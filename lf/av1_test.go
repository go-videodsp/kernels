package lf

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

// av1Oracle is the sample filtering process of AV1 (7.14.6), one line at a
// time on the plane itself, in the shape of the decoder that uses these
// kernels (internal/postfilter of go-avkit/av1): the reference the kernels
// must equal bit for bit.
func av1Oracle(pix []uint16, off, stride int, vertical bool, size int, chroma bool, lines, limit, blimit, thresh, bitDepth int) {
	step, lineStep := stride, 1
	if vertical {
		step, lineStep = 1, stride
	}
	plane := 0
	if chroma {
		plane = 1
	}
	for l := 0; l < lines; l++ {
		oracleSample(pix, off+l*lineStep, step, bitDepth, plane, limit, blimit, thresh, size)
	}
}

func oAbs(a int) int {
	if a < 0 {
		return -a
	}
	return a
}

func oClip3(lo, hi, v int) int { return max(lo, min(hi, v)) }

func oracleSample(pix []uint16, at, step, bitDepth, plane, limit, blimit, thresh, filterSize int) {
	q := func(k int) int { return int(pix[at+k*step]) }
	pp := func(k int) int { return int(pix[at-(k+1)*step]) }
	bd := uint(bitDepth - 8)
	q0, q1, p0, p1 := q(0), q(1), pp(0), pp(1)

	hev := oAbs(p1-p0) > thresh<<bd || oAbs(q1-q0) > thresh<<bd
	filterLen := 16
	switch {
	case filterSize == 4:
		filterLen = 4
	case plane != 0:
		filterLen = 6
	case filterSize == 8:
		filterLen = 8
	}
	limitBd, blimitBd := limit<<bd, blimit<<bd
	mask := oAbs(p1-p0) > limitBd || oAbs(q1-q0) > limitBd || oAbs(p0-q0)*2+oAbs(p1-q1)/2 > blimitBd
	var q2, q3, p2, p3 int
	if filterLen >= 6 {
		q2, p2 = q(2), pp(2)
		mask = mask || oAbs(p2-p1) > limitBd || oAbs(q2-q1) > limitBd
	}
	if filterLen >= 8 {
		q3, p3 = q(3), pp(3)
		mask = mask || oAbs(p3-p2) > limitBd || oAbs(q3-q2) > limitBd
	}
	if mask {
		return
	}
	t := 1 << bd
	flat := false
	if filterSize >= 8 {
		m := oAbs(p1-p0) > t || oAbs(q1-q0) > t || oAbs(p2-p0) > t || oAbs(q2-q0) > t
		if filterLen >= 8 {
			m = m || oAbs(p3-p0) > t || oAbs(q3-q0) > t
		}
		flat = !m
	}
	flat2 := false
	if filterSize >= 16 {
		flat2 = !(oAbs(pp(6)-p0) > t || oAbs(q(6)-q0) > t ||
			oAbs(pp(5)-p0) > t || oAbs(q(5)-q0) > t ||
			oAbs(pp(4)-p0) > t || oAbs(q(4)-q0) > t)
	}
	switch {
	case filterSize == 4 || !flat:
		lo, hi := -(1 << uint(bitDepth-1)), 1<<uint(bitDepth-1)-1
		c := func(v int) int { return oClip3(lo, hi, v) }
		off := 0x80 << uint(bitDepth-8)
		ps1, ps0, qs0, qs1 := p1-off, p0-off, q0-off, q1-off
		filter := 0
		if hev {
			filter = c(ps1 - qs1)
		}
		filter = c(filter + 3*(qs0-ps0))
		filter1 := c(filter+4) >> 3
		filter2 := c(filter+3) >> 3
		pix[at] = uint16(c(qs0-filter1) + off)
		pix[at-step] = uint16(c(ps0+filter2) + off)
		if !hev {
			filter = (filter1 + 1) >> 1
			pix[at+step] = uint16(c(qs1-filter) + off)
			pix[at-2*step] = uint16(c(ps1+filter) + off)
		}
	case filterSize == 8 || !flat2:
		oracleWide(pix, at, step, plane, 3)
	default:
		oracleWide(pix, at, step, plane, 4)
	}
}

func oracleWide(pix []uint16, at, step, plane int, log2Size uint) {
	n, n2 := 6, 1
	if log2Size == 3 {
		if plane == 0 {
			n, n2 = 3, 0
		} else {
			n = 2
		}
	}
	var F [12]int
	for i := -n; i < n; i++ {
		t := 0
		for j := -n; j <= n; j++ {
			p := oClip3(-(n + 1), n, i+j)
			tap := 1
			if oAbs(j) <= n2 {
				tap = 2
			}
			t += int(pix[at+p*step]) * tap
		}
		F[i+n] = (t + 1<<(log2Size-1)) >> log2Size
	}
	for i := -n; i < n; i++ {
		pix[at+i*step] = uint16(F[i+n])
	}
}

// av1Case is one randomly drawn edge.
type av1Case struct {
	size, lines, bitDepth, limit, blimit, thresh int
	chroma, vertical                             bool
}

const av1Guard = 0xBEEF

// av1Plane builds a plane of w x h samples whose area around the edge follows
// one of several patterns: the wide filters only run on flat-ish data, the
// narrow one on steps, the mask on noise.
func av1Plane(rng *rand.Rand, w, h, bitDepth int) []uint16 {
	maxv := 1<<bitDepth - 1
	pix := make([]uint16, w*h)
	switch rng.Intn(5) {
	case 0: // noise over the full range
		for i := range pix {
			pix[i] = uint16(rng.Intn(maxv + 1))
		}
	case 1: // flat with a few steps of one unit of the bit depth
		base := rng.Intn(maxv + 1)
		unit := 1 << uint(bitDepth-8)
		for i := range pix {
			pix[i] = uint16(oClip3(0, maxv, base+rng.Intn(3)*unit-unit))
		}
	case 2: // gentle noise
		base := rng.Intn(maxv + 1)
		amp := 1 + rng.Intn(24<<uint(bitDepth-8))
		for i := range pix {
			pix[i] = uint16(oClip3(0, maxv, base+rng.Intn(2*amp+1)-amp))
		}
	case 3: // a step across the middle, both sides gentle
		a, b := rng.Intn(maxv+1), rng.Intn(maxv+1)
		amp := 1 + rng.Intn(4<<uint(bitDepth-8))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := a
				if x >= w/2 {
					v = b
				}
				pix[y*w+x] = uint16(oClip3(0, maxv, v+rng.Intn(2*amp+1)-amp))
			}
		}
	default: // extremes
		for i := range pix {
			pix[i] = uint16([]int{0, maxv, maxv / 2, 1, maxv - 1}[rng.Intn(5)])
		}
	}
	return pix
}

func av1Draw(rng *rand.Rand) av1Case {
	c := av1Case{
		lines:    []int{4, 8}[rng.Intn(2)],
		bitDepth: []int{8, 10, 12}[rng.Intn(3)],
		vertical: rng.Intn(2) == 0,
		chroma:   rng.Intn(3) == 0,
	}
	if c.chroma {
		c.size = []int{4, 8}[rng.Intn(2)]
	} else {
		c.size = []int{4, 8, 16}[rng.Intn(3)]
	}
	switch rng.Intn(4) {
	case 0: // the strengths the decoder derives
		lvl := rng.Intn(64)
		c.limit = max(1, lvl)
		c.blimit = 2*(lvl+2) + c.limit
		c.thresh = lvl >> 4
	case 1: // the whole range
		c.limit, c.blimit, c.thresh = rng.Intn(256), rng.Intn(256), rng.Intn(256)
	case 2: // permissive: every mask test passes unless the data is wild
		c.limit, c.blimit, c.thresh = 40+rng.Intn(24), 150+rng.Intn(100), rng.Intn(4)
	default:
		c.limit, c.blimit, c.thresh = 255, 255, 255
	}
	return c
}

// av1Run runs the kernel and the oracle on copies of one plane and fails when
// they differ; it returns the number of samples the filter changed.
func av1Compare(t testing.TB, pix []uint16, w int, c av1Case, off int) int {
	t.Helper()
	got := append([]uint16(nil), pix...)
	want := append([]uint16(nil), pix...)
	AV1Edge(got, off, w, c.vertical, c.size, c.chroma, c.lines, c.limit, c.blimit, c.thresh, c.bitDepth)
	av1Oracle(want, off, w, c.vertical, c.size, c.chroma, c.lines, c.limit, c.blimit, c.thresh, c.bitDepth)
	changed := 0
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("%+v off %d: sample %d is %d, want %d", c, off, i, got[i], want[i])
		}
		if got[i] != pix[i] {
			changed++
		}
	}
	return changed
}

// av1Place returns the offset of q0 for a w x h plane with the edge in the
// middle, and the plane size that holds the largest window.
const av1W, av1H = 40, 40

func av1Off(vertical bool) int {
	if vertical {
		return 16*av1W + 20
	}
	return 20*av1W + 16
}

func TestAV1EdgeAgainstOracle(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	changedWide := map[string]int{}
	for n := 0; n < 40000; n++ {
		c := av1Draw(rng)
		pix := av1Plane(rng, av1W, av1H, c.bitDepth)
		ch := av1Compare(t, pix, av1W, c, av1Off(c.vertical))
		if ch > 0 && c.size >= 8 {
			changedWide[strings.Join([]string{string(rune('0' + c.size/8)), map[bool]string{false: "luma", true: "chroma"}[c.chroma]}, " ")]++
		}
	}
	// The generator must reach the wide filters, or the equality means little.
	for _, k := range []string{"1 luma", "2 luma", "1 chroma"} {
		if changedWide[k] < 100 {
			t.Errorf("only %d edges of kind %q changed a sample", changedWide[k], k)
		}
	}
}

// Every changed sample of a size-16 edge that lies outside the narrow filter's
// reach proves the wide-16 path ran; count them directly.
func TestAV1EdgeReachesTheWideFilters(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	reach := map[int]int{}
	for n := 0; n < 20000; n++ {
		c := av1Draw(rng)
		c.size, c.chroma = 16, false
		pix := av1Plane(rng, av1W, av1H, c.bitDepth)
		off := av1Off(c.vertical)
		got := append([]uint16(nil), pix...)
		AV1Edge(got, off, av1W, c.vertical, 16, false, c.lines, c.limit, c.blimit, c.thresh, c.bitDepth)
		step := av1W
		if c.vertical {
			step = 1
		}
		for k := 3; k <= 6; k++ { // p3..p6: only the wide-16 filter writes p3..p5
			if got[off-(k+1)*step] != pix[off-(k+1)*step] {
				reach[k]++
			}
		}
	}
	for k := 3; k <= 5; k++ { // p5 is the last sample that is written
		if reach[k] == 0 {
			t.Errorf("p%d was never written", k)
		}
	}
	if reach[6] != 0 {
		t.Errorf("p6 was written %d times", reach[6])
	}
}

// Nothing outside the written window moves, whatever the stride.
func TestAV1EdgeLeavesTheRestAlone(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for n := 0; n < 3000; n++ {
		c := av1Draw(rng)
		w := 24 + rng.Intn(20)
		pix := av1Plane(rng, w, 40, c.bitDepth)
		off := 20*w + 10 + rng.Intn(4)
		if c.vertical {
			off = 12*w + 12 + rng.Intn(8)
		}
		av1Compare(t, pix, w, c, off) // equality with the oracle covers every sample
	}
}

func TestAV1EdgeRefusals(t *testing.T) {
	pix := make([]uint16, 64*64)
	for _, tc := range []struct {
		name string
		call func()
	}{
		{"size", func() { AV1Edge(pix, 2000, 64, false, 6, false, 4, 1, 1, 0, 8) }},
		{"chroma16", func() { AV1Edge(pix, 2000, 64, false, 16, true, 4, 1, 1, 0, 8) }},
		{"lines", func() { AV1Edge(pix, 2000, 64, false, 4, false, 5, 1, 1, 0, 8) }},
		{"depth", func() { AV1Edge(pix, 2000, 64, false, 4, false, 4, 1, 1, 0, 9) }},
		{"strength", func() { AV1Edge(pix, 2000, 64, false, 4, false, 4, 256, 1, 0, 8) }},
		{"negative strength", func() { AV1Edge(pix, 2000, 64, false, 4, false, 4, 1, -1, 0, 8) }},
		{"offset", func() { AV1Edge(pix, len(pix), 64, false, 4, false, 4, 1, 1, 0, 8) }},
		{"negative offset", func() { AV1Edge(pix, -1, 64, false, 4, false, 4, 1, 1, 0, 8) }},
		{"above", func() { AV1Edge(pix, 64*3+20, 64, false, 16, false, 4, 1, 1, 0, 8) }},
		{"below", func() { AV1Edge(pix, len(pix)-64*5, 64, false, 16, false, 4, 1, 1, 0, 8) }},
		{"left", func() { AV1Edge(pix, 4, 64, true, 16, false, 4, 1, 1, 0, 8) }},
		{"right", func() { AV1Edge(pix, len(pix)-1, 64, true, 16, false, 4, 1, 1, 0, 8) }},
		{"last column", func() { AV1Edge(pix[:len(pix)-3*64-5], len(pix)-3*64-6, 64, true, 16, false, 4, 1, 1, 0, 8) }},
		{"lines past the end", func() { AV1Edge(pix, len(pix)-10, 64, true, 4, false, 8, 1, 1, 0, 8) }},
		{"huge stride", func() { AV1Edge(pix, 2000, math.MaxInt, false, 16, false, 4, 1, 1, 0, 8) }},
		{"negative stride", func() { AV1Edge(pix, 2000, -64, false, 4, false, 4, 1, 1, 0, 8) }},
		{"small stride", func() { AV1Edge(pix, 2000, 3, false, 4, false, 4, 1, 1, 0, 8) }},
		{"small vertical stride", func() { AV1Edge(pix, 2000, 5, true, 8, false, 4, 1, 1, 0, 8) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				v := recover()
				s, _ := v.(string)
				if !strings.HasPrefix(s, "lf: AV1Edge: ") {
					t.Fatalf("recovered %v, want an lf: AV1Edge: panic", v)
				}
			}()
			tc.call()
		})
	}
}

// The tightest windows are accepted, and nothing outside them is touched.
func TestAV1EdgeTightWindows(t *testing.T) {
	for _, vertical := range []bool{false, true} {
		for _, size := range []int{4, 8, 16} {
			for _, chroma := range []bool{false, true} {
				if chroma && size == 16 {
					continue
				}
				_, r := av1KindOf(size, chroma)
				for _, lines := range []int{4, 8} {
					// A plane that is exactly the window, in a slice of the same length.
					w, h := 2*r, lines
					if !vertical {
						w, h = lines, 2*r
					}
					rng := rand.New(rand.NewSource(int64(size*100 + lines)))
					pix := av1Plane(rng, w, h, 10)
					off := r // vertical: q0 is column r of row 0
					if !vertical {
						off = r * w
					}
					c := av1Case{size, lines, 10, 40, 200, 2, chroma, vertical}
					av1Compare(t, pix, w, c, off)
				}
			}
		}
	}
}

func TestAV1EdgeAllocatesNothing(t *testing.T) {
	pix := make([]uint16, av1W*av1H)
	for i := range pix {
		pix[i] = uint16(500 + i%3)
	}
	for _, size := range []int{4, 8, 16} {
		for _, vertical := range []bool{false, true} {
			off := av1Off(vertical)
			n := testing.AllocsPerRun(50, func() {
				AV1Edge(pix, off, av1W, vertical, size, false, 8, 40, 150, 1, 10)
			})
			if n != 0 {
				t.Errorf("size %d vertical %v: %v allocations", size, vertical, n)
			}
		}
	}
}

func TestAV1Clip3(t *testing.T) {
	for _, c := range []struct{ lo, hi, v, want int }{
		{-8, 7, -9, -8}, {-8, 7, -8, -8}, {-8, 7, 0, 0}, {-8, 7, 7, 7}, {-8, 7, 8, 7},
	} {
		if got := av1Clip3(c.lo, c.hi, c.v); got != c.want {
			t.Errorf("av1Clip3(%d, %d, %d) = %d, want %d", c.lo, c.hi, c.v, got, c.want)
		}
	}
	for _, c := range [][3]int{{3, 5, 2}, {5, 3, 2}, {4, 4, 0}} {
		if got := av1AbsDiff(c[0], c[1]); got != c[2] {
			t.Errorf("av1AbsDiff(%d, %d) = %d, want %d", c[0], c[1], got, c[2])
		}
	}
}

func benchAV1(b *testing.B, size int, vertical bool, bitDepth int, kernel bool) {
	pix := make([]uint16, av1W*av1H)
	for i := range pix {
		pix[i] = uint16((500 + i%3) >> uint(10-bitDepth))
	}
	off := av1Off(vertical)
	lim, blim, th := 40, 150, 1
	b.ReportAllocs()
	b.SetBytes(int64(8 * 2 * size))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if kernel {
			AV1Edge(pix, off, av1W, vertical, size, false, 8, lim, blim, th, bitDepth)
		} else {
			av1Oracle(pix, off, av1W, vertical, size, false, 8, lim, blim, th, bitDepth)
		}
	}
}

func BenchmarkAV1Edge(b *testing.B) {
	for _, bd := range []int{8, 10} {
		for _, size := range []int{4, 8, 16} {
			for _, vertical := range []bool{false, true} {
				for _, kernel := range []bool{true, false} {
					name := map[bool]string{true: "kernel", false: "portable"}[kernel]
					dir := map[bool]string{true: "v", false: "h"}[vertical]
					b.Run(name+"/"+dir+string(rune('0'+size/4))+"/"+string(rune('0'+bd/10))+string(rune('0'+bd%10))+"bit", func(b *testing.B) {
						benchAV1(b, size, vertical, bd, kernel)
					})
				}
			}
		}
	}
}

func FuzzAV1Edge(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, uint8(0), uint8(0), uint8(0), uint8(7), uint8(40), uint8(150), uint8(2))
	f.Add([]byte{255, 255, 0, 0, 255, 255, 0, 0}, uint8(1), uint8(2), uint8(1), uint8(2), uint8(255), uint8(255), uint8(255))
	f.Fuzz(func(t *testing.T, data []byte, sel, depth, pos, lines, limit, blimit, thresh uint8) {
		c := av1Case{
			size:     []int{4, 8, 16}[int(sel)%3],
			chroma:   sel&4 != 0,
			vertical: sel&8 != 0,
			lines:    []int{4, 8}[int(lines)&1],
			bitDepth: []int{8, 10, 12}[int(depth)%3],
			limit:    int(limit), blimit: int(blimit), thresh: int(thresh),
		}
		if c.chroma && c.size == 16 {
			c.size = 8
		}
		pix := make([]uint16, av1W*av1H)
		maxv := 1<<c.bitDepth - 1
		for i := range pix {
			if len(data) > 0 {
				pix[i] = uint16(int(data[i%len(data)]) * maxv / 255)
			}
		}
		off := av1Off(c.vertical) + int(pos%4)
		av1Compare(t, pix, av1W, c, off)
	})
}
