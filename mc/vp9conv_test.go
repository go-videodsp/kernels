package mc

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// The three VP9 interpolation kernels of libvpx (vp9_filter.c: regular, sharp
// and smooth, sixteen positions each; position 0 is the full-sample kernel).
var vp9Regular = [16][8]int16{
	{0, 0, 0, 128, 0, 0, 0, 0}, {0, 1, -5, 126, 8, -3, 1, 0}, {-1, 3, -10, 122, 18, -6, 2, 0}, {-1, 4, -13, 118, 27, -9, 3, -1},
	{-1, 4, -16, 112, 37, -11, 4, -1}, {-1, 5, -18, 105, 48, -14, 4, -1}, {-1, 5, -19, 97, 58, -16, 5, -1}, {-1, 6, -19, 88, 68, -18, 5, -1},
	{-1, 6, -19, 78, 78, -19, 6, -1}, {-1, 5, -18, 68, 88, -19, 6, -1}, {-1, 5, -16, 58, 97, -19, 5, -1}, {-1, 4, -14, 48, 105, -18, 5, -1},
	{-1, 4, -11, 37, 112, -16, 4, -1}, {-1, 3, -9, 27, 118, -13, 4, -1}, {0, 2, -6, 18, 122, -10, 3, -1}, {0, 1, -3, 8, 126, -5, 1, 0},
}

var vp9Sharp = [16][8]int16{
	{0, 0, 0, 128, 0, 0, 0, 0}, {-1, 3, -7, 127, 8, -3, 1, 0}, {-2, 5, -13, 125, 17, -6, 3, -1}, {-3, 7, -17, 121, 27, -10, 5, -2},
	{-4, 9, -20, 115, 37, -13, 6, -2}, {-4, 10, -23, 108, 48, -16, 8, -3}, {-4, 10, -24, 100, 59, -19, 9, -3}, {-4, 11, -24, 90, 70, -21, 10, -4},
	{-4, 11, -23, 80, 80, -23, 11, -4}, {-4, 10, -21, 70, 90, -24, 11, -4}, {-3, 9, -19, 59, 100, -24, 10, -4}, {-3, 8, -16, 48, 108, -23, 10, -4},
	{-2, 6, -13, 37, 115, -20, 9, -4}, {-2, 5, -10, 27, 121, -17, 7, -3}, {-1, 3, -6, 17, 125, -13, 5, -2}, {0, 1, -3, 8, 127, -7, 3, -1},
}

var vp9Smooth = [16][8]int16{
	{0, 0, 0, 128, 0, 0, 0, 0}, {-3, -1, 32, 64, 38, 1, -3, 0}, {-2, -2, 29, 63, 41, 2, -3, 0}, {-2, -2, 26, 63, 43, 4, -4, 0},
	{-2, -3, 24, 62, 46, 5, -4, 0}, {-2, -3, 21, 60, 49, 7, -4, 0}, {-1, -4, 18, 59, 51, 9, -4, 0}, {-1, -4, 16, 57, 53, 12, -4, -1},
	{-1, -4, 14, 55, 55, 14, -4, -1}, {-1, -4, 12, 53, 57, 16, -4, -1}, {0, -4, 9, 51, 59, 18, -4, -1}, {0, -4, 7, 49, 60, 21, -3, -2},
	{0, -4, 5, 46, 62, 24, -3, -2}, {0, -4, 4, 43, 63, 26, -2, -2}, {0, -3, 2, 41, 63, 29, -2, -2}, {0, -3, 1, 38, 64, 32, -1, -3},
}

// allTaps is every kernel row of the three filters (the full-sample row is in
// it three times), plus the bilinear rows libvpx uses for 2-tap prediction.
func allTaps() [][8]int16 {
	var out [][8]int16
	for _, f := range [][16][8]int16{vp9Regular, vp9Sharp, vp9Smooth} {
		out = append(out, f[:]...)
	}
	for i := 0; i < 16; i++ {
		out = append(out, [8]int16{0, 0, 0, int16(128 - 8*i), int16(8 * i), 0, 0, 0})
	}
	return out
}

// convPlane is n samples of one of four kinds: noise, 0/255 noise (the inputs
// that reach the extreme sums), a flat plane and a ramp.
func convPlane(r *rand.Rand, n, kind int) []byte {
	p := make([]byte, n)
	switch kind {
	case 0:
		r.Read(p)
	case 1:
		for i := range p {
			p[i] = byte(255 * r.Intn(2))
		}
	case 2:
		v := byte(r.Intn(256))
		for i := range p {
			p[i] = v
		}
	default:
		for i := range p {
			p[i] = byte(i*7 + r.Intn(3))
		}
	}
	return p
}

type convCall struct {
	kind int // 0 horizontal, 1 vertical, 2 both
	avg  bool
}

var convCalls = []convCall{{0, false}, {1, false}, {2, false}, {0, true}, {1, true}, {2, true}}

func (c convCall) String() string {
	return fmt.Sprintf("%s/avg=%v", [3]string{"H", "V", "HV"}[c.kind], c.avg)
}

// footprint is the columns and rows of the source window of a call.
func (c convCall) footprint(w, h int) (cols, rows int) {
	cols, rows = w, h
	if c.kind != 1 {
		cols = w + 7
	}
	if c.kind != 0 {
		rows = h + 7
	}
	return
}

// run calls the public function of c.
func (c convCall) run(dst []byte, ds int, src []byte, off, ss int, th, tv *[8]int16, w, h int) {
	switch {
	case c.kind == 0 && !c.avg:
		VP9Convolve8H(dst, ds, src, off, ss, th, w, h)
	case c.kind == 1 && !c.avg:
		VP9Convolve8V(dst, ds, src, off, ss, tv, w, h)
	case c.kind == 2 && !c.avg:
		VP9Convolve8(dst, ds, src, off, ss, th, tv, w, h)
	case c.kind == 0:
		VP9Convolve8AvgH(dst, ds, src, off, ss, th, w, h)
	case c.kind == 1:
		VP9Convolve8AvgV(dst, ds, src, off, ss, tv, w, h)
	default:
		VP9Convolve8Avg(dst, ds, src, off, ss, th, tv, w, h)
	}
}

// ref is the same call on the scalar reference.
func (c convCall) ref(dst []byte, ds int, src []byte, off, ss int, th, tv *[8]int16, w, h int) {
	switch c.kind {
	case 0:
		vp9ConvRef(dst, ds, src, off, ss, th, w, h, false, c.avg)
	case 1:
		vp9ConvRef(dst, ds, src, off, ss, tv, w, h, true, c.avg)
	default:
		tmp := make([]byte, (h+7)*w)
		vp9ConvRef(tmp, w, src, off, ss, th, w, h+7, false, false)
		vp9ConvRef(dst, ds, tmp, 0, w, tv, w, h, true, c.avg)
	}
}

// The reference is the arithmetic of vpx_convolve.c: a hand-checked block.
func TestVP9ConvRefArithmetic(t *testing.T) {
	// taps (0 0 0 64 64 0 0 0): the average of two neighbours, rounded up.
	taps := [8]int16{0, 0, 0, 64, 64, 0, 0, 0}
	src := []byte{9, 9, 9, 10, 13, 255, 0, 0, 0, 0, 0, 0}
	dst := make([]byte, 3)
	vp9ConvRef(dst, 3, src, 0, 12, &taps, 3, 1, false, false)
	if want := []byte{12, 134, 128}; !bytes.Equal(dst, want) { // (10+13+1)/2, (13+255+1)/2, (255+0+1)/2
		t.Errorf("rounded mean = %v, want %v", dst, want)
	}
	// avg: (dst + res + 1) >> 1.
	dst = []byte{20, 21, 0}
	vp9ConvRef(dst, 3, src, 0, 12, &taps, 3, 1, false, true)
	if want := []byte{16, 78, 64}; !bytes.Equal(dst, want) {
		t.Errorf("avg = %v, want %v", dst, want)
	}
	// Clipping: a sharpening kernel over a step overshoots both ways.
	sharp := [8]int16{0, 0, -32, 96, 96, -32, 0, 0}
	dst = make([]byte, 1)
	vp9ConvRef(dst, 1, []byte{0, 0, 255, 0, 0, 255, 0, 0}, 0, 8, &sharp, 1, 1, false, false) // -127
	if dst[0] != 0 {
		t.Errorf("low clip = %v, want 0", dst)
	}
	vp9ConvRef(dst, 1, []byte{0, 0, 0, 255, 255, 0, 0, 0}, 0, 8, &sharp, 1, 1, false, false) // 383
	if dst[0] != 255 {
		t.Errorf("high clip = %v, want 255", dst)
	}
}

// Every public function equals the reference, for every kernel row, on the
// widths of the assembly classes and the widths it leaves to the reference,
// over a destination larger than the block (the bytes around it must not be
// written).
func TestVP9ConvMatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	taps := allTaps()
	for _, c := range convCalls {
		for _, w := range []int{1, 4, 8, 12, 16, 24, 32, 64, 96} {
			for _, h := range []int{1, 2, 3, 8, 16, 33, 64} {
				if w == 96 && h > 8 {
					continue
				}
				t.Run(fmt.Sprintf("%v/%dx%d", c, w, h), func(t *testing.T) {
					cols, rows := c.footprint(w, h)
					for round := 0; round < 12; round++ {
						ss := cols + r.Intn(40)
						ds := w + r.Intn(9)
						off := r.Intn(5)
						src := convPlane(r, off+(rows-1)*ss+cols, round%4)
						dst := convPlane(r, (h-1)*ds+w+r.Intn(5), round%4)
						want := append([]byte(nil), dst...)
						th, tv := &taps[r.Intn(len(taps))], &taps[r.Intn(len(taps))]
						c.ref(want, ds, src, off, ss, th, tv, w, h)
						c.run(dst, ds, src, off, ss, th, tv, w, h)
						if !bytes.Equal(dst, want) {
							t.Fatalf("round %d taps %v %v: differs from the reference", round, *th, *tv)
						}
					}
				})
			}
		}
	}
}

// Random kernels (every tap in the int8 range, small and large, the ones the
// exactness proof accepts and the ones it refuses) on 0/255 noise, which
// reaches the extreme sums: the proof must hold for the kernels it accepts and
// the reference must take the others.
func TestVP9ConvRandomTaps(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	accepted, refused := 0, 0
	for round := 0; round < 4000; round++ {
		var taps [8]int16
		scale := []int{4, 20, 60, 128}[r.Intn(4)]
		for k := range taps {
			taps[k] = int16(r.Intn(2*scale) - scale)
			if r.Intn(8) == 0 {
				taps[k] = int16([]int{-128, 127, 0}[r.Intn(3)])
			}
		}
		if _, ok := vp9ConvPairs(&taps); ok {
			accepted++
		} else {
			refused++
		}
		for _, c := range convCalls[:2] {
			w, h := []int{4, 8, 16, 32, 64}[r.Intn(5)], 1+r.Intn(8)
			cols, rows := c.footprint(w, h)
			src := convPlane(r, (rows-1)*cols+cols, 1)
			dst := make([]byte, w*h)
			want := make([]byte, w*h)
			c.ref(want, w, src, 0, cols, &taps, &taps, w, h)
			c.run(dst, w, src, 0, cols, &taps, &taps, w, h)
			if !bytes.Equal(dst, want) {
				t.Fatalf("taps %v %v: differs from the reference", taps, c)
			}
		}
	}
	if accepted < 500 || refused < 500 {
		t.Errorf("the property test saw %d accepted and %d refused kernels", accepted, refused)
	}
}

// The exact sums: for the kernels of the proof, the sample vector that
// maximises (255 under positive taps, 0 under negative) and the one that
// minimises the sum, on both directions.
func TestVP9ConvExtremeSums(t *testing.T) {
	for i, taps := range allTaps() {
		for _, flip := range []bool{false, true} {
			for _, c := range convCalls[:2] {
				col := make([]byte, 8)
				for k := range col {
					if (taps[k] > 0) != flip {
						col[k] = 255
					}
				}
				w, h := 16, 4
				cols, rows := c.footprint(w, h)
				src := make([]byte, rows*cols)
				for y := 0; y < rows; y++ {
					for x := 0; x < cols; x++ {
						if c.kind == 0 {
							src[y*cols+x] = col[x%8]
						} else {
							src[y*cols+x] = col[y%8]
						}
					}
				}
				dst, want := make([]byte, w*h), make([]byte, w*h)
				c.ref(want, w, src, 0, cols, &taps, &taps, w, h)
				c.run(dst, w, src, 0, cols, &taps, &taps, w, h)
				if !bytes.Equal(dst, want) {
					t.Fatalf("taps #%d %v flip=%v %v: differs from the reference", i, taps, flip, c)
				}
			}
		}
	}
}

// The proof accepts every interpolation kernel of VP9 but the full-sample one
// (128 does not fit a signed byte), and refuses sums that could leave int16.
func TestVP9ConvPairs(t *testing.T) {
	for name, f := range map[string][16][8]int16{"regular": vp9Regular, "sharp": vp9Sharp, "smooth": vp9Smooth} {
		for i := range f {
			_, ok := vp9ConvPairs(&f[i])
			if ok != (i != 0) {
				t.Errorf("%s[%d] %v: accepted=%v", name, i, f[i], ok)
			}
		}
	}
	pairs, ok := vp9ConvPairs(&[8]int16{-1, 3, -7, 127, 8, -3, 1, 0})
	if !ok || pairs != [4]uint16{0x03ff, 0x7ff9, 0xfd08, 0x0001} {
		t.Errorf("pairs = %#x, %v", pairs, ok)
	}
	for _, bad := range [][8]int16{
		{0, 0, 0, 128, 0, 0, 0, 0},        // 128 is not a signed byte
		{0, 0, 0, -129, 0, 0, 0, 0},       // neither is -129
		{127, 127, 127, 0, 0, 0, 0, 0},    // pair 0 alone reaches 64770
		{127, 0, 0, 0, 0, 0, 127, 127},    // pair 0 + pair 3 reach 32385 + 32385
		{127, 0, 2, 0, 2, 0, 0, 0},        // the partial sum with the smaller middle pair and 64 reaches 32959
		{-128, -128, 0, 0, 0, 0, 0, 0},    // the pair sum reaches -65280
		{-100, 0, 0, 0, 0, 0, -100, -50},  // pair 0 + pair 3 reach -38250
		{-31, 0, -35, 0, -35, 0, -31, 0},  // only the last add (the larger middle pair) falls below -32768
		{0, 0, -128, -128, 0, 0, 0, 0},    // a middle pair alone reaches -65280
		{-19, 10, 127, 7, -20, 14, 0, -4}, // the larger middle pair alone reaches 34170 and saturates under a negative sum
		{127, 0, -10, 0, 0, 0, 127, 0},    // pair 0 + pair 3 saturate before a negative middle pair
	} {
		if _, ok := vp9ConvPairs(&bad); ok {
			t.Errorf("%v accepted", bad)
		}
	}
	// Both middle pairs at 32385 fit: only the last add saturates, at the top.
	if _, ok := vp9ConvPairs(&[8]int16{0, 0, 127, 0, 127, 0, 0, 0}); !ok {
		t.Error("two middle pairs of 127 must be accepted")
	}
}

// Sizes outside the stack intermediate of the 2-D forms (w or h above 64) run
// the reference and still give the 2-D result.
func TestVP9Conv2DLarge(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, c := range convCalls[2:3] {
		for _, wh := range [][2]int{{128, 4}, {4, 65}, {70, 70}} {
			w, h := wh[0], wh[1]
			cols, rows := c.footprint(w, h)
			src := convPlane(r, rows*cols, 0)
			dst, want := make([]byte, w*h), make([]byte, w*h)
			c.ref(want, w, src, 0, cols, &vp9Sharp[5], &vp9Regular[9], w, h)
			c.run(dst, w, src, 0, cols, &vp9Sharp[5], &vp9Regular[9], w, h)
			if !bytes.Equal(dst, want) {
				t.Errorf("%v %dx%d: differs from the reference", c, w, h)
			}
		}
	}
}

// A call panics, before writing, when a footprint does not fit or a stride is
// out of range.
func TestVP9ConvPanics(t *testing.T) {
	taps := &vp9Regular[3]
	for _, c := range convCalls {
		cols, rows := c.footprint(16, 8)
		n := (rows-1)*cols + cols
		for _, tc := range []struct {
			name         string
			src, dst, ds int
			ss, off      int
			w, h         int
		}{
			{"source one short", n - 1, 128, 16, cols, 0, 16, 8},
			{"offset moves it out", n, 128, 16, cols, 1, 16, 8},
			{"destination one short", n, 127, 16, cols, 0, 16, 8},
			{"destination stride below the width", n, 128, 15, cols, 0, 16, 8},
			{"negative source stride", n, 128, 16, -1, 0, 16, 8},
			{"negative width", n, 128, 16, cols, 0, -1, 8},
			{"negative height", n, 128, 16, cols, 0, 16, -1},
			{"huge source stride", n, 128, 16, math.MaxInt, 0, 16, 8},
			{"huge destination stride", n, 128, math.MaxInt, cols, 0, 16, 8},
		} {
			t.Run(fmt.Sprintf("%v/%s", c, tc.name), func(t *testing.T) {
				src, dst := make([]byte, tc.src), bytes.Repeat([]byte{0x5a}, tc.dst)
				func() {
					defer func() {
						if recover() == nil {
							t.Error("no panic")
						}
					}()
					c.run(dst, tc.ds, src, tc.off, tc.ss, taps, taps, tc.w, tc.h)
				}()
				if !bytes.Equal(dst, bytes.Repeat([]byte{0x5a}, tc.dst)) {
					t.Error("a refused call wrote to the destination")
				}
			})
		}
	}
}

// An empty block is a no-op whatever the slices are.
func TestVP9ConvEmpty(t *testing.T) {
	for _, c := range convCalls {
		c.run(nil, 0, nil, 0, 0, &vp9Regular[3], &vp9Regular[3], 0, 0)
		c.run(nil, 0, nil, 0, 0, &vp9Regular[3], &vp9Regular[3], 16, 0)
		for _, wh := range [][2]int{{-1, 0}, {0, -1}, {-1, 16}, {16, -1}} {
			func() {
				defer func() {
					if recover() == nil {
						t.Errorf("%v %dx%d: no panic", c, wh[0], wh[1])
					}
				}()
				c.run(make([]byte, 64), 16, make([]byte, 4096), 0, 64, &vp9Regular[3], &vp9Regular[3], wh[0], wh[1])
			}()
		}
		c.run(nil, 0, nil, 0, 0, &vp9Regular[3], &vp9Regular[3], 0, 16)
	}
}

func BenchmarkVP9Conv(b *testing.B) {
	r := rand.New(rand.NewSource(5))
	for _, c := range []convCall{{0, false}, {1, false}, {2, false}, {2, true}} {
		for _, wh := range [][2]int{{4, 4}, {8, 8}, {16, 16}, {32, 32}, {64, 64}} {
			w, h := wh[0], wh[1]
			cols, rows := c.footprint(w, h)
			src := convPlane(r, rows*cols+64, 0)
			dst := make([]byte, w*h)
			for _, impl := range []string{"asm", "ref"} {
				b.Run(fmt.Sprintf("%v/%dx%d/%s", c, w, h, impl), func(b *testing.B) {
					b.SetBytes(int64(w * h))
					for i := 0; i < b.N; i++ {
						if impl == "asm" {
							c.run(dst, w, src, 0, cols, &vp9Sharp[5], &vp9Sharp[11], w, h)
						} else {
							c.ref(dst, w, src, 0, cols, &vp9Sharp[5], &vp9Sharp[11], w, h)
						}
					}
				})
			}
		}
	}
}
