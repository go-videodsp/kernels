package lf

import (
	"bytes"
	"math"
	"math/rand"
	"testing"
)

// vp8RowPlanes is the arguments of one VP8FilterRow call.
type vp8RowPlanes struct {
	y, u, v          []byte
	yOff, uOff, vOff int
	ys, cs           int
}

func (p vp8RowPlanes) clone() vp8RowPlanes {
	p.y = append([]byte(nil), p.y...)
	p.u = append([]byte(nil), p.u...)
	p.v = append([]byte(nil), p.v...)
	return p
}

func (p vp8RowPlanes) equal(q vp8RowPlanes) bool {
	return bytes.Equal(p.y, q.y) && bytes.Equal(p.u, q.u) && bytes.Equal(p.v, q.v)
}

func (p vp8RowPlanes) filter(mbs []VP8MBFilter) {
	VP8FilterRow(p.y, p.u, p.v, p.yOff, p.uOff, p.vOff, p.ys, p.cs, mbs)
}

// perEdge is VP8FilterRow written as the per-edge public calls, in the order of
// vp8_loop_filter_row_normal.
func (p vp8RowPlanes) perEdge(mbs []VP8MBFilter) {
	for i, m := range mbs {
		y, u, v := p.yOff+16*i, p.uOff+8*i, p.vOff+8*i
		if m.Edges&VP8Left != 0 {
			VP8MBLoopFilterV(p.y, y, p.ys, m.MBLimit, m.Limit, m.Thresh)
			VP8MBLoopFilterUVV(p.u, p.v, u, v, p.cs, m.MBLimit, m.Limit, m.Thresh)
		}
		if m.Edges&VP8Inner != 0 {
			VP8LoopFilterV(p.y, y+4, p.ys, m.BLimit, m.Limit, m.Thresh)
			VP8LoopFilterV(p.y, y+8, p.ys, m.BLimit, m.Limit, m.Thresh)
			VP8LoopFilterV(p.y, y+12, p.ys, m.BLimit, m.Limit, m.Thresh)
			VP8LoopFilterUVV(p.u, p.v, u+4, v+4, p.cs, m.BLimit, m.Limit, m.Thresh)
		}
		if m.Edges&VP8Top != 0 {
			VP8MBLoopFilterH(p.y, y, p.ys, m.MBLimit, m.Limit, m.Thresh)
			VP8MBLoopFilterUVH(p.u, p.v, u, v, p.cs, m.MBLimit, m.Limit, m.Thresh)
		}
		if m.Edges&VP8Inner != 0 {
			VP8LoopFilterH(p.y, y+4*p.ys, p.ys, m.BLimit, m.Limit, m.Thresh)
			VP8LoopFilterH(p.y, y+8*p.ys, p.ys, m.BLimit, m.Limit, m.Thresh)
			VP8LoopFilterH(p.y, y+12*p.ys, p.ys, m.BLimit, m.Limit, m.Thresh)
			VP8LoopFilterUVH(p.u, p.v, u+4*p.cs, v+4*p.cs, p.cs, m.BLimit, m.Limit, m.Thresh)
		}
	}
}

// vp8ExactRow is planes that are exactly the windows of a row of n macroblocks
// with a left and a top edge; pad widens the strides.
func vp8ExactRow(r *rand.Rand, n, pad int) vp8RowPlanes {
	p := vp8RowPlanes{ys: 16*n + pad, cs: 8*n + pad}
	p.yOff, p.uOff, p.vOff = 4*p.ys+4, 4*p.cs+4, 4*p.cs+4
	p.y = smoothPlane(r, 19*p.ys+4+16*n)
	p.u = smoothPlane(r, 11*p.cs+4+8*n)
	p.v = smoothPlane(r, 11*p.cs+4+8*n)
	return p
}

// vp8RandomRow draws the edges and the thresholds of n macroblocks, the values
// the kernels do not take (a limit of 255) included.
func vp8RandomRow(r *rand.Rand, n int) []VP8MBFilter {
	mbs := make([]VP8MBFilter, n)
	for i := range mbs {
		t := vp8Thresholds(r)
		mbs[i] = VP8MBFilter{t.blimit, vp8Thresholds(r).blimit, t.limit, t.thresh, VP8Edges(r.Intn(8))}
		switch r.Intn(8) {
		case 0:
			mbs[i].MBLimit = 255
		case 1:
			mbs[i].BLimit = 255
		}
	}
	return mbs
}

func TestVP8FilterRowMatchesPerEdgeCalls(t *testing.T) {
	r := rand.New(rand.NewSource(81))
	changed := 0
	for round := 0; round < 4000; round++ {
		n := 1 + r.Intn(5)
		p := vp8ExactRow(r, n, r.Intn(3)*r.Intn(20))
		mbs := vp8RandomRow(r, n)
		before, want := p.clone(), p.clone()
		want.perEdge(mbs)
		p.filter(mbs)
		if !p.equal(want) {
			t.Fatalf("round %d: differs from the per-edge calls (%+v)", round, mbs)
		}
		if !p.equal(before) {
			changed++
		}
	}
	if changed < 2000 {
		t.Errorf("only %d of 4000 rows changed a sample", changed)
	}
}

// Each edge alone changes the samples of its own filter and no others, so a
// swapped threshold or a missing plane cannot hide behind another edge.
func TestVP8FilterRowEachEdgeAlone(t *testing.T) {
	r := rand.New(rand.NewSource(82))
	for _, e := range []VP8Edges{VP8Left, VP8Top, VP8Inner} {
		var y, u, v bool
		for round := 0; round < 200; round++ {
			p := vp8ExactRow(r, 2, 0)
			before, want := p.clone(), p.clone()
			// The limit of the other filter is 0: using it rejects almost all.
			m := VP8MBFilter{MBLimit: 193, Limit: 63, Thresh: 2, Edges: e}
			if e == VP8Inner {
				m.MBLimit, m.BLimit = 0, 193
			}
			mbs := []VP8MBFilter{{}, m}
			want.perEdge(mbs)
			p.filter(mbs)
			if !p.equal(want) {
				t.Fatalf("edges %d: differs from the per-edge calls", e)
			}
			y = y || !bytes.Equal(p.y, before.y)
			u = u || !bytes.Equal(p.u, before.u)
			v = v || !bytes.Equal(p.v, before.v)
		}
		if !y || !u || !v {
			t.Errorf("edges %d: changed y %v u %v v %v", e, y, u, v)
		}
	}
}

// vp8RowFits is the region proof on math/big-free small numbers: the oracle of
// the refusals.
func vp8RowFits(p vp8RowPlanes, mbs []VP8MBFilter) bool {
	var above, left int
	for _, m := range mbs {
		if m.Edges&VP8Top != 0 {
			above = 4
		}
	}
	if mbs[0].Edges&VP8Left != 0 {
		left = 4
	}
	fits := func(n, off, stride, size int) bool {
		return off-above*stride-left >= 0 && off+(size-1)*stride+size*len(mbs)-1 < n && stride >= size*len(mbs)
	}
	return fits(len(p.y), p.yOff, p.ys, 16) && fits(len(p.u), p.uOff, p.cs, 8) && fits(len(p.v), p.vOff, p.cs, 8)
}

// VP8FilterRow accepts planes cut exactly to the windows and refuses, before
// writing, anything one sample or one stride short, on each plane.
func TestVP8FilterRowWindowBoundary(t *testing.T) {
	r := rand.New(rand.NewSource(83))
	for _, e := range []VP8Edges{VP8Left, VP8Top, VP8Inner, vp8AllEdges} {
		for n := 1; n <= 3; n++ {
			mbs := make([]VP8MBFilter, n)
			for i := range mbs {
				mbs[i] = VP8MBFilter{100, 90, 20, 2, e}
			}
			above, left := 0, 0
			if e&VP8Top != 0 {
				above = 4
			}
			if e&VP8Left != 0 {
				left = 4
			}
			exact := func() vp8RowPlanes {
				p := vp8ExactRow(r, n, 0)
				yCut, cCut := (4-above)*p.ys+4-left, (4-above)*p.cs+4-left
				p.y, p.u, p.v = p.y[yCut:], p.u[cCut:], p.v[cCut:]
				p.yOff, p.uOff, p.vOff = p.yOff-yCut, p.uOff-cCut, p.vOff-cCut
				return p
			}
			for name, change := range map[string]func(p *vp8RowPlanes){
				"exact":    func(p *vp8RowPlanes) {},
				"y end":    func(p *vp8RowPlanes) { p.y = p.y[:len(p.y)-1] },
				"u end":    func(p *vp8RowPlanes) { p.u = p.u[:len(p.u)-1] },
				"v end":    func(p *vp8RowPlanes) { p.v = p.v[:len(p.v)-1] },
				"y start":  func(p *vp8RowPlanes) { p.yOff-- },
				"u start":  func(p *vp8RowPlanes) { p.uOff-- },
				"v start":  func(p *vp8RowPlanes) { p.vOff-- },
				"y stride": func(p *vp8RowPlanes) { p.ys-- },
				"c stride": func(p *vp8RowPlanes) { p.cs-- },
			} {
				p := exact()
				change(&p)
				ok := vp8RowFits(p, mbs)
				if ok != (name == "exact") {
					t.Fatalf("edges %d n %d %s: the oracle says %v", e, n, name, ok)
				}
				before := p.clone()
				if panicked := mbPanics(func() { p.filter(mbs) }); panicked == ok {
					t.Errorf("edges %d n %d %s: panicked %v", e, n, name, panicked)
				} else if panicked && !p.equal(before) {
					t.Errorf("edges %d n %d %s: refused after writing", e, n, name)
				}
			}
		}
	}
}

// The windows depend on all the macroblocks for the rows above, and on the
// first one only for the columns to the left.
func TestVP8FilterRowWindowFollowsTheEdges(t *testing.T) {
	r := rand.New(rand.NewSource(84))
	p := vp8ExactRow(r, 2, 0)
	yCut, cCut := 4*p.ys+4, 4*p.cs+4
	p.y, p.u, p.v = p.y[yCut:], p.u[cCut:], p.v[cCut:]
	p.yOff, p.uOff, p.vOff = 0, 0, 0
	at := func(a, b VP8Edges) []VP8MBFilter {
		return []VP8MBFilter{{100, 90, 20, 2, a}, {100, 90, 20, 2, b}}
	}
	if mbPanics(func() { p.filter(at(VP8Inner, VP8Left|VP8Inner)) }) {
		t.Error("the left edge of the second macroblock needs no column outside the row")
	}
	if !mbPanics(func() { p.filter(at(VP8Left, VP8Inner)) }) {
		t.Error("the left edge of the first macroblock was accepted without the columns it reads")
	}
	if !mbPanics(func() { p.filter(at(VP8Inner, VP8Top)) }) {
		t.Error("the top edge of the second macroblock was accepted without the rows it reads")
	}
}

func TestVP8FilterRowRefusals(t *testing.T) {
	r := rand.New(rand.NewSource(85))
	mbs := []VP8MBFilter{{100, 90, 20, 2, vp8AllEdges}}
	for name, change := range map[string]func(p *vp8RowPlanes){
		"huge y stride": func(p *vp8RowPlanes) { p.ys = math.MaxInt },
		"wrap y stride": func(p *vp8RowPlanes) { p.ys = math.MaxInt/4 + 1 },
		"huge c stride": func(p *vp8RowPlanes) { p.cs = math.MaxInt },
		"min y stride":  func(p *vp8RowPlanes) { p.ys = math.MinInt },
		"min c stride":  func(p *vp8RowPlanes) { p.cs = math.MinInt },
		"huge y offset": func(p *vp8RowPlanes) { p.yOff = math.MaxInt },
		"min u offset":  func(p *vp8RowPlanes) { p.uOff = math.MinInt },
		"max v offset":  func(p *vp8RowPlanes) { p.vOff = math.MaxInt },
		"same u and v":  func(p *vp8RowPlanes) { p.v = p.u },
		"empty y":       func(p *vp8RowPlanes) { p.y = nil },
	} {
		p := vp8ExactRow(r, 1, 0)
		change(&p)
		if !mbPanics(func() { p.filter(mbs) }) {
			t.Errorf("%s: accepted", name)
		}
	}
	p := vp8ExactRow(r, 1, 0)
	if !mbPanics(func() { p.filter([]VP8MBFilter{{100, 90, 20, 2, VP8Inner | 8}}) }) {
		t.Error("an unknown edge bit was accepted")
	}

	// U and V in one buffer: windows that touch are accepted, windows that
	// share one sample are refused, whichever comes first.
	n := len(p.u)
	buf := smoothPlane(r, 2*n)
	for _, swap := range []bool{false, true} {
		for shared := 0; shared <= 1; shared++ {
			a, b := buf[:n], buf[n-shared:][:n]
			if swap {
				a, b = b, a
			}
			q := p
			q.u, q.v = a, b
			if got := mbPanics(func() { q.filter(mbs) }); got != (shared == 1) {
				t.Errorf("swap %v, %d shared samples: panicked %v", swap, shared, got)
			}
		}
	}

	// Nothing to filter: the planes are not looked at.
	for _, n := range []int{0, 3} {
		if mbPanics(func() { VP8FilterRow(nil, nil, nil, -1, -1, -1, 0, 0, make([]VP8MBFilter, n)) }) {
			t.Errorf("%d macroblocks without an edge: the planes were looked at", n)
		}
	}
}

// FuzzVP8FilterRow: a call panics exactly when the region proof fails, a
// refused call writes nothing, an accepted one equals the per-edge calls.
func FuzzVP8FilterRow(f *testing.F) {
	r := rand.New(rand.NewSource(86))
	p := vp8ExactRow(r, 2, 0)
	f.Add(p.y, p.u, p.v, uint16(p.yOff), uint16(p.uOff), uint16(p.vOff), uint16(p.ys), uint16(p.cs), []byte{100, 90, 20, 2, 7, 60, 50, 20, 2, 7})
	f.Add(p.y, p.u, p.v, uint16(p.yOff), uint16(p.uOff), uint16(p.vOff), uint16(p.ys), uint16(p.cs), []byte{255, 90, 20, 2, 7, 60, 255, 20, 2, 5})
	f.Add(p.y, p.u, p.v[1:], uint16(p.yOff), uint16(p.uOff), uint16(p.vOff), uint16(p.ys), uint16(p.cs), []byte{100, 90, 20, 2, 1, 0, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, y, u, v []byte, yo, uo, vo, ys, cs uint16, desc []byte) {
		var mbs []VP8MBFilter
		var union VP8Edges
		for ; len(desc) >= 5 && len(mbs) < 8; desc = desc[5:] {
			m := VP8MBFilter{desc[0], desc[1], desc[2], desc[3], VP8Edges(desc[4] & 7)}
			union |= m.Edges
			mbs = append(mbs, m)
		}
		p := vp8RowPlanes{y, u, v, int(yo), int(uo), int(vo), int(ys), int(cs)}.clone()
		before := p.clone()
		ok := union == 0 || vp8RowFits(p, mbs)
		if panicked := mbPanics(func() { p.filter(mbs) }); panicked == ok {
			t.Fatalf("panicked %v, windows fit %v", panicked, ok)
		}
		want := before
		if ok {
			want.perEdge(mbs)
		}
		if !p.equal(want) {
			t.Fatalf("differs from the per-edge calls (fits %v, %+v)", ok, mbs)
		}
	})
}

func BenchmarkVP8FilterRow(b *testing.B) {
	r := rand.New(rand.NewSource(87))
	const n = 120
	p := vp8ExactRow(r, n, 64)
	mbs := make([]VP8MBFilter, n)
	for i := range mbs {
		mbs[i] = VP8MBFilter{66, 50, 20, 2, vp8AllEdges}
	}
	for name, run := range map[string]func([]VP8MBFilter){"row": p.filter, "per-edge": p.perEdge} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(n * 384)
			for i := 0; i < b.N; i++ {
				run(mbs)
			}
		})
	}
}
