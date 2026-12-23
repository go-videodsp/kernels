package lf

import (
	"bytes"
	"math/rand"
	"testing"
)

// The reference of the row entries is libvpx's loops, spelled with the public
// per-edge entry points (the dispatch the row entries replace).

func rowThr(t *VP9Thr) (uint8, uint8, uint8) { return t.Mblim, t.Lim, t.HevThr }

func refVertRow2(pix []byte, off, stride int, mask16, mask8, mask4, mask4Int uint32, narrow bool, thr *[64]VP9Thr, lfl []uint8) {
	cutoff, fwd := uint32(0xffff), 8
	if narrow {
		cutoff, fwd = 0xff, 4
	}
	dualOne := uint32(1 | 1<<uint(fwd))
	ss0 := off
	for mask := (mask16 | mask8 | mask4 | mask4Int) & cutoff; mask != 0; mask = (mask &^ dualOne) >> 1 {
		if mask&dualOne != 0 {
			l0, l1 := &thr[lfl[0]], &thr[lfl[fwd]]
			ss1 := ss0 + 8*stride
			one := func(m uint32, dx int, dual func(int, *VP9Thr, *VP9Thr), single func(int, *VP9Thr)) {
				switch {
				case m&dualOne == dualOne:
					dual(ss0+dx, l0, l1)
				case m&1 != 0:
					single(ss0+dx, l0)
				case m&dualOne != 0:
					single(ss1+dx, l1)
				}
			}
			one(mask16, 0, func(o int, a, _ *VP9Thr) {
				b, l, h := rowThr(a)
				VP9LpfV16Dual(pix, o, stride, b, l, h)
			}, func(o int, a *VP9Thr) {
				b, l, h := rowThr(a)
				VP9LpfV16(pix, o, stride, b, l, h)
			})
			one(mask8, 0, func(o int, a, c *VP9Thr) {
				b, l, h := rowThr(a)
				b1, l1, h1 := rowThr(c)
				VP9LpfV8Dual(pix, o, stride, b, l, h, b1, l1, h1)
			}, func(o int, a *VP9Thr) {
				b, l, h := rowThr(a)
				VP9LpfV8(pix, o, stride, b, l, h)
			})
			four := func(m uint32, dx int) {
				one(m, dx, func(o int, a, c *VP9Thr) {
					b, l, h := rowThr(a)
					b1, l1, h1 := rowThr(c)
					VP9LpfV4Dual(pix, o, stride, b, l, h, b1, l1, h1)
				}, func(o int, a *VP9Thr) {
					b, l, h := rowThr(a)
					VP9LpfV4(pix, o, stride, b, l, h)
				})
			}
			four(mask4, 0)
			four(mask4Int, 4)
		}
		ss0 += 8
		lfl = lfl[1:]
		mask16 >>= 1
		mask8 >>= 1
		mask4 >>= 1
		mask4Int >>= 1
	}
}

func refHorizRow(pix []byte, off, stride int, mask16, mask8, mask4, mask4Int uint32, thr *[64]VP9Thr, lfl []uint8) {
	h4 := func(o int, a *VP9Thr) {
		b, l, h := rowThr(a)
		VP9LpfH4(pix, o, stride, b, l, h)
	}
	h4d := func(o int, a, c *VP9Thr) {
		b, l, h := rowThr(a)
		b1, l1, h1 := rowThr(c)
		VP9LpfH4Dual(pix, o, stride, b, l, h, b1, l1, h1)
	}
	inner := func(level, next *VP9Thr) {
		if mask4Int&3 == 3 {
			h4d(off+4*stride, level, next)
		} else if mask4Int&1 != 0 {
			h4(off+4*stride, level)
		} else if mask4Int&2 != 0 {
			h4(off+8+4*stride, next)
		}
	}
	for mask := mask16 | mask8 | mask4 | mask4Int; mask != 0; {
		count := 1
		if mask&1 != 0 {
			level := &thr[lfl[0]]
			switch {
			case mask16&1 != 0:
				b, l, h := rowThr(level)
				if mask16&3 == 3 {
					VP9LpfH16Dual(pix, off, stride, b, l, h)
					count = 2
				} else {
					VP9LpfH16(pix, off, stride, b, l, h)
				}
			case mask8&1 != 0:
				b, l, h := rowThr(level)
				if mask8&3 == 3 {
					next := &thr[lfl[1]]
					b1, l1, h1 := rowThr(next)
					VP9LpfH8Dual(pix, off, stride, b, l, h, b1, l1, h1)
					inner(level, next)
					count = 2
				} else {
					VP9LpfH8(pix, off, stride, b, l, h)
					if mask4Int&1 != 0 {
						h4(off+4*stride, level)
					}
				}
			case mask4&1 != 0:
				if mask4&3 == 3 {
					next := &thr[lfl[1]]
					h4d(off, level, next)
					inner(level, next)
					count = 2
				} else {
					h4(off, level)
					if mask4Int&1 != 0 {
						h4(off+4*stride, level)
					}
				}
			default:
				h4(off+4*stride, level)
			}
		}
		off += 8 * count
		lfl = lfl[count:]
		mask >>= uint(count)
		mask16 >>= uint(count)
		mask8 >>= uint(count)
		mask4 >>= uint(count)
		mask4Int >>= uint(count)
	}
}

func rowPlane(rng *rand.Rand, n int) []byte {
	p := make([]byte, n)
	base := byte(rng.Intn(200) + 20)
	for i := range p {
		switch rng.Intn(16) {
		case 0:
			base = byte(rng.Intn(256))
			p[i] = base
		case 1:
			p[i] = byte(rng.Intn(256))
		default:
			p[i] = base + byte(rng.Intn(4))
		}
	}
	return p
}

func rowThrTable(rng *rand.Rand) *[64]VP9Thr {
	var t [64]VP9Thr
	for i := range t {
		t[i] = VP9Thr{uint8(rng.Intn(194)), uint8(1 + rng.Intn(63)), uint8(rng.Intn(4))}
	}
	if rng.Intn(8) == 0 {
		t[rng.Intn(64)].Mblim = 255
	}
	return &t
}

func rowLfl(rng *rand.Rand, n int) []uint8 {
	l := make([]uint8, n)
	for i := range l {
		l[i] = uint8(rng.Intn(64))
	}
	return l
}

// forceRows lets the row entries run on a target with no accelerated kernel
// (they then use the scalar reference), restoring the seam afterwards.
func forceRows(t *testing.T) {
	t.Helper()
	old := vp9RowsForce
	vp9RowsForce = true
	t.Cleanup(func() { vp9RowsForce = old })
}

func TestVP9RowsNoAccelDeclines(t *testing.T) {
	if vp9Accel() {
		t.Skip("accelerated kernel present")
	}
	var thr [64]VP9Thr
	if VP9LpfVertRow2(make([]byte, 1<<14), 4096, 128, 1, 0, 0, 0, false, &thr, make([]uint8, 32)) {
		t.Fatal("no accelerated kernel, yet the vertical row entry ran")
	}
	if VP9LpfHorizRow(make([]byte, 1<<14), 4096, 128, 1, 0, 0, 0, &thr, make([]uint8, 32)) {
		t.Fatal("no accelerated kernel, yet the horizontal row entry ran")
	}
}

func TestVP9LpfVertRow2MatchesPerEdge(t *testing.T) {
	forceRows(t)
	rng := rand.New(rand.NewSource(1))
	const stride = 128
	for it := 0; it < 3000; it++ {
		narrow := it%3 == 0
		a := rowPlane(rng, stride*40)
		b := bytes.Clone(a)
		off := 8*stride + 16
		thr := rowThrTable(rng)
		lfl := rowLfl(rng, 32)
		var m [4]uint32
		for i := range m {
			if rng.Intn(4) != 0 {
				m[i] = rng.Uint32() & rng.Uint32()
			}
		}
		if !VP9LpfVertRow2(b, off, stride, m[0], m[1], m[2], m[3], narrow, thr, lfl) {
			t.Fatalf("iteration %d: the row entry declined a row that fits", it)
		}
		refVertRow2(a, off, stride, m[0], m[1], m[2], m[3], narrow, thr, lfl)
		if !bytes.Equal(a, b) {
			t.Fatalf("iteration %d: masks %x narrow %v: result differs from the per-edge sequence", it, m, narrow)
		}
	}
}

func TestVP9LpfHorizRowMatchesPerEdge(t *testing.T) {
	forceRows(t)
	rng := rand.New(rand.NewSource(2))
	const stride = 256
	for it := 0; it < 3000; it++ {
		a := rowPlane(rng, stride*32)
		b := bytes.Clone(a)
		off := 8*stride + 16
		thr := rowThrTable(rng)
		lfl := rowLfl(rng, 32)
		var m [4]uint32
		for i := range m {
			if rng.Intn(4) != 0 {
				m[i] = rng.Uint32() & rng.Uint32() & 0xffff
			}
		}
		if !VP9LpfHorizRow(b, off, stride, m[0], m[1], m[2], m[3], thr, lfl) {
			t.Fatalf("iteration %d: the row entry declined a row that fits", it)
		}
		refHorizRow(a, off, stride, m[0], m[1], m[2], m[3], thr, lfl)
		if !bytes.Equal(a, b) {
			t.Fatalf("iteration %d: masks %x: result differs from the per-edge sequence", it, m)
		}
	}
}

// A row whose footprint does not fit, or whose level list is short, is
// declined without a write.
func TestVP9RowsDecline(t *testing.T) {
	forceRows(t)
	var thr [64]VP9Thr
	for i := range thr {
		thr[i] = VP9Thr{40, 10, 1}
	}
	rng := rand.New(rand.NewSource(3))
	const stride = 64
	base := rowPlane(rng, stride*40)
	lfl := make([]uint8, 32)
	type call struct {
		name string
		run  func(p []byte, off, stride int, l []uint8) bool
	}
	calls := []call{
		{"vert", func(p []byte, off, st int, l []uint8) bool {
			return VP9LpfVertRow2(p, off, st, 0x0101, 0x0202, 0x0404, 0x0808, false, &thr, l)
		}},
		{"vert16", func(p []byte, off, st int, l []uint8) bool {
			return VP9LpfVertRow2(p, off, st, 0x0101, 0, 0, 0, false, &thr, l)
		}},
		{"horiz", func(p []byte, off, st int, l []uint8) bool {
			return VP9LpfHorizRow(p, off, st, 0x3, 0xc, 0x30, 0xc0, &thr, l)
		}},
		{"horiz16", func(p []byte, off, st int, l []uint8) bool {
			return VP9LpfHorizRow(p, off, st, 0x3, 0, 0, 0, &thr, l)
		}},
	}
	const good = 8*stride + 16
	for _, c := range calls {
		if !c.run(bytes.Clone(base), good, stride, lfl) {
			t.Fatalf("%s: declined a row that fits", c.name)
		}
		for _, tc := range []struct {
			what        string
			off, stride int
			n           int
			lfl         []uint8
		}{
			{"offset before the taps", 2, stride, len(base), lfl},
			{"stride below 16", good, 8, len(base), lfl},
			{"negative offset", -1, stride, len(base), lfl},
			{"offset at the end", len(base), stride, len(base), lfl},
			{"slice too short", good, stride, good + 20, lfl},
			{"level list too short", good, stride, len(base), lfl[:1]},
		} {
			p := bytes.Clone(base[:tc.n])
			before := bytes.Clone(p)
			if safely(t, c.name+": "+tc.what, func() bool { return c.run(p, tc.off, tc.stride, tc.lfl) }) {
				t.Errorf("%s: %s: not declined", c.name, tc.what)
			}
			if !bytes.Equal(p, before) {
				t.Errorf("%s: %s: declined call wrote", c.name, tc.what)
			}
		}
	}
}

// Both sides of every footprint bound: the exact fit is filtered, one sample
// less (or one before the first tap) is declined with the plane untouched.
func TestVP9RowsBounds(t *testing.T) {
	forceRows(t)
	var thr [64]VP9Thr
	for i := range thr {
		thr[i] = VP9Thr{40, 10, 1}
	}
	rng := rand.New(rand.NewSource(5))
	const stride = 64
	lfl := make([]uint8, 32)
	const off = 8*stride + 16
	for _, c := range []struct {
		name        string
		minN        int // smallest plane for off
		minOff      int // smallest offset on a large plane
		run         func(p []byte, off int) bool
		strideAbove bool
	}{
		{"vert16", off + 7 + 15*stride + 1, 8, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0x0101, 0, 0, 0, false, &thr, lfl)
		}, true},
		{"vert", off + 7 + 24 + 15*stride + 1, 8, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0x0101, 0x0202, 0x0404, 0x0808, false, &thr, lfl)
		}, true},
		{"vert4", off + 3 + 15*stride + 1, 4, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0, 0, 0x0101, 0, false, &thr, lfl)
		}, true},
		// The inner 4-edge alone, without any 16-wide one, still reads 8
		// columns (up to +7) from its block.
		{"vert4int", off + 7 + 15*stride + 1, 0, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0, 0, 0, 0x0101, false, &thr, lfl)
		}, true},
		{"vert4intlast", off + 7 + 24 + 15*stride + 1, 0, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0, 0, 0, 0x0808, false, &thr, lfl)
		}, true},
		{"vert4intnarrow", off + 7 + 7*stride + 1, 0, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0, 0, 0, 0x1, true, &thr, lfl)
		}, true},
		{"vertnarrow", off + 3 + 7*stride + 1, 4, func(p []byte, o int) bool {
			return VP9LpfVertRow2(p, o, stride, 0, 0, 0x1, 0, true, &thr, lfl)
		}, true},
		{"horiz16", off + 7*stride + 16, 8 * stride, func(p []byte, o int) bool {
			return VP9LpfHorizRow(p, o, stride, 0x3, 0, 0, 0, &thr, lfl)
		}, false},
		{"horiz", off + 7*stride + 64, 8 * stride, func(p []byte, o int) bool {
			return VP9LpfHorizRow(p, o, stride, 0x3, 0xc, 0x30, 0xc0, &thr, lfl)
		}, false},
		{"horiz4", off + 3*stride + 8, 4 * stride, func(p []byte, o int) bool {
			return VP9LpfHorizRow(p, o, stride, 0, 0, 0x1, 0, &thr, lfl)
		}, false},
	} {
		big := rowPlane(rng, c.minN+4*stride)
		if !c.run(bytes.Clone(big[:c.minN]), off) {
			t.Errorf("%s: declined the exact fit", c.name)
		}
		short := bytes.Clone(big[:c.minN-1])
		keep := bytes.Clone(short)
		if safely(t, c.name+": short", func() bool { return c.run(short, off) }) || !bytes.Equal(short, keep) {
			t.Errorf("%s: one sample short not declined cleanly", c.name)
		}
		if !c.run(bytes.Clone(big), c.minOff) {
			t.Errorf("%s: declined the first offset that fits", c.name)
		}
		p := bytes.Clone(big)
		if safely(t, c.name+": early offset", func() bool { return c.run(p, c.minOff-1) }) || !bytes.Equal(p, big) {
			t.Errorf("%s: offset before the taps not declined cleanly", c.name)
		}
		// A stride wider than the plane.
		small := big[:stride-1]
		if safely(t, c.name+": stride", func() bool { return c.run(bytes.Clone(small), 20) }) {
			t.Errorf("%s: stride beyond the plane not declined", c.name)
		}
	}
}

// Regression: with only mask4Int set on the last column, the plane the old
// bound accepted (4 samples short) must be declined, never read past its end.
func TestVP9RowsInner4Footprint(t *testing.T) {
	forceRows(t)
	var thr [64]VP9Thr
	lfl := make([]uint8, 32)
	const stride = 64
	const off = 8*stride + 16
	// Exact need: the last tap of the last column of the second block row.
	need := off + 7 + 8*3 + 15*stride + 1
	old := need - 4
	p := rowPlane(rand.New(rand.NewSource(9)), old)
	keep := bytes.Clone(p)
	if safely(t, "inner4 old size", func() bool {
		return VP9LpfVertRow2(p, off, stride, 0, 0, 0, 0x0808, false, &thr, lfl)
	}) {
		t.Error("the inner 4-edge ran on a plane too short for its last tap")
	}
	if !bytes.Equal(p, keep) {
		t.Error("a declined call wrote")
	}
}

// With the seam on, the entries decline whatever the host can do.
func TestVP9RowsSeamOff(t *testing.T) {
	forceRows(t)
	var thr [64]VP9Thr
	lfl := make([]uint8, 32)
	p := make([]byte, 64*40)
	vp9RowsOff = true
	defer func() { vp9RowsOff = false }()
	if VP9LpfVertRow2(p, 8*64+16, 64, 0x0101, 0, 0, 0, false, &thr, lfl) {
		t.Error("vert: ran with the seam off")
	}
	if VP9LpfHorizRow(p, 8*64+16, 64, 0x3, 0, 0, 0, &thr, lfl) {
		t.Error("horiz: ran with the seam off")
	}
}

// No mask bit set: nothing to do, and the call says so without a proof.
func TestVP9RowsEmpty(t *testing.T) {
	forceRows(t)
	var thr [64]VP9Thr
	if !VP9LpfVertRow2(nil, 0, 0, 0, 0, 0, 0, false, &thr, nil) || !VP9LpfHorizRow(nil, 0, 0, 0, 0, 0, 0, &thr, nil) {
		t.Fatal("an empty row was declined")
	}
}

func FuzzVP9LpfRows(f *testing.F) {
	f.Add(int64(1), uint32(0x0101), uint32(0x0202), uint32(0x0404), uint32(0x0808), 130, 5)
	f.Fuzz(func(t *testing.T, seed int64, m16, m8, m4, m4i uint32, stride, off int) {
		forceRows(t)
		rng := rand.New(rand.NewSource(seed))
		a := rowPlane(rng, 8192)
		thr := rowThrTable(rng)
		lfl := rowLfl(rng, 40)
		for _, vert := range []bool{true, false} {
			b := bytes.Clone(a)
			var ok bool
			if vert {
				ok = VP9LpfVertRow2(b, off, stride, m16, m8, m4, m4i, seed&1 == 0, thr, lfl)
			} else {
				ok = VP9LpfHorizRow(b, off, stride, m16&0xffff, m8&0xffff, m4&0xffff, m4i&0xffff, thr, lfl)
			}
			if !ok {
				if !bytes.Equal(a, b) {
					t.Fatal("a declined call wrote")
				}
				continue
			}
			c := bytes.Clone(a)
			if vert {
				refVertRow2(c, off, stride, m16, m8, m4, m4i, seed&1 == 0, thr, lfl)
			} else {
				refHorizRow(c, off, stride, m16&0xffff, m8&0xffff, m4&0xffff, m4i&0xffff, thr, lfl)
			}
			if !bytes.Equal(b, c) {
				t.Fatal("result differs from the per-edge sequence")
			}
		}
	})
}

// safely runs f and reports a panic as a failed assertion: a row entry that
// lets an out-of-footprint call through must be caught as "not declined", not
// as a crash.
func safely(t *testing.T, what string, f func() bool) (ran bool) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: not declined, the call panicked: %v", what, r)
			ran = true
		}
	}()
	return f()
}
