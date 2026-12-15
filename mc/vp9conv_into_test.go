package mc

import (
	"bytes"
	"math"
	"math/rand"
	"testing"
)

// intoTaps is the kernel of (filter, position) from the independent copies of
// the tables of this package's tests.
func intoTaps(filter, pos int) *[8]int16 {
	switch filter {
	case VP9FilterRegular:
		return &vp9Regular[pos]
	case VP9FilterSmooth:
		return &vp9Smooth[pos]
	case VP9FilterSharp:
		return &vp9Sharp[pos]
	}
	i := int16(pos)
	return &[8]int16{0, 0, 0, 128 - 8*i, 8 * i, 0, 0, 0}
}

// intoWant is what VP9Convolve8Into must write, built from the scalar reference
// alone: libvpx's vp9 predict[subX != 0][subY != 0][avg].
func intoWant(dst []byte, ds int, src []byte, off, ss int, filter, subX, subY, w, h int, avg bool) {
	switch {
	case subX == 0 && subY == 0:
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := int(src[off+y*ss+x])
				if avg {
					v = (int(dst[y*ds+x]) + v + 1) >> 1
				}
				dst[y*ds+x] = byte(v)
			}
		}
	case subY == 0:
		vp9ConvRef(dst, ds, src, off-3, ss, intoTaps(filter, subX), w, h, false, avg)
	case subX == 0:
		vp9ConvRef(dst, ds, src, off-3*ss, ss, intoTaps(filter, subY), w, h, true, avg)
	default:
		tmp := make([]byte, (h+7)*w)
		vp9ConvRef(tmp, w, src, off-3*ss-3, ss, intoTaps(filter, subX), w, h+7, false, false)
		vp9ConvRef(dst, ds, tmp, 0, w, intoTaps(filter, subY), w, h, true, avg)
	}
}

// intoFits is the footprint the entry must accept, computed from the contract.
func intoFits(srcLen, off, ss, dstLen, ds, filter, subX, subY, w, h int) bool {
	if filter < 0 || filter > 3 || subX < 0 || subX > 15 || subY < 0 || subY > 15 || w < 0 || h < 0 {
		return false
	}
	if w == 0 || h == 0 {
		return true
	}
	if ss < 0 || ds < w {
		return false
	}
	first, last := off, off+(h-1)*ss+w-1
	if subX != 0 {
		first, last = first-3, last+4
	}
	if subY != 0 {
		first, last = first-3*ss, last+4*ss
	}
	return first >= 0 && last < srcLen && (h-1)*ds+w <= dstLen
}

func TestVP9ConvolveIntoMatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(52))
	var scratch [VP9ConvScratch]byte
	for _, w := range []int{1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96} {
		for _, h := range []int{1, 2, 4, 8, 16, 32, 64, 66} {
			for filter := 0; filter < 4; filter++ {
				for _, sub := range [][2]int{{0, 0}, {0, 5}, {11, 0}, {3, 3}, {1, 15}, {8, 8}, {15, 2}} {
					for _, avg := range []bool{false, true} {
						ss := w + 7 + r.Intn(9)
						ds := w + r.Intn(5)
						off := 3*ss + 3 + r.Intn(3)
						src := convPlane(r, off+(h+4)*ss+w+4, r.Intn(4))
						dst := convPlane(r, (h-1)*ds+w+r.Intn(4), r.Intn(4))
						want := append([]byte(nil), dst...)
						intoWant(want, ds, src, off, ss, filter, sub[0], sub[1], w, h, avg)
						r.Read(scratch[:]) // garbage: the entry must not depend on its content
						VP9Convolve8Into(dst, ds, src, off, ss, &scratch, filter, sub[0], sub[1], w, h, avg)
						if !bytes.Equal(dst, want) {
							t.Fatalf("w=%d h=%d filter=%d sub=%v avg=%v differs from the reference", w, h, filter, sub, avg)
						}
					}
				}
			}
		}
	}
}

// The slices are exactly the footprint: the assembly may not touch one sample
// more (the window is 3 before and 4 after, per direction).
func TestVP9ConvolveIntoTightSlices(t *testing.T) {
	r := rand.New(rand.NewSource(53))
	var scratch [VP9ConvScratch]byte
	for _, w := range []int{4, 8, 16, 32, 64} {
		for _, sub := range [][2]int{{4, 0}, {0, 4}, {4, 4}} {
			const h, ss = 8, 100
			first := 0 // the block origin, so that the window starts at the slice start
			if sub[0] != 0 {
				first = 3
			}
			if sub[1] != 0 {
				first += 3 * ss
			}
			last := first + (h-1)*ss + w - 1
			if sub[0] != 0 {
				last += 4
			}
			if sub[1] != 0 {
				last += 4 * ss
			}
			src := append([]byte(nil), convPlane(r, last+1, 0)...) // len == last+1
			dst := make([]byte, (h-1)*w+w)
			want := make([]byte, len(dst))
			intoWant(want, w, src, first, ss, VP9FilterSharp, sub[0], sub[1], w, h, false)
			VP9Convolve8Into(dst, w, src, first, ss, &scratch, VP9FilterSharp, sub[0], sub[1], w, h, false)
			if !bytes.Equal(dst, want) {
				t.Fatalf("w=%d sub=%v differs", w, sub)
			}
		}
	}
}

func TestVP9ConvolveIntoPanics(t *testing.T) {
	var scratch [VP9ConvScratch]byte
	src := make([]byte, 40*40)
	dst := make([]byte, 16*16)
	before := append([]byte(nil), dst...)
	call := func(name string, f func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Errorf("%s: no panic", name)
			}
			if !bytes.Equal(dst, before) {
				t.Errorf("%s: a refused call wrote", name)
			}
		}()
		f()
	}
	base := 3*40 + 3
	call("negative w", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, 0, 1, 1, -1, 8, false) })
	call("negative h", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, 0, 1, 1, 8, -1, false) })
	call("negative src stride", func() { VP9Convolve8Into(dst, 16, src, base, -40, &scratch, 0, 1, 1, 8, 8, false) })
	call("dst stride below w", func() { VP9Convolve8Into(dst, 7, src, base, 40, &scratch, 0, 1, 1, 8, 8, false) })
	call("filter 4", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, 4, 1, 1, 8, 8, false) })
	call("filter -1", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, -1, 1, 1, 8, 8, false) })
	call("subX 16", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, 0, 16, 1, 8, 8, false) })
	call("subY -1", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, 0, 1, -1, 8, 8, false) })
	call("nil scratch, 2-D", func() { VP9Convolve8Into(dst, 16, src, base, 40, nil, 0, 1, 1, 8, 8, false) })
	call("src above window", func() { VP9Convolve8Into(dst, 16, src, 2*40+3, 40, &scratch, 0, 1, 1, 8, 8, false) })
	call("src left of window", func() { VP9Convolve8Into(dst, 16, src, 2, 40, &scratch, 0, 1, 0, 8, 8, false) })
	call("src below window", func() { VP9Convolve8Into(dst, 16, src, 30*40+3, 40, &scratch, 0, 0, 1, 8, 8, false) })
	call("src right of window", func() { VP9Convolve8Into(dst, 16, src, 1589, 40, &scratch, 0, 1, 0, 8, 1, false) })
	call("copy past the end", func() { VP9Convolve8Into(dst, 16, src, 39*40+35, 40, &scratch, 0, 0, 0, 8, 8, false) })
	call("dst too short", func() { VP9Convolve8Into(dst[:100], 16, src, base, 40, &scratch, 0, 1, 1, 8, 8, false) })
	call("huge stride", func() { VP9Convolve8Into(dst, 16, src, base, math.MaxInt, &scratch, 0, 1, 1, 8, 8, false) })
	call("huge dst stride", func() { VP9Convolve8Into(dst, math.MaxInt, src, base, 40, &scratch, 0, 1, 1, 8, 8, false) })
	call("huge w", func() { VP9Convolve8Into(dst, math.MaxInt, src, base, 40, &scratch, 0, 1, 1, math.MaxInt, 8, false) })
	call("huge h", func() { VP9Convolve8Into(dst, 16, src, base, 40, &scratch, 0, 1, 1, 8, math.MaxInt-1, false) })
	call("empty src", func() { VP9Convolve8Into(dst, 16, nil, 0, 40, &scratch, 0, 1, 1, 8, 8, false) })
}

// An empty block is not a violation, whatever the slices, the strides or the
// scratch: it returns without a panic and writes nothing.
func TestVP9ConvolveIntoEmptyBlock(t *testing.T) {
	dst := []byte{1, 2, 3}
	for _, c := range [][2]int{{0, 8}, {8, 0}, {0, 0}} {
		for _, sub := range [][2]int{{0, 0}, {1, 0}, {0, 1}, {1, 1}} {
			func() {
				defer func() {
					if e := recover(); e != nil {
						t.Errorf("block %v sub %v: panicked: %v", c, sub, e)
					}
				}()
				VP9Convolve8Into(nil, -1, nil, -5, -1, nil, 0, sub[0], sub[1], c[0], c[1], true)
				VP9Convolve8Into(dst, 0, nil, 0, 0, nil, 3, sub[0], sub[1], c[0], c[1], false)
			}()
		}
	}
	if !bytes.Equal(dst, []byte{1, 2, 3}) {
		t.Error("an empty block wrote")
	}
}

// The 1-D forms and the copy take no scratch.
func TestVP9ConvolveIntoNilScratch(t *testing.T) {
	r := rand.New(rand.NewSource(54))
	src := convPlane(r, 40*40, 0)
	for _, sub := range [][2]int{{0, 0}, {5, 0}, {0, 5}} {
		dst := convPlane(r, 16*16, 0)
		want := append([]byte(nil), dst...)
		intoWant(want, 16, src, 3*40+3, 40, VP9FilterRegular, sub[0], sub[1], 16, 16, true)
		VP9Convolve8Into(dst, 16, src, 3*40+3, 40, nil, VP9FilterRegular, sub[0], sub[1], 16, 16, true)
		if !bytes.Equal(dst, want) {
			t.Errorf("sub=%v differs", sub)
		}
	}
}

func TestVP9ConvolveIntoNoAllocs(t *testing.T) {
	var scratch [VP9ConvScratch]byte
	src := make([]byte, 100*100)
	dst := make([]byte, 64*64)
	for i := range src {
		src[i] = byte(i * 7)
	}
	for _, w := range []int{4, 8, 16, 32, 64} {
		n := testing.AllocsPerRun(50, func() {
			for filter := 0; filter < 4; filter++ {
				VP9Convolve8Into(dst, 64, src, 3*100+3, 100, &scratch, filter, 5, 0, w, 8, false)
				VP9Convolve8Into(dst, 64, src, 3*100+3, 100, &scratch, filter, 0, 5, w, 8, true)
				VP9Convolve8Into(dst, 64, src, 3*100+3, 100, &scratch, filter, 5, 9, w, 8, false)
				VP9Convolve8Into(dst, 64, src, 3*100+3, 100, &scratch, filter, 7, 3, w, 8, true)
				VP9Convolve8Into(dst, 64, src, 3*100+3, 100, &scratch, filter, 0, 0, w, 8, true)
			}
		})
		if n != 0 {
			t.Errorf("w=%d: %v allocations per run, want 0", w, n)
		}
	}
}

// FuzzVP9ConvolveInto: any bytes, size, offset, strides, filter, positions and
// average flag. A call whose contract is violated panics and writes nothing;
// any other equals the scalar reference.
func FuzzVP9ConvolveInto(f *testing.F) {
	r := rand.New(rand.NewSource(9))
	pl := convPlane(r, 80*80, 0)
	f.Add(pl, uint16(3*80+3), uint16(80), uint16(16), uint16(16), uint8(0), uint8(5), uint8(9), false)
	f.Add(pl, uint16(3*80+3), uint16(70), uint16(4), uint16(9), uint8(2), uint8(0), uint8(7), true)
	f.Add(pl, uint16(3*80+3), uint16(64), uint16(32), uint16(8), uint8(3), uint8(15), uint8(0), true)
	f.Add(pl, uint16(0), uint16(80), uint16(8), uint16(8), uint8(1), uint8(0), uint8(0), false)
	f.Add(pl[:200], uint16(100), uint16(16), uint16(8), uint16(8), uint8(4), uint8(16), uint8(1), false)

	f.Fuzz(func(t *testing.T, src []byte, offIn, ssIn, wIn, hIn uint16, filterIn, subXIn, subYIn uint8, avg bool) {
		w, h := int(wIn)%129, int(hIn)%80
		off, ss := int(offIn), int(ssIn)%200
		ds := w + int(offIn)%7
		filter, subX, subY := int(filterIn)%5, int(subXIn)%17, int(subYIn)%17
		dst := make([]byte, 3)
		if h > 0 && w > 0 {
			dst = make([]byte, (h-1)*ds+w+3)
		}
		for i := range dst {
			dst[i] = byte(i * 7)
		}
		before := append([]byte(nil), dst...)
		var scratch [VP9ConvScratch]byte
		ok := intoFits(len(src), off, ss, len(dst), ds, filter, subX, subY, w, h)
		var panicked bool
		func() {
			defer func() { panicked = recover() != nil }()
			VP9Convolve8Into(dst, ds, src, off, ss, &scratch, filter, subX, subY, w, h, avg)
		}()
		if panicked == ok {
			t.Fatalf("panicked=%v but contract ok=%v", panicked, ok)
		}
		if panicked {
			if !bytes.Equal(dst, before) {
				t.Fatal("a refused call wrote to the destination")
			}
			return
		}
		want := append([]byte(nil), before...)
		if w != 0 && h != 0 {
			intoWant(want, ds, src, off, ss, filter, subX, subY, w, h, avg)
		}
		if !bytes.Equal(dst, want) {
			t.Fatal("differs from the reference")
		}
	})
}
