package mc

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// mcFam is a family of predictors: the public function, the scalar reference
// and the oracle written after the C of libvpx.
type mcFam int

const (
	famSix mcFam = iota
	famBil
)

func (f mcFam) String() string { return [2]string{"SixTap", "Bilinear"}[f] }

// run calls the public function.
func (f mcFam) run(dst []byte, ds int, src []byte, off, ss, xo, yo, w, h int) {
	if f == famSix {
		VP8SixTap(dst, ds, src, off, ss, xo, yo, w, h)
	} else {
		VP8Bilinear(dst, ds, src, off, ss, xo, yo, w, h)
	}
}

// ref calls the scalar reference (the positions must not both be 0).
func (f mcFam) ref(dst []byte, ds int, src []byte, off, ss, xo, yo, w, h int) {
	if f == famSix {
		vp8SixTapRef(dst, ds, src, off, ss, xo, yo, w, h)
	} else {
		vp8BilinearRef(dst, ds, src, off, ss, xo, yo, w, h)
	}
}

// footprint is the window of the source a call reads, relative to the origin:
// the rows and columns before it and the total rows and columns.
func (f mcFam) footprint(xo, yo, w, h int) (rb, cb, rows, cols int) {
	before, after := 2, 3
	if f == famBil {
		before, after = 0, 1
	}
	rows, cols = h, w
	if xo != 0 {
		cb, cols = before, w+before+after
	}
	if yo != 0 {
		rb, rows = before, h+before+after
	}
	return
}

// libvpx is the oracle: the C of vp8/common/filter.c, both passes always, over
// the whole window (it reads the samples a zero tap multiplies), on a plane
// that has them. dst is w*h.
func (f mcFam) libvpx(src []byte, o, ss, xo, yo, w, h int) []byte {
	out := make([]byte, w*h)
	if f == famSix {
		hf, vf := vp8SubPelFilters[xo], vp8SubPelFilters[yo]
		fdata := make([]int, (h+5)*w)
		for i := 0; i < h+5; i++ {
			for j := 0; j < w; j++ {
				t := 64
				for k := 0; k < 6; k++ {
					t += int(src[o+(i-2)*ss+j-2+k]) * int(hf[k])
				}
				fdata[i*w+j] = min(max(t>>7, 0), 255)
			}
		}
		for i := 0; i < h; i++ {
			for j := 0; j < w; j++ {
				t := 64
				for k := 0; k < 6; k++ {
					t += fdata[(i+k)*w+j] * int(vf[k])
				}
				out[i*w+j] = byte(min(max(t>>7, 0), 255))
			}
		}
		return out
	}
	hf, vf := vp8BilinearFilters[xo], vp8BilinearFilters[yo]
	fdata := make([]int, (h+1)*w)
	for i := 0; i < h+1; i++ {
		for j := 0; j < w; j++ {
			fdata[i*w+j] = (int(src[o+i*ss+j])*int(hf[0]) + int(src[o+i*ss+j+1])*int(hf[1]) + 64) >> 7
		}
	}
	for i := 0; i < h; i++ {
		for j := 0; j < w; j++ {
			out[i*w+j] = byte((fdata[i*w+j]*int(vf[0]) + fdata[(i+1)*w+j]*int(vf[1]) + 64) >> 7)
		}
	}
	return out
}

// plane builds a source plane of stride ss whose origin is at o and which has
// every sample libvpx can read around a w x h block.
func mcPlane(r *rand.Rand, ss, w, h, kind int) (src []byte, o int) {
	o = 2*ss + 2
	return convPlane(r, (h+5)*ss+w+6, kind), o
}

// The oracle against two hand-checked blocks.
func TestVP8MCArithmetic(t *testing.T) {
	// Bilinear, position 4 (64, 64): the rounded mean of two neighbours.
	src := []byte{10, 13, 255, 0, 0, 0, 0, 0}
	dst := make([]byte, 3)
	VP8Bilinear(dst, 3, src, 0, 8, 4, 0, 3, 1)
	if want := []byte{12, 134, 128}; !bytes.Equal(dst, want) { // (10+13+1)/2, (13+255+1)/2, (255+0+1)/2
		t.Errorf("bilinear mean = %v, want %v", dst, want)
	}
	// Six-tap, position 4 (3 -16 77 77 -16 3) over a step: the filter overshoots
	// and the pass clamps.
	row := []byte{0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255}
	dst = make([]byte, 6)
	VP8SixTap(dst, 6, row, 2, 11, 4, 0, 6, 1)
	// x=0 sees 0 0 0 255 255 255: 255 * (77 - 16 + 3) = 16320, (16320+64)>>7 = 128.
	want := make([]byte, 6)
	for x := range want {
		sum := 64
		for k := 0; k < 6; k++ {
			sum += int(row[2+x-2+k]) * int(vp8SubPelFilters[4][k])
		}
		want[x] = byte(min(max(sum>>7, 0), 255))
	}
	if !bytes.Equal(dst, want) || dst[0] != 128 {
		t.Errorf("six-tap step = %v, want %v", dst, want)
	}
	// 255 255 255 0 0 0 under (3 -16 77 77 -16 3): 255 * 64 = 16320 -> 128.
	row = []byte{255, 255, 255, 0, 0, 0, 0, 0, 0}
	dst = make([]byte, 1)
	VP8SixTap(dst, 1, row, 2, 9, 4, 0, 1, 1)
	if dst[0] != 128 {
		t.Errorf("six-tap = %d, want 128", dst[0])
	}
	// 0 255 255 0 0 0: 255 * (77 - 16) = 15555, (15555+64)>>7 = 122.
	row = []byte{0, 255, 255, 0, 0, 0, 0, 0, 0}
	VP8SixTap(dst, 1, row, 2, 9, 4, 0, 1, 1)
	if dst[0] != 122 {
		t.Errorf("six-tap = %d, want 122", dst[0])
	}
	// Position 2 (2 -11 108 36 -8 1) over 0 0 255 255 255 255: 255 * 137 = 34935
	// is above 255 after the shift: clamps high.
	row = []byte{0, 0, 255, 255, 255, 255, 255, 0, 0, 0}
	VP8SixTap(dst, 1, row, 2, 10, 2, 0, 1, 1)
	if dst[0] != 255 {
		t.Errorf("high clamp = %d, want 255", dst[0])
	}
	row = []byte{0, 255, 0, 0, 0, 0, 0, 0, 0, 0}
	VP8SixTap(dst, 1, row, 2, 10, 2, 0, 1, 1) // -11*255 + ... < 0: clamps to 0
	if dst[0] != 0 {
		t.Errorf("low clamp = %d, want 0", dst[0])
	}
}

// Every public function equals the C of libvpx for every pair of positions
// (the identity passes included, which are skipped), on the widths of the
// vector kernels and the sizes it leaves to the reference, over a destination
// larger than the block (the bytes around it must not be written).
func TestVP8MCMatchesLibvpx(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, f := range []mcFam{famSix, famBil} {
		for _, w := range []int{1, 4, 8, 12, 16, 20, 32} {
			for _, h := range []int{1, 3, 4, 8, 16, 17, 33} {
				t.Run(fmt.Sprintf("%v/%dx%d", f, w, h), func(t *testing.T) {
					for xo := 0; xo < 8; xo++ {
						for yo := 0; yo < 8; yo++ {
							if xo|yo == 0 && f == famBil {
								continue // libvpx asserts a position other than 0 and 0
							}
							ss := w + 8 + r.Intn(24)
							src, o := mcPlane(r, ss, w, h, (xo+yo)%4)
							ds := w + r.Intn(9)
							dst := convPlane(r, (h-1)*ds+w+r.Intn(5), (xo+yo)%4)
							full := f.libvpx(src, o, ss, xo, yo, w, h)
							want := append([]byte(nil), dst...)
							for y := 0; y < h; y++ {
								copy(want[y*ds:], full[y*w:(y+1)*w])
							}
							f.run(dst, ds, src, o, ss, xo, yo, w, h)
							if !bytes.Equal(dst, want) {
								t.Fatalf("positions %d,%d: differs from libvpx", xo, yo)
							}
						}
					}
				})
			}
		}
	}
}

// Both positions 0 is a copy of the block (the six-tap reference of libvpx, with
// the identity filters, gives the same bytes); the bilinear libvpx asserts it
// never happens, and the copy is the natural answer.
func TestVP8MCCopy(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for _, f := range []mcFam{famSix, famBil} {
		w, h, ss := 8, 5, 20
		src, o := mcPlane(r, ss, w, h, 0)
		dst := make([]byte, (h-1)*11+w)
		f.run(dst, 11, src, o, ss, 0, 0, w, h)
		for y := 0; y < h; y++ {
			if !bytes.Equal(dst[y*11:y*11+w], src[o+y*ss:o+y*ss+w]) {
				t.Fatalf("%v row %d is not copied", f, y)
			}
		}
		if f == famSix {
			if want := f.libvpx(src, o, ss, 0, 0, w, h); !bytes.Equal(dst[:w], want[:w]) {
				t.Error("the libvpx identity filters differ from the copy")
			}
		}
	}
}

// 0/255 noise reaches the extreme sums of every filter; the exact maximising
// and minimising samples are in TestVP8MCExtremeSums.
func TestVP8MCExtremeNoise(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, f := range []mcFam{famSix, famBil} {
		for xo := 0; xo < 8; xo++ {
			for yo := 0; yo < 8; yo++ {
				if xo|yo == 0 {
					continue
				}
				for _, wh := range [][2]int{{4, 4}, {8, 4}, {8, 8}, {16, 16}} {
					w, h := wh[0], wh[1]
					for round := 0; round < 20; round++ {
						ss := w + 6
						src, o := mcPlane(r, ss, w, h, 1)
						dst := make([]byte, w*h)
						f.run(dst, w, src, o, ss, xo, yo, w, h)
						if want := f.libvpx(src, o, ss, xo, yo, w, h); !bytes.Equal(dst, want) {
							t.Fatalf("%v %d,%d %dx%d round %d: differs from libvpx", f, xo, yo, w, h, round)
						}
					}
				}
			}
		}
	}
}

// The exact sums: the sample plane that maximises the first pass of every row
// the second pass weights positively (255 under the positive taps, 0 under the
// negative ones) and minimises it for the others, and its complement, for every
// pair of positions of the six-tap filters.
func TestVP8MCExtremeSums(t *testing.T) {
	for xo := 1; xo < 8; xo++ {
		for yo := 0; yo < 8; yo++ {
			hf, vf := vp8SubPelFilters[xo], vp8SubPelFilters[yo]
			for _, flip := range []bool{false, true} {
				w, h := 16, 16
				ss := w + 6
				src, o := mcPlane(rand.New(rand.NewSource(4)), ss, w, h, 2)
				for y := -2; y < h+3; y++ {
					for x := -2; x < w+3; x++ {
						rowMax := vf[(y+2)%6] > 0
						if yo == 0 {
							rowMax = true
						}
						colPos := hf[(x+2)%6] > 0
						colNeg := hf[(x+2)%6] < 0
						v := byte(0)
						if (rowMax && colPos) || (!rowMax && colNeg) {
							v = 255
						}
						if flip {
							v = 255 - v
						}
						src[o+y*ss+x] = v
					}
				}
				dst := make([]byte, w*h)
				VP8SixTap(dst, w, src, o, ss, xo, yo, w, h)
				if want := famSix.libvpx(src, o, ss, xo, yo, w, h); !bytes.Equal(dst, want) {
					t.Fatalf("positions %d,%d flip=%v: differs from libvpx", xo, yo, flip)
				}
			}
		}
	}
}

// The filters the kernels run are provably exact, and the proof refuses what can
// leave int16.
func TestVP8MCPairs(t *testing.T) {
	for i := 1; i < 8; i++ {
		if _, ok := vp8SixTapPairs(&vp8SubPelFilters[i]); !ok {
			t.Errorf("six-tap filter %d refused", i)
		}
		if _, ok := vp8BilinearPairs(&vp8BilinearFilters[i]); !ok {
			t.Errorf("bilinear filter %d refused", i)
		}
	}
	if !vp8MCExact {
		t.Error("the tables are not all exact")
	}
	// The identity does not fit a signed byte: the kernels are never run with it.
	if _, ok := vp8SixTapPairs(&vp8SubPelFilters[0]); ok {
		t.Error("the six-tap identity accepted")
	}
	if _, ok := vp8BilinearPairs(&vp8BilinearFilters[0]); ok {
		t.Error("the bilinear identity accepted")
	}
	// (2 -11 108 36 -8 1): pairs (0,5), (1,3), (2,4), the first tap in the low byte.
	pairs, ok := vp8SixTapPairs(&vp8SubPelFilters[2])
	if !ok || pairs != [3]uint16{0x0102, 0x24f5, 0xf86c} {
		t.Errorf("pairs = %#x, %v", pairs, ok)
	}
	if p, ok := vp8BilinearPairs(&[2]int16{112, 16}); !ok || p != 0x1070 {
		t.Errorf("bilinear pair = %#x, %v", p, ok)
	}
	for _, bad := range [][6]int16{
		{0, 0, 128, 0, 0, 0},     // 128 is not a signed byte
		{0, 0, -129, 0, 0, 0},    // neither is -129
		{0, 0, 0, 0, 0, 128},     // the second tap of a pair
		{0, 0, 0, 0, 0, -129},    // likewise
		{127, 0, 0, 0, 0, 127},   // the pair (0,5) alone reaches 64770
		{-128, 0, 0, 0, 0, -128}, // the pair sum reaches -65280
		{127, 127, 0, 0, 0, 0},   // pair 0 + pair 1 reach 32385 + 32385
		{-100, -40, 0, 0, 0, 0},  // pair 0 + pair 1 reach -25500 - 10200
		{127, 0, 0, 2, 0, 0},     // pair 1 = (0, 2) with pair 0 reaches 32385 + 510
		{0, 0, 127, 0, 127, 0},   // the last pair alone reaches 64770
		{0, 0, -128, 0, -128, 0}, // and -65280
	} {
		if _, ok := vp8SixTapPairs(&bad); ok {
			t.Errorf("%v accepted", bad)
		}
	}
	for _, bad := range [][2]int16{{-1, 0}, {0, -1}, {128, 0}, {0, 128}, {127, 127}} {
		if _, ok := vp8BilinearPairs(&bad); ok {
			t.Errorf("%v accepted", bad)
		}
	}
	// A last pair at its limit (127 total) fits, and the first two pairs
	// together at theirs (127 total) fit: only the last add may saturate.
	if _, ok := vp8SixTapPairs(&[6]int16{64, 63, 0, 0, 127, 0}); !ok {
		t.Error("pairs at their limits must be accepted")
	}
	// A table with one bad filter is reported as such, and the others are packed.
	six, bil := vp8SubPelFilters, vp8BilinearFilters
	six[5] = [6]int16{127, 127, 0, 127, 0, 0}
	if packed, ok := vp8PackTaps(&six, &bil); ok || packed[1][4] != [3]uint16{0x4040} {
		t.Errorf("bad six-tap table: ok=%v", ok)
	}
	six, bil = vp8SubPelFilters, vp8BilinearFilters
	bil[3] = [2]int16{128, 0}
	if _, ok := vp8PackTaps(&six, &bil); ok {
		t.Error("bad bilinear table reported exact")
	}
}

// Sizes the vector kernels do not run (a width other than 4, 8, 16 or a height
// above 16) run the reference, whose intermediate outgrows its stack block for
// the largest, and give the 2-D result.
func TestVP8MCLarge(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for _, f := range []mcFam{famSix, famBil} {
		for _, wh := range [][2]int{{64, 3}, {4, 40}, {40, 40}, {16, 17}} {
			w, h := wh[0], wh[1]
			ss := w + 9
			src, o := mcPlane(r, ss, w, h, 0)
			dst := make([]byte, w*h)
			f.run(dst, w, src, o, ss, 3, 5, w, h)
			if want := f.libvpx(src, o, ss, 3, 5, w, h); !bytes.Equal(dst, want) {
				t.Errorf("%v %dx%d: differs from libvpx", f, w, h)
			}
		}
	}
}

// A call panics, before writing, when a footprint does not fit, a stride or a
// position is out of range.
func TestVP8MCPanics(t *testing.T) {
	for _, f := range []mcFam{famSix, famBil} {
		for _, pos := range [][2]int{{3, 0}, {0, 5}, {2, 6}} {
			xo, yo := pos[0], pos[1]
			rb, cb, rows, cols := f.footprint(xo, yo, 16, 8)
			ss := cols + 3
			n := (rows-1)*ss + cols
			o := rb*ss + cb
			for _, tc := range []struct {
				name         string
				src, dst, ds int
				ss, off      int
				xo, yo       int
				w, h         int
			}{
				{"source one short", n - 1, 128, 16, ss, o, xo, yo, 16, 8},
				{"origin too early", n, 128, 16, ss, o - 1, xo, yo, 16, 8},
				{"origin one late", n, 128, 16, ss, o + 1, xo, yo, 16, 8},
				{"destination one short", n, 127, 16, ss, o, xo, yo, 16, 8},
				{"destination stride below the width", n, 128, 15, ss, o, xo, yo, 16, 8},
				{"negative source stride", n, 128, 16, -1, o, xo, yo, 16, 8},
				{"negative width", n, 128, 16, ss, o, xo, yo, -1, 8},
				{"negative height", n, 128, 16, ss, o, xo, yo, 16, -1},
				{"huge source stride", n, 128, 16, math.MaxInt, o, xo, yo, 16, 8},
				{"huge destination stride", n, 128, math.MaxInt, ss, o, xo, yo, 16, 8},
				{"negative offset", n, 128, 16, ss, -1, xo, yo, 16, 8},
				{"offset past the slice", n, 128, 16, ss, n, xo, yo, 16, 8},
				{"position 8", n, 128, 16, ss, o, 8, yo, 16, 8},
				{"negative position", n, 128, 16, ss, o, xo, -1, 16, 8},
			} {
				t.Run(fmt.Sprintf("%v/%d,%d/%s", f, xo, yo, tc.name), func(t *testing.T) {
					src, dst := make([]byte, tc.src), bytes.Repeat([]byte{0x5a}, tc.dst)
					func() {
						defer func() {
							if recover() == nil {
								t.Error("no panic")
							}
						}()
						f.run(dst, tc.ds, src, tc.off, tc.ss, tc.xo, tc.yo, tc.w, tc.h)
					}()
					if !bytes.Equal(dst, bytes.Repeat([]byte{0x5a}, tc.dst)) {
						t.Error("a refused call wrote to the destination")
					}
				})
			}
		}
	}
}

// An empty block is a no-op whatever the slices are; a negative one, or a
// position out of range, is not.
func TestVP8MCEmpty(t *testing.T) {
	for _, f := range []mcFam{famSix, famBil} {
		f.run(nil, 0, nil, 0, 0, 3, 4, 0, 0)
		f.run(nil, 0, nil, 0, 0, 3, 4, 16, 0)
		f.run(nil, 0, nil, 0, 0, 3, 4, 0, 16)
		for _, c := range [][4]int{{-1, 0, 3, 4}, {0, -1, 3, 4}, {-1, 16, 3, 4}, {16, -1, 3, 4}, {0, 0, 8, 4}, {16, 0, 3, -1}} {
			func() {
				defer func() {
					if recover() == nil {
						t.Errorf("%v %v: no panic", f, c)
					}
				}()
				f.run(make([]byte, 64), 16, make([]byte, 4096), 0, 64, c[2], c[3], c[0], c[1])
			}()
		}
	}
}

func BenchmarkVP8MC(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	for _, f := range []mcFam{famSix, famBil} {
		for _, pos := range [][2]int{{4, 0}, {0, 4}, {4, 4}, {2, 6}} {
			for _, wh := range [][2]int{{4, 4}, {8, 4}, {8, 8}, {16, 16}} {
				w, h := wh[0], wh[1]
				ss := 48
				src, o := mcPlane(r, ss, w, h, 0)
				dst := make([]byte, w*h)
				for _, impl := range []string{"asm", "ref"} {
					b.Run(fmt.Sprintf("%v/%d,%d/%dx%d/%s", f, pos[0], pos[1], w, h, impl), func(b *testing.B) {
						b.SetBytes(int64(w * h))
						for i := 0; i < b.N; i++ {
							if impl == "asm" {
								f.run(dst, w, src, o, ss, pos[0], pos[1], w, h)
							} else {
								f.ref(dst, w, src, o, ss, pos[0], pos[1], w, h)
							}
						}
					})
				}
			}
		}
	}
}
