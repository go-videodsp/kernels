package lf

import (
	"bytes"
	"math"
	"math/rand"
	"testing"
)

// vp9Public8 calls the exported eight-line function for a level and direction.
func vp9Public8(pix []byte, off, stride int, vertical bool, level vp9Level, t vp9Thr) {
	switch {
	case level == vp9L4 && !vertical:
		VP9LpfH4(pix, off, stride, t.blimit, t.limit, t.thresh)
	case level == vp9L4:
		VP9LpfV4(pix, off, stride, t.blimit, t.limit, t.thresh)
	case level == vp9L8 && !vertical:
		VP9LpfH8(pix, off, stride, t.blimit, t.limit, t.thresh)
	case level == vp9L8:
		VP9LpfV8(pix, off, stride, t.blimit, t.limit, t.thresh)
	case !vertical:
		VP9LpfH16(pix, off, stride, t.blimit, t.limit, t.thresh)
	default:
		VP9LpfV16(pix, off, stride, t.blimit, t.limit, t.thresh)
	}
}

// TestVP9SingleMatchesReference: the eight-line entries equal the reference on
// eight lines, and the whole plane is compared, so a write to lines 8..15 (or
// anywhere else) shows.
func TestVP9SingleMatchesReference(t *testing.T) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			t.Run(vp9Name(level, vertical), func(t *testing.T) {
				r := rand.New(rand.NewSource(100 + int64(level)*2 + b2i(vertical)))
				for round := 0; round < 3000; round++ {
					stride := 16 + r.Intn(3)*r.Intn(17)
					off := 16*stride + 16
					pix := vp9Plane(r, stride, vertical, off)
					th := vp9Thresholds(r)
					want := append([]byte(nil), pix...)
					vp9RefEdge(want, off, stride, vertical, level, 8, th, th)
					vp9Public8(pix, off, stride, vertical, level, th)
					if !bytes.Equal(pix, want) {
						t.Fatalf("round %d stride %d thresholds %+v: differs from the reference", round, stride, th)
					}
				}
			})
		}
	}
}

// TestVP9SingleExtremes mirrors TestVP9Extremes on eight lines, including the
// blimit 255 case that takes the reference.
func TestVP9SingleExtremes(t *testing.T) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			for _, d := range []int{0, 1, 2, 3, 4, 7, 8, 15, 16, 127, 128, 255} {
				for _, lim := range []int{0, 1, 2, 3, 7, 8, 16, 127, 128, 255} {
					stride, off := 16, 16*16+16
					pix := make([]byte, 48*stride)
					for k := 0; k < 16; k++ {
						for tap := -8; tap < 8; tap++ {
							v := 128
							if tap >= 0 {
								v += d / 2
							}
							if tap == -1 || tap == 1 {
								v += d - d/2
							}
							if (k+tap)%5 == 0 {
								v ^= 1
							}
							v = max(0, min(255, v))
							if vertical {
								pix[off+k*stride+tap] = byte(v)
							} else {
								pix[off+tap*stride+k] = byte(v)
							}
						}
					}
					for _, bl := range []int{0, 1, 2*d + d/2, 2*d + d/2 - 1, 2*d + d/2 + 1, 254, 255} {
						if bl < 0 || bl > 255 {
							continue
						}
						for _, th := range []int{0, 1, d, 255} {
							tt := vp9Thr{uint8(bl), uint8(lim), uint8(th)}
							want := append([]byte(nil), pix...)
							got := append([]byte(nil), pix...)
							vp9RefEdge(want, off, stride, vertical, level, 8, tt, tt)
							vp9Public8(got, off, stride, vertical, level, tt)
							if !bytes.Equal(got, want) {
								t.Fatalf("%s d=%d lim=%d bl=%d th=%d: differs from the reference", vp9Name(level, vertical), d, lim, bl, th)
							}
						}
					}
				}
			}
		}
	}
}

// TestVP9SingleIsHalfOfDual: filtering lines 0..7 with the single entry and
// lines 8..15 (one eight lines on) with it again equals the Dual call.
func TestVP9SingleIsHalfOfDual(t *testing.T) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			r := rand.New(rand.NewSource(7 + int64(level)))
			for round := 0; round < 500; round++ {
				const stride = 32
				off := 16*stride + 16
				pix := vp9Plane(r, stride, vertical, off)
				th := vp9Thresholds(r)
				want := append([]byte(nil), pix...)
				vp9Public(want, off, stride, vertical, level, th, th)
				second := off + 8
				if vertical {
					second = off + 8*stride
				}
				vp9Public8(pix, off, stride, vertical, level, th)
				vp9Public8(pix, second, stride, vertical, level, th)
				if !bytes.Equal(pix, want) {
					t.Fatalf("%s round %d: two single calls differ from one Dual", vp9Name(level, vertical), round)
				}
			}
		}
	}
}

func TestVP9SinglePanics(t *testing.T) {
	big := make([]byte, 64*64)
	for _, c := range []struct {
		name        string
		off, stride int
		pix         []byte
		call        func(pix []byte, off, stride int)
	}{
		{"stride", 20*16 + 8, 8, big, func(p []byte, o, s int) { VP9LpfH16(p, o, s, 1, 1, 1) }},
		{"first row", 7 * 64, 64, big, func(p []byte, o, s int) { VP9LpfH16(p, o, s, 1, 1, 1) }},
		{"last row", 57 * 64, 64, big, func(p []byte, o, s int) { VP9LpfH16(p, o, s, 1, 1, 1) }},
		{"right edge", 63*64 + 58, 64, big, func(p []byte, o, s int) { VP9LpfH16(p, o, s, 1, 1, 1) }},
		{"v rows", 57*64 + 8, 64, big, func(p []byte, o, s int) { VP9LpfV16(p, o, s, 1, 1, 1) }},
		{"v 8 left", 3, 64, big, func(p []byte, o, s int) { VP9LpfV8(p, o, s, 1, 1, 1) }},
		{"v 4 bottom", 57*64 + 8, 64, big, func(p []byte, o, s int) { VP9LpfV4(p, o, s, 1, 1, 1) }},
		{"h 8 top", 3 * 64, 64, big, func(p []byte, o, s int) { VP9LpfH8(p, o, s, 1, 1, 1) }},
		{"huge stride", 100, math.MaxInt / 4, big, func(p []byte, o, s int) { VP9LpfH4(p, o, s, 1, 1, 1) }},
		{"negative off", -1, 64, big, func(p []byte, o, s int) { VP9LpfV4(p, o, s, 1, 1, 1) }},
		{"empty", 0, 64, nil, func(p []byte, o, s int) { VP9LpfV16(p, o, s, 1, 1, 1) }},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic", c.name)
				}
			}()
			c.call(c.pix, c.off, c.stride)
		}()
	}
	// Eight lines fit where sixteen would not.
	VP9LpfV16(big, 56*64+8, 64, 1, 1, 1)
	VP9LpfH16(big, 8*64+56, 64, 1, 1, 1)
	VP9LpfV4(big, 4+56*64, 64, 1, 1, 1)
}

func BenchmarkVP9Single(b *testing.B) {
	for _, level := range vp9Levels {
		for _, vertical := range []bool{false, true} {
			for _, impl := range []string{"api", "ref"} {
				b.Run(vp9Name(level, vertical)+"/"+impl, func(b *testing.B) {
					r := rand.New(rand.NewSource(3))
					const stride = 64
					off := 16*stride + 16
					planes := make([][]byte, 64)
					for i := range planes {
						planes[i] = vp9Plane(r, stride, vertical, off)
					}
					work := make([]byte, len(planes[0]))
					t0 := vp9Thr{66, 20, 2}
					b.SetBytes(8)
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						if i%16 == 0 {
							copy(work, planes[(i/16)%len(planes)])
						}
						if impl == "ref" {
							vp9RefEdge(work, off, stride, vertical, level, 8, t0, t0)
						} else {
							vp9Public8(work, off, stride, vertical, level, t0)
						}
					}
				})
			}
		}
	}
}
