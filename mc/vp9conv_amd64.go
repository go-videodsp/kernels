//go:build amd64 && !purego

package mc

import "github.com/go-videodsp/kernels/cpu"

var vp9ConvAVX2 bool

func init() { vp9ConvAVX2 = cpu.HasAVX2 }

// vp9ConvPass runs one pass (the bounds are proved by the caller). The assembly
// takes the widths 4, 8, 16 and the multiples of 32, and the taps vp9ConvPairs
// can prove; the reference takes the rest.
func vp9ConvPass(dst []byte, ds int, src []byte, off, ss int, taps *[8]int16, w, h int, vertical, avg bool) {
	if w == 0 || h == 0 {
		return // nothing to write, and the slices may be empty
	}
	class := 0
	switch {
	case w == 4:
	case w == 8:
		class = 1
	case w == 16:
		class = 2
	case w%32 == 0:
		class = 3
	default:
		vp9ConvRef(dst, ds, src, off, ss, taps, w, h, vertical, avg)
		return
	}
	pairs, ok := vp9ConvPairs(taps)
	if !vp9ConvAVX2 || !ok {
		vp9ConvRef(dst, ds, src, off, ss, taps, w, h, vertical, avg)
		return
	}
	v, a := 0, 0
	if vertical {
		v = 1
	}
	if avg {
		a = 1
	}
	vp9ConvFuncs[a][v][class](&dst[0], ds, &src[off], ss, &pairs, w, h)
}
