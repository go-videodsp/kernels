//go:build amd64 && !purego

package mc

import "github.com/go-videodsp/kernels/cpu"

var vp9ConvAVX2 bool

func init() { vp9ConvAVX2 = cpu.HasAVX2 }

// vp9ConvPass runs one pass (the bounds are proved by the caller). The assembly
// takes the widths 4, 8, 16 and the multiples of 32, and the taps vp9ConvPairs
// can prove; the reference takes the rest.
//
// The packed taps of the VP9 kernels come from a static table (vp9ConvTable),
// found by the taps' value; any other taps are packed on the stack. Neither
// path allocates.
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
	if !vp9ConvAVX2 {
		vp9ConvRef(dst, ds, src, off, ss, taps, w, h, vertical, avg)
		return
	}
	i := class
	if vertical {
		i += 4
	}
	if avg {
		i += 8
	}
	if e := vp9ConvLookup(taps); e != nil {
		vp9ConvDispatch(i, &dst[0], ds, &src[off], ss, &e.pairs, w, h)
		return
	}
	pairs, ok := vp9ConvPairs(taps)
	if !ok {
		vp9ConvRef(dst, ds, src, off, ss, taps, w, h, vertical, avg)
		return
	}
	vp9ConvDispatch(i, &dst[0], ds, &src[off], ss, &pairs, w, h)
}
