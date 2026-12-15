//go:build amd64 && !purego

package mc

import "github.com/go-videodsp/kernels/cpu"

var vp9ConvAVX2 bool

func init() { vp9ConvAVX2 = cpu.HasAVX2 }

// vp9ConvInto is VP9Convolve8Into after its proof, for a non-zero position in
// at least one direction: one class selection, taps by index in the static
// packed table, the kernels called directly (the 2-D form through the caller's
// scratch, which is only read where the first pass has written it).
func vp9ConvInto(dst []byte, ds int, src []byte, off, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	var class int
	switch {
	case w == 4:
	case w == 8:
		class = 1
	case w == 16:
		class = 2
	case w%32 == 0:
		class = 3
	default:
		vp9ConvIntoRef(dst, ds, src, off, ss, scratch, filter, subX, subY, w, h, avg)
		return
	}
	if !vp9ConvAVX2 {
		vp9ConvIntoRef(dst, ds, src, off, ss, scratch, filter, subX, subY, w, h, avg)
		return
	}
	last := class + 4 + 8*b2i(avg) // the vertical kernel, which writes dst when subY != 0
	switch {
	case subY == 0:
		if e := &vp9ConvPacked[filter][subX]; e.ok {
			vp9ConvDispatch(class+8*b2i(avg), &dst[0], ds, &src[off-3], ss, &e.pairs, w, h)
			return
		}
	case subX == 0:
		if e := &vp9ConvPacked[filter][subY]; e.ok {
			vp9ConvDispatch(last, &dst[0], ds, &src[off-3*ss], ss, &e.pairs, w, h)
			return
		}
	default:
		eh, ev := &vp9ConvPacked[filter][subX], &vp9ConvPacked[filter][subY]
		if eh.ok && ev.ok && w <= vp9ConvMax && h <= vp9ConvMax {
			vp9ConvDispatch(class, &scratch[0], vp9ConvMax, &src[off-3*ss-3], ss, &eh.pairs, w, h+7)
			vp9ConvDispatch(last, &dst[0], ds, &scratch[0], vp9ConvMax, &ev.pairs, w, h)
			return
		}
	}
	vp9ConvIntoRef(dst, ds, src, off, ss, scratch, filter, subX, subY, w, h, avg)
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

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
