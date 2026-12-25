//go:build amd64 && !purego

package mc

// VP9Convolve8Direct is VP9Convolve8Trusted in one Go frame: the same
// preconditions, the same bytes, and the kernels are called from this function
// instead of from a second one behind it. Blocks no kernel takes go to
// VP9Convolve8Trusted, which finds nothing written.
//
// The class selection mirrors vp9ConvFast (vp9conv_amd64.go); a change to one
// belongs in the other, and TestVP9ConvDirectMatchesChecked compares the bytes.
func VP9Convolve8Direct(dst *byte, ds int, src *byte, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	class := -1
	switch {
	case w == 4:
		class = 0
	case w == 8:
		class = 1
	case w == 16:
		class = 2
	case w%32 == 0:
		class = 3
	}
	if class < 0 || subX|subY == 0 || !vp9ConvAVX2 {
		VP9Convolve8Trusted(dst, ds, src, ss, scratch, filter, subX, subY, w, h, avg)
		return
	}
	last := class + 4 + 8*b2i(avg) // the vertical kernel, which writes dst when subY != 0
	switch {
	case subY == 0:
		if e := &vp9ConvPacked[filter][subX]; e.ok {
			vp9ConvDispatch(class+8*b2i(avg), dst, ds, at(src, -3), ss, &e.pairs, w, h)
			return
		}
	case subX == 0:
		if e := &vp9ConvPacked[filter][subY]; e.ok {
			vp9ConvDispatch(last, dst, ds, at(src, -3*ss), ss, &e.pairs, w, h)
			return
		}
	default:
		eh, ev := &vp9ConvPacked[filter][subX], &vp9ConvPacked[filter][subY]
		if eh.ok && ev.ok && w <= vp9ConvMax && h <= vp9ConvMax {
			s := at(src, -3*ss-3)
			if w <= 8 {
				// One call for both passes (the stride of the scratch is w).
				switch {
				case w == 4 && !avg:
					vp9ConvHV4(dst, ds, s, ss, &eh.pairs, &ev.pairs, &scratch[0], h)
				case w == 4:
					vp9ConvAvgHV4(dst, ds, s, ss, &eh.pairs, &ev.pairs, &scratch[0], h)
				case !avg:
					vp9ConvHV8(dst, ds, s, ss, &eh.pairs, &ev.pairs, &scratch[0], h)
				default:
					vp9ConvAvgHV8(dst, ds, s, ss, &eh.pairs, &ev.pairs, &scratch[0], h)
				}
				return
			}
			vp9ConvDispatch(class, &scratch[0], vp9ConvMax, s, ss, &eh.pairs, w, h+7)
			vp9ConvDispatch(last, dst, ds, &scratch[0], vp9ConvMax, &ev.pairs, w, h)
			return
		}
	}
	VP9Convolve8Trusted(dst, ds, src, ss, scratch, filter, subX, subY, w, h, avg)
}
