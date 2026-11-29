package mc

// The scalar reference of the VP9 8-tap convolution passes: a port of
// convolve_horiz, convolve_vert and their _avg forms of vpx_dsp/vpx_convolve.c
// of libvpx v1.17.0, for the case the decoders spend their time in (the step is
// 16, so the filter is one kernel row). It is the equality oracle of the
// assembly kernels and the fallback for sizes and taps they do not cover.
//
// The sample the first tap multiplies is src[off] for the first output; the
// samples of an output are src[off + k], k = 0..7, for a horizontal pass and
// src[off + k*stride] for a vertical one.

// vp9ConvRef filters a w x h block.
func vp9ConvRef(dst []byte, ds int, src []byte, off, ss int, taps *[8]int16, w, h int, vertical, avg bool) {
	step := 1
	if vertical {
		step = ss
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			base := off + y*ss + x
			sum := 0
			for k := 0; k < 8; k++ {
				sum += int(src[base+k*step]) * int(taps[k])
			}
			v := min(max((sum+64)>>7, 0), 255)
			if avg {
				v = (int(dst[y*ds+x]) + v + 1) >> 1
			}
			dst[y*ds+x] = byte(v)
		}
	}
}
