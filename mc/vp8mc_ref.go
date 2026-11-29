package mc

// The scalar reference of the VP8 sub-pixel predictors: a port of
// filter_block2d_first_pass, filter_block2d_second_pass and the
// filter_block2d_bil_* passes of vp8/common/filter.c of libvpx v1.17.0. It is the
// equality oracle of the assembly kernels and the fallback for sizes they do not
// cover. A pass whose position is 0 is the identity filter in libvpx
// (128 * x + 64) >> 7 = x), and is skipped here, which is what keeps the
// footprint exact. Both positions must not be 0 (the callers copy).

// vp8SixTapRef predicts a w x h block whose origin is src[o].
func vp8SixTapRef(dst []byte, ds int, src []byte, o, ss, xo, yo, w, h int) {
	if xo|yo == 0 {
		panic("mc: VP8 reference called with both positions 0 (the callers copy)")
	}
	// rows is the first pass: the rows -2 .. h+2 when a vertical pass follows.
	r0, rn := 0, h
	if yo != 0 {
		r0, rn = -2, h+3
	}
	var buf [vp8MCTmp]byte
	tmp := buf[:]
	if w*(rn-r0) > len(tmp) {
		tmp = make([]byte, w*(rn-r0))
	}
	hf, vf := &vp8SubPelFilters[xo], &vp8SubPelFilters[yo]
	for y := r0; y < rn; y++ {
		row := o + y*ss
		for x := 0; x < w; x++ {
			v := int(src[row+x])
			if xo != 0 {
				sum := 64
				for k := 0; k < 6; k++ {
					sum += int(src[row+x-2+k]) * int(hf[k])
				}
				v = min(max(sum>>7, 0), 255)
			}
			tmp[(y-r0)*w+x] = byte(v)
		}
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := int(tmp[(y-r0)*w+x])
			if yo != 0 {
				sum := 64
				for k := 0; k < 6; k++ {
					sum += int(tmp[(y+k)*w+x]) * int(vf[k])
				}
				v = min(max(sum>>7, 0), 255)
			}
			dst[y*ds+x] = byte(v)
		}
	}
}

// vp8BilinearRef predicts a w x h block whose origin is src[o].
func vp8BilinearRef(dst []byte, ds int, src []byte, o, ss, xo, yo, w, h int) {
	if xo|yo == 0 {
		panic("mc: VP8 reference called with both positions 0 (the callers copy)")
	}
	rn := h
	if yo != 0 {
		rn = h + 1
	}
	var buf [vp8MCTmp]byte
	tmp := buf[:]
	if w*rn > len(tmp) {
		tmp = make([]byte, w*rn)
	}
	hf, vf := &vp8BilinearFilters[xo], &vp8BilinearFilters[yo]
	for y := 0; y < rn; y++ {
		row := o + y*ss
		for x := 0; x < w; x++ {
			v := int(src[row+x])
			if xo != 0 {
				v = (v*int(hf[0]) + int(src[row+x+1])*int(hf[1]) + 64) >> 7
			}
			tmp[y*w+x] = byte(v)
		}
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := int(tmp[y*w+x])
			if yo != 0 {
				v = (v*int(vf[0]) + int(tmp[(y+1)*w+x])*int(vf[1]) + 64) >> 7
			}
			dst[y*ds+x] = byte(v)
		}
	}
}
