package mc

import "unsafe"

// VP9Convolve8Trusted is VP9Convolve8Into without its proof: the caller has
// proved the footprint once (as libvpx's callers do, and as dav1d's mc entry
// does), so the call is the dispatch and the kernel and nothing else. It takes
// the addresses of dst[0] and of src[off], the block's own sample.
//
// PRECONDITIONS (violating any of them is undefined behaviour: reads and
// writes outside the slices, with no panic):
//
//   - w >= 1 and h >= 1; ds >= w; ss >= 0;
//   - filter is 0..3 and subX, subY are 0..15 (an out-of-range value panics on
//     the table index, but is not part of the contract);
//   - dst..dst+(h-1)*ds+w-1 is writable;
//   - src is readable from -3 columns when subX != 0, to +4 columns after the
//     last of the w columns, and likewise -3 and +4 rows when subY != 0, i.e.
//     every sample of the (w+7 or w) x (h+7 or h) window;
//   - scratch is non-nil when subX != 0 and subY != 0;
//   - dst, src and scratch do not overlap.
//
// Anything the caller cannot prove goes through VP9Convolve8Into, which checks
// and panics. The result is the bytes of VP9Convolve8Into's.
func VP9Convolve8Trusted(dst *byte, ds int, src *byte, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	if subX|subY != 0 && vp9ConvFast(dst, ds, src, ss, scratch, filter, subX, subY, w, h, avg) {
		return
	}
	vp9ConvTrustedSlow(dst, ds, src, ss, scratch, filter, subX, subY, w, h, avg)
}

// vp9ConvTrustedSlow runs the full-sample forms and the scalar reference (no
// kernel for the width, no AVX2, a 2-D block over 64) on slices rebuilt from
// the proved footprint.
func vp9ConvTrustedSlow(dst *byte, ds int, src *byte, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	dstS := unsafe.Slice(dst, (h-1)*ds+w)
	if subX == 0 && subY == 0 {
		vp9FullPel(dstS, ds, unsafe.Slice(src, (h-1)*ss+w), 0, ss, w, h, avg)
		return
	}
	var rowsBefore, rowsAfter, colsBefore, colsAfter int
	if subY != 0 {
		rowsBefore, rowsAfter = 3, 4
	}
	if subX != 0 {
		colsBefore, colsAfter = 3, 4
	}
	before := rowsBefore*ss + colsBefore
	srcS := unsafe.Slice((*byte)(unsafe.Add(unsafe.Pointer(src), -before)), before+(h-1+rowsAfter)*ss+w+colsAfter)
	vp9ConvIntoRef(dstS, ds, srcS, before, ss, scratch, filter, subX, subY, w, h, avg)
}
