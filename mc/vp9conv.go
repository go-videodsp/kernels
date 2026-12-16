package mc

import (
	"fmt"
	"math/bits"
	"sync/atomic"

	"github.com/go-videodsp/kernels/internal/bounds"
)

//go:generate go run ../internal/genvp9conv ..

// The VP9 8-tap subpel convolution of vpx_dsp/vpx_convolve.c (libvpx v1.17.0)
// for the fast case of the decoders, a step of 16 (one filter kernel row for
// the whole block): vpx_convolve8_horiz, vpx_convolve8_vert, vpx_convolve8 (a
// horizontal pass into an (h+7)-row intermediate, then a vertical pass) and
// the _avg forms, which average the result with the destination,
// (dst + res + 1) >> 1.
//
// src[off] is the sample the first tap of the first output multiplies: the
// caller passes the position of the block minus 3 samples (horizontal), minus 3
// rows (vertical) or both (the 2-D forms). With taps t[0..7],
//
//	dst[y*dstStride+x] = clip((sum_k src[off + y*srcStride + x + k] * t[k] + 64) >> 7)
//
// for a horizontal pass, and the same with src[off + (y+k)*srcStride + x] for a
// vertical one. The 2-D forms read the rows 0 .. h+6 and the columns 0 .. w+6
// of that window, and the first taps are the horizontal ones.
//
// The footprint a call reads is exactly the samples above (the window of the
// block, w+7 columns by h rows for a horizontal pass, w columns by h+7 rows for
// a vertical one, w+7 by h+7 for the 2-D forms) and the footprint it writes is
// the w x h block of dst. Every function panics, before touching dst, when a
// footprint does not fit in its slice, when srcStride is negative or dstStride
// is smaller than w (the rows of the block would overlap), or when w or h is
// negative. A block with w or h equal to 0 is empty. dst and src must not
// overlap.
//
// The assembly covers w = 4, 8, 16 and any multiple of 32 on amd64 with AVX2,
// for taps it can prove exact (every VP9 interpolation kernel but the
// full-sample one); the 2-D forms need w <= 64 and h <= 64 (the VP9 block
// sizes) for their stack intermediate. Everything else runs the scalar
// reference, which gives the same bytes.

// intermediate is the stride of the intermediate block of the 2-D forms, and
// its capacity in rows (64 plus the 7 extra rows).
const (
	vp9ConvMax  = 64
	vp9ConvRows = vp9ConvMax + 7
)

// VP9Convolve8H is vpx_convolve8_horiz for a step of 16: a horizontal 8-tap
// pass over a w x h block.
func VP9Convolve8H(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h)
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, false, false)
}

// VP9Convolve8V is vpx_convolve8_vert for a step of 16.
func VP9Convolve8V(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w, h+7)
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, true, false)
}

// VP9Convolve8AvgH is vpx_convolve8_avg_horiz for a step of 16.
func VP9Convolve8AvgH(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h)
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, false, true)
}

// VP9Convolve8AvgV is vpx_convolve8_avg_vert for a step of 16.
func VP9Convolve8AvgV(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w, h+7)
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, true, true)
}

// VP9Convolve8 is vpx_convolve8 for steps of 16: the horizontal pass with
// tapsH over the h+7 rows of the window, then the vertical pass with tapsV.
func VP9Convolve8(dst []byte, dstStride int, src []byte, off, srcStride int, tapsH, tapsV *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h+7)
	vp9Conv2D(dst, dstStride, src, off, srcStride, tapsH, tapsV, w, h, false)
}

// VP9Convolve8Avg is vpx_convolve8_avg for steps of 16: vpx_convolve8 whose
// result is averaged with the destination.
func VP9Convolve8Avg(dst []byte, dstStride int, src []byte, off, srcStride int, tapsH, tapsV *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h+7)
	vp9Conv2D(dst, dstStride, src, off, srcStride, tapsH, tapsV, w, h, true)
}

// VP9ConvScratch is the size of the scratch block VP9Convolve8Into takes: the
// (64+7) rows of 64 samples of the intermediate of a 2-D convolution.
const VP9ConvScratch = vp9ConvRows * vp9ConvMax

// VP9Convolve8Into is the whole of libvpx's vp9_convolve dispatch for a step of
// 16 in one call: vpx_convolve_copy, vpx_convolve8_horiz, vpx_convolve8_vert or
// vpx_convolve8, with their _avg forms when avg is set, chosen by whether subX
// and subY (the sub-sample positions 0..15) are zero, with the taps of
// kernel[subX] / kernel[subY] of the given filter (VP9FilterRegular, ...,
// VP9FilterBilinear), read from a static table.
//
// Unlike the functions above, off is the position of the block itself: the call
// reads 3 samples before and 4 after the block in each direction whose position
// is not zero (columns for subX, rows for subY), and nothing else. The footprint
// is proved against the slices once per call; every violation panics before
// anything is written, as for the other entries: a negative size, a negative
// srcStride, a dstStride smaller than w, a filter outside 0..3, a position
// outside 0..15, a nil scratch when both positions are not zero, or a window
// that does not fit. A block with w or h equal to 0 is empty. dst, src and
// scratch must not overlap.
//
// scratch is the caller's intermediate block of the 2-D form (w and h up to 64;
// larger blocks allocate); it is not zeroed and not read before it is written,
// so a decoder owns one for all its calls. The result is the bytes of the scalar
// reference whatever the target.
func VP9Convolve8Into(dst []byte, ds int, src []byte, off, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	if uint(filter) >= vp9FilterCount || uint(subX) >= 16 || uint(subY) >= 16 {
		panic(fmt.Sprintf("mc: VP9 convolve filter %d positions %d,%d out of range", filter, subX, subY))
	}
	if w < 0 || h < 0 {
		panic(fmt.Sprintf("mc: VP9 convolve block %dx%d is negative", w, h))
	}
	if w == 0 || h == 0 {
		return
	}
	if ss < 0 || ds < w {
		panic(fmt.Sprintf("mc: VP9 convolve strides do not fit: source %d (must not be negative), destination %d (at least the width %d)", ss, ds, w))
	}
	if subX != 0 && subY != 0 && scratch == nil {
		panic("mc: VP9 convolve 2-D form needs a scratch block")
	}
	var rowsBefore, rowsAfter, colsBefore, colsAfter int
	if subY != 0 {
		rowsBefore, rowsAfter = 3, 4
	}
	if subX != 0 {
		colsBefore, colsAfter = 3, 4
	}
	if !vp9IntoFits(len(dst), ds, len(src), off, ss, w, h, rowsBefore, rowsAfter, colsBefore, colsAfter) {
		vp9IntoRefuse(len(dst), ds, len(src), off, ss, w, h, rowsBefore, rowsAfter, colsBefore, colsAfter)
	}
	if subX == 0 && subY == 0 {
		vp9FullPel(dst, ds, src, off, ss, w, h, avg)
		return
	}
	vp9ConvInto(dst, ds, src, off, ss, scratch, filter, subX, subY, w, h, avg)
}

// vp9IntoSmall bounds the operands for which the products of vp9IntoFits cannot
// wrap an int (2^21 * 2^31 = 2^52, sums of a few of them stay far below 2^63).
//
// 64-bit: size 2^21, stride 2^31, length 2^40: a product is below 2^52 and a sum
// of a length and a product below 2^53. 32-bit: size 2^8, stride 2^18, length
// 2^28: a product is below 2^26 and the sum below 2^29.
const (
	vp9IntoSmallSize   = 1 << (21 - 13*(1-bits.UintSize/64))
	vp9IntoSmallStride = 1 << (31 - 13*(1-bits.UintSize/64))
	vp9IntoSmallLen    = 1 << (40 - 12*(1-bits.UintSize/64))
)

// vp9IntoFits is the one bounds proof of VP9Convolve8Into: the source window
// (rowsBefore/colsBefore before off, h-1+rowsAfter rows and w-1+colsAfter columns
// after it) and the destination block w x h of stride ds. It accepts exactly what
// the two bounds.Window calls of vp9IntoRefuse accept. When every operand is
// small no product can wrap and plain integer arithmetic decides; anything else
// (a huge size or stride, a negative value) is handed to bounds.Window, whose
// arithmetic cannot wrap on any target.
func vp9IntoFits(dstLen, ds, srcLen, off, ss, w, h, rowsBefore, rowsAfter, colsBefore, colsAfter int) bool {
	if uint(w-1) < vp9IntoSmallSize && uint(h-1) < vp9IntoSmallSize &&
		uint(ss) < vp9IntoSmallStride && uint(ds) < vp9IntoSmallStride &&
		uint(off) < uint(srcLen) && uint(srcLen) < vp9IntoSmallLen && dstLen > 0 && uint(dstLen) < vp9IntoSmallLen {
		// off is a valid index; the products below are below 2^52.
		if off-rowsBefore*ss-colsBefore < 0 {
			return false
		}
		if off+(h-1+rowsAfter)*ss+w-1+colsAfter >= srcLen {
			return false
		}
		return (h-1)*ds+w-1 < dstLen
	}
	return vp9IntoSlow(dstLen, ds, srcLen, off, ss, w, h, rowsBefore, rowsAfter, colsBefore, colsAfter)
}

// vp9IntoSlowCalls counts the proofs vp9IntoFits handed to bounds.Window, so a
// test can assert that an ordinary block is decided without it.
var vp9IntoSlowCalls atomic.Int64

func vp9IntoSlow(dstLen, ds, srcLen, off, ss, w, h, rowsBefore, rowsAfter, colsBefore, colsAfter int) bool {
	vp9IntoSlowCalls.Add(1)
	// h-1+4 and w-1+4 wrap negative for a size near the maximum int: refused.
	if _, _, ok := bounds.Window(srcLen, off, ss, rowsBefore, h-1+rowsAfter, colsBefore, w-1+colsAfter); !ok {
		return false
	}
	_, _, ok := bounds.Window(dstLen, 0, ds, 0, h-1, 0, w-1)
	return ok
}

// vp9IntoRefuse panics with the message of the first window that does not fit.
func vp9IntoRefuse(dstLen, ds, srcLen, off, ss, w, h, rowsBefore, rowsAfter, colsBefore, colsAfter int) {
	if _, _, ok := bounds.Window(srcLen, off, ss, rowsBefore, h-1+rowsAfter, colsBefore, w-1+colsAfter); !ok {
		panic(fmt.Sprintf("mc: VP9 convolve source window around %dx%d does not fit: offset %d stride %d length %d", w, h, off, ss, srcLen))
	}
	panic(fmt.Sprintf("mc: VP9 convolve destination block %dx%d does not fit: stride %d length %d", w, h, ds, dstLen))
}

// vp9ConvIntoRef is VP9Convolve8Into's body for a proved footprint on the
// scalar reference (the fallback of every target).
func vp9ConvIntoRef(dst []byte, ds int, src []byte, off, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	switch {
	case subY == 0:
		vp9ConvRef(dst, ds, src, off-3, ss, &vp9FilterTaps[filter][subX], w, h, false, avg)
	case subX == 0:
		vp9ConvRef(dst, ds, src, off-3*ss, ss, &vp9FilterTaps[filter][subY], w, h, true, avg)
	default:
		tmp := scratch[:]
		if w > vp9ConvMax || h > vp9ConvMax {
			tmp = make([]byte, (h+7)*w)
			vp9ConvRef(tmp, w, src, off-3*ss-3, ss, &vp9FilterTaps[filter][subX], w, h+7, false, false)
			vp9ConvRef(dst, ds, tmp, 0, w, &vp9FilterTaps[filter][subY], w, h, true, avg)
			return
		}
		vp9ConvRef(tmp, vp9ConvMax, src, off-3*ss-3, ss, &vp9FilterTaps[filter][subX], w, h+7, false, false)
		vp9ConvRef(dst, ds, tmp, 0, vp9ConvMax, &vp9FilterTaps[filter][subY], w, h, true, avg)
	}
}

// vp9Conv2D runs the two passes through a stack block of 64-sample rows.
func vp9Conv2D(dst []byte, ds int, src []byte, off, ss int, tapsH, tapsV *[8]int16, w, h int, avg bool) {
	if w == 0 || h == 0 {
		return // the first pass would read the rows of a window nobody checked
	}
	if w > vp9ConvMax || h > vp9ConvMax {
		tmp := make([]byte, (h+7)*w)
		vp9ConvRef(tmp, w, src, off, ss, tapsH, w, h+7, false, false)
		vp9ConvRef(dst, ds, tmp, 0, w, tapsV, w, h, true, avg)
		return
	}
	var tmp [vp9ConvRows * vp9ConvMax]byte
	vp9ConvPass(tmp[:], vp9ConvMax, src, off, ss, tapsH, w, h+7, false, false)
	vp9ConvPass(dst, ds, tmp[:], 0, vp9ConvMax, tapsV, w, h, true, avg)
}

// vp9ConvCheck is the bounds proof (internal/bounds.Window: no product can wrap
// on any target): the source window is cols x rows from off, the destination
// block w x h.
func vp9ConvCheck(dstLen, ds, srcLen, off, ss, w, h, cols, rows int) {
	if w < 0 || h < 0 {
		panic(fmt.Sprintf("mc: VP9 convolve block %dx%d is negative", w, h))
	}
	if w == 0 || h == 0 {
		return
	}
	if ss < 0 || ds < w {
		panic(fmt.Sprintf("mc: VP9 convolve strides do not fit: source %d (must not be negative), destination %d (at least the width %d)", ss, ds, w))
	}
	if _, _, ok := bounds.Window(srcLen, off, ss, 0, rows-1, 0, cols-1); !ok {
		panic(fmt.Sprintf("mc: VP9 convolve source window %dx%d does not fit: offset %d stride %d length %d", cols, rows, off, ss, srcLen))
	}
	if _, _, ok := bounds.Window(dstLen, 0, ds, 0, h-1, 0, w-1); !ok {
		panic(fmt.Sprintf("mc: VP9 convolve destination block %dx%d does not fit: stride %d length %d", w, h, ds, dstLen))
	}
}

// vp9ConvPairs packs the taps as the four byte pairs VPMADDUBSW multiplies and
// reports whether the kernels are exact for them.
//
// Exactness: VPMADDUBSW adds two products into a signed 16-bit lane with
// saturation, and the kernels then add the four pair sums with saturating
// 16-bit adds, in the order pair 0 + pair 3, then the smaller of pairs 1 and
// 2, then the rounding constant 64, then the larger. Each tap must fit a signed
// byte; each pair sum must lie in int16 for every sample (a sample is in
// 0..255, so the sum of a pair lies between 255 times its negative taps and 255
// times its positive ones); every partial sum but the last must lie in int16
// over the same intervals (the minimum of two values is at most the smaller
// upper bound and at least the smaller lower bound, the maximum at least the
// larger lower bound); and the last add may saturate only at the top: a true
// sum of 32768 or more rounds to 256 or more and clips to 255, as the
// saturated 32767 does, while saturation at the bottom is excluded by the
// interval check. The result then equals clip((sum + 64) >> 7) for every input.
func vp9ConvPairs(taps *[8]int16) (pairs [4]uint16, ok bool) {
	var lo, hi [4]int
	for m := 0; m < 4; m++ {
		a, b := int(taps[2*m]), int(taps[2*m+1])
		if a < -128 || a > 127 || b < -128 || b > 127 {
			return pairs, false
		}
		pairs[m] = uint16(uint8(int8(a))) | uint16(uint8(int8(b)))<<8
		lo[m] = 255 * (min(a, 0) + min(b, 0))
		hi[m] = 255 * (max(a, 0) + max(b, 0))
		// A pair that saturates is wrong whatever it is added to, the
		// larger middle pair included: the true sum may still be in range.
		if lo[m] < -32768 || hi[m] > 32767 {
			return pairs, false
		}
	}
	// The first add needs no check of its own: the second add's interval
	// contains it (its upper bound is no smaller, and its lower bound is
	// lower than the first's by the minimum of the middle pairs plus 64,
	// which is below -64 or zero, and then the first's is already out).
	s1lo, s1hi := lo[0]+lo[3], hi[0]+hi[3]
	s2lo, s2hi := s1lo+min(lo[1], lo[2])+64, s1hi+min(hi[1], hi[2])+64
	if s2lo < -32768 || s2hi > 32767 {
		return pairs, false
	}
	if s2lo+max(lo[1], lo[2]) < -32768 {
		return pairs, false
	}
	return pairs, true
}
