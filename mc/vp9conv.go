package mc

import (
	"fmt"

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
	if w == 0 || h == 0 {
		return
	}
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, false, false)
}

// VP9Convolve8V is vpx_convolve8_vert for a step of 16.
func VP9Convolve8V(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w, h+7)
	if w == 0 || h == 0 {
		return
	}
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, true, false)
}

// VP9Convolve8AvgH is vpx_convolve8_avg_horiz for a step of 16.
func VP9Convolve8AvgH(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h)
	if w == 0 || h == 0 {
		return
	}
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, false, true)
}

// VP9Convolve8AvgV is vpx_convolve8_avg_vert for a step of 16.
func VP9Convolve8AvgV(dst []byte, dstStride int, src []byte, off, srcStride int, taps *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w, h+7)
	if w == 0 || h == 0 {
		return
	}
	vp9ConvPass(dst, dstStride, src, off, srcStride, taps, w, h, true, true)
}

// VP9Convolve8 is vpx_convolve8 for steps of 16: the horizontal pass with
// tapsH over the h+7 rows of the window, then the vertical pass with tapsV.
func VP9Convolve8(dst []byte, dstStride int, src []byte, off, srcStride int, tapsH, tapsV *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h+7)
	if w == 0 || h == 0 {
		return
	}
	vp9Conv2D(dst, dstStride, src, off, srcStride, tapsH, tapsV, w, h, false)
}

// VP9Convolve8Avg is vpx_convolve8_avg for steps of 16: vpx_convolve8 whose
// result is averaged with the destination.
func VP9Convolve8Avg(dst []byte, dstStride int, src []byte, off, srcStride int, tapsH, tapsV *[8]int16, w, h int) {
	vp9ConvCheck(len(dst), dstStride, len(src), off, srcStride, w, h, w+7, h+7)
	if w == 0 || h == 0 {
		return
	}
	vp9Conv2D(dst, dstStride, src, off, srcStride, tapsH, tapsV, w, h, true)
}

// vp9Conv2D runs the two passes through a stack block of 64-sample rows.
func vp9Conv2D(dst []byte, ds int, src []byte, off, ss int, tapsH, tapsV *[8]int16, w, h int, avg bool) {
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
