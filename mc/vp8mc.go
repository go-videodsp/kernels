package mc

import (
	"fmt"

	"github.com/go-videodsp/kernels/internal/bounds"
)

//go:generate go run ../internal/genvp8mc ..

// The VP8 sub-pixel motion compensation of vp8/common/filter.c (libvpx
// v1.17.0): the six-tap predictors vp8_sixtap_predict{4x4,8x4,8x8,16x16} and the
// bilinear predictors vp8_bilinear_predict{4x4,8x4,8x8,16x16}, for any block of
// a width of 4, 8 or 16 and a height of 1 to 16 on the vector kernels, and for
// any size on the scalar reference. xoff and yoff are the eighth-sample
// positions, 0 to 7, that index the filter tables; the first pass filters the
// rows horizontally with xoff, the second the columns of that result with yoff.
// A position of 0 is the identity filter (128 on the centre sample), so a pass
// with position 0 is skipped, and both positions 0 is a copy.
//
// off is the index in src of the sample at the origin of the block, the
// pointer libvpx takes as src_ptr. The six-tap filters reach 2 samples before
// and 3 after the block along a pass whose position is not 0, the bilinear ones
// 1 after:
//
//	six-tap  columns -2 .. w+2 (xoff != 0) or 0 .. w-1, rows -2 .. h+2 (yoff != 0) or 0 .. h-1
//	bilinear columns  0 .. w   (xoff != 0) or 0 .. w-1, rows  0 .. h   (yoff != 0) or 0 .. h-1
//
// relative to the origin. That is exactly the footprint a call reads: never a
// sample outside it, not even the ones libvpx reads and multiplies by a zero
// tap. It writes exactly the w x h block of dst. Every function panics, before
// touching dst, when a footprint does not fit in its slice, when srcStride is
// negative or dstStride is smaller than w (the rows of the block would
// overlap), when w or h is negative, or when a position is outside 0..7. A
// block with w or h equal to 0 is empty. dst and src must not overlap.
//
// The assembly runs on amd64 with AVX2 and gives the same bytes as the scalar
// reference, which runs everywhere else.

// vp8MCRows is the most rows of the vector kernels, and the capacity of the
// stack intermediate of the reference (21 rows of 16 bytes).
const (
	vp8MCRows = 16
	vp8MCTmp  = (vp8MCRows + 5) * 16
)

// The two filter tables of vp8/common/filter.c.
var (
	vp8SubPelFilters = [8][6]int16{
		{0, 0, 128, 0, 0, 0},
		{0, -6, 123, 12, -1, 0},
		{2, -11, 108, 36, -8, 1},
		{0, -9, 93, 50, -6, 0},
		{3, -16, 77, 77, -16, 3},
		{0, -6, 50, 93, -9, 0},
		{1, -8, 36, 108, -11, 2},
		{0, -1, 12, 123, -6, 0},
	}
	vp8BilinearFilters = [8][2]int16{
		{128, 0}, {112, 16}, {96, 32}, {80, 48}, {64, 64}, {48, 80}, {32, 96}, {16, 112},
	}
)

// VP8SixTap is vp8_sixtap_predict for a w x h block: the horizontal six-tap
// pass with the filter xoff over the rows -2 .. h+2, clamped to a byte, then the
// vertical pass with the filter yoff.
func VP8SixTap(dst []byte, dstStride int, src []byte, off, srcStride, xoff, yoff, w, h int) {
	first, ok := vp8MCCheck(len(dst), dstStride, len(src), off, srcStride, xoff, yoff, w, h, 2, 3)
	if !ok {
		return
	}
	if xoff|yoff == 0 {
		vp8MCCopy(dst, dstStride, src, off, srcStride, w, h)
		return
	}
	vp8SixTapPredict(dst, dstStride, src, off, srcStride, xoff, yoff, w, h, first)
}

// VP8Bilinear is vp8_bilinear_predict for a w x h block: the horizontal two-tap
// pass with the filter xoff over the rows 0 .. h, then the vertical pass with
// yoff.
func VP8Bilinear(dst []byte, dstStride int, src []byte, off, srcStride, xoff, yoff, w, h int) {
	first, ok := vp8MCCheck(len(dst), dstStride, len(src), off, srcStride, xoff, yoff, w, h, 0, 1)
	if !ok {
		return
	}
	if xoff|yoff == 0 {
		vp8MCCopy(dst, dstStride, src, off, srcStride, w, h)
		return
	}
	vp8BilinearPredict(dst, dstStride, src, off, srcStride, xoff, yoff, w, h, first)
}

// vp8MCCopy is the copy of the block at off, for the positions 0 and 0.
func vp8MCCopy(dst []byte, ds int, src []byte, off, ss, w, h int) {
	for y := 0; y < h; y++ {
		copy(dst[y*ds:y*ds+w], src[off+y*ss:off+y*ss+w])
	}
}

// vp8MCCheck is the bounds proof (internal/bounds.Window: no product can wrap
// on any target). The taps reach before columns and rows before the block and
// after of them past it, along each pass whose position is not 0. It reports
// whether there is anything to do, and the index of the first sample of the
// source window (the one the kernels start from).
func vp8MCCheck(dstLen, ds, srcLen, off, ss, xo, yo, w, h, before, after int) (first int, ok bool) {
	if w < 0 || h < 0 {
		panic(fmt.Sprintf("mc: VP8 prediction block %dx%d is negative", w, h))
	}
	if uint(xo) > 7 || uint(yo) > 7 {
		panic(fmt.Sprintf("mc: VP8 prediction positions %d, %d are not in 0..7", xo, yo))
	}
	if w == 0 || h == 0 {
		return 0, false
	}
	if ss < 0 || ds < w {
		panic(fmt.Sprintf("mc: VP8 prediction strides do not fit: source %d (must not be negative), destination %d (at least the width %d)", ss, ds, w))
	}
	cb, ca, rb, ra := 0, w-1, 0, h-1
	if xo != 0 {
		cb, ca = before, w-1+after
	}
	if yo != 0 {
		rb, ra = before, h-1+after
	}
	first, _, okSrc := bounds.Window(srcLen, off, ss, rb, ra, cb, ca)
	if !okSrc {
		panic(fmt.Sprintf("mc: VP8 prediction source window does not fit: origin %d stride %d length %d, block %dx%d at %d,%d", off, ss, srcLen, w, h, xo, yo))
	}
	if _, _, okDst := bounds.Window(dstLen, 0, ds, 0, h-1, 0, w-1); !okDst {
		panic(fmt.Sprintf("mc: VP8 prediction destination block %dx%d does not fit: stride %d length %d", w, h, ds, dstLen))
	}
	return first, true
}

// vp8SixTapPairs packs the taps as the three byte pairs (0,5), (1,3) and (2,4)
// that VPMADDUBSW multiplies, one 16-bit word each (the first tap of the pair in
// the low byte), and reports whether the kernels are exact for them.
//
// Exactness: VPMADDUBSW adds two products into a signed 16-bit lane with
// saturation, and the kernels then add the pair sums with saturating 16-bit
// adds in the order pair 0 + pair 1, the rounding constant 64, then pair 2. Each
// tap must fit a signed byte; each pair sum must lie in int16 for every sample (a
// sample is in 0..255, so the sum of a pair lies between 255 times its negative
// taps and 255 times its positive ones); and the two partial sums before the
// last add must lie in int16 over the same intervals. The last add may
// saturate, at either end: a true sum of 32768 or more rounds to 256 or more
// and clamps to 255, as the saturated 32767 does, and one below -32768 gives a
// negative result, which clamps to 0, as the saturated -32768 does. The result
// then equals clamp((sum + 64) >> 7) for every input.
func vp8SixTapPairs(taps *[6]int16) (pairs [3]uint16, ok bool) {
	order := [3][2]int{{0, 5}, {1, 3}, {2, 4}}
	var lo, hi [3]int
	for m, o := range order {
		a, b := int(taps[o[0]]), int(taps[o[1]])
		if a < -128 || a > 127 || b < -128 || b > 127 {
			return pairs, false
		}
		pairs[m] = uint16(uint8(int8(a))) | uint16(uint8(int8(b)))<<8
		lo[m] = 255 * (min(a, 0) + min(b, 0))
		hi[m] = 255 * (max(a, 0) + max(b, 0))
		if lo[m] < -32768 || hi[m] > 32767 {
			return pairs, false
		}
	}
	s1lo, s1hi := lo[0]+lo[1], hi[0]+hi[1]
	if s1lo < -32768 || s1hi > 32767 || s1lo+64 < -32768 || s1hi+64 > 32767 {
		return pairs, false
	}
	return pairs, true
}

// vp8BilinearPairs packs the two taps as one byte pair and reports whether the
// kernel is exact: the taps are signed bytes (so 128, the identity, is out: the
// kernels are never run with it) and the sum of the pair plus 64 stays in int16.
func vp8BilinearPairs(taps *[2]int16) (pair uint16, ok bool) {
	a, b := int(taps[0]), int(taps[1])
	if a < 0 || a > 127 || b < 0 || b > 127 {
		return 0, false
	}
	return uint16(a) | uint16(b)<<8, 255*(a+b)+64 <= 32767
}

// vp8PackTaps packs the filters of positions 1 to 7 for the kernels, and
// reports whether all of them are exact. Position 0 is never run.
func vp8PackTaps(six *[8][6]int16, bil *[8][2]int16) (pairs [2][8][3]uint16, ok bool) {
	ok = true
	for i := 1; i < 8; i++ {
		p, okS := vp8SixTapPairs(&six[i])
		q, okB := vp8BilinearPairs(&bil[i])
		pairs[0][i] = p
		pairs[1][i] = [3]uint16{q}
		ok = ok && okS && okB
	}
	return pairs, ok
}

// vp8MCPairs and vp8MCExact are the packed filters of the two tables.
var vp8MCPairs, vp8MCExact = vp8PackTaps(&vp8SubPelFilters, &vp8BilinearFilters)
