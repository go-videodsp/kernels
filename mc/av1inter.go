package mc

import "fmt"

//go:generate go run ../internal/genav1mc ..

// AV1 sub-sample motion compensation, the block inter prediction process of
// the AV1 specification (7.11.3.4) for an unscaled block whose samples all lie
// inside the reference plane: two 8-tap passes,
//
//	inter[r][c] = Round2(sum_t fh[t] * src[r*ss+c+t],   round0)   r in 0..h+6
//	dst[r*w+c]  = Round2(sum_t fv[t] * inter[r+t][c],   round1)   r in 0..h-1
//
// with Round2(x, n) = (x + (1 << n >> 1)) >> n on a signed x. The filter taps
// are the ones the caller selected (a 4-tap variant is an 8-tap row with zero
// ends); the kernels do not know the filter tables.
//
// Blocks that touch the plane edge or that are scaled are the caller's: the
// edge replication and the per-column step of the scaled process are not
// here.

// AV1InterScratchLen is the length of the scratch AV1Inter needs for a w by h
// block: the h+7 rows of w samples of the first pass.
func AV1InterScratchLen(w, h int) int { return (h + 7) * w }

// av1MaxBlock bounds a block side, as AV1 does (128).
const av1MaxBlock = 128

// AV1Inter predicts one w by h block. src[0] is the reference sample at
// (x0-3, y0-3) of the block's integer position (x0, y0) and the footprint
// src[r*ss+c], 0 <= r < h+7, 0 <= c < w+7, is read; dst receives h rows of w
// int32 (stride w); scratch is at least AV1InterScratchLen(w, h). Samples must
// be below 1<<bitDepth, with bitDepth at most 12: for a larger sample the
// result is unspecified (the call stays memory-safe). round0 and round1 are
// InterRound0 and InterRound1 (at most 30).
//
// The result is bit-exact with the two loops above. When the first pass could
// leave sixteen bits for these taps and this bit depth (it never does for the
// AV1 filters) the call runs the scalar reference instead of the kernel.
//
// AV1Inter panics, before writing anything, when a size, a stride or a slice
// does not fit the footprint.
func AV1Inter(dst []int32, w, h int, src []uint16, ss int, fh, fv *[8]int16, round0, round1 uint, bitDepth int, scratch []int16) {
	av1InterCheck(len(dst), w, h, len(src), ss, len(scratch), round0, round1, bitDepth)
	if av1Fits16(fh, round0, bitDepth) && av1Fast(dst, w, h, src, ss, fh, fv, round0, round1, scratch) {
		return
	}
	av1InterRef(dst, w, h, src, ss, fh, fv, round0, round1)
}

// AV1InterFast reports whether AV1Inter runs blocks of width w with a SIMD
// kernel on this CPU (AVX2: 4, 8 and the multiples of 16; NEON: 4 and the
// multiples of 8). A caller that needs the portable path for the other widths,
// say to avoid the scratch, asks here instead of copying the list. The kernels
// still fall back to the scalar loops for a filter whose first pass could leave
// sixteen bits; the answer is about the width and the CPU only.
func AV1InterFast(w int) bool { return av1FastWidth(w) }

func av1InterCheck(dstLen, w, h, srcLen, ss, scratchLen int, round0, round1 uint, bitDepth int) {
	if w < 1 || h < 1 || w > av1MaxBlock || h > av1MaxBlock {
		panic(fmt.Sprintf("mc: AV1 inter block %dx%d out of range 1..%d", w, h, av1MaxBlock))
	}
	if round0 > 30 || round1 > 30 || bitDepth < 1 || bitDepth > 12 {
		panic(fmt.Sprintf("mc: AV1 inter rounding %d,%d or bit depth %d out of range", round0, round1, bitDepth))
	}
	if ss < 0 || ss > srcLen || int64(h+6)*int64(ss)+int64(w+7) > int64(srcLen) {
		panic(fmt.Sprintf("mc: AV1 inter source footprint %dx%d does not fit: stride %d length %d", w+7, h+7, ss, srcLen))
	}
	if w*h > dstLen {
		panic(fmt.Sprintf("mc: AV1 inter destination %dx%d does not fit: length %d", w, h, dstLen))
	}
	if AV1InterScratchLen(w, h) > scratchLen {
		panic(fmt.Sprintf("mc: AV1 inter scratch %d is shorter than %d", scratchLen, AV1InterScratchLen(w, h)))
	}
}

// av1Fits16 proves that the first pass stays in sixteen bits: the largest
// magnitude of a sum is (1<<bitDepth - 1) * sum|taps|, and the rounded shift
// of it must stay below 1<<15 (which covers the negative side as well).
func av1Fits16(fh *[8]int16, round0 uint, bitDepth int) bool {
	var sum int64
	for _, t := range fh {
		if t < 0 {
			sum -= int64(t)
		} else {
			sum += int64(t)
		}
	}
	return (((int64(1)<<uint(bitDepth)-1)*sum)+(int64(1)<<round0>>1))>>round0 <= 32767
}

// av1InterRef is the specification's two loops with a 32-bit intermediate
// (the exact reference and the fallback).
func av1InterRef(dst []int32, w, h int, src []uint16, ss int, fh, fv *[8]int16, round0, round1 uint) {
	inter := make([]int32, (h+7)*w)
	rnd0 := int32(1) << round0 >> 1
	for r := 0; r < h+7; r++ {
		for c := 0; c < w; c++ {
			var s int32
			for t := 0; t < 8; t++ {
				s += int32(fh[t]) * int32(src[r*ss+c+t])
			}
			inter[r*w+c] = (s + rnd0) >> round0
		}
	}
	rnd1 := int32(1) << round1 >> 1
	for r := 0; r < h; r++ {
		for c := 0; c < w; c++ {
			var s int32
			for t := 0; t < 8; t++ {
				s += int32(fv[t]) * inter[(r+t)*w+c]
			}
			dst[r*w+c] = (s + rnd1) >> round1
		}
	}
}
