//go:build amd64 && !purego

package lf

import "github.com/go-videodsp/kernels/cpu"

// The dual kernels filter sixteen lines: pix points at q0 of the first line,
// the halves of the lines take their own thresholds (thr0 the first eight, thr1
// the last eight); the single-edge kernels (the x8 ones) filter eight lines with
// one set. The thresholds are passed by pointer, as libvpx's
// filter_selectively_horiz does: a kernel broadcasts them from memory, nothing
// is copied per edge. They need AVX2; elsewhere the reference runs.

var vp9AVX2 bool

func init() { vp9AVX2 = cpu.HasAVX2 }

// vp9Accel reports whether the edge entries run a vector kernel (the row
// entries decline otherwise: the caller's scalar path is faster than the
// reference here).
func vp9Accel() bool { return vp9AVX2 }

// vp9RowV and vp9RowH walk a row in assembly (see internal/genvp9lf) and return
// the first block column they left to the caller, cols or more when none. The
// caller has proved the footprint of the row and the length of lfl, and passes
// at least one column.
func vp9RowV(pix []byte, off, stride int, masks uint64, cols, fwd int, thr *[64]VP9Thr, lfl []uint8) int {
	if !vp9AVX2 {
		return 0
	}
	return vp9LpfRowV(&pix[off], stride, masks, cols, &thr[0], &lfl[0], fwd)
}

func vp9RowH(pix []byte, off, stride int, masks uint64, cols int, thr *[64]VP9Thr, lfl []uint8) int {
	if !vp9AVX2 {
		return 0
	}
	return vp9LpfRowH(&pix[off], stride, masks, cols, &thr[0], &lfl[0])
}

func vp9Edge8(pix []byte, off, stride int, vertical bool, level vp9Level, thr *VP9Thr) {
	t := thr.v()
	if !vp9AVX2 || t.blimit == 255 {
		vp9RefEdge(pix, off, stride, vertical, level, 8, t, t)
		return
	}
	p := &pix[off]
	switch {
	case level == vp9L4 && !vertical:
		vp9LpfH4x8(p, stride, thr)
	case level == vp9L4:
		vp9LpfV4x8(p, stride, thr)
	case level == vp9L8 && !vertical:
		vp9LpfH8x8(p, stride, thr)
	case level == vp9L8:
		vp9LpfV8x8(p, stride, thr)
	case !vertical:
		vp9LpfH16x8(p, stride, thr)
	default:
		vp9LpfV16x8(p, stride, thr)
	}
}

func vp9Edge(pix []byte, off, stride int, vertical bool, level vp9Level, thr0, thr1 *VP9Thr) {
	t0, t1 := thr0.v(), thr1.v()
	// The saturating sum of the blimit test is exact for blimit below 255 (VP9
	// never uses more than 193); the reference takes the rest.
	if !vp9AVX2 || t0.blimit == 255 || t1.blimit == 255 {
		vp9RefEdge(pix, off, stride, vertical, level, 16, t0, t1)
		return
	}
	// One call level below the entry point: the dispatch is part of vp9Edge.
	p := &pix[off]
	switch {
	case level == vp9L4 && !vertical:
		vp9LpfH4(p, stride, thr0, thr1)
	case level == vp9L4:
		vp9LpfV4(p, stride, thr0, thr1)
	case level == vp9L8 && !vertical:
		vp9LpfH8(p, stride, thr0, thr1)
	case level == vp9L8:
		vp9LpfV8(p, stride, thr0, thr1)
	case !vertical:
		vp9LpfH16(p, stride, thr0, thr1)
	default:
		vp9LpfV16(p, stride, thr0, thr1)
	}
}
