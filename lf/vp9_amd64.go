//go:build amd64 && !purego

package lf

import "github.com/go-videodsp/kernels/cpu"

// The dual kernels filter sixteen lines: pix points at q0 of the first line,
// the halves of the lines take their own thresholds (t0 the first eight, t1 the
// last eight); the single-edge kernels (the x8 ones) filter eight lines with
// one set. The thresholds are passed by pointer, as libvpx's
// filter_selectively_horiz does: a kernel broadcasts them from memory, nothing
// is copied per edge. They need AVX2; elsewhere the reference runs.

var vp9AVX2 bool

func init() { vp9AVX2 = cpu.HasAVX2 }

// vp9Accel reports whether the edge entries run a vector kernel (the row
// entries decline otherwise: the caller's scalar path is faster than the
// reference here).
func vp9Accel() bool { return vp9AVX2 }

func vp9Edge8(pix []byte, off, stride int, vertical bool, level vp9Level, t *VP9Thr) {
	if !vp9AVX2 || t.Mblim == 255 {
		vp9RefEdge(pix, off, stride, vertical, level, 8, t.v(), t.v())
		return
	}
	p := &pix[off]
	switch {
	case level == vp9L4 && !vertical:
		vp9LpfH4x8(p, stride, t)
	case level == vp9L4:
		vp9LpfV4x8(p, stride, t)
	case level == vp9L8 && !vertical:
		vp9LpfH8x8(p, stride, t)
	case level == vp9L8:
		vp9LpfV8x8(p, stride, t)
	case !vertical:
		vp9LpfH16x8(p, stride, t)
	default:
		vp9LpfV16x8(p, stride, t)
	}
}

func vp9Edge(pix []byte, off, stride int, vertical bool, level vp9Level, t0, t1 *VP9Thr) {
	// The saturating sum of the blimit test is exact for blimit below 255 (VP9
	// never uses more than 193); the reference takes the rest.
	if !vp9AVX2 || t0.Mblim == 255 || t1.Mblim == 255 {
		vp9RefEdge(pix, off, stride, vertical, level, 16, t0.v(), t1.v())
		return
	}
	// One call level below the entry point: the dispatch is part of vp9Edge.
	p := &pix[off]
	switch {
	case level == vp9L4 && !vertical:
		vp9LpfH4(p, stride, t0, t1)
	case level == vp9L4:
		vp9LpfV4(p, stride, t0, t1)
	case level == vp9L8 && !vertical:
		vp9LpfH8(p, stride, t0, t1)
	case level == vp9L8:
		vp9LpfV8(p, stride, t0, t1)
	case !vertical:
		vp9LpfH16(p, stride, t0, t1)
	default:
		vp9LpfV16(p, stride, t0, t1)
	}
}
