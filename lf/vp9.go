package lf

import (
	"fmt"

	"github.com/go-videodsp/kernels/internal/bounds"
)

//go:generate go run ../internal/genvp9lf ..

// The VP9 loop filters of vpx_dsp/loopfilter.c (libvpx v1.17.0), for the
// _dual entry points: sixteen lines of an edge per call. pix[off] is q0 of the
// first line; p_i is the sample i+1 before it across the edge and q_i the
// sample i after it. A horizontal edge runs along a row (line k is column k,
// across the edge is the stride); a vertical edge runs along a column (line k
// is row k, across the edge is one sample). The footprint is the lines times
// the taps the filter reads, and it is also all a call writes:
//
//	filter 4 and 8   p3 .. q3   (4 samples before the edge, 4 after)
//	filter 16        p7 .. q7   (8 before, 8 after)
//
// Every function panics, before touching pix, when the footprint does not fit
// in pix or when stride < 16 (the lines of an edge must not overlap).
//
// blimit, limit and thresh are the three thresholds of one filter level
// (mblim or blim, lim, hev_thr of libvpx's loop_filter_info_n): blimit bounds
// |p0 - q0| * 2 + |p1 - q1| / 2, limit the differences between neighbouring
// samples, thresh the high-edge-variance test.

// VP9LpfH4Dual is vpx_lpf_horizontal_4_dual: filter4 on the sixteen columns
// starting at pix[off]; the first eight use blimit0, limit0, thresh0 and the
// last eight blimit1, limit1, thresh1.
func VP9LpfH4Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, false, vp9L4)
	vp9Edge(pix, off, stride, false, vp9L4, vp9Thr{blimit0, limit0, thresh0}, vp9Thr{blimit1, limit1, thresh1})
}

// VP9LpfV4Dual is vpx_lpf_vertical_4_dual: filter4 on the sixteen rows
// starting at pix[off].
func VP9LpfV4Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, true, vp9L4)
	vp9Edge(pix, off, stride, true, vp9L4, vp9Thr{blimit0, limit0, thresh0}, vp9Thr{blimit1, limit1, thresh1})
}

// VP9LpfH8Dual is vpx_lpf_horizontal_8_dual: filter8 (the 7-tap filter on flat
// lines, filter4 elsewhere) on sixteen columns.
func VP9LpfH8Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, false, vp9L8)
	vp9Edge(pix, off, stride, false, vp9L8, vp9Thr{blimit0, limit0, thresh0}, vp9Thr{blimit1, limit1, thresh1})
}

// VP9LpfV8Dual is vpx_lpf_vertical_8_dual: filter8 on sixteen rows.
func VP9LpfV8Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, true, vp9L8)
	vp9Edge(pix, off, stride, true, vp9L8, vp9Thr{blimit0, limit0, thresh0}, vp9Thr{blimit1, limit1, thresh1})
}

// VP9LpfH16Dual is vpx_lpf_horizontal_16_dual: filter16 (the 15-tap filter on
// very flat lines, then filter8) on sixteen columns with one set of
// thresholds.
func VP9LpfH16Dual(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check(pix, off, stride, false, vp9L16)
	t := vp9Thr{blimit, limit, thresh}
	vp9Edge(pix, off, stride, false, vp9L16, t, t)
}

// VP9LpfV16Dual is vpx_lpf_vertical_16_dual: filter16 on sixteen rows.
func VP9LpfV16Dual(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check(pix, off, stride, true, vp9L16)
	t := vp9Thr{blimit, limit, thresh}
	vp9Edge(pix, off, stride, true, vp9L16, t, t)
}

// vp9Check is the bounds proof (internal/bounds.Window: no product can wrap on
// any target).
func vp9Check(pix []byte, off, stride int, vertical bool, level vp9Level) {
	if stride < 16 {
		panic(fmt.Sprintf("lf: stride %d is smaller than the 16 lines of an edge", stride))
	}
	before, after := 4, 3
	if level == vp9L16 {
		before, after = 8, 7
	}
	var ok bool
	if vertical {
		_, _, ok = bounds.Window(len(pix), off, stride, 0, 15, before, after)
	} else {
		_, _, ok = bounds.Window(len(pix), off, stride, before, after, 0, 15)
	}
	if !ok {
		panic(fmt.Sprintf("lf: VP9 edge footprint does not fit: offset %d stride %d vertical %v length %d", off, stride, vertical, len(pix)))
	}
}
