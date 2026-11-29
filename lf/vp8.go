package lf

import (
	"fmt"

	"github.com/go-videodsp/kernels/internal/bounds"
)

//go:generate go run ../internal/genvp8lf ..

// The VP8 loop filters of vp8/common/loopfilter_filters.c (libvpx v1.17.0): the
// three filters a decoder applies along an edge, each over a whole edge per
// call. pix[off] is q0 of the first line; p_i is the sample i+1 before it
// across the edge and q_i the sample i after it. A horizontal edge runs along
// a row (line k is column k, across the edge is the stride); a vertical edge
// runs along a column (line k is row k, across the edge is one sample).
//
//	normal inner edge (vp8_filter)         reads p3 .. q3, writes p1 .. q1
//	macroblock edge (vp8_mbfilter)         reads p3 .. q3, writes p2 .. q2
//	simple filter (vp8_simple_filter)      reads p1 .. q1, writes p0 and q0
//
// The luma entry points filter the sixteen lines of an edge, the UV ones the
// eight lines of U and the eight of V in one call (u and v are two planes: the
// footprints of the two must not overlap). Every function panics, before
// touching a plane, when a footprint does not fit its slice or when stride is
// smaller than the lines it filters at once (16 for luma and the simple
// filter, 8 for U and V), so that the lines of an edge cannot overlap.
//
// blimit, limit and thresh are the three thresholds of one filter level
// (mblim or blim, lim and hev_thr of libvpx's loop_filter_info; the simple
// filter uses blimit only): blimit bounds |p0 - q0| * 2 + |p1 - q1| / 2, limit
// the differences between neighbouring samples, thresh the high-edge-variance
// test. The kernels need AVX2; a blimit of 255 (libvpx never uses more than
// 193) takes the portable reference.

// VP8LoopFilterH is the normal filter on a horizontal inner edge of luma: the
// sixteen columns starting at pix[off].
func VP8LoopFilterH(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(pix), off, stride, false, 4, 3, 16)
	vp8Edge(pix, off, stride, false, vp8Inner, vp8Thr{blimit, limit, thresh})
}

// VP8LoopFilterV is the normal filter on a vertical inner edge of luma: the
// sixteen rows starting at pix[off].
func VP8LoopFilterV(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(pix), off, stride, true, 4, 3, 16)
	vp8Edge(pix, off, stride, true, vp8Inner, vp8Thr{blimit, limit, thresh})
}

// VP8MBLoopFilterH is the macroblock-edge filter on a horizontal edge of luma.
func VP8MBLoopFilterH(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(pix), off, stride, false, 4, 3, 16)
	vp8Edge(pix, off, stride, false, vp8MB, vp8Thr{blimit, limit, thresh})
}

// VP8MBLoopFilterV is the macroblock-edge filter on a vertical edge of luma.
func VP8MBLoopFilterV(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(pix), off, stride, true, 4, 3, 16)
	vp8Edge(pix, off, stride, true, vp8MB, vp8Thr{blimit, limit, thresh})
}

// VP8SimpleFilterH is vp8_loop_filter_simple_horizontal_edge: the simple
// filter on the sixteen columns starting at pix[off].
func VP8SimpleFilterH(pix []byte, off, stride int, blimit uint8) {
	vp8Check(len(pix), off, stride, false, 2, 1, 16)
	vp8Edge(pix, off, stride, false, vp8Simple, vp8Thr{blimit: blimit})
}

// VP8SimpleFilterV is vp8_loop_filter_simple_vertical_edge: the simple filter
// on the sixteen rows starting at pix[off].
func VP8SimpleFilterV(pix []byte, off, stride int, blimit uint8) {
	vp8Check(len(pix), off, stride, true, 2, 1, 16)
	vp8Edge(pix, off, stride, true, vp8Simple, vp8Thr{blimit: blimit})
}

// VP8LoopFilterUVH is the normal filter on a horizontal inner edge of chroma:
// the eight columns starting at u[uoff] and the eight starting at v[voff].
func VP8LoopFilterUVH(u, v []byte, uoff, voff, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(u), uoff, stride, false, 4, 3, 8)
	vp8Check(len(v), voff, stride, false, 4, 3, 8)
	vp8EdgeUV(u, v, uoff, voff, stride, false, vp8Inner, vp8Thr{blimit, limit, thresh})
}

// VP8LoopFilterUVV is the normal filter on a vertical inner edge of chroma:
// the eight rows starting at u[uoff] and the eight starting at v[voff].
func VP8LoopFilterUVV(u, v []byte, uoff, voff, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(u), uoff, stride, true, 4, 3, 8)
	vp8Check(len(v), voff, stride, true, 4, 3, 8)
	vp8EdgeUV(u, v, uoff, voff, stride, true, vp8Inner, vp8Thr{blimit, limit, thresh})
}

// VP8MBLoopFilterUVH is the macroblock-edge filter on a horizontal edge of
// chroma.
func VP8MBLoopFilterUVH(u, v []byte, uoff, voff, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(u), uoff, stride, false, 4, 3, 8)
	vp8Check(len(v), voff, stride, false, 4, 3, 8)
	vp8EdgeUV(u, v, uoff, voff, stride, false, vp8MB, vp8Thr{blimit, limit, thresh})
}

// VP8MBLoopFilterUVV is the macroblock-edge filter on a vertical edge of
// chroma.
func VP8MBLoopFilterUVV(u, v []byte, uoff, voff, stride int, blimit, limit, thresh uint8) {
	vp8Check(len(u), uoff, stride, true, 4, 3, 8)
	vp8Check(len(v), voff, stride, true, 4, 3, 8)
	vp8EdgeUV(u, v, uoff, voff, stride, true, vp8MB, vp8Thr{blimit, limit, thresh})
}

// vp8Check is the bounds proof (internal/bounds.Window: no product can wrap on
// any target) for lines lines of an edge: before and after are the samples
// read across the edge, width the lines filtered at once.
func vp8Check(n, off, stride int, vertical bool, before, after, width int) {
	if stride < width {
		panic(fmt.Sprintf("lf: stride %d is smaller than the %d lines of an edge", stride, width))
	}
	var ok bool
	if vertical {
		_, _, ok = bounds.Window(n, off, stride, 0, width-1, before, after)
	} else {
		_, _, ok = bounds.Window(n, off, stride, before, after, 0, width-1)
	}
	if !ok {
		panic(fmt.Sprintf("lf: VP8 edge footprint does not fit: offset %d stride %d vertical %v length %d", off, stride, vertical, n))
	}
}
