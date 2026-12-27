package lf

import (
	"fmt"
	"unsafe"

	"github.com/go-videodsp/kernels/internal/bounds"
)

// VP8Edges is the set of edges of one VP8 macroblock the normal loop filter
// runs on, for VP8FilterRow.
type VP8Edges uint8

const (
	// VP8Left is the edge shared with the macroblock to the left, filtered with
	// the macroblock-edge filter: luma column 0, chroma column 0.
	VP8Left VP8Edges = 1 << iota
	// VP8Top is the edge shared with the macroblock above, filtered with the
	// macroblock-edge filter: luma row 0, chroma row 0.
	VP8Top
	// VP8Inner is the inner edges of both directions, filtered with the normal
	// inner filter: luma 4, 8 and 12, chroma 4.
	VP8Inner
)

const vp8AllEdges = VP8Left | VP8Top | VP8Inner

// VP8MBFilter is the normal loop filter of one macroblock: the edges to filter
// and the thresholds of its filter level (libvpx's loop_filter_info: mblim,
// blim, lim and hev_thr). MBLimit applies to VP8Left and VP8Top, BLimit to
// VP8Inner. Edges 0 leaves the macroblock alone (a filter level of 0).
type VP8MBFilter struct {
	MBLimit, BLimit, Limit, Thresh uint8
	Edges                          VP8Edges
}

// VP8FilterRow applies the normal loop filter to a row of macroblocks, 4:2:0,
// as vp8_loop_filter_row_normal of libvpx does: macroblock by macroblock from
// left to right and, in each, the left edge, the inner vertical edges, the top
// edge and the inner horizontal edges, on luma, U and V. mbs[i] is the
// macroblock whose first samples are y[yOff+16*i], u[uOff+8*i] and
// v[vOff+8*i]. The result is that of the per-edge calls (VP8MBLoopFilterV,
// VP8LoopFilterV, VP8MBLoopFilterUVV and so on) in that order, with the bounds
// proved once per plane for the row instead of once per edge.
//
// The proof is a region proof, at least as strong as the per-edge proofs it
// replaces: the luma window is the 16 rows of the len(mbs) macroblocks, plus 4
// rows above when any of them has VP8Top and 4 columns to the left when the
// first has VP8Left; the chroma windows are the 8 rows likewise. A window that
// does not fit its slice is refused even where the edges' own footprints would
// fit. VP8FilterRow panics, before touching a plane, when a window does not
// fit, when yStride < 16*len(mbs) or uvStride < 8*len(mbs) (the macroblocks
// would overlap), when the address ranges of the U and V windows, first sample
// to last, cross, or when Edges has an unknown bit. The ranges are what is
// compared, not the samples: U and V interleaved row by row in one buffer are
// refused although they share no sample. A Y window that overlaps U or V is not
// detected; every access still stays inside the windows, but the samples are
// unspecified. VP8FilterRow returns without looking at the planes when no
// macroblock has an edge to filter.
func VP8FilterRow(y, u, v []byte, yOff, uOff, vOff, yStride, uvStride int, mbs []VP8MBFilter) {
	var union VP8Edges
	for i := range mbs {
		union |= mbs[i].Edges
	}
	if union == 0 {
		return
	}
	if union&^vp8AllEdges != 0 {
		panic(fmt.Sprintf("lf: unknown VP8 edges %#x", uint8(union)))
	}
	// Divided, not multiplied: 16*len(mbs) could wrap on a 32-bit target.
	if len(mbs) > yStride/16 || len(mbs) > uvStride/8 {
		panic(fmt.Sprintf("lf: strides %d and %d are too small for %d macroblocks", yStride, uvStride, len(mbs)))
	}
	above, left := 0, 0
	if union&VP8Top != 0 {
		above = 4
	}
	if mbs[0].Edges&VP8Left != 0 {
		left = 4
	}
	_, _, yOK := bounds.Window(len(y), yOff, yStride, above, 15, left, 16*len(mbs)-1)
	u0, u1, uOK := bounds.Window(len(u), uOff, uvStride, above, 7, left, 8*len(mbs)-1)
	v0, v1, vOK := bounds.Window(len(v), vOff, uvStride, above, 7, left, 8*len(mbs)-1)
	if !yOK || !uOK || !vOK {
		panic(fmt.Sprintf("lf: VP8 row of %d macroblocks does not fit: offsets %d %d %d strides %d %d lengths %d %d %d",
			len(mbs), yOff, uOff, vOff, yStride, uvStride, len(y), len(u), len(v)))
	}
	pu := uintptr(unsafe.Pointer(unsafe.SliceData(u)))
	pv := uintptr(unsafe.Pointer(unsafe.SliceData(v)))
	if pu+uintptr(u0) <= pv+uintptr(v1) && pv+uintptr(v0) <= pu+uintptr(u1) {
		panic(fmt.Sprintf("lf: the address ranges of the U and V windows cross (offsets %d and %d, stride %d)", uOff, vOff, uvStride))
	}
	vp8Row(y, u, v, yOff, uOff, vOff, yStride, uvStride, mbs)
}

// vp8RefMB is one macroblock of VP8FilterRow on the scalar reference.
func vp8RefMB(y, u, v []byte, yo, uo, vo, ys, cs int, m *VP8MBFilter) {
	mb := vp8Thr{m.MBLimit, m.Limit, m.Thresh}
	in := vp8Thr{m.BLimit, m.Limit, m.Thresh}
	for _, vertical := range []bool{true, false} {
		outer, yStep, cStep := VP8Top, ys, cs
		if vertical {
			outer, yStep, cStep = VP8Left, 1, 1
		}
		if m.Edges&outer != 0 {
			vp8RefEdge(y, yo, ys, vertical, vp8MB, 16, mb)
			vp8RefEdge(u, uo, cs, vertical, vp8MB, 8, mb)
			vp8RefEdge(v, vo, cs, vertical, vp8MB, 8, mb)
		}
		if m.Edges&VP8Inner != 0 {
			for k := 4; k < 16; k += 4 {
				vp8RefEdge(y, yo+k*yStep, ys, vertical, vp8Inner, 16, in)
			}
			vp8RefEdge(u, uo+4*cStep, cs, vertical, vp8Inner, 8, in)
			vp8RefEdge(v, vo+4*cStep, cs, vertical, vp8Inner, 8, in)
		}
	}
}
