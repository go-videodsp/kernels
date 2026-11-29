package lf

// The scalar reference of the VP8 loop filters: a line-by-line port of
// vp8/common/loopfilter_filters.c of libvpx v1.17.0 (vp8_filter_mask,
// vp8_hevmask, vp8_filter, vp8_mbfilter, vp8_simple_filter_mask,
// vp8_simple_filter and the edge loops). It is the equality oracle of the
// assembly kernels, not a fast path: lines are independent of one another, so
// one line is filtered at a time, with the arithmetic of the C code (signed
// char saturation, int promotion).

// vp8Kind is the filter applied along an edge.
type vp8Kind int

const (
	vp8Inner  vp8Kind = iota // vp8_filter: the inner edges of a macroblock
	vp8MB                    // vp8_mbfilter: the macroblock edges
	vp8Simple                // vp8_simple_filter: the simple filter type
)

type vp8Thr struct{ blimit, limit, thresh uint8 }

func vp8Abs(a, b uint8) int {
	d := int(a) - int(b)
	return max(d, -d)
}

func vp8Clamp(t int) int8 {
	return int8(min(127, max(-128, t)))
}

// vp8FilterMask is vp8_filter_mask: -1 when the edge is filtered at all.
func vp8FilterMask(limit, blimit, p3, p2, p1, p0, q0, q1, q2, q3 uint8) int8 {
	l := int(limit)
	if vp8Abs(p3, p2) > l || vp8Abs(p2, p1) > l || vp8Abs(p1, p0) > l ||
		vp8Abs(q1, q0) > l || vp8Abs(q2, q1) > l || vp8Abs(q3, q2) > l ||
		vp8Abs(p0, q0)*2+vp8Abs(p1, q1)/2 > int(blimit) {
		return 0
	}
	return -1
}

// vp8HevMask is vp8_hevmask: -1 on high edge variance.
func vp8HevMask(thresh, p1, p0, q0, q1 uint8) int8 {
	if vp8Abs(p1, p0) > int(thresh) || vp8Abs(q1, q0) > int(thresh) {
		return -1
	}
	return 0
}

// vp8SimpleMask is vp8_simple_filter_mask.
func vp8SimpleMask(blimit, p1, p0, q0, q1 uint8) int8 {
	if vp8Abs(p0, q0)*2+vp8Abs(p1, q1)/2 <= int(blimit) {
		return -1
	}
	return 0
}

// vp8Filter is vp8_filter.
func vp8Filter(mask, hev int8, op1, op0, oq0, oq1 *uint8) {
	ps1, ps0 := int8(*op1^0x80), int8(*op0^0x80)
	qs0, qs1 := int8(*oq0^0x80), int8(*oq1^0x80)

	filter := vp8Clamp(int(ps1) - int(qs1))
	filter &= hev
	filter = vp8Clamp(int(filter) + 3*(int(qs0)-int(ps0)))
	filter &= mask

	filter1 := vp8Clamp(int(filter)+4) >> 3
	filter2 := vp8Clamp(int(filter)+3) >> 3
	*oq0 = uint8(vp8Clamp(int(qs0)-int(filter1))) ^ 0x80
	*op0 = uint8(vp8Clamp(int(ps0)+int(filter2))) ^ 0x80

	filter = filter1
	filter++
	filter >>= 1
	filter &^= hev
	*oq1 = uint8(vp8Clamp(int(qs1)-int(filter))) ^ 0x80
	*op1 = uint8(vp8Clamp(int(ps1)+int(filter))) ^ 0x80
}

// vp8MBFilter is vp8_mbfilter.
func vp8MBFilter(mask, hev int8, op2, op1, op0, oq0, oq1, oq2 *uint8) {
	ps2, ps1, ps0 := int8(*op2^0x80), int8(*op1^0x80), int8(*op0^0x80)
	qs0, qs1, qs2 := int8(*oq0^0x80), int8(*oq1^0x80), int8(*oq2^0x80)

	filter := vp8Clamp(int(ps1) - int(qs1))
	filter = vp8Clamp(int(filter) + 3*(int(qs0)-int(ps0)))
	filter &= mask

	filter2 := filter & hev
	filter1 := vp8Clamp(int(filter2)+4) >> 3
	filter2 = vp8Clamp(int(filter2)+3) >> 3
	qs0 = vp8Clamp(int(qs0) - int(filter1))
	ps0 = vp8Clamp(int(ps0) + int(filter2))

	filter &^= hev
	s := int(filter)

	u := vp8Clamp((63 + s*27) >> 7)
	*oq0 = uint8(vp8Clamp(int(qs0)-int(u))) ^ 0x80
	*op0 = uint8(vp8Clamp(int(ps0)+int(u))) ^ 0x80

	u = vp8Clamp((63 + s*18) >> 7)
	*oq1 = uint8(vp8Clamp(int(qs1)-int(u))) ^ 0x80
	*op1 = uint8(vp8Clamp(int(ps1)+int(u))) ^ 0x80

	u = vp8Clamp((63 + s*9) >> 7)
	*oq2 = uint8(vp8Clamp(int(qs2)-int(u))) ^ 0x80
	*op2 = uint8(vp8Clamp(int(ps2)+int(u))) ^ 0x80
}

// vp8SimpleFilter is vp8_simple_filter.
func vp8SimpleFilter(mask int8, op1, op0, oq0, oq1 *uint8) {
	p1, p0 := int8(*op1^0x80), int8(*op0^0x80)
	q0, q1 := int8(*oq0^0x80), int8(*oq1^0x80)

	filter := vp8Clamp(int(p1) - int(q1))
	filter = vp8Clamp(int(filter) + 3*(int(q0)-int(p0)))
	filter &= mask

	filter1 := vp8Clamp(int(filter)+4) >> 3
	*oq0 = uint8(vp8Clamp(int(q0)-int(filter1))) ^ 0x80
	filter2 := vp8Clamp(int(filter)+3) >> 3
	*op0 = uint8(vp8Clamp(int(p0)+int(filter2))) ^ 0x80
}

// vp8RefLine filters the line whose q0 is pix[s]; st is the distance between
// the samples across the edge (stride for a horizontal edge, 1 for a vertical
// one).
func vp8RefLine(pix []byte, s, st int, kind vp8Kind, t vp8Thr) {
	if kind == vp8Simple {
		mask := vp8SimpleMask(t.blimit, pix[s-2*st], pix[s-st], pix[s], pix[s+st])
		vp8SimpleFilter(mask, &pix[s-2*st], &pix[s-st], &pix[s], &pix[s+st])
		return
	}
	mask := vp8FilterMask(t.limit, t.blimit, pix[s-4*st], pix[s-3*st], pix[s-2*st], pix[s-st],
		pix[s], pix[s+st], pix[s+2*st], pix[s+3*st])
	hev := vp8HevMask(t.thresh, pix[s-2*st], pix[s-st], pix[s], pix[s+st])
	if kind == vp8Inner {
		vp8Filter(mask, hev, &pix[s-2*st], &pix[s-st], &pix[s], &pix[s+st])
		return
	}
	vp8MBFilter(mask, hev, &pix[s-3*st], &pix[s-2*st], &pix[s-st], &pix[s], &pix[s+st], &pix[s+2*st])
}

// vp8RefEdge filters n lines of an edge: pix[off] is q0 of the first line; a
// horizontal edge has its lines along a row (line k is column k), a vertical
// one along a column (line k is row k).
func vp8RefEdge(pix []byte, off, stride int, vertical bool, kind vp8Kind, n int, t vp8Thr) {
	st, ls := stride, 1
	if vertical {
		st, ls = 1, stride
	}
	for k := 0; k < n; k++ {
		vp8RefLine(pix, off+k*ls, st, kind, t)
	}
}
