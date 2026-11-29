package lf

// The scalar reference of the VP9 loop filters: a line-by-line port of
// vpx_dsp/loopfilter.c of libvpx v1.17.0 (filter_mask, flat_mask4, flat_mask5,
// hev_mask, filter4, filter8, filter16 and the vpx_lpf_* entry points). It is
// the equality oracle of the assembly kernels, not a fast path: lines are
// independent of one another, so one line is filtered at a time, with the
// arithmetic of the C code (int8 saturation, int promotion).

// vp9Level is the widest filter an edge may use: 4 (filter4 only), 8 (filter8,
// the 7-tap filter on flat edges) or 16 (filter16, the 15-tap filter on very
// flat edges).
type vp9Level int

const (
	vp9L4  vp9Level = 4
	vp9L8  vp9Level = 8
	vp9L16 vp9Level = 16
)

func vp9Abs(a, b uint8) int {
	if a > b {
		return int(a) - int(b)
	}
	return int(b) - int(a)
}

func vp9Clamp(t int) int8 {
	if t < -128 {
		return -128
	}
	if t > 127 {
		return 127
	}
	return int8(t)
}

// vp9FilterMask is filter_mask: true when the edge is filtered at all.
func vp9FilterMask(limit, blimit, p3, p2, p1, p0, q0, q1, q2, q3 uint8) bool {
	l := int(limit)
	return !(vp9Abs(p3, p2) > l || vp9Abs(p2, p1) > l || vp9Abs(p1, p0) > l ||
		vp9Abs(q1, q0) > l || vp9Abs(q2, q1) > l || vp9Abs(q3, q2) > l ||
		vp9Abs(p0, q0)*2+vp9Abs(p1, q1)/2 > int(blimit))
}

// vp9Flat4 is flat_mask4 with threshold 1.
func vp9Flat4(p3, p2, p1, p0, q0, q1, q2, q3 uint8) bool {
	return !(vp9Abs(p1, p0) > 1 || vp9Abs(q1, q0) > 1 || vp9Abs(p2, p0) > 1 ||
		vp9Abs(q2, q0) > 1 || vp9Abs(p3, p0) > 1 || vp9Abs(q3, q0) > 1)
}

// vp9Flat5 is flat_mask5 with threshold 1.
func vp9Flat5(p4, p3, p2, p1, p0, q0, q1, q2, q3, q4 uint8) bool {
	return vp9Flat4(p3, p2, p1, p0, q0, q1, q2, q3) && !(vp9Abs(p4, p0) > 1 || vp9Abs(q4, q0) > 1)
}

// vp9Filter4 is filter4 on the four samples around the edge; mask is the
// filter_mask result (a false mask leaves the samples as they are, exactly as
// the C code's zero filter does).
func vp9Filter4(mask bool, thresh uint8, op1, op0, oq0, oq1 *uint8) {
	ps1, ps0 := int8(*op1^0x80), int8(*op0^0x80)
	qs0, qs1 := int8(*oq0^0x80), int8(*oq1^0x80)
	var hev int8
	if vp9Abs(*op1, *op0) > int(thresh) || vp9Abs(*oq1, *oq0) > int(thresh) {
		hev = -1
	}
	var m int8
	if mask {
		m = -1
	}
	filter := vp9Clamp(int(ps1)-int(qs1)) & hev
	filter = vp9Clamp(int(filter)+3*(int(qs0)-int(ps0))) & m
	filter1 := vp9Clamp(int(filter)+4) >> 3
	filter2 := vp9Clamp(int(filter)+3) >> 3
	*oq0 = uint8(vp9Clamp(int(qs0)-int(filter1))) ^ 0x80
	*op0 = uint8(vp9Clamp(int(ps0)+int(filter2))) ^ 0x80
	outer := ((filter1 + 1) >> 1) & ^hev
	*oq1 = uint8(vp9Clamp(int(qs1)-int(outer))) ^ 0x80
	*op1 = uint8(vp9Clamp(int(ps1)+int(outer))) ^ 0x80
}

// vp9RefLine filters the line whose q0 is pix[s]; st is the distance between
// the samples across the edge (stride for a horizontal edge, 1 for a vertical
// one).
func vp9RefLine(pix []byte, s, st int, level vp9Level, blimit, limit, thresh uint8) {
	p3, p2, p1, p0 := pix[s-4*st], pix[s-3*st], pix[s-2*st], pix[s-st]
	q0, q1, q2, q3 := pix[s], pix[s+st], pix[s+2*st], pix[s+3*st]
	mask := vp9FilterMask(limit, blimit, p3, p2, p1, p0, q0, q1, q2, q3)
	if level == vp9L4 {
		vp9Filter4(mask, thresh, &pix[s-2*st], &pix[s-st], &pix[s], &pix[s+st])
		return
	}
	flat := vp9Flat4(p3, p2, p1, p0, q0, q1, q2, q3)
	if level == vp9L16 {
		// flat_mask5(1, s[-8], s[-7], s[-6], s[-5], p0, q0, s[4..7]) of
		// mb_lpf_horizontal_edge_w.
		flat2 := vp9Flat5(pix[s-8*st], pix[s-7*st], pix[s-6*st], pix[s-5*st], p0, q0,
			pix[s+4*st], pix[s+5*st], pix[s+6*st], pix[s+7*st])
		if flat2 && flat && mask {
			p7, p6, p5, p4 := int(pix[s-8*st]), int(pix[s-7*st]), int(pix[s-6*st]), int(pix[s-5*st])
			ip3, ip2, ip1, ip0 := int(p3), int(p2), int(p1), int(p0)
			iq0, iq1, iq2, iq3 := int(q0), int(q1), int(q2), int(q3)
			q4, q5, q6, q7 := int(pix[s+4*st]), int(pix[s+5*st]), int(pix[s+6*st]), int(pix[s+7*st])
			pix[s-7*st] = uint8((p7*7 + p6*2 + p5 + p4 + ip3 + ip2 + ip1 + ip0 + iq0 + 8) >> 4)
			pix[s-6*st] = uint8((p7*6 + p6 + p5*2 + p4 + ip3 + ip2 + ip1 + ip0 + iq0 + iq1 + 8) >> 4)
			pix[s-5*st] = uint8((p7*5 + p6 + p5 + p4*2 + ip3 + ip2 + ip1 + ip0 + iq0 + iq1 + iq2 + 8) >> 4)
			pix[s-4*st] = uint8((p7*4 + p6 + p5 + p4 + ip3*2 + ip2 + ip1 + ip0 + iq0 + iq1 + iq2 + iq3 + 8) >> 4)
			pix[s-3*st] = uint8((p7*3 + p6 + p5 + p4 + ip3 + ip2*2 + ip1 + ip0 + iq0 + iq1 + iq2 + iq3 + q4 + 8) >> 4)
			pix[s-2*st] = uint8((p7*2 + p6 + p5 + p4 + ip3 + ip2 + ip1*2 + ip0 + iq0 + iq1 + iq2 + iq3 + q4 + q5 + 8) >> 4)
			pix[s-st] = uint8((p7 + p6 + p5 + p4 + ip3 + ip2 + ip1 + ip0*2 + iq0 + iq1 + iq2 + iq3 + q4 + q5 + q6 + 8) >> 4)
			pix[s] = uint8((p6 + p5 + p4 + ip3 + ip2 + ip1 + ip0 + iq0*2 + iq1 + iq2 + iq3 + q4 + q5 + q6 + q7 + 8) >> 4)
			pix[s+st] = uint8((p5 + p4 + ip3 + ip2 + ip1 + ip0 + iq0 + iq1*2 + iq2 + iq3 + q4 + q5 + q6 + q7*2 + 8) >> 4)
			pix[s+2*st] = uint8((p4 + ip3 + ip2 + ip1 + ip0 + iq0 + iq1 + iq2*2 + iq3 + q4 + q5 + q6 + q7*3 + 8) >> 4)
			pix[s+3*st] = uint8((ip3 + ip2 + ip1 + ip0 + iq0 + iq1 + iq2 + iq3*2 + q4 + q5 + q6 + q7*4 + 8) >> 4)
			pix[s+4*st] = uint8((ip2 + ip1 + ip0 + iq0 + iq1 + iq2 + iq3 + q4*2 + q5 + q6 + q7*5 + 8) >> 4)
			pix[s+5*st] = uint8((ip1 + ip0 + iq0 + iq1 + iq2 + iq3 + q4 + q5*2 + q6 + q7*6 + 8) >> 4)
			pix[s+6*st] = uint8((ip0 + iq0 + iq1 + iq2 + iq3 + q4 + q5 + q6*2 + q7*7 + 8) >> 4)
			return
		}
	}
	if flat && mask {
		ip3, ip2, ip1, ip0 := int(p3), int(p2), int(p1), int(p0)
		iq0, iq1, iq2, iq3 := int(q0), int(q1), int(q2), int(q3)
		pix[s-3*st] = uint8((ip3 + ip3 + ip3 + 2*ip2 + ip1 + ip0 + iq0 + 4) >> 3)
		pix[s-2*st] = uint8((ip3 + ip3 + ip2 + 2*ip1 + ip0 + iq0 + iq1 + 4) >> 3)
		pix[s-st] = uint8((ip3 + ip2 + ip1 + 2*ip0 + iq0 + iq1 + iq2 + 4) >> 3)
		pix[s] = uint8((ip2 + ip1 + ip0 + 2*iq0 + iq1 + iq2 + iq3 + 4) >> 3)
		pix[s+st] = uint8((ip1 + ip0 + iq0 + 2*iq1 + iq2 + iq3 + iq3 + 4) >> 3)
		pix[s+2*st] = uint8((ip0 + iq0 + iq1 + 2*iq2 + iq3 + iq3 + iq3 + 4) >> 3)
		return
	}
	vp9Filter4(mask, thresh, &pix[s-2*st], &pix[s-st], &pix[s], &pix[s+st])
}

// vp9RefEdge filters n lines of an edge: pix[off] is q0 of the first line;
// a horizontal edge has its lines along a row (line k is column k), a vertical
// one along a column (line k is row k). The two threshold sets apply to the
// first and second half of the lines (the _dual entry points of libvpx).
func vp9RefEdge(pix []byte, off, stride int, vertical bool, level vp9Level, n int, t0, t1 vp9Thr) {
	st, ls := stride, 1
	if vertical {
		st, ls = 1, stride
	}
	for k := 0; k < n; k++ {
		t := t0
		if k >= n/2 {
			t = t1
		}
		vp9RefLine(pix, off+k*ls, st, level, t.blimit, t.limit, t.thresh)
	}
}

type vp9Thr struct{ blimit, limit, thresh uint8 }
