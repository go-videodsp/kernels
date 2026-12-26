package lf

import "fmt"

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
	vp9Edge(pix, off, stride, false, vp9L4, &VP9Thr{blimit0, limit0, thresh0}, &VP9Thr{blimit1, limit1, thresh1})
}

// VP9LpfV4Dual is vpx_lpf_vertical_4_dual: filter4 on the sixteen rows
// starting at pix[off].
func VP9LpfV4Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, true, vp9L4)
	vp9Edge(pix, off, stride, true, vp9L4, &VP9Thr{blimit0, limit0, thresh0}, &VP9Thr{blimit1, limit1, thresh1})
}

// VP9LpfH8Dual is vpx_lpf_horizontal_8_dual: filter8 (the 7-tap filter on flat
// lines, filter4 elsewhere) on sixteen columns.
func VP9LpfH8Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, false, vp9L8)
	vp9Edge(pix, off, stride, false, vp9L8, &VP9Thr{blimit0, limit0, thresh0}, &VP9Thr{blimit1, limit1, thresh1})
}

// VP9LpfV8Dual is vpx_lpf_vertical_8_dual: filter8 on sixteen rows.
func VP9LpfV8Dual(pix []byte, off, stride int, blimit0, limit0, thresh0, blimit1, limit1, thresh1 uint8) {
	vp9Check(pix, off, stride, true, vp9L8)
	vp9Edge(pix, off, stride, true, vp9L8, &VP9Thr{blimit0, limit0, thresh0}, &VP9Thr{blimit1, limit1, thresh1})
}

// VP9LpfH16Dual is vpx_lpf_horizontal_16_dual: filter16 (the 15-tap filter on
// very flat lines, then filter8) on sixteen columns with one set of
// thresholds.
func VP9LpfH16Dual(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check(pix, off, stride, false, vp9L16)
	t := &VP9Thr{blimit, limit, thresh}
	vp9Edge(pix, off, stride, false, vp9L16, t, t)
}

// VP9LpfV16Dual is vpx_lpf_vertical_16_dual: filter16 on sixteen rows.
func VP9LpfV16Dual(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check(pix, off, stride, true, vp9L16)
	t := &VP9Thr{blimit, limit, thresh}
	vp9Edge(pix, off, stride, true, vp9L16, t, t)
}

// The single entries filter eight lines, the vpx_lpf_{horizontal,vertical}_{4,8,16}
// of libvpx: pix[off] is q0 of the first line, the footprint is eight lines of
// the same taps, and the same panics apply (stride < 16 included).

// VP9LpfH4 is vpx_lpf_horizontal_4: filter4 on the eight columns starting at pix[off].
func VP9LpfH4(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check8(pix, off, stride, false, vp9L4)
	vp9Edge8(pix, off, stride, false, vp9L4, &VP9Thr{blimit, limit, thresh})
}

// VP9LpfV4 is vpx_lpf_vertical_4: filter4 on the eight rows starting at pix[off].
func VP9LpfV4(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check8(pix, off, stride, true, vp9L4)
	vp9Edge8(pix, off, stride, true, vp9L4, &VP9Thr{blimit, limit, thresh})
}

// VP9LpfH8 is vpx_lpf_horizontal_8 on eight columns.
func VP9LpfH8(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check8(pix, off, stride, false, vp9L8)
	vp9Edge8(pix, off, stride, false, vp9L8, &VP9Thr{blimit, limit, thresh})
}

// VP9LpfV8 is vpx_lpf_vertical_8 on eight rows.
func VP9LpfV8(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check8(pix, off, stride, true, vp9L8)
	vp9Edge8(pix, off, stride, true, vp9L8, &VP9Thr{blimit, limit, thresh})
}

// VP9LpfH16 is vpx_lpf_horizontal_16 (the 8-column form) on eight columns.
func VP9LpfH16(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check8(pix, off, stride, false, vp9L16)
	vp9Edge8(pix, off, stride, false, vp9L16, &VP9Thr{blimit, limit, thresh})
}

// VP9LpfV16 is vpx_lpf_vertical_16 on eight rows.
func VP9LpfV16(pix []byte, off, stride int, blimit, limit, thresh uint8) {
	vp9Check8(pix, off, stride, true, vp9L16)
	vp9Edge8(pix, off, stride, true, vp9L16, &VP9Thr{blimit, limit, thresh})
}

// vp9Check is the bounds proof: no call to internal/bounds, the cold path is
// out of line.
func vp9Check(pix []byte, off, stride int, vertical bool, level vp9Level) {
	before, after := 4, 3
	if level == vp9L16 {
		before, after = 8, 7
	}
	if !vp9Fits(len(pix), off, stride, vertical, before, after) {
		vp9Refuse(len(pix), off, stride, vertical)
	}
}

// vp9Check8 is vp9Check for the eight-line entries.
func vp9Check8(pix []byte, off, stride int, vertical bool, level vp9Level) {
	before, after := 4, 3
	if level == vp9L16 {
		before, after = 8, 7
	}
	if !vp9Fits8(len(pix), off, stride, vertical, before, after) {
		vp9Refuse(len(pix), off, stride, vertical)
	}
}

// vp9Fits reports whether the footprint of an edge of sixteen lines (before and
// after samples around the edge) lies inside a slice of n bytes.
func vp9Fits(n, off, stride int, vertical bool, before, after int) bool {
	return vp9FitsLines(n, off, stride, vertical, before, after, 15)
}

// vp9Fits8 is vp9Fits for an edge of eight lines.
func vp9Fits8(n, off, stride int, vertical bool, before, after int) bool {
	return vp9FitsLines(n, off, stride, vertical, before, after, 7)
}

// vp9FitsLines reports whether the footprint of an edge of last+1 lines lies
// inside a slice of n bytes. It agrees with bounds.Window
// (TestVP9FitsAgreesWithWindow) and, like it, cannot wrap on any target: the
// stride is compared with n before any product is taken, and the products are
// taken in int64 (at most 15 * n); the proof holds for n < 2^59, since
// 16 * n < 2^63, and a slice cannot be longer (n above 2^58 is refused).
func vp9FitsLines(n, off, stride int, vertical bool, before, after, last int) bool {
	if int64(n) > 1<<58 {
		return false
	}
	if stride < 16 || stride > n || off < 0 || off >= n {
		return false
	}
	o, s, nn, l := int64(off), int64(stride), int64(n), int64(last)
	if vertical {
		return o >= int64(before) && o+int64(after)+l*s < nn
	}
	return o >= int64(before)*s && o+int64(after)*s+l < nn
}

// vp9Refuse panics with the reason an edge was refused. It is kept out of line
// so the check above stays inlinable.
//
//go:noinline
func vp9Refuse(n, off, stride int, vertical bool) {
	if stride < 16 {
		panic(fmt.Sprintf("lf: stride %d is smaller than the 16 lines of an edge", stride))
	}
	panic(fmt.Sprintf("lf: VP9 edge footprint does not fit: offset %d stride %d vertical %v length %d", off, stride, vertical, n))
}
