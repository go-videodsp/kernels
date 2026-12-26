package lf

import "math/bits"

// The row entries: the loop of libvpx's filter_selectively_vert_row2 and
// filter_selectively_horiz (vp9/common/vp9_loopfilter.c, v1.17.0) in one
// call, so that a decoder pays one bounds proof and one call for a whole
// row (pair) of 8x8 blocks instead of a wrapper stack per edge. The edges are
// filtered in exactly the order and with exactly the arguments of the C loops,
// so the result is the sequence of the per-edge entry points (the tests assert
// it).
//
// Both return false, touching nothing, when they cannot do the whole row: no
// accelerated kernel on this target (the scalar reference is slower than the
// caller's own path), or the footprint of the whole row, proved once, does not
// fit in pix, or lfl is too short. The caller then runs its per-edge loop,
// which reports a refusal the way it always did. They never panic for
// geometry; an lfl value above 63 indexes thr and panics, as in the caller's
// loop.

// vp9RowsOff is a test seam: set, the row entries behave as on a host with no
// accelerated kernel.
var vp9RowsOff bool

// vp9RowsForce is a test seam: set, the row entries run on a target with no
// accelerated kernel too, through the scalar reference, so the loops are
// exercised (and covered) on every platform.
var vp9RowsForce bool

func vp9RowsOK() bool { return (vp9Accel() || vp9RowsForce) && !vp9RowsOff }

// VP9Thr is one filter level of libvpx's loop_filter_info_n: mblim (the
// blimit of the block edges, blim of the inner ones is the same value here),
// lim and hev_thr. The amd64 kernels read the three bytes in this order through
// a pointer (TestVP9ThrLayout).
type VP9Thr struct{ Mblim, Lim, HevThr uint8 }

func (t *VP9Thr) v() vp9Thr { return vp9Thr{t.Mblim, t.Lim, t.HevThr} }

// vp9RowBefore is the number of samples a row of edges reads before its first
// edge: 8 for filter 16, 4 for filters 4 and 8; the inner 4-edges sit 4 after
// the origin and read from it.
func vp9RowBefore(m16, m84 uint32) int {
	switch {
	case m16 != 0:
		return 8
	case m84 != 0:
		return 4
	}
	return 0
}

// VP9LpfVertRow2 is filter_selectively_vert_row2: the vertical edges of two
// rows of 8x8 blocks (sixteen pixel rows, the second at pix[off+8*stride]) in
// one pass over the block columns. The mask bits are libvpx's: bit c of a mask
// is column c of the first row of blocks, bit c+8 (c+4 when narrow, the
// subsampled planes) the second one. thr is the level table and lfl the level
// index of each block, the second row 8 (4 when narrow) entries on.
func VP9LpfVertRow2(pix []byte, off, stride int, mask16, mask8, mask4, mask4Int uint32, narrow bool, thr *[64]VP9Thr, lfl []uint8) bool {
	if !vp9RowsOK() {
		return false
	}
	cutoff, fwd := uint32(0xffff), 8
	if narrow {
		cutoff, fwd = 0xff, 4
	}
	low := uint32(1)<<uint(fwd) - 1
	all := (mask16 | mask8 | mask4 | mask4Int) & cutoff
	cols := bits.Len32((all | all>>uint(fwd)) & low)
	if cols == 0 {
		return true
	}
	last := 7
	if all>>uint(fwd)&low != 0 {
		last = 15
	}
	m16 := mask16 & cutoff
	after := 3
	if (m16 | mask4Int&cutoff) != 0 { // the inner 4-edge at +4 reads up to +7
		after = 7
	}
	before := vp9RowBefore(m16, (mask8|mask4)&cutoff)
	n := len(pix)
	if int64(n) > 1<<58 || stride < 16 || stride > n || off < 0 || off >= n || len(lfl) < cols+fwd {
		return false
	}
	o, s, nn := int64(off), int64(stride), int64(n)
	if o < int64(before) || o+int64(after)+8*int64(cols-1)+int64(last)*s >= nn {
		return false
	}

	masks := vp9PackMasks(m16, mask8&cutoff, mask4&cutoff, mask4Int&cutoff)
	if narrow { // the second row of blocks sits at bit 8 for the walk
		masks = masks&0x000f000f000f000f | masks&0x00f000f000f000f0<<4
	}
	if col := vp9RowV(pix, off, stride, masks, cols, fwd, thr, lfl); col < cols {
		c := uint(col)
		vp9VertRow2(pix, off+8*col, stride, mask16>>c, mask8>>c, mask4>>c, mask4Int>>c, all>>c, cols-col, fwd, thr, lfl[col:])
	}
	return true
}

// vp9PackMasks puts four sixteen-bit masks in one word, m16 lowest.
func vp9PackMasks(m16, m8, m4, m4Int uint32) uint64 {
	return uint64(m16) | uint64(m8)<<16 | uint64(m4)<<32 | uint64(m4Int)<<48
}

// vp9VertRow2 is the loop of VP9LpfVertRow2 over cols block columns, for the
// targets without a walk in assembly and for the columns that walk hands back:
// a level outside the table, which panics here, and a blimit of 255, which the
// reference filters.
func vp9VertRow2(pix []byte, ss0, stride int, mask16, mask8, mask4, mask4Int, mask uint32, cols, fwd int, thr *[64]VP9Thr, lfl []uint8) {
	dualOne := uint32(1 | 1<<uint(fwd))
	for ; cols > 0; cols-- {
		if mask&dualOne != 0 {
			l0 := &thr[lfl[0]]
			l1 := &thr[lfl[fwd]]
			ss1 := ss0 + 8*stride

			if mask16&dualOne != 0 {
				if mask16&dualOne == dualOne {
					vp9Edge(pix, ss0, stride, true, vp9L16, l0, l0)
				} else if mask16&1 != 0 {
					vp9Edge8(pix, ss0, stride, true, vp9L16, l0)
				} else {
					vp9Edge8(pix, ss1, stride, true, vp9L16, l1)
				}
			}
			if mask8&dualOne != 0 {
				if mask8&dualOne == dualOne {
					vp9Edge(pix, ss0, stride, true, vp9L8, l0, l1)
				} else if mask8&1 != 0 {
					vp9Edge8(pix, ss0, stride, true, vp9L8, l0)
				} else {
					vp9Edge8(pix, ss1, stride, true, vp9L8, l1)
				}
			}
			if mask4&dualOne != 0 {
				if mask4&dualOne == dualOne {
					vp9Edge(pix, ss0, stride, true, vp9L4, l0, l1)
				} else if mask4&1 != 0 {
					vp9Edge8(pix, ss0, stride, true, vp9L4, l0)
				} else {
					vp9Edge8(pix, ss1, stride, true, vp9L4, l1)
				}
			}
			if mask4Int&dualOne != 0 {
				if mask4Int&dualOne == dualOne {
					vp9Edge(pix, ss0+4, stride, true, vp9L4, l0, l1)
				} else if mask4Int&1 != 0 {
					vp9Edge8(pix, ss0+4, stride, true, vp9L4, l0)
				} else {
					vp9Edge8(pix, ss1+4, stride, true, vp9L4, l1)
				}
			}
		}
		ss0 += 8
		lfl = lfl[1:]
		mask >>= 1
		mask16 >>= 1
		mask8 >>= 1
		mask4 >>= 1
		mask4Int >>= 1
	}
}

// VP9LpfHorizRow is filter_selectively_horiz: the horizontal edges of one row
// of 8x8 blocks, adjacent blocks of the same filter being filtered as one
// sixteen-column edge. Bit c of a mask is block column c; thr and lfl are as
// in VP9LpfVertRow2.
func VP9LpfHorizRow(pix []byte, off, stride int, mask16, mask8, mask4, mask4Int uint32, thr *[64]VP9Thr, lfl []uint8) bool {
	if !vp9RowsOK() {
		return false
	}
	all := mask16 | mask8 | mask4 | mask4Int
	cols := bits.Len32(all) // at most 32: the masks are 32 bits wide
	if cols == 0 {
		return true
	}
	after := 3
	if mask16|mask4Int != 0 {
		after = 7
	}
	before := vp9RowBefore(mask16, mask8|mask4)
	n := len(pix)
	if int64(n) > 1<<58 || stride < 16 || stride > n || off < 0 || off >= n || len(lfl) < cols {
		return false
	}
	o, s, nn := int64(off), int64(stride), int64(n)
	if o < int64(before)*s || o+int64(after)*s+8*int64(cols)-1 >= nn {
		return false
	}

	col := 0
	if cols <= 15 { // the packed masks of the walk: a pair reads bit col+1
		col = vp9RowH(pix, off, stride, vp9PackMasks(mask16, mask8, mask4, mask4Int), cols, thr, lfl)
	}
	if col < cols {
		c := uint(col)
		vp9HorizRow(pix, off+8*col, stride, mask16>>c, mask8>>c, mask4>>c, mask4Int>>c, thr, lfl[col:])
	}
	return true
}

// vp9HorizRow is the loop of VP9LpfHorizRow, with the role vp9VertRow2 has for
// the vertical edges.
func vp9HorizRow(pix []byte, off, stride int, mask16, mask8, mask4, mask4Int uint32, thr *[64]VP9Thr, lfl []uint8) {
	for mask := mask16 | mask8 | mask4 | mask4Int; mask != 0; {
		count := 1
		if mask&1 != 0 {
			level := &thr[lfl[0]]
			switch {
			case mask16&1 != 0:
				if mask16&3 == 3 {
					vp9Edge(pix, off, stride, false, vp9L16, level, level)
					count = 2
				} else {
					vp9Edge8(pix, off, stride, false, vp9L16, level)
				}
			case mask8&1 != 0:
				if mask8&3 == 3 {
					next := &thr[lfl[1]]
					vp9Edge(pix, off, stride, false, vp9L8, level, next)
					if mask4Int&3 == 3 {
						vp9Edge(pix, off+4*stride, stride, false, vp9L4, level, next)
					} else if mask4Int&1 != 0 {
						vp9Edge8(pix, off+4*stride, stride, false, vp9L4, level)
					} else if mask4Int&2 != 0 {
						vp9Edge8(pix, off+8+4*stride, stride, false, vp9L4, next)
					}
					count = 2
				} else {
					vp9Edge8(pix, off, stride, false, vp9L8, level)
					if mask4Int&1 != 0 {
						vp9Edge8(pix, off+4*stride, stride, false, vp9L4, level)
					}
				}
			case mask4&1 != 0:
				if mask4&3 == 3 {
					next := &thr[lfl[1]]
					vp9Edge(pix, off, stride, false, vp9L4, level, next)
					if mask4Int&3 == 3 {
						vp9Edge(pix, off+4*stride, stride, false, vp9L4, level, next)
					} else if mask4Int&1 != 0 {
						vp9Edge8(pix, off+4*stride, stride, false, vp9L4, level)
					} else if mask4Int&2 != 0 {
						vp9Edge8(pix, off+8+4*stride, stride, false, vp9L4, next)
					}
					count = 2
				} else {
					vp9Edge8(pix, off, stride, false, vp9L4, level)
					if mask4Int&1 != 0 {
						vp9Edge8(pix, off+4*stride, stride, false, vp9L4, level)
					}
				}
			default:
				vp9Edge8(pix, off+4*stride, stride, false, vp9L4, level)
			}
		}
		off += 8 * count
		lfl = lfl[count:]
		mask >>= uint(count)
		mask16 >>= uint(count)
		mask8 >>= uint(count)
		mask4 >>= uint(count)
		mask4Int >>= uint(count)
	}
}
