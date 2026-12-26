// Command genvp9lf writes the amd64 AVX2 assembly for the VP9 loop filters
// (package lf, lf/vp9_amd64.s) and the Go declarations that go with it.
//
// Run from the repository root: go run ./internal/genvp9lf
//
// The kernels are written from the scalar specification, vpx_dsp/loopfilter.c
// of libvpx v1.17.0 (filter_mask, flat_mask4, flat_mask5, hev_mask, filter4,
// filter8, filter16), not from any SIMD code. One call filters sixteen lines
// of an edge, one line per byte lane of an XMM register; the first eight lines
// and the last eight carry their own thresholds (the _dual entry points).
//
//   - Masks are computed in byte lanes: |a - b| is two unsigned saturating
//     subtractions or-ed together, "max <= limit" is a saturating subtraction
//     equal to zero, and |p0 - q0| * 2 + |p1 - q1| / 2 > blimit is a saturating
//     sum (exact for blimit < 255, which the Go wrapper guarantees) compared
//     the same way. When no line passes the mask the kernel returns.
//   - filter4 runs in signed byte lanes with saturating arithmetic, as the C
//     does with int8: the three saturating additions of qs0 - ps0 equal
//     clamp(filter + 3 * (qs0 - ps0)), and the shifts by 3 and 1 are the
//     logical word shift, a byte mask and a sign fix.
//   - filter8 and filter16 run in sixteen-bit lanes (sixteen lines per YMM)
//     from a zero-extended copy of the original rows kept on the stack: the
//     first output is the full sum, every following output adds and subtracts
//     the terms that differ from the previous one. Their results replace the
//     lines whose masks say so with VPBLENDVB; they only run when at least one
//     line needs them.
//
// A horizontal edge reads its rows with one load per row. A vertical edge is
// transposed first (sixteen rows of eight bytes become eight rows of sixteen
// lines in a stack scratch, twice for the sixteen-wide filter), the same code
// filters the scratch, and the rows are transposed back.
//
// The filters are assembly routines behind two kinds of entry: one kernel per
// edge, and the two row walks, which run the loops of libvpx's
// filter_selectively_vert_row2 and filter_selectively_horiz without returning
// to Go between edges.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

type gen struct {
	b        strings.Builder
	vertical bool
	level    int // 4, 8 or 16
	kmin     int // first row: -4 or -8
	wBase    int // offset of the zero-extended copy of the rows on the stack
	nlabel   int
	eight    bool // the single-edge kernels: eight lines, one per low byte lane
}

func (g *gen) f(format string, a ...any) { fmt.Fprintf(&g.b, "\t"+format+"\n", a...) }
func (g *gen) label(l string)            { fmt.Fprintf(&g.b, "%s:\n", l) }

// ld loads a row of the lines into X(reg): eight bytes (the upper lanes read
// zero) for the eight-line kernels, sixteen otherwise.
func (g *gen) ld(mem string, reg int) {
	if g.eight {
		g.f("VMOVQ %s, X%d", mem, reg)
		return
	}
	g.f("VMOVDQU %s, X%d", mem, reg)
}

// msk moves the byte-lane sign bits of X(src) to dst; the eight-line kernels
// keep the low eight, the upper lanes hold nothing.
func (g *gen) msk(src int, dst string) {
	g.f("VPMOVMSKB X%d, %s", src, dst)
	if g.eight {
		g.f("ANDL $255, %s", dst)
	}
}

// row is the memory operand of sample row k, p7 = -8 .. p0 = -1, q0 = 0 ..
// q7 = 7, of the sixteen (or eight) lines. A scratch row of a vertical kernel
// holds one qword per line in the eight-line kernels, an xmm in the others.
func (g *gen) row(k int) string {
	if g.eight && g.vertical {
		return fmt.Sprintf("%d(R14)", 8*(k-g.kmin))
	}
	if g.vertical {
		return fmt.Sprintf("%d(R14)", 16*(k-g.kmin))
	}
	idx := [8]string{"", "(DX*1)", "(DX*2)", "(R9*1)", "(DX*4)", "(R10*1)", "(R9*2)", "(R11*1)"}
	if k < 0 {
		return "(R8)" + idx[k+8]
	}
	return "(DI)" + idx[k]
}

// w is the zero-extended copy (sixteen words) of row k.
func (g *gen) w(k int) string { return fmt.Sprintf("%d(R14)", g.wBase+32*(k+8)) }

// absd writes |a - b| of byte lanes into X(dst), using X(tmp).
func (g *gen) absd(dst, a, b, tmp int) {
	g.f("VPSUBUSB X%d, X%d, X%d", b, a, tmp)
	g.f("VPSUBUSB X%d, X%d, X%d", a, b, dst)
	g.f("VPOR X%d, X%d, X%d", tmp, dst, dst)
}

// sra is the byte-lane arithmetic shift right by n (1 or 3) of X(x).
func (g *gen) sra(x, n int) {
	mask, sign := "lfb1f", "lfb10"
	if n == 1 {
		mask, sign = "lfb7f", "lfb40"
	}
	g.f("VPSRLW $%d, X%d, X%d", n, x, x)
	g.f("VPAND %s<>(SB), X%d, X%d", mask, x, x)
	g.f("VPXOR %s<>(SB), X%d, X%d", sign, x, x)
	g.f("VPSUBB %s<>(SB), X%d, X%d", sign, x, x)
}

// masks leaves the mask in X12, nohev in X11 and, for the levels 8 and 16,
// flat in X8; X0..X7 hold p3..q3 on exit. The thresholds are in X13 (blimit),
// X14 (limit) and X15 (thresh). It jumps to done when no line passes.
func (g *gen) masks() {
	for i := 0; i < 8; i++ {
		g.ld(g.row(i-4), i)
	}
	// X8 = max of the six neighbour differences; X11 = |p1-p0|, X12 = |q1-q0|.
	g.absd(8, 0, 1, 9)
	g.absd(9, 1, 2, 10)
	g.f("VPMAXUB X9, X8, X8")
	g.absd(11, 2, 3, 10)
	g.f("VPMAXUB X11, X8, X8")
	g.absd(12, 5, 4, 10)
	g.f("VPMAXUB X12, X8, X8")
	g.absd(9, 6, 5, 10)
	g.f("VPMAXUB X9, X8, X8")
	g.absd(9, 7, 6, 10)
	g.f("VPMAXUB X9, X8, X8")
	g.f("VPMAXUB X12, X11, X9") // max(|p1-p0|, |q1-q0|): hev and flat
	g.f("VPSUBUSB X14, X8, X8") // > limit
	g.absd(10, 3, 4, 11)
	g.f("VPADDUSB X10, X10, X10") // |p0-q0| * 2
	g.absd(12, 2, 5, 11)
	g.f("VPSRLW $1, X12, X12")
	g.f("VPAND lfb7f<>(SB), X12, X12") // |p1-q1| / 2
	g.f("VPADDUSB X12, X10, X10")
	g.f("VPSUBUSB X13, X10, X10") // > blimit
	g.f("VPOR X10, X8, X8")
	g.f("VPXOR X10, X10, X10")
	g.f("VPCMPEQB X10, X8, X12") // mask
	g.f("VPSUBUSB X15, X9, X11")
	g.f("VPCMPEQB X10, X11, X11") // nohev
	if g.level > 4 {
		for _, p := range [][2]int{{1, 3}, {6, 4}, {0, 3}, {7, 4}} {
			g.absd(8, p[0], p[1], 13)
			g.f("VPMAXUB X8, X9, X9")
		}
		g.f("VPSUBUSB lfb01<>(SB), X9, X8")
		g.f("VPCMPEQB X10, X8, X8") // flat
	}
	g.msk(12, "AX")
	g.f("TESTL AX, AX")
	g.f("JZ done")
}

// expand stores the zero-extended copy of rows from..to of the stack; the
// rows -4..3 come from X0..X7.
func (g *gen) expand(from, to int) {
	for k := from; k <= to; k++ {
		if k >= -4 && k <= 3 {
			g.f("VPMOVZXBW X%d, Y13", k+4)
		} else if g.eight {
			g.f("VPMOVZXBW %s, X13", g.row(k)) // eight bytes; the VEX form clears the upper half
		} else {
			g.f("VPMOVZXBW %s, Y13", g.row(k))
		}
		g.f("VMOVDQU Y13, %s", g.w(k))
	}
}

// filter4 turns X2..X5 (p1, p0, q0, q1) into the filter4 result; X11 is
// nohev and X12 the mask.
func (g *gen) filter4() {
	for i := 2; i <= 5; i++ {
		g.f("VPXOR lfb80<>(SB), X%d, X%d", i, i)
	}
	g.f("VPSUBSB X5, X2, X13")  // ps1 - qs1
	g.f("VPANDN X13, X11, X13") // & hev
	g.f("VPSUBSB X3, X4, X14")  // qs0 - ps0
	g.f("VPADDSB X14, X13, X13")
	g.f("VPADDSB X14, X13, X13")
	g.f("VPADDSB X14, X13, X13")
	g.f("VPAND X12, X13, X13") // filter
	g.f("VPADDSB lfb04<>(SB), X13, X14")
	g.sra(14, 3) // filter1
	g.f("VPADDSB lfb03<>(SB), X13, X13")
	g.sra(13, 3) // filter2
	g.f("VPSUBSB X14, X4, X4")
	g.f("VPADDSB X13, X3, X3")
	g.f("VPADDB lfb01<>(SB), X14, X14")
	g.sra(14, 1)
	g.f("VPAND X11, X14, X14") // & ~hev
	g.f("VPSUBSB X14, X5, X5")
	g.f("VPADDSB X14, X2, X2")
	for i := 2; i <= 5; i++ {
		g.f("VPXOR lfb80<>(SB), X%d, X%d", i, i)
	}
}

// coeffs is the weight of each row (-8..7) in the output at row k of the
// filter with radius r over the rows lo..hi (the end rows repeat).
func coeffs(k, r, lo, hi int) [16]int {
	var c [16]int
	for j := k - r; j <= k+r; j++ {
		jj := j
		if jj < lo {
			jj = lo
		}
		if jj > hi {
			jj = hi
		}
		c[jj+8]++
	}
	c[k+8]++
	return c
}

// taps emits the outputs k = from..to of the moving-average filter of radius
// r over the rows lo..hi, in pairs: each pair is packed and blended over cur
// with the mask X(mask), and calls put to place it. The running sum is Y13,
// the two outputs Y14 and Y15.
func (g *gen) taps(from, to, r, lo, hi, shift, mask int, cur func(k int) (reg int, load bool), put func(k, reg int)) {
	var prev [16]int
	for k := from; k <= to; k++ {
		c := coeffs(k, r, lo, hi)
		if k == from {
			first := true
			for p := 0; p < 16; p++ {
				for n := 0; n < c[p]; n++ {
					if first {
						g.f("VMOVDQU %s, Y13", g.w(p-8))
						first = false
					} else {
						g.f("VPADDW %s, Y13, Y13", g.w(p-8))
					}
				}
			}
			g.f("VPADDW lfw%d<>(SB), Y13, Y13", 1<<(shift-1))
		} else {
			for p := 0; p < 16; p++ {
				d := c[p] - prev[p]
				for ; d > 0; d-- {
					g.f("VPADDW %s, Y13, Y13", g.w(p-8))
				}
				for ; d < 0; d++ {
					g.f("VPSUBW %s, Y13, Y13", g.w(p-8))
				}
			}
		}
		prev = c
		out := 14 + (k-from)%2
		g.f("VPSRLW $%d, Y13, Y%d", shift, out)
		if (k-from)%2 == 1 {
			g.f("VPACKUSWB Y15, Y14, Y14")
			g.f("VPERMQ $0xD8, Y14, Y14")
			for half := 0; half < 2; half++ {
				kk := k - 1 + half
				reg, load := cur(kk)
				if load {
					g.ld(g.row(kk), reg)
				}
				if half == 0 {
					g.f("VPBLENDVB X%d, X14, X%d, X%d", mask, reg, reg)
				} else {
					g.f("VEXTRACTI128 $1, Y14, X14")
					g.f("VPBLENDVB X%d, X14, X%d, X%d", mask, reg, reg)
				}
				put(kk, reg)
			}
		}
	}
}

func (g *gen) store(reg, k int) {
	if g.eight {
		g.f("VMOVQ X%d, %s", reg, g.row(k))
		return
	}
	g.f("VMOVDQU X%d, %s", reg, g.row(k))
}

// core is the filter proper: the rows are in the scratch or in memory.
func (g *gen) core() {
	g.masks()
	if g.level == 4 {
		g.filter4()
		for i := 2; i <= 5; i++ {
			g.store(i, i-4)
		}
		return
	}
	// m8 = flat & mask in X8.
	g.f("VPAND X12, X8, X8")
	g.msk(8, "CX")
	if g.level == 16 {
		g.f("XORL R12, R12")
		g.f("TESTL CX, CX")
		g.f("JZ noflat2")
		// flat2: |p4..p7 - p0| and |q4..q7 - q0| <= 1, on the m8 lines.
		g.f("VPXOR X9, X9, X9")
		for k := -8; k <= -5; k++ {
			g.ld(g.row(k), 13)
			g.absd(14, 13, 3, 15)
			g.f("VPMAXUB X14, X9, X9")
		}
		for k := 4; k <= 7; k++ {
			g.ld(g.row(k), 13)
			g.absd(14, 13, 4, 15)
			g.f("VPMAXUB X14, X9, X9")
		}
		g.f("VPSUBUSB lfb01<>(SB), X9, X9")
		g.f("VPXOR X10, X10, X10")
		g.f("VPCMPEQB X10, X9, X9")
		g.f("VPAND X8, X9, X9") // flat2 & flat & mask
		g.msk(9, "R12")
		g.label("noflat2")
	}
	g.f("TESTL CX, CX")
	g.f("JZ nowide")
	g.expand(-4, 3)
	if g.level == 16 {
		g.f("TESTL R12, R12")
		g.f("JZ noexp2")
		g.expand(-8, -5)
		g.expand(4, 7)
		g.label("noexp2")
	}
	g.label("nowide")
	g.filter4()
	// Rows p2 and q2 are the originals, p1..q1 the filter4 result.
	g.f("TESTL CX, CX")
	g.f("JZ store")
	g.taps(-3, 2, 3, -4, 3, 3, 8,
		func(k int) (int, bool) { return k + 4, false },
		func(k, reg int) {})
	if g.level == 16 {
		g.f("TESTL R12, R12")
		g.f("JZ store")
		g.taps(-7, 6, 7, -8, 7, 4, 9,
			func(k int) (int, bool) {
				if k >= -3 && k <= 2 {
					return k + 4, false
				}
				if k < 0 {
					return 10, true
				}
				return 0, true
			},
			func(k, reg int) {
				if k < -3 || k > 2 {
					g.store(reg, k)
				}
			})
	}
	g.label("store")
	for i := 1; i <= 6; i++ {
		g.store(i, i-4)
	}
}

func (g *gen) transposeIn(colStart, sc int) {
	sub := func(base string, k int) string {
		return [4]string{"(" + base + ")", "(" + base + ")(DX*1)", "(" + base + ")(DX*2)", "(" + base + ")(R13*1)"}[k]
	}
	g.f("LEAQ %d(DI), R8", colStart)
	g.f("LEAQ (R8)(DX*4), R9")
	g.f("LEAQ (R9)(DX*4), R10")
	g.f("LEAQ (R10)(DX*4), R11")
	for k := 0; k < 8; k++ {
		lo, hi := "R8", "R10"
		if k >= 4 {
			lo, hi = "R9", "R11"
		}
		g.f("VMOVQ %s, X%d", sub(lo, k%4), k)
		g.f("VPINSRQ $1, %s, X%d, X%d", sub(hi, k%4), k, k)
	}
	for i := 0; i < 4; i++ {
		a, b, lo := 2*i, 2*i+1, 8+i
		g.f("VPUNPCKLBW X%d, X%d, X%d", b, a, lo)
		g.f("VPUNPCKHBW X%d, X%d, X%d", b, a, a)
	}
	g.f("VPUNPCKLWD X9, X8, X1")
	g.f("VPUNPCKHWD X9, X8, X8")
	g.f("VPUNPCKLWD X11, X10, X3")
	g.f("VPUNPCKHWD X11, X10, X10")
	g.f("VPUNPCKLWD X2, X0, X5")
	g.f("VPUNPCKHWD X2, X0, X0")
	g.f("VPUNPCKLWD X6, X4, X7")
	g.f("VPUNPCKHWD X6, X4, X4")
	g.f("VPUNPCKLDQ X3, X1, X9")
	g.f("VPUNPCKHDQ X3, X1, X1")
	g.f("VPUNPCKLDQ X10, X8, X3")
	g.f("VPUNPCKHDQ X10, X8, X8")
	g.f("VPUNPCKLDQ X7, X5, X10")
	g.f("VPUNPCKHDQ X7, X5, X5")
	g.f("VPUNPCKLDQ X4, X0, X7")
	g.f("VPUNPCKHDQ X4, X0, X0")
	g.f("VPUNPCKLQDQ X10, X9, X11")
	g.f("VPUNPCKHQDQ X10, X9, X9")
	g.f("VPUNPCKLQDQ X5, X1, X10")
	g.f("VPUNPCKHQDQ X5, X1, X1")
	g.f("VPUNPCKLQDQ X7, X3, X5")
	g.f("VPUNPCKHQDQ X7, X3, X3")
	g.f("VPUNPCKLQDQ X0, X8, X7")
	g.f("VPUNPCKHQDQ X0, X8, X8")
	for i, r := range []int{11, 9, 10, 1, 5, 3, 7, 8} {
		g.f("VMOVDQU X%d, %d(R14)", r, sc+16*i)
	}
}

func (g *gen) transposeOut(colStart, sc int) {
	sub := func(base string, k int) string {
		return [4]string{"(" + base + ")", "(" + base + ")(DX*1)", "(" + base + ")(DX*2)", "(" + base + ")(R13*1)"}[k]
	}
	g.f("LEAQ %d(DI), R8", colStart)
	g.f("LEAQ (R8)(DX*4), R9")
	g.f("LEAQ (R9)(DX*4), R10")
	g.f("LEAQ (R10)(DX*4), R11")
	for i := 0; i < 8; i++ {
		g.f("VMOVDQU %d(R14), X%d", sc+16*i, i)
	}
	for i := 0; i < 4; i++ {
		a, b, lo := 2*i, 2*i+1, 8+i
		g.f("VPUNPCKLBW X%d, X%d, X%d", b, a, lo)
		g.f("VPUNPCKHBW X%d, X%d, X%d", b, a, a)
	}
	g.f("VPUNPCKLWD X9, X8, X1")
	g.f("VPUNPCKHWD X9, X8, X8")
	g.f("VPUNPCKLWD X11, X10, X3")
	g.f("VPUNPCKHWD X11, X10, X10")
	g.f("VPUNPCKLWD X2, X0, X5")
	g.f("VPUNPCKHWD X2, X0, X0")
	g.f("VPUNPCKLWD X6, X4, X7")
	g.f("VPUNPCKHWD X6, X4, X4")
	g.f("VPUNPCKLDQ X3, X1, X9")
	g.f("VPUNPCKHDQ X3, X1, X1")
	g.f("VPUNPCKLDQ X10, X8, X3")
	g.f("VPUNPCKHDQ X10, X8, X8")
	g.f("VPUNPCKLDQ X7, X5, X10")
	g.f("VPUNPCKHDQ X7, X5, X5")
	g.f("VPUNPCKLDQ X4, X0, X7")
	g.f("VPUNPCKHDQ X4, X0, X0")
	for i, r := range []int{9, 1, 3, 8, 10, 5, 7, 0} {
		base := [4]string{"R8", "R9", "R10", "R11"}[i/2]
		g.f("VMOVQ X%d, %s", r, sub(base, 2*(i%2)))
		g.f("VPEXTRQ $1, X%d, %s", r, sub(base, 2*(i%2)+1))
	}
}

// net8 transposes the 8x8 bytes held in the low qwords of X0..X7 (row i =
// X(i)): the result is X4..X7, the pair of columns (0,1), (2,3), (4,5), (6,7)
// as two qwords each. X8..X11 are scratch.
func (g *gen) net8() {
	for i := 0; i < 4; i++ {
		g.f("VPUNPCKLBW X%d, X%d, X%d", 2*i+1, 2*i, 8+i)
	}
	g.f("VPUNPCKLWD X9, X8, X0")
	g.f("VPUNPCKHWD X9, X8, X1")
	g.f("VPUNPCKLWD X11, X10, X2")
	g.f("VPUNPCKHWD X11, X10, X3")
	g.f("VPUNPCKLDQ X2, X0, X4")
	g.f("VPUNPCKHDQ X2, X0, X5")
	g.f("VPUNPCKLDQ X3, X1, X6")
	g.f("VPUNPCKHDQ X3, X1, X7")
}

// rows8 points R8 at the first of eight rows (column colStart of the first
// line) and R9 four rows below; line k is sub(R8 or R9, k%4).
func (g *gen) rows8(colStart int) func(k int) string {
	g.f("LEAQ %d(DI), R8", colStart)
	g.f("LEAQ (R8)(DX*4), R9")
	return func(k int) string {
		base := [2]string{"R8", "R9"}[k/4]
		return [4]string{"(" + base + ")", "(" + base + ")(DX*1)", "(" + base + ")(DX*2)", "(" + base + ")(R13*1)"}[k%4]
	}
}

// transposeIn8 loads eight lines of eight bytes starting at column colStart
// and stores the eight columns (one qword each, the lines in the bytes) at sc.
func (g *gen) transposeIn8(colStart, sc int) {
	line := g.rows8(colStart)
	for k := 0; k < 8; k++ {
		g.f("VMOVQ %s, X%d", line(k), k)
	}
	g.net8()
	for m := 0; m < 4; m++ {
		g.f("VMOVDQU X%d, %d(R14)", 4+m, sc+16*m)
	}
}

// transposeOut8 writes the columns at sc back to the eight lines.
func (g *gen) transposeOut8(colStart, sc int) {
	line := g.rows8(colStart)
	for i := 0; i < 8; i++ {
		g.f("VMOVQ %d(R14), X%d", sc+8*i, i)
	}
	g.net8()
	for m := 0; m < 4; m++ {
		g.f("VMOVQ X%d, %s", 4+m, line(2*m))
		g.f("VMOVHPS X%d, %s", 4+m, line(2*m+1))
	}
}

// thresholds builds the byte vectors of blimit, limit and thresh in X13, X14 and
// X15 from the VP9Thr (three bytes, in that order) at AX, for all lines; the
// sixteen-line kernels take the high eight lines from the one at CX.
func (g *gen) thresholds() {
	for i := range 3 {
		g.f("VPBROADCASTB %d(AX), X%d", i, 13+i)
	}
	if g.eight {
		return
	}
	for i := range 3 {
		g.f("VPBROADCASTB %d(CX), X0", i)
		g.f("VPUNPCKLQDQ X0, X%d, X%d", 13+i, 13+i)
	}
}

const (
	sig  = "pix *byte, stride int, t0, t1 *VP9Thr"
	sig8 = "pix *byte, stride int, t *VP9Thr"
)

// The bodies are routines shared by the per-edge entries and the row walks.
// They have no frame (a stack-growth prologue would not preserve the registers
// they are passed): the caller owns the scratch.
//
//	DI  q0 of the first line          DX  stride
//	R14 the scratch, scratchH or scratchV bytes
//	AX  thresholds of the lines (of the first eight in a dual body)
//	CX  thresholds of the last eight lines (dual bodies)
//	horizontal edges: R8 = DI - 8*stride, R9, R10, R11 = 3, 5, 7*stride
//	vertical edges:   R13 = 3*stride
//
// They clobber AX, CX, R12 and the vector registers, the vertical ones R8 to
// R11 too, and preserve everything else.
const (
	scratchH = 512
	scratchV = 768
)

func bodyName(vertical bool, level int, eight bool) string {
	dir, lines := "H", ""
	if vertical {
		dir = "V"
	}
	if eight {
		lines = "x8"
	}
	return fmt.Sprintf("vp9Lpf%s%d%sbody<>", dir, level, lines)
}

// strides sets the stride multiples the bodies of one direction expect.
func (g *gen) strides(vertical bool) {
	if vertical {
		g.f("LEAQ (DX)(DX*2), R13")
		return
	}
	g.f("LEAQ (DX)(DX*2), R9")
	g.f("LEAQ (DX)(DX*4), R10")
	g.f("LEAQ (R10)(DX*2), R11")
}

// entry is the Go-callable kernel of one edge around its body.
func (g *gen) entry(name string, vertical bool, level int, eight bool) string {
	g.b.Reset()
	frame := scratchH
	if vertical {
		frame = scratchV
	}
	if eight {
		fmt.Fprintf(&g.b, "// func %s(%s)\n", name, sig8)
		fmt.Fprintf(&g.b, "TEXT ·%s(SB), 0, $%d-24\n", name, frame)
	} else {
		fmt.Fprintf(&g.b, "// func %s(%s)\n", name, sig)
		fmt.Fprintf(&g.b, "TEXT ·%s(SB), 0, $%d-32\n", name, frame)
	}
	g.f("MOVQ pix+0(FP), DI")
	g.f("MOVQ stride+8(FP), DX")
	if eight {
		g.f("MOVQ t+16(FP), AX")
	} else {
		g.f("MOVQ t0+16(FP), AX")
		g.f("MOVQ t1+24(FP), CX")
	}
	g.f("MOVQ SP, R14")
	g.strides(vertical)
	if !vertical {
		g.f("LEAQ (DX*8), R12")
		g.f("MOVQ DI, R8")
		g.f("SUBQ R12, R8")
	}
	g.f("CALL %s(SB)", bodyName(vertical, level, eight))
	g.f("VZEROUPPER")
	g.f("RET")
	g.b.WriteString("\n")
	return g.b.String()
}

func (g *gen) body(vertical bool, level int, eight bool) string {
	g.b.Reset()
	g.vertical, g.level, g.eight = vertical, level, eight
	g.kmin = -4
	if level == 16 {
		g.kmin = -8
	}
	g.wBase = 0
	if vertical {
		g.wBase = 256
	}
	fmt.Fprintf(&g.b, "TEXT %s(SB), NOSPLIT, $0-0\n", bodyName(vertical, level, eight))
	if vertical {
		switch {
		case eight:
			g.transposeIn8(g.kmin, 0)
			if level == 16 {
				g.transposeIn8(0, 64)
			}
		default:
			g.transposeIn(g.kmin, 0)
			if level == 16 {
				g.transposeIn(0, 128)
			}
		}
	}
	g.thresholds()
	g.core()
	if vertical {
		switch {
		case eight:
			g.transposeOut8(g.kmin, 0)
			if level == 16 {
				g.transposeOut8(0, 64)
			}
		default:
			g.transposeOut(g.kmin, 0)
			if level == 16 {
				g.transposeOut(0, 128)
			}
		}
	}
	g.label("done")
	g.f("RET")
	g.b.WriteString("\n")
	return g.b.String()
}

// The row walks: filter_selectively_vert_row2 and filter_selectively_horiz over
// the bodies. The Go caller has proved the footprint of the whole row and the
// length of lfl. The four masks come packed, sixteen bits each, mask16 lowest:
// bit col of a field is the block column (the vertical walk has the second row
// of blocks at bit col+8). A right shift per column lets the low bits of a
// field reach the top of the one below, never the bits the walk tests.
//
// Before it touches a column the walk checks the levels that column uses; on
// one above 63 or a blimit of 255 it stops and returns the column, which the Go
// loop takes over (the reference filter, or the index panic). Otherwise it
// returns a value of at least cols.
const (
	sigV = "pix *byte, stride int, masks uint64, cols int, thr *VP9Thr, lfl *uint8, fwd int) (col int"
	sigH = "pix *byte, stride int, masks uint64, cols int, thr *VP9Thr, lfl *uint8) (col int"
)

// fields are the bit offsets of the packed masks.
const (
	f16 = 16 * iota
	f8
	f4
	f4Int
)

// thr turns the lfl entry at mem into the address of its thresholds in reg,
// kept at slot(R14) too, or leaves the walk.
func (g *gen) thr(mem, reg string, slot int) {
	g.f("MOVBLZX %s, %s", mem, reg)
	g.f("CMPL %s, $63", reg)
	g.f("JHI stop")
	g.f("LEAQ (%s)(%s*2), %s", reg, reg, reg)
	g.f("ADDQ thr+32(FP), %s", reg)
	g.f("CMPB (%s), $0xff", reg)
	g.f("JEQ stop")
	g.f("MOVQ %s, %d(R14)", reg, slot)
}

func (g *gen) walkStart() {
	g.f("MOVQ pix+0(FP), DI")
	g.f("MOVQ stride+8(FP), DX")
	g.f("MOVQ masks+16(FP), BX")
	g.f("MOVQ SP, R14")
	g.f("XORL SI, SI")
}

func (g *gen) walkEnd(ret int) {
	g.label("stop")
	g.f("MOVQ SI, col+%d(FP)", ret)
	g.f("VZEROUPPER")
	g.f("RET")
	g.b.WriteString("\n")
}

func (g *gen) walkV() string {
	g.b.Reset()
	const l0, l1 = scratchV, scratchV + 8
	fmt.Fprintf(&g.b, "// func vp9LpfRowV(%s)\n", sigV)
	fmt.Fprintf(&g.b, "TEXT ·vp9LpfRowV(SB), 0, $%d-64\n", scratchV+16)
	g.walkStart()
	g.strides(true)
	g.label("column")
	g.f("CMPQ SI, cols+24(FP)")
	g.f("JGE stop")
	g.f("MOVQ $0x0101010101010101, R12") // bits col and col+8 of each mask
	g.f("TESTQ R12, BX")
	g.f("JZ next")
	g.f("MOVQ lfl+40(FP), R8")
	g.f("ADDQ SI, R8")
	g.f("MOVQ fwd+48(FP), R9")
	g.thr("(R8)", "AX", l0)
	g.thr("(R8)(R9*1)", "CX", l1)
	for _, e := range []struct{ field, level, dx int }{{f16, 16, 0}, {f8, 8, 0}, {f4, 4, 0}, {f4Int, 4, 4}} {
		id := fmt.Sprintf("%d", e.field)
		call := func(eight bool) { g.f("CALL %s(SB)", bodyName(true, e.level, eight)) }
		g.f("BTQ $%d, BX", e.field)
		g.f("JCC second%s", id)
		if e.dx != 0 {
			g.f("ADDQ $%d, DI", e.dx)
		}
		g.f("MOVQ %d(R14), AX", l0)
		g.f("BTQ $%d, BX", e.field+8)
		g.f("JCC first%s", id)
		if e.level == 16 {
			g.f("MOVQ AX, CX") // vpx_lpf_vertical_16_dual takes one level
		} else {
			g.f("MOVQ %d(R14), CX", l1)
		}
		call(false)
		g.f("JMP back%s", id)
		g.label("first" + id)
		call(true)
		g.label("back" + id)
		if e.dx != 0 {
			g.f("SUBQ $%d, DI", e.dx)
		}
		g.f("JMP end%s", id)
		g.label("second" + id)
		g.f("BTQ $%d, BX", e.field+8)
		g.f("JCC end%s", id)
		g.f("LEAQ %d(DI)(DX*8), DI", e.dx)
		g.f("MOVQ %d(R14), AX", l1)
		call(true)
		g.f("LEAQ (DX*8), R8")
		g.f("SUBQ R8, DI")
		if e.dx != 0 {
			g.f("SUBQ $%d, DI", e.dx)
		}
		g.label("end" + id)
	}
	g.label("next")
	g.f("ADDQ $8, DI")
	g.f("INCQ SI")
	g.f("SHRQ $1, BX")
	g.f("JMP column")
	g.walkEnd(56)
	return g.b.String()
}

func (g *gen) walkH() string {
	g.b.Reset()
	const l0, l1 = scratchH, scratchH + 8
	fmt.Fprintf(&g.b, "// func vp9LpfRowH(%s)\n", sigH)
	fmt.Fprintf(&g.b, "TEXT ·vp9LpfRowH(SB), 0, $%d-56\n", scratchH+16)
	call := func(level int, eight bool) {
		g.f("MOVQ DI, R8")
		g.f("SUBQ R13, R8")
		g.f("CALL %s(SB)", bodyName(false, level, eight))
	}
	// inner filters the 4-edge four rows down (dx columns on) and comes back.
	inner := func(dx int, eight bool) {
		g.f("LEAQ %d(DI)(DX*4), DI", dx)
		call(4, eight)
		g.f("LEAQ (DX*4), R8")
		g.f("SUBQ R8, DI")
		if dx != 0 {
			g.f("SUBQ $%d, DI", dx)
		}
	}
	g.walkStart()
	g.strides(false)
	g.f("LEAQ (DX*8), R13")
	g.label("column")
	g.f("CMPQ SI, cols+24(FP)")
	g.f("JGE stop")
	g.f("MOVQ $0x0001000100010001, R12")
	g.f("TESTQ R12, BX")
	g.f("JZ next1")
	g.f("MOVQ lfl+40(FP), R8")
	g.f("ADDQ SI, R8")
	g.thr("(R8)", "AX", l0)
	g.f("BTQ $%d, BX", f16)
	g.f("JCS edge16")
	g.f("BTQ $%d, BX", f8)
	g.f("JCS edge8")
	g.f("BTQ $%d, BX", f4)
	g.f("JCS edge4")
	inner(0, true)
	g.f("JMP next1")

	g.label("edge16")
	g.f("BTQ $%d, BX", f16+1)
	g.f("JCC one16")
	g.f("MOVQ AX, CX") // vpx_lpf_horizontal_16_dual takes one level
	call(16, false)
	g.f("JMP next2")
	g.label("one16")
	call(16, true)
	g.f("JMP next1")

	for _, e := range []struct{ field, level int }{{f8, 8}, {f4, 4}} {
		g.label(fmt.Sprintf("edge%d", e.level))
		g.f("BTQ $%d, BX", e.field+1)
		g.f("JCC one%d", e.level)
		g.thr("1(R8)", "CX", l1)
		call(e.level, false)
		g.f("JMP inner2")
		g.label(fmt.Sprintf("one%d", e.level))
		call(e.level, true)
		g.f("JMP inner1")
	}

	g.label("inner1")
	g.f("BTQ $%d, BX", f4Int)
	g.f("JCC next1")
	g.f("MOVQ %d(R14), AX", l0)
	inner(0, true)
	g.f("JMP next1")

	g.label("inner2")
	g.f("BTQ $%d, BX", f4Int)
	g.f("JCC innerSecond")
	g.f("MOVQ %d(R14), AX", l0)
	g.f("BTQ $%d, BX", f4Int+1)
	g.f("JCC innerFirst")
	g.f("MOVQ %d(R14), CX", l1)
	inner(0, false)
	g.f("JMP next2")
	g.label("innerFirst")
	inner(0, true)
	g.f("JMP next2")
	g.label("innerSecond")
	g.f("BTQ $%d, BX", f4Int+1)
	g.f("JCC next2")
	g.f("MOVQ %d(R14), AX", l1)
	inner(8, true)

	g.label("next2")
	g.f("ADDQ $16, DI")
	g.f("ADDQ $2, SI")
	g.f("SHRQ $2, BX")
	g.f("JMP column")
	g.label("next1")
	g.f("ADDQ $8, DI")
	g.f("INCQ SI")
	g.f("SHRQ $1, BX")
	g.f("JMP column")
	g.walkEnd(48)
	return g.b.String()
}

const header = "// Code generated by internal/genvp9lf; DO NOT EDIT.\n\n"

func generate() (string, string) {
	var s, t strings.Builder
	s.WriteString(header)
	s.WriteString("//go:build amd64 && !purego\n\n#include \"textflag.h\"\n\n")
	for _, c := range []struct {
		name string
		b    byte
	}{{"lfb01", 0x01}, {"lfb03", 0x03}, {"lfb04", 0x04}, {"lfb10", 0x10}, {"lfb1f", 0x1f}, {"lfb40", 0x40}, {"lfb7f", 0x7f}, {"lfb80", 0x80}} {
		for o := 0; o < 16; o += 8 {
			fmt.Fprintf(&s, "DATA %s<>+%d(SB)/8, $0x%016x\n", c.name, o, uint64(c.b)*0x0101010101010101)
		}
		fmt.Fprintf(&s, "GLOBL %s<>(SB), RODATA|NOPTR, $16\n\n", c.name)
	}
	for _, c := range []struct {
		name string
		v    uint64
	}{{"lfw4", 4 * 0x0001000100010001}, {"lfw8", 8 * 0x0001000100010001}} {
		for o := 0; o < 32; o += 8 {
			fmt.Fprintf(&s, "DATA %s<>+%d(SB)/8, $0x%016x\n", c.name, o, c.v)
		}
		fmt.Fprintf(&s, "GLOBL %s<>(SB), RODATA|NOPTR, $32\n\n", c.name)
	}
	t.WriteString(header)
	t.WriteString("//go:build amd64 && !purego\n\npackage lf\n\n")
	g := &gen{}
	// The dual edges, then the single ones: eight lines, one set of thresholds.
	for _, eight := range []bool{false, true} {
		for _, level := range []int{4, 8, 16} {
			for _, vertical := range []bool{false, true} {
				name, args := strings.TrimSuffix(bodyName(vertical, level, eight), "body<>"), sig
				if eight {
					args = sig8
				}
				s.WriteString(g.body(vertical, level, eight))
				s.WriteString(g.entry(name, vertical, level, eight))
				fmt.Fprintf(&t, "//go:noescape\nfunc %s(%s)\n\n", name, args)
			}
		}
	}
	s.WriteString(g.walkV())
	s.WriteString(g.walkH())
	fmt.Fprintf(&t, "//go:noescape\nfunc vp9LpfRowV(%s)\n\n", sigV)
	fmt.Fprintf(&t, "//go:noescape\nfunc vp9LpfRowH(%s)\n\n", sigH)
	return s.String(), strings.TrimRight(t.String(), "\n") + "\n"
}

var osExit = os.Exit

// files maps each generated file, relative to the repository root, to its
// content.
func files() map[string]string {
	asm, decl := generate()
	return map[string]string{
		"lf/vp9_amd64.s":      asm,
		"lf/vp9_amd64_tab.go": decl,
	}
}

func run(root string) error {
	for name, body := range files() {
		if err := os.WriteFile(filepath.Join(root, name), []byte(body), 0o644); err != nil {
			return err
		}
	}
	return nil
}

func main() {
	dir := "."
	if len(os.Args) > 1 {
		dir = os.Args[1]
	}
	if err := run(dir); err != nil {
		fmt.Fprintln(os.Stderr, "genvp9lf:", err)
		osExit(1)
	}
}
