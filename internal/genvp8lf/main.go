// Command genvp8lf writes the amd64 AVX2 assembly for the VP8 loop filters
// (package lf, lf/vp8_amd64.s) and the Go declarations that go with it.
//
// Run from the repository root: go run ./internal/genvp8lf
//
// The kernels are written from the scalar specification,
// vp8/common/loopfilter_filters.c of libvpx v1.17.0 (vp8_filter_mask,
// vp8_hevmask, vp8_filter, vp8_mbfilter, vp8_simple_filter_mask,
// vp8_simple_filter), not from any SIMD code. One call filters the sixteen
// lines of an edge, one line per byte lane of an XMM register: sixteen lines
// of luma, or the eight lines of U and the eight of V.
//
//   - Masks are computed in byte lanes: |a - b| is two unsigned saturating
//     subtractions or-ed together, "max <= limit" is a saturating subtraction
//     equal to zero, and |p0 - q0| * 2 + |p1 - q1| / 2 > blimit is a saturating
//     sum (exact for blimit < 255, which the Go wrapper guarantees) compared
//     the same way. When no line passes the mask the kernel returns.
//   - vp8_filter (the inner edges) and vp8_simple_filter run in signed byte
//     lanes with saturating arithmetic, as the C does with signed char: the
//     three saturating additions of qs0 - ps0 equal clamp(filter + 3 * (qs0 -
//     ps0)), and the shifts by 3 and 1 are the logical word shift, a byte mask
//     and a sign fix.
//   - vp8_mbfilter (the macroblock edges) does the same up to the filter value,
//     then widens it to sixteen-bit lanes for the three taps (63 + s * 27,
//     18 and 9) >> 7; the results fit a signed byte (|s| <= 128), so no clamp
//     is needed, and the packed bytes are applied with saturating adds.
//
// A horizontal edge reads its rows with one load per row (two eight-byte
// loads for U and V). A vertical edge is transposed first (sixteen rows of
// eight bytes become eight rows of sixteen lines in a stack scratch; the
// simple filter transposes only the four taps it reads), the same code filters
// the scratch, and the rows are transposed back.
//
// The three inner luma edges of a macroblock also have a kernel of their own,
// vp8LfH3 and vp8LfV3 (see innerEdges): the rows after an edge stay in registers
// for the next one, and the vertical edges share one transposition of the
// sixteen by sixteen block each way, in YMM registers.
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
	uv       bool // U in DI, V in SI, eight lines each; else sixteen lines of DI
	kmin     int  // first row read: -4 (inner, macroblock) or -2 (simple)
}

func (g *gen) f(format string, a ...any) { fmt.Fprintf(&g.b, "\t"+format+"\n", a...) }
func (g *gen) label(l string)            { fmt.Fprintf(&g.b, "%s:\n", l) }

var idx = [4]string{"", "(DX*1)", "(DX*2)", "(R9*1)"}

// addr is the memory operand of row k of the horizontal edge of the plane in DI
// (R8 is its row kmin) or, with v, of the plane in SI (R10 is its row kmin).
func (g *gen) addr(k int, v bool) string {
	base, first := "DI", "R8"
	if v {
		base, first = "SI", "R10"
	}
	if k < 0 {
		return "(" + first + ")" + idx[k-g.kmin]
	}
	return "(" + base + ")" + idx[k]
}

// load puts row k (sixteen lines) into X(reg).
func (g *gen) load(k, reg int) {
	switch {
	case g.vertical:
		g.f("VMOVDQU %d(R14), X%d", 16*(k-g.kmin), reg)
	case g.uv:
		g.f("VMOVQ %s, X%d", g.addr(k, false), reg)
		g.f("VPINSRQ $1, %s, X%d, X%d", g.addr(k, true), reg, reg)
	default:
		g.f("VMOVDQU %s, X%d", g.addr(k, false), reg)
	}
}

// store writes X(reg) back as row k.
func (g *gen) store(reg, k int) {
	switch {
	case g.vertical:
		g.f("VMOVDQU X%d, %d(R14)", reg, 16*(k-g.kmin))
	case g.uv:
		g.f("VMOVQ X%d, %s", reg, g.addr(k, false))
		g.f("VPEXTRQ $1, X%d, %s", reg, g.addr(k, true))
	default:
		g.f("VMOVDQU X%d, %s", reg, g.addr(k, false))
	}
}

// absd writes |a - b| of byte lanes into X(dst), using X(tmp).
func (g *gen) absd(dst, a, b, tmp int) {
	g.f("VPSUBUSB X%d, X%d, X%d", b, a, tmp)
	g.f("VPSUBUSB X%d, X%d, X%d", a, b, dst)
	g.f("VPOR X%d, X%d, X%d", tmp, dst, dst)
}

// sra is the byte-lane arithmetic shift right by n (1 or 3) of X(x).
func (g *gen) sra(x, n int) {
	mask, sign := "v8b1f", "v8b10"
	if n == 1 {
		mask, sign = "v8b7f", "v8b40"
	}
	g.f("VPSRLW $%d, X%d, X%d", n, x, x)
	g.f("VPAND %s<>(SB), X%d, X%d", mask, x, x)
	g.f("VPXOR %s<>(SB), X%d, X%d", sign, x, x)
	g.f("VPSUBB %s<>(SB), X%d, X%d", sign, x, x)
}

// flip80 converts the registers between unsigned samples and signed ones.
func (g *gen) flip80(regs ...int) {
	for _, r := range regs {
		g.f("VPXOR v8b80<>(SB), X%d, X%d", r, r)
	}
}

// xor80 is flip80 on X(from)..X(to).
func (g *gen) xor80(from, to int) {
	for i := from; i <= to; i++ {
		g.flip80(i)
	}
}

// masks leaves the filter mask in X12 and nohev (the lines whose |p1-p0| and
// |q1-q0| are both within thresh) in X11; X0..X7 hold p3..q3 on exit. The
// thresholds are in X13 (blimit), X14 (limit) and X15 (thresh). It jumps to
// done when no line passes.
func (g *gen) masks() {
	for i := 0; i < 8; i++ {
		g.load(i-4, i)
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
	g.f("VPMAXUB X12, X11, X9") // max(|p1-p0|, |q1-q0|): hev
	g.f("VPSUBUSB X14, X8, X8") // > limit
	g.absd(10, 3, 4, 11)
	g.f("VPADDUSB X10, X10, X10") // |p0-q0| * 2
	g.absd(12, 2, 5, 11)
	g.f("VPSRLW $1, X12, X12")
	g.f("VPAND v8b7f<>(SB), X12, X12") // |p1-q1| / 2
	g.f("VPADDUSB X12, X10, X10")
	g.f("VPSUBUSB X13, X10, X10") // > blimit
	g.f("VPOR X10, X8, X8")
	g.f("VPXOR X10, X10, X10")
	g.f("VPCMPEQB X10, X8, X12") // mask
	g.f("VPSUBUSB X15, X9, X11")
	g.f("VPCMPEQB X10, X11, X11") // nohev
	g.f("VPMOVMSKB X12, AX")
	g.f("TESTL AX, AX")
	g.f("JZ done")
}

// filterValue turns X(a)..X(d) = ps1, ps0, qs0, qs1 (signed) into the filter
// value clamp(clamp(ps1 - qs1) + 3 * (qs0 - ps0)) in X13 (X14 is scratch).
func (g *gen) filterValue(a, b, c, d int) {
	g.f("VPSUBSB X%d, X%d, X13", d, a)
	g.f("VPSUBSB X%d, X%d, X14", b, c)
	for i := 0; i < 3; i++ {
		g.f("VPADDSB X14, X13, X13")
	}
}

// inner is vp8_filter on the registers of p1, p0, q0 and q1; X11 is nohev and
// X12 the mask, X13 and X14 are scratch. The outer taps join the filter value
// only on high-variance lines.
func (g *gen) inner(p1, p0, q0, q1 int) {
	g.flip80(p1, p0, q0, q1)
	g.f("VPSUBSB X%d, X%d, X13", q1, p1) // ps1 - qs1
	g.f("VPANDN X13, X11, X13")          // & hev
	g.f("VPSUBSB X%d, X%d, X14", p0, q0) // qs0 - ps0
	for i := 0; i < 3; i++ {
		g.f("VPADDSB X14, X13, X13")
	}
	g.f("VPAND X12, X13, X13") // filter
	g.f("VPADDSB v8b04<>(SB), X13, X14")
	g.sra(14, 3) // Filter1
	g.f("VPADDSB v8b03<>(SB), X13, X13")
	g.sra(13, 3) // Filter2
	g.f("VPSUBSB X14, X%d, X%d", q0, q0)
	g.f("VPADDSB X13, X%d, X%d", p0, p0)
	g.f("VPADDB v8b01<>(SB), X14, X14")
	g.sra(14, 1)
	g.f("VPAND X11, X14, X14") // & ~hev
	g.f("VPSUBSB X14, X%d, X%d", q1, q1)
	g.f("VPADDSB X14, X%d, X%d", p1, p1)
	g.flip80(p1, p0, q0, q1)
}

// blockRow is the memory operand of row k (0 .. 15) of the block whose rows 0
// and 1 are at DI and SI; R9, R10 and R11 are 3, 5 and 7 strides.
func blockRow(k int) string {
	return [2]string{"(DI)", "(SI)"}[k&1] +
		[8]string{"", "(DX*2)", "(DX*4)", "(R9*2)", "(DX*8)", "(R10*2)", "(R9*4)", "(R11*2)"}[k>>1]
}

// scratchRow is row k of the transposed block in the stack scratch.
func scratchRow(k int) string { return fmt.Sprintf("%d(R14)", 16*k) }

// innerEdges filters the edges before rows 4, 8 and 12 of the sixteen rows
// that row addresses; the thresholds are at thr(R14), sixteen bytes each.
//
// The edge before row 4e changes the rows 4e-2 .. 4e+1 and no other edge does,
// so the four rows after an edge stay in their registers, filtered, and are the
// four rows before the next one: an edge loads four rows, not eight. Likewise
// |q3-q2|, which the filter leaves alone, is |p1-p0| of the next edge (X15).
//
// An edge none of whose lines passes the mask is skipped, filter and stores:
// its rows are then in their registers as loaded, which is what the next edge
// reads. With collect, R8 is the OR of the three masks: zero when no edge
// filtered anything.
func (g *gen) innerEdges(row func(k int) string, thr int, collect bool) {
	if collect {
		g.f("XORL R8, R8")
	}
	r := [8]int{0, 1, 2, 3, 4, 5, 6, 7} // the registers of p3 .. q3
	for k := 0; k < 4; k++ {
		g.f("VMOVDQU %s, X%d", row(k), r[k])
	}
	g.absd(15, r[2], r[3], 10)
	for e := 4; e < 16; e += 4 {
		for k := 0; k < 4; k++ {
			g.f("VMOVDQU %s, X%d", row(e+k), r[4+k])
		}
		// X8 = max of the six neighbour differences.
		g.absd(8, r[0], r[1], 10)
		g.absd(9, r[1], r[2], 10)
		g.f("VPMAXUB X9, X8, X8")
		g.absd(9, r[5], r[4], 10)
		g.f("VPMAXUB X9, X15, X11") // max(|p1-p0|, |q1-q0|): hev
		g.f("VPMAXUB X11, X8, X8")
		g.absd(9, r[6], r[5], 10)
		g.f("VPMAXUB X9, X8, X8")
		g.absd(15, r[7], r[6], 10)
		g.f("VPMAXUB X15, X8, X8")
		g.f("VPSUBUSB %d(R14), X8, X8", thr+16) // > limit
		g.absd(9, r[3], r[4], 10)
		g.f("VPADDUSB X9, X9, X9") // |p0-q0| * 2
		g.absd(12, r[2], r[5], 10)
		g.f("VPSRLW $1, X12, X12")
		g.f("VPAND v8b7f<>(SB), X12, X12") // |p1-q1| / 2
		g.f("VPADDUSB X12, X9, X9")
		g.f("VPSUBUSB %d(R14), X9, X9", thr) // > blimit
		g.f("VPOR X9, X8, X8")
		g.f("VPXOR X10, X10, X10")
		g.f("VPCMPEQB X10, X8, X12") // mask
		g.f("VPMOVMSKB X12, AX")
		if collect {
			g.f("ORL AX, R8")
		}
		g.f("TESTL AX, AX")
		g.f("JZ edge%d", e+4)
		g.f("VPSUBUSB %d(R14), X11, X11", thr+32)
		g.f("VPCMPEQB X10, X11, X11") // nohev
		g.inner(r[2], r[3], r[4], r[5])
		for k := 2; k < 6; k++ {
			g.f("VMOVDQU X%d, %s", r[k], row(e-4+k))
		}
		g.label(fmt.Sprintf("edge%d", e+4)) // the next edge, or the end
		r = [8]int{r[4], r[5], r[6], r[7], r[0], r[1], r[2], r[3]}
	}
}

// transpose16 turns the sixteen rows of sixteen bytes that load addresses into
// their sixteen columns, and hands store the operand pairs: the register Y(r)
// holds column k in its low half and column k+1 in its high half.
func (g *gen) transpose16(load func(k int) string, store func(r, k int)) {
	for k := 0; k < 8; k++ {
		g.f("VMOVDQU %s, X%d", load(k), k)
		g.f("VINSERTI128 $1, %s, Y%d, Y%d", load(k+8), k, k)
	}
	// Each stage interleaves pairs of registers of one half of the register
	// file into the other half, both 128-bit lanes (rows 0-7, rows 8-15) alike.
	stage := func(unit string, from, to int, pairs [4][2]int) {
		for i, p := range pairs {
			g.f("VPUNPCKL%s Y%d, Y%d, Y%d", unit, from+p[1], from+p[0], to+2*i)
			g.f("VPUNPCKH%s Y%d, Y%d, Y%d", unit, from+p[1], from+p[0], to+2*i+1)
		}
	}
	stage("BW", 0, 8, [4][2]int{{0, 1}, {2, 3}, {4, 5}, {6, 7}})
	stage("WD", 8, 0, [4][2]int{{0, 2}, {4, 6}, {1, 3}, {5, 7}})
	stage("DQ", 0, 8, [4][2]int{{0, 2}, {1, 3}, {4, 6}, {5, 7}})
	for i := 0; i < 8; i++ {
		// Rows 0-7 of two columns per lane, to one column per lane.
		g.f("VPERMQ $0xD8, Y%d, Y%d", 8+i, 8+i)
		store(8+i, 2*i)
	}
}

// inner3 generates the three inner luma edges of a macroblock in one call; pix
// is the first sample of the macroblock, and the kernel stays inside its
// sixteen rows of sixteen bytes. Where no line of the three edges passes the
// mask nothing is written, and the vertical kernel does not transpose back.
func (g *gen) inner3(name string, vertical bool) (asm, decl string) {
	g.b.Reset()
	const sig = "pix *byte, stride, bl, li, th int"
	// The scratch (sixteen rows, aligned to 32 bytes) and the thresholds.
	frame, thr := 48, 0
	if vertical {
		frame, thr = 256+48+32, 256
	}
	fmt.Fprintf(&g.b, "// func %s(%s)\n", name, sig)
	fmt.Fprintf(&g.b, "TEXT ·%s(SB), NOSPLIT, $%d-40\n", name, frame)
	g.f("MOVQ pix+0(FP), DI")
	g.f("MOVQ stride+8(FP), DX")
	g.f("LEAQ (DI)(DX*1), SI")
	g.f("LEAQ (DX)(DX*2), R9")
	g.f("LEAQ (DX)(DX*4), R10")
	g.f("LEAQ (R9)(DX*4), R11")
	if vertical {
		g.f("LEAQ 31(SP), R14")
		g.f("ANDQ $~31, R14")
	} else {
		g.f("MOVQ SP, R14")
	}
	for i, arg := range []string{"bl+16(FP)", "li+24(FP)", "th+32(FP)"} {
		g.bcast(arg, i)
		g.f("VMOVDQU X%d, %d(R14)", i, thr+16*i)
	}
	if vertical {
		g.transpose16(blockRow, func(r, k int) { g.f("VMOVDQU Y%d, %s", r, scratchRow(k)) })
		g.innerEdges(scratchRow, thr, true)
		g.f("TESTL R8, R8")
		g.f("JZ done")
		g.transpose16(scratchRow, func(r, k int) {
			g.f("VMOVDQU X%d, %s", r, blockRow(k))
			g.f("VEXTRACTI128 $1, Y%d, %s", r, blockRow(k+1))
		})
		g.label("done")
	} else {
		g.innerEdges(blockRow, thr, false)
	}
	g.f("VZEROUPPER")
	g.f("RET")
	g.b.WriteString("\n")
	return g.b.String(), fmt.Sprintf("//go:noescape\nfunc %s(%s)\n\n", name, sig)
}

// mb is vp8_mbfilter on X1..X6 (p2 .. q2); X11 is nohev and X12 the mask.
func (g *gen) mb() {
	g.xor80(1, 6)
	g.filterValue(2, 3, 4, 5)
	g.f("VPAND X12, X13, X13")  // filter_value & mask
	g.f("VPANDN X13, X11, X14") // Filter2 = filter_value & hev
	g.f("VPADDSB v8b04<>(SB), X14, X15")
	g.sra(15, 3) // Filter1
	g.f("VPADDSB v8b03<>(SB), X14, X14")
	g.sra(14, 3) // Filter2
	g.f("VPSUBSB X15, X4, X4")
	g.f("VPADDSB X14, X3, X3")
	g.f("VPAND X11, X13, X13") // filter_value & ~hev
	g.f("VPMOVSXBW X13, Y8")
	// u = (63 + s * k) >> 7 for k = 27, 18, 9, in words; |u| <= 27 fits a byte.
	for _, c := range []struct{ k, y int }{{27, 9}, {18, 10}, {9, 8}} {
		g.f("VPMULLW v8w%d<>(SB), Y8, Y%d", c.k, c.y)
		g.f("VPADDW v8w63<>(SB), Y%d, Y%d", c.y, c.y)
		g.f("VPSRAW $7, Y%d, Y%d", c.y, c.y)
	}
	g.f("VPACKSSWB Y10, Y9, Y9") // u27 | u18 per lane
	g.f("VPERMQ $0xD8, Y9, Y9")  // X9 = u27, upper half u18
	g.f("VEXTRACTI128 $1, Y9, X10")
	g.f("VPACKSSWB Y8, Y8, Y8")
	g.f("VPERMQ $0xD8, Y8, Y8") // X8 = u9
	g.f("VPSUBSB X9, X4, X4")
	g.f("VPADDSB X9, X3, X3")
	g.f("VPSUBSB X10, X5, X5")
	g.f("VPADDSB X10, X2, X2")
	g.f("VPSUBSB X8, X6, X6")
	g.f("VPADDSB X8, X1, X1")
	g.xor80(1, 6)
	for i := 1; i <= 6; i++ {
		g.store(i, i-4)
	}
}

// simpleMask leaves in X12 the lines with |p0-q0| * 2 + |p1-q1| / 2 <= blimit
// (X13), from X0..X3 = p1, p0, q0, q1.
func (g *gen) simpleMask() {
	g.absd(4, 1, 2, 5)
	g.f("VPADDUSB X4, X4, X4")
	g.absd(6, 0, 3, 5)
	g.f("VPSRLW $1, X6, X6")
	g.f("VPAND v8b7f<>(SB), X6, X6")
	g.f("VPADDUSB X6, X4, X4")
	g.f("VPSUBUSB X13, X4, X4")
	g.f("VPXOR X5, X5, X5")
	g.f("VPCMPEQB X5, X4, X12")
	g.f("VPMOVMSKB X12, AX")
	g.f("TESTL AX, AX")
	g.f("JZ done")
}

// simple is vp8_simple_filter on X0..X3 = p1, p0, q0, q1; only p0 and q0 move.
func (g *gen) simple() {
	g.xor80(0, 3)
	g.filterValue(0, 1, 2, 3)
	g.f("VPAND X12, X13, X13")
	g.f("VPADDSB v8b04<>(SB), X13, X14")
	g.sra(14, 3) // Filter1
	g.f("VPADDSB v8b03<>(SB), X13, X13")
	g.sra(13, 3) // Filter2
	g.f("VPSUBSB X14, X2, X2")
	g.f("VPADDSB X13, X1, X1")
	g.xor80(1, 2)
}

// transposeIn loads the sixteen rows of eight bytes starting at column
// colStart (U's eight rows, then V's, for the uv kernels) and stores the eight
// transposed rows of sixteen lines in the scratch.
func (g *gen) transposeIn() {
	g.rowBases()
	for k := 0; k < 8; k++ {
		lo, hi := "R8", "R10"
		if k >= 4 {
			lo, hi = "R9", "R11"
		}
		g.f("VMOVQ %s, X%d", sub(lo, k%4), k)
		g.f("VPINSRQ $1, %s, X%d, X%d", sub(hi, k%4), k, k)
	}
	g.transpose8()
	for i, r := range []int{11, 9, 10, 1, 5, 3, 7, 8} {
		g.f("VMOVDQU X%d, %d(R14)", r, 16*i)
	}
}

func (g *gen) transposeOut() {
	g.rowBases()
	for i := 0; i < 8; i++ {
		g.f("VMOVDQU %d(R14), X%d", 16*i, i)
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

func sub(base string, k int) string {
	return [4]string{"(" + base + ")", "(" + base + ")(DX*1)", "(" + base + ")(DX*2)", "(" + base + ")(R13*1)"}[k]
}

// rowBases points R8 and R9 at rows 0 and 4 of the first plane, R10 and R11 at
// rows 8 and 12 (luma) or rows 0 and 4 of the second plane (uv), at the column
// kmin.
func (g *gen) rowBases() {
	g.f("LEAQ %d(DI), R8", g.kmin)
	g.f("LEAQ (R8)(DX*4), R9")
	if g.uv {
		g.f("LEAQ %d(SI), R10", g.kmin)
	} else {
		g.f("LEAQ (R9)(DX*4), R10")
	}
	g.f("LEAQ (R10)(DX*4), R11")
}

// transpose8 turns X0..X7 (eight rows of [row r | row r+8], eight columns)
// into the eight columns of sixteen lines in X11, X9, X10, X1, X5, X3, X7, X8.
func (g *gen) transpose8() {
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
}

// simpleIn gathers p1, p0, q0, q1 of the sixteen rows of the vertical simple
// filter (four bytes per row, columns -2 .. 1) into X0..X3.
func (g *gen) simpleIn() {
	g.rowBases()
	for i := 0; i < 4; i++ {
		base := [4]string{"R8", "R9", "R10", "R11"}[i]
		g.f("VMOVD %s, X%d", sub(base, 0), i)
		for k := 1; k < 4; k++ {
			g.f("VPINSRD $%d, %s, X%d, X%d", k, sub(base, k), i, i)
		}
		g.f("VPSHUFB v8shuf<>(SB), X%d, X%d", i, i)
	}
	g.f("VPUNPCKLDQ X1, X0, X4")
	g.f("VPUNPCKHDQ X1, X0, X5")
	g.f("VPUNPCKLDQ X3, X2, X6")
	g.f("VPUNPCKHDQ X3, X2, X7")
	g.f("VPUNPCKLQDQ X6, X4, X0")
	g.f("VPUNPCKHQDQ X6, X4, X1")
	g.f("VPUNPCKLQDQ X7, X5, X2")
	g.f("VPUNPCKHQDQ X7, X5, X3")
}

// simpleOut writes p0 and q0 (X1, X2) of the sixteen rows back, two bytes per
// row, at columns -1 and 0.
func (g *gen) simpleOut() {
	g.f("VPUNPCKLBW X2, X1, X4")
	g.f("VPUNPCKHBW X2, X1, X5")
	for r := 0; r < 16; r++ {
		base := [4]string{"R8", "R9", "R10", "R11"}[r/4]
		reg := 4 + r/8
		g.f("VPEXTRW $%d, X%d, 1%s", r%8, reg, sub(base, r%4))
	}
}

// bcast loads the argument into every byte of X(n).
func (g *gen) bcast(arg string, n int) {
	g.f("MOVQ %s, AX", arg)
	g.f("VMOVD AX, X%d", n)
	g.f("VPBROADCASTB X%d, X%d", n, n)
}

type kind int

const (
	kInner kind = iota
	kMB
	kSimple
)

// kernel generates one function; the horizontal ones need no scratch.
func (g *gen) kernel(name string, k kind, vertical, uv bool) (asm, decl string) {
	g.b.Reset()
	g.vertical, g.uv = vertical, uv
	g.kmin = -4
	if k == kSimple {
		g.kmin = -2
	}
	// The frame arguments: the pointers (one, or u and v), stride, then
	// blimit, limit and thresh (blimit alone for the simple filter).
	sig, ptr, a := "pix *byte, stride, bl, li, th int", "pix+0(FP)", 8
	switch {
	case k == kSimple:
		sig = "pix *byte, stride, bl int"
	case uv:
		sig, ptr, a = "u, v *byte, stride, bl, li, th int", "u+0(FP)", 16
	}
	size := a + 8 + 24
	if k == kSimple {
		size = a + 8 + 8
	}
	frame := 0
	if vertical {
		frame = 128
	}
	fmt.Fprintf(&g.b, "// func %s(%s)\n", name, sig)
	fmt.Fprintf(&g.b, "TEXT ·%s(SB), NOSPLIT, $%d-%d\n", name, frame, size)
	g.f("MOVQ %s, DI", ptr)
	if uv {
		g.f("MOVQ v+8(FP), SI")
	}
	g.f("MOVQ stride+%d(FP), DX", a)
	switch {
	case vertical:
		g.f("MOVQ SP, R14")
		g.f("LEAQ (DX)(DX*2), R13")
	default:
		g.f("LEAQ (DX)(DX*2), R9")
		g.f("MOVQ DX, AX")
		g.f("SHLQ $%d, AX", map[int]int{-4: 2, -2: 1}[g.kmin])
		g.f("MOVQ DI, R8")
		g.f("SUBQ AX, R8")
		if uv {
			g.f("MOVQ SI, R10")
			g.f("SUBQ AX, R10")
		}
	}
	// Argument registers: blimit, limit, thresh broadcast into X13, X14, X15.
	g.bcast(fmt.Sprintf("bl+%d(FP)", a+8), 13)
	if k != kSimple {
		g.bcast(fmt.Sprintf("li+%d(FP)", a+16), 14)
		g.bcast(fmt.Sprintf("th+%d(FP)", a+24), 15)
	}
	switch k {
	case kSimple:
		if vertical {
			g.simpleIn()
		} else {
			for i := 0; i < 4; i++ {
				g.load(i-2, i)
			}
		}
		g.simpleMask()
		g.simple()
		if vertical {
			g.simpleOut()
		} else {
			g.store(1, -1)
			g.store(2, 0)
		}
	default:
		if vertical {
			g.transposeIn()
		}
		g.masks()
		if k == kInner {
			g.inner(2, 3, 4, 5)
			for i := 2; i <= 5; i++ {
				g.store(i, i-4)
			}
		} else {
			g.mb()
		}
		if vertical {
			g.transposeOut()
		}
	}
	g.label("done")
	g.f("VZEROUPPER")
	g.f("RET")
	g.b.WriteString("\n")
	return g.b.String(), fmt.Sprintf("//go:noescape\nfunc %s(%s)\n\n", name, sig)
}

const header = "// Code generated by internal/genvp8lf; DO NOT EDIT.\n\n"

func generate() (string, string) {
	var s, t strings.Builder
	s.WriteString(header)
	s.WriteString("//go:build amd64 && !purego\n\n#include \"textflag.h\"\n\n")
	for _, c := range []struct {
		name string
		b    byte
	}{{"v8b01", 0x01}, {"v8b03", 0x03}, {"v8b04", 0x04}, {"v8b10", 0x10}, {"v8b1f", 0x1f}, {"v8b40", 0x40}, {"v8b7f", 0x7f}, {"v8b80", 0x80}} {
		for o := 0; o < 16; o += 8 {
			fmt.Fprintf(&s, "DATA %s<>+%d(SB)/8, $0x%016x\n", c.name, o, uint64(c.b)*0x0101010101010101)
		}
		fmt.Fprintf(&s, "GLOBL %s<>(SB), RODATA|NOPTR, $16\n\n", c.name)
	}
	for _, c := range []struct {
		name string
		v    uint64
	}{{"v8w9", 9}, {"v8w18", 18}, {"v8w27", 27}, {"v8w63", 63}} {
		for o := 0; o < 32; o += 8 {
			fmt.Fprintf(&s, "DATA %s<>+%d(SB)/8, $0x%016x\n", c.name, o, c.v*0x0001000100010001)
		}
		fmt.Fprintf(&s, "GLOBL %s<>(SB), RODATA|NOPTR, $32\n\n", c.name)
	}
	// The four bytes of each row, p1 p0 q0 q1 of four rows, to p1 x4, p0 x4, q0 x4, q1 x4.
	s.WriteString("DATA v8shuf<>+0(SB)/8, $0x0d0905010c080400\n")
	s.WriteString("DATA v8shuf<>+8(SB)/8, $0x0f0b07030e0a0602\n")
	s.WriteString("GLOBL v8shuf<>(SB), RODATA|NOPTR, $16\n\n")

	t.WriteString(header)
	t.WriteString("//go:build amd64 && !purego\n\npackage lf\n\n")
	g := &gen{}
	for _, c := range []struct {
		name string
		k    kind
		uv   bool
	}{
		{"vp8Lf", kInner, false}, {"vp8LfUV", kInner, true},
		{"vp8Mb", kMB, false}, {"vp8MbUV", kMB, true},
		{"vp8Simple", kSimple, false},
	} {
		for _, vertical := range []bool{false, true} {
			dir := "H"
			if vertical {
				dir = "V"
			}
			asm, decl := g.kernel(c.name+dir, c.k, vertical, c.uv)
			s.WriteString(asm)
			t.WriteString(decl)
		}
	}
	for _, vertical := range []bool{false, true} {
		name := "vp8LfH3"
		if vertical {
			name = "vp8LfV3"
		}
		asm, decl := g.inner3(name, vertical)
		s.WriteString(asm)
		t.WriteString(decl)
	}
	return s.String(), strings.TrimRight(t.String(), "\n") + "\n"
}

var osExit = os.Exit

// files maps each generated file, relative to the repository root, to its
// content.
func files() map[string]string {
	asm, decl := generate()
	return map[string]string{
		"lf/vp8_amd64.s":      asm,
		"lf/vp8_amd64_tab.go": decl,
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
		fmt.Fprintln(os.Stderr, "genvp8lf:", err)
		osExit(1)
	}
}
