// Command genvp9conv writes the amd64 AVX2 assembly for the VP9 8-tap
// convolution passes (package mc, mc/vp9conv_amd64.s) and the Go declarations
// that go with it.
//
// Run from the repository root: go run ./internal/genvp9conv
//
// The kernels are written from the scalar specification, vpx_convolve8_horiz_c
// and vpx_convolve8_vert_c of libvpx v1.17.0 (vpx_dsp/vpx_convolve.c: the sum
// of eight taps times eight samples, ROUND_POWER_OF_TWO(sum, FILTER_BITS) with
// FILTER_BITS = 7, clip_pixel; the _avg forms average the result with the
// destination, ROUND_POWER_OF_TWO(dst + res, 1)), not from any SIMD code. The
// instruction choice, VPMADDUBSW on byte pairs, is the well known one for
// 8-bit convolution; the Go side proves, per set of taps, that its saturating
// 16-bit partial sums cannot change the result, and runs the scalar reference
// for any taps it cannot prove.
//
// The taps are passed as four byte pairs (t0 t1), (t2 t3), (t4 t5), (t6 t7),
// one 16-bit word each. VPMADDUBSW multiplies unsigned sample bytes by signed
// tap bytes and adds neighbouring products into 16-bit lanes; the four sums of
// an output are combined with saturating adds in the order pair0 + pair3, then
// the smaller of pair1 and pair2, then the rounding constant 64, then the
// larger, and the result is shifted right by 7 (arithmetic) and packed to bytes
// with unsigned saturation, which is the clip.
//
//   - Horizontal: a load at p + 2m holds, in 16-bit lane j, the sample pair
//     (p[2m+2j], p[2m+2j+1]); multiplied by the tap pair m it gives the part of
//     output 2j that pair m contributes. Loads at p, p+2, p+4, p+6 give the even
//     outputs, loads at p+1, p+3, p+5, p+7 the odd ones. The even and odd words
//     are packed side by side and a byte shuffle (0 8 1 9 ...) interleaves them
//     into the output order. There is no widening and no cross-lane work.
//   - Vertical: the rows 2m and 2m+1 are interleaved byte by byte (the pair a
//     VPMADDUBSW wants), the low and the high halves are multiplied by the tap
//     pair m and summed in the same order. The packed low and high halves are
//     already in output order (the unpack and the pack both work inside a
//     128-bit lane).
//
// One kernel exists per width class (4, 8, 16, and a multiple of 32 that loops
// over 32-byte chunks) and per direction, with and without the average. Each
// reads exactly the samples the eight taps of the outputs name and writes
// exactly the outputs.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/go-asmgen/asmgen/amd64"
)

// class is a width class: the vector, the bytes of a chunk and the load that
// reads one row of the chunk.
type class struct {
	n    int    // bytes of the chunk: 4, 8, 16 or 32
	vec  string // "X" or "Y"
	load string // VMOVD, VMOVQ or VMOVDQU
	loop bool   // the width is a multiple of n and the kernel loops over chunks
}

var classes = []class{
	{4, "X", "VMOVD", false},
	{8, "X", "VMOVQ", false},
	{16, "X", "VMOVDQU", false},
	{32, "Y", "VMOVDQU", true},
}

// gen writes one kernel at a time through the asmgen amd64 Builder b.
type gen struct {
	b        *amd64.Builder
	c        class
	vertical bool
	avg      bool
}

// r is vector register i at the width of the class.
func (g *gen) r(i int) amd64.VReg {
	if g.c.vec == "X" {
		return amd64.XReg(i)
	}
	return amd64.YReg(i)
}

// ld loads one row of a chunk (VMOVD, VMOVQ or VMOVDQU, as the class says)
// into register i.
func (g *gen) ld(i int, mem string) {
	switch g.c.n {
	case 4:
		g.b.VMOVD(amd64.XReg(i), mem)
	case 8:
		g.b.VMOVQ(amd64.XReg(i), mem)
	default:
		g.b.VMOVDQU(g.r(i), mem)
	}
}

// hAddr is the operand of the byte at offset off of the row of the current
// chunk (horizontal kernels).
func (g *gen) hAddr(off int) string {
	disp := ""
	if off != 0 {
		disp = fmt.Sprint(off)
	}
	if g.c.loop {
		return fmt.Sprintf("%s(SI)(R11*1)", disp)
	}
	return fmt.Sprintf("%s(SI)", disp)
}

// vAddr is the operand of row k (0..7) of the current chunk (vertical
// kernels): AX is the first row of the chunk, BX the fifth, DX the stride and
// R9 three strides.
func (g *gen) vAddr(k int) string {
	return [8]string{"(AX)", "(AX)(DX*1)", "(AX)(DX*2)", "(AX)(R9*1)", "(BX)", "(BX)(DX*1)", "(BX)(DX*2)", "(BX)(R9*1)"}[k]
}

func (g *gen) dstAddr() string {
	if g.c.loop {
		return "(DI)(R11*1)"
	}
	return "(DI)"
}

// combine turns the four pair sums in registers a (pair 0), b (pair 1), c
// (pair 2) and d (pair 3) into the shifted result in a, in the order the proof
// of the Go side assumes. Registers t1 and t2 are scratch; X4/Y4 holds 64.
func (g *gen) combine(a, b, c, d, t int) {
	g.b.VPADDSW(g.r(a), g.r(a), g.r(d))
	g.b.VPMINSW(g.r(t), g.r(b), g.r(c))
	g.b.VPMAXSW(g.r(b), g.r(b), g.r(c))
	g.b.VPADDSW(g.r(a), g.r(a), g.r(t))
	g.b.VPADDSW(g.r(a), g.r(a), g.r(4))
	g.b.VPADDSW(g.r(a), g.r(a), g.r(b))
	g.b.VPSRAW(g.r(a), g.r(a), 7)
}

// hChunk filters one chunk of one row. The even outputs are summed in
// registers 6..9, the odd ones in 10..13; the shifted sums end in 6 and 10.
func (g *gen) hChunk() {
	for par := 0; par < 2; par++ {
		base := 6 + 4*par
		order := []int{0, 3, 1, 2} // pair 0, 3 first, then 1 and 2
		regs := map[int]int{0: base, 1: base + 1, 2: base + 2, 3: base + 3}
		for _, m := range order {
			reg := regs[m]
			g.ld(reg, g.hAddr(2*m+par))
			g.b.VPMADDUBSW(g.r(reg), g.r(reg), g.r(m))
		}
		g.combine(base, base+1, base+2, base+3, base+3)
	}
	// Even words in 6, odd in 10: pack side by side, then interleave.
	g.b.VPACKUSWB(g.r(6), g.r(6), g.r(10))
	g.b.VPSHUFB(g.r(6), g.r(6), g.r(5))
}

// pairV loads rows 2m and 2m+1 and writes the products of the interleaved low
// half to lo and, when hi >= 0, of the high half to hi. Registers 10 and 11
// are scratch.
func (g *gen) pairV(m, lo, hi int) {
	g.ld(10, g.vAddr(2*m))
	g.ld(11, g.vAddr(2*m+1))
	g.b.VPUNPCKLBW(g.r(lo), g.r(10), g.r(11))
	if hi >= 0 {
		g.b.VPUNPCKHBW(g.r(hi), g.r(10), g.r(11))
	}
	g.b.VPMADDUBSW(g.r(lo), g.r(lo), g.r(m))
	if hi >= 0 {
		g.b.VPMADDUBSW(g.r(hi), g.r(hi), g.r(m))
	}
}

// vChunk filters one chunk of one output row; the packed result ends in 6.
func (g *gen) vChunk() {
	if g.c.n <= 8 {
		g.pairV(0, 6, -1)
		g.pairV(3, 9, -1)
		g.pairV(1, 7, -1)
		g.pairV(2, 8, -1)
		g.combine(6, 7, 8, 9, 9)
		g.b.VPACKUSWB(g.r(6), g.r(6), g.r(6))
		return
	}
	g.pairV(0, 6, 14)
	g.pairV(3, 12, 13)
	g.b.VPADDSW(g.r(6), g.r(6), g.r(12))
	g.b.VPADDSW(g.r(14), g.r(14), g.r(13))
	g.pairV(1, 7, 15)
	g.pairV(2, 8, 13)
	g.b.VPMINSW(g.r(9), g.r(7), g.r(8))
	g.b.VPMAXSW(g.r(7), g.r(7), g.r(8))
	g.b.VPMINSW(g.r(12), g.r(15), g.r(13))
	g.b.VPMAXSW(g.r(15), g.r(15), g.r(13))
	g.b.VPADDSW(g.r(6), g.r(6), g.r(9))
	g.b.VPADDSW(g.r(14), g.r(14), g.r(12))
	g.b.VPADDSW(g.r(6), g.r(6), g.r(4))
	g.b.VPADDSW(g.r(14), g.r(14), g.r(4))
	g.b.VPADDSW(g.r(6), g.r(6), g.r(7))
	g.b.VPADDSW(g.r(14), g.r(14), g.r(15))
	g.b.VPSRAW(g.r(6), g.r(6), 7)
	g.b.VPSRAW(g.r(14), g.r(14), 7)
	g.b.VPACKUSWB(g.r(6), g.r(6), g.r(14))
}

// store writes register 6, averaged with the destination for the _avg forms.
func (g *gen) store() {
	d := g.dstAddr()
	if g.avg {
		if g.c.n >= 16 {
			g.b.VPAVGBMem(g.r(6), g.r(6), d)
		} else {
			g.ld(14, d)
			g.b.VPAVGB(amd64.X6, amd64.X6, amd64.X14)
		}
	}
	switch g.c.n {
	case 4:
		g.b.VMOVDStore(d, amd64.X6)
	case 8:
		g.b.VMOVQStore(d, amd64.X6)
	default:
		g.b.VMOVDQUStore(d, g.r(6))
	}
}

const sig = "dst *byte, ds int, src *byte, ss int, pairs *[4]uint16, w, h int"

// kernelSig is the ABI0 layout of sig: $0-56.
var kernelSig = amd64.Layout(
	[]string{"dst", "ds", "src", "ss", "pairs", "w", "h"},
	[]amd64.Type{amd64.Ptr, amd64.Int64, amd64.Ptr, amd64.Int64, amd64.Ptr, amd64.Int64, amd64.Int64},
	nil, nil)

func (g *gen) kernel(name string) string {
	g.b = amd64.NewFunc(name, kernelSig, 0)
	for _, a := range [...]struct{ arg, reg string }{
		{"dst", "DI"}, {"ds", "R8"}, {"src", "SI"}, {"ss", "DX"},
		{"pairs", "AX"}, {"w", "CX"}, {"h", "R10"},
	} {
		g.b.LoadArg(a.arg, a.reg)
	}
	for m := 0; m < 4; m++ {
		if m == 0 {
			g.b.VPBROADCASTW(g.r(0), "(AX)")
		} else {
			g.b.VPBROADCASTW(g.r(m), fmt.Sprintf("%d(AX)", 2*m))
		}
	}
	g.b.VMOVDQU(g.r(4), "vcbias<>(SB)")
	if !g.vertical {
		g.b.VMOVDQU(g.r(5), "vcshuf<>(SB)")
	} else {
		g.b.Raw("LEAQ (DX)(DX*2), R9")
	}
	g.b.Label("row")
	if g.c.loop {
		g.b.Raw("XORQ R11, R11")
		g.b.Label("chunk")
	}
	if g.vertical {
		if g.c.loop {
			g.b.Raw("LEAQ (SI)(R11*1), AX")
		} else {
			g.b.Raw("MOVQ SI, AX")
		}
		g.b.Raw("LEAQ (AX)(DX*4), BX")
		g.vChunk()
	} else {
		g.hChunk()
	}
	g.store()
	if g.c.loop {
		g.b.Raw("ADDQ $%d, R11", g.c.n)
		g.b.Raw("CMPQ R11, CX")
		g.b.Raw("JB chunk")
	}
	g.b.Raw("ADDQ DX, SI")
	g.b.Raw("ADDQ R8, DI")
	g.b.Raw("DECQ R10")
	g.b.Raw("JNZ row")
	g.b.Raw("VZEROUPPER")
	g.b.Ret()
	return fmt.Sprintf("// func %s(%s)\n%s\n", name, sig, g.b.Func().String())
}

// The two-row horizontal body (widths 4 and 8). One YMM holds two rows, one per
// 128-bit lane, gathered by a byte shuffle per tap pair: a row of w+7 samples
// is read exactly (an 8-byte load, then an overlapping load that ends on the
// last sample of the footprint), so sample k sits at byte k for k < 8 and at
// byte k+1 after, and the four masks of vcm<n> name those bytes. The four pair
// products of both rows are summed together (the order of the proof), shifted,
// packed, and each lane is stored to its own row.
//
// Registers: Y0..Y3 taps, Y4 the rounding constant, Y5..Y8 the masks, Y9 the
// rows, Y10..Y13 the products. SI and R12 are the two source rows, DI and
// DI+R8 the two destination rows.

// hMask returns the byte shuffle of tap pair m for a chunk of n outputs: output
// x of the pair names the samples x+2m and x+2m+1.
func hMask(n, m int) [16]byte {
	var b [16]byte
	for i := range b {
		b[i] = 0x80
	}
	for i := 0; i < 2*n; i++ {
		k := i/2 + 2*m + i%2
		if k >= 8 {
			k++
		}
		b[i] = byte(k)
	}
	return b
}

func (g *gen) h2Body(single bool) {
	n := g.c.n
	// Load the rows.
	row := func(reg int, ptr string) {
		if n == 4 {
			g.b.Raw("VMOVQ (%s), X%d", ptr, reg)
			g.b.Raw("VPINSRD $2, 7(%s), X%d, X%d", ptr, reg, reg)
		} else {
			g.b.Raw("VMOVQ (%s), X%d", ptr, reg)
			g.b.Raw("VMOVQ 7(%s), X14", ptr)
			g.b.Raw("VPUNPCKLQDQ X14, X%d, X%d", reg, reg)
		}
	}
	row(9, "SI")
	row(15, "R12")
	g.b.Raw("VINSERTI128 $1, X15, Y9, Y9")
	for m := 0; m < 4; m++ {
		g.b.Raw("VPSHUFB Y%d, Y9, Y%d", 5+m, 10+m)
		g.b.Raw("VPMADDUBSW Y%d, Y%d, Y%d", m, 10+m, 10+m)
	}
	g.combine(10, 11, 12, 13, 13)
	g.b.Raw("VPACKUSWB Y10, Y10, Y10")
	if !single {
		g.b.Raw("VEXTRACTI128 $1, Y10, X11")
	}
	for r, reg := range []int{10, 11} {
		if single && r == 1 {
			break
		}
		d := "(DI)"
		if r == 1 {
			d = "(DI)(R8*1)"
		}
		if g.avg {
			if n == 4 {
				g.b.Raw("VMOVD %s, X14", d)
			} else {
				g.b.Raw("VMOVQ %s, X14", d)
			}
			g.b.Raw("VPAVGB X14, X%d, X%d", reg, reg)
		}
		if n == 4 {
			g.b.Raw("VMOVD X%d, %s", reg, d)
		} else {
			g.b.Raw("VMOVQ X%d, %s", reg, d)
		}
	}
}

// h2Setup broadcasts the taps pointed to by reg into Y0..Y3 and loads the
// constants.
func (g *gen) h2Setup(pairsReg string) {
	for m := 0; m < 4; m++ {
		g.b.Raw("VPBROADCASTW %d(%s), Y%d", 2*m, pairsReg, m)
	}
	g.b.Raw("VMOVDQU vcbias<>(SB), Y4")
	for m := 0; m < 4; m++ {
		g.b.Raw("VMOVDQU vcm%d<>+%d(SB), Y%d", g.c.n, 32*m, 5+m)
	}
}

// h2Kernel is the standalone horizontal kernel of width 4 or 8: rows two at a
// time, then a single row when the height is odd.
func (g *gen) h2Kernel(name string) string {
	g.c.vec = "Y"
	g.b = amd64.NewFunc(name, kernelSig, 0)
	for _, a := range [...]struct{ arg, reg string }{
		{"dst", "DI"}, {"ds", "R8"}, {"src", "SI"}, {"ss", "DX"},
		{"pairs", "AX"}, {"h", "R10"},
	} {
		g.b.LoadArg(a.arg, a.reg)
	}
	g.h2Setup("AX")
	g.b.Raw("CMPQ R10, $2")
	g.b.Raw("JB tail")
	g.b.Label("pair")
	g.b.Raw("LEAQ (SI)(DX*1), R12")
	g.h2Body(false)
	g.b.Raw("LEAQ (SI)(DX*2), SI")
	g.b.Raw("LEAQ (DI)(R8*2), DI")
	g.b.Raw("SUBQ $2, R10")
	g.b.Raw("CMPQ R10, $2")
	g.b.Raw("JAE pair")
	g.b.Label("tail")
	g.b.Raw("TESTQ R10, R10")
	g.b.Raw("JZ done")
	g.b.Raw("MOVQ SI, R12")
	g.h2Body(true)
	g.b.Label("done")
	g.b.Raw("VZEROUPPER")
	g.b.Ret()
	return fmt.Sprintf("// func %s(%s)\n%s\n", name, sig, g.b.Func().String())
}

const fusedSig = "dst *byte, ds int, src *byte, ss int, ph, pv *[4]uint16, scratch *byte, h int"

var fusedLayout = amd64.Layout(
	[]string{"dst", "ds", "src", "ss", "ph", "pv", "scratch", "h"},
	[]amd64.Type{amd64.Ptr, amd64.Int64, amd64.Ptr, amd64.Int64, amd64.Ptr, amd64.Ptr, amd64.Ptr, amd64.Int64},
	nil, nil)

func fusedName(avg bool, n int) string {
	a := ""
	if avg {
		a = "Avg"
	}
	return fmt.Sprintf("vp9Conv%sHV%d", a, n)
}

// fusedKernel is the whole 2-D form of width 4 or 8 in one call: the
// horizontal pass over the h+7 rows (two at a time, the second row clamped to
// the last row of the window, whose extra result lands in the spare row of the
// scratch block) into the scratch block with a stride of n, then the vertical
// pass from the scratch block into dst. Both passes are those of the
// single-pass kernels; fusing them saves a call and the second setup.
func (g *gen) fusedKernel(name string) string {
	g.c.vec = "Y"
	n := g.c.n
	g.b = amd64.NewFunc(name, fusedLayout, 0)
	for _, a := range [...]struct{ arg, reg string }{
		{"src", "SI"}, {"ss", "DX"}, {"ph", "AX"}, {"scratch", "DI"}, {"h", "R10"},
	} {
		g.b.LoadArg(a.arg, a.reg)
	}
	avg := g.avg
	g.avg = false // the horizontal pass never averages
	g.h2Setup("AX")
	g.b.Raw("MOVQ DI, R11")     // the scratch block, for the second pass
	g.b.Raw("MOVQ $%d, R8", n)  // its stride
	g.b.Raw("LEAQ 6(R10), BX")  // the last row of the window
	g.b.Raw("IMULQ DX, BX")     //
	g.b.Raw("ADDQ SI, BX")      //
	g.b.Raw("LEAQ 8(R10), R13") // h+7 rows, in pairs
	g.b.Raw("SHRQ $1, R13")     //
	g.b.Label("hl")
	g.b.Raw("LEAQ (SI)(DX*1), R12")
	g.b.Raw("CMPQ R12, BX")
	g.b.Raw("CMOVQHI BX, R12")
	g.h2Body(false)
	g.b.Raw("LEAQ (SI)(DX*2), SI")
	g.b.Raw("LEAQ (DI)(R8*2), DI")
	g.b.Raw("DECQ R13")
	g.b.Raw("JNZ hl")
	g.avg = avg
	// The vertical pass, from the scratch block.
	g.b.LoadArg("pv", "AX")
	g.b.LoadArg("dst", "DI")
	g.b.LoadArg("ds", "R8")
	g.b.Raw("MOVQ R11, SI")
	g.b.Raw("MOVQ $%d, DX", n)
	g.b.Raw("LEAQ (DX)(DX*2), R9")
	for m := 0; m < 4; m++ {
		g.b.Raw("VPBROADCASTW %d(AX), X%d", 2*m, m)
	}
	g.c.vec = "X"
	g.vertical = true
	g.b.Label("row")
	g.b.Raw("MOVQ SI, AX")
	g.b.Raw("LEAQ (AX)(DX*4), BX")
	g.vChunk()
	g.store()
	g.b.Raw("ADDQ DX, SI")
	g.b.Raw("ADDQ R8, DI")
	g.b.Raw("DECQ R10")
	g.b.Raw("JNZ row")
	g.b.Raw("VZEROUPPER")
	g.b.Ret()
	return fmt.Sprintf("// func %s(%s)\n%s\n", name, fusedSig, g.b.Func().String())
}

const header = "// Code generated by internal/genvp9conv; DO NOT EDIT.\n\n"

func kernelName(vertical, avg bool, n int) string {
	dir := "H"
	if vertical {
		dir = "V"
	}
	a := ""
	if avg {
		a = "Avg"
	}
	return fmt.Sprintf("vp9Conv%s%s%d", a, dir, n)
}

func generate() (string, string) {
	var s, t strings.Builder
	s.WriteString(header)
	s.WriteString("//go:build amd64 && !purego\n\n#include \"textflag.h\"\n\n")
	// Sixty-four in every 16-bit lane, and the byte shuffle that interleaves
	// the even and the odd outputs of a horizontal chunk.
	for o := 0; o < 32; o += 8 {
		fmt.Fprintf(&s, "DATA vcbias<>+%d(SB)/8, $0x%016x\n", o, uint64(64)*0x0001000100010001)
	}
	s.WriteString("GLOBL vcbias<>(SB), RODATA|NOPTR, $32\n\n")
	for o := 0; o < 32; o += 16 {
		fmt.Fprintf(&s, "DATA vcshuf<>+%d(SB)/8, $0x0b030a0209010800\n", o)
		fmt.Fprintf(&s, "DATA vcshuf<>+%d(SB)/8, $0x0f070e060d050c04\n", o+8)
	}
	s.WriteString("GLOBL vcshuf<>(SB), RODATA|NOPTR, $32\n\n")
	// The gather masks of the two-row horizontal kernels: four of 32 bytes (the
	// same 16 in both lanes) for each of the widths 4 and 8.
	for _, n := range []int{4, 8} {
		for m := 0; m < 4; m++ {
			mk := hMask(n, m)
			for lane := 0; lane < 2; lane++ {
				for q := 0; q < 2; q++ {
					var v uint64
					for i := 0; i < 8; i++ {
						v |= uint64(mk[8*q+i]) << (8 * i)
					}
					fmt.Fprintf(&s, "DATA vcm%d<>+%d(SB)/8, $0x%016x\n", n, 32*m+16*lane+8*q, v)
				}
			}
		}
		fmt.Fprintf(&s, "GLOBL vcm%d<>(SB), RODATA|NOPTR, $128\n\n", n)
	}

	t.WriteString(header)
	t.WriteString("//go:build amd64 && !purego\n\npackage mc\n\n")
	g := &gen{}
	for _, avg := range []bool{false, true} {
		for _, vertical := range []bool{false, true} {
			for _, c := range classes {
				g.c, g.vertical, g.avg = c, vertical, avg
				name := kernelName(vertical, avg, c.n)
				if !vertical && c.n <= 8 {
					s.WriteString(g.h2Kernel(name))
				} else {
					s.WriteString(g.kernel(name))
				}
				fmt.Fprintf(&t, "//go:noescape\nfunc %s(%s)\n\n", name, sig)
			}
		}
	}
	for _, avg := range []bool{false, true} {
		for _, c := range classes[:2] {
			g.c, g.vertical, g.avg = c, false, avg
			name := fusedName(avg, c.n)
			s.WriteString(g.fusedKernel(name))
			fmt.Fprintf(&t, "//go:noescape\nfunc %s(%s)\n\n", name, fusedSig)
		}
	}
	// The dispatch table: [avg][vertical][class].
	// A switch of direct calls, not a table of function values: a call through
	// a function value makes its pointer argument escape, which put the packed
	// taps on the heap at every pass.
	t.WriteString("// vp9ConvDispatch calls the kernel of index avg*8 + vertical*4 + class.\n")
	t.WriteString("func vp9ConvDispatch(i int, dst *byte, ds int, src *byte, ss int, pairs *[4]uint16, w, h int) {\n\tswitch i {\n")
	idx := 0
	for _, avg := range []bool{false, true} {
		for _, vertical := range []bool{false, true} {
			for _, c := range classes {
				fmt.Fprintf(&t, "\tcase %d:\n\t\t%s(dst, ds, src, ss, pairs, w, h)\n", idx, kernelName(vertical, avg, c.n))
				idx++
			}
		}
	}
	t.WriteString("\t}\n}\n")
	return s.String(), t.String()
}

var osExit = os.Exit

// files maps each generated file, relative to the repository root, to its
// content.
func files() map[string]string {
	asm, decl := generate()
	return map[string]string{
		"mc/vp9conv_amd64.s":      asm,
		"mc/vp9conv_amd64_tab.go": decl,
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
		fmt.Fprintln(os.Stderr, "genvp9conv:", err)
		osExit(1)
	}
}
