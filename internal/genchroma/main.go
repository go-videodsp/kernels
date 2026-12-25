// Command genchroma writes the amd64 AVX2 and arm64 NEON assembly for the
// H.264 chroma sample interpolation (package mc: PutChroma, PutChromaPair).
//
// Run from the repository root: go run ./internal/genchroma
//
// The kernels are written from ITU-T H.264 (V16) (06/2026), clause 8.4.2.2.2,
// Equation 8-270 (the bilinear interpolation of the four neighbouring samples
// A, B, C, D with the eighth-sample fractions xFrac and yFrac):
//
//	((8 - xFrac) * (8 - yFrac) * A + xFrac * (8 - yFrac) * B +
//	 (8 - xFrac) * yFrac * C + xFrac * yFrac * D + 32) >> 6
//
// Arithmetic: the expression is the vertical combination of two horizontal
// ones, H(r) = (8 - xFrac) * s[r][x] + xFrac * s[r][x+1] (at most 8 * 255 =
// 2040, one multiply-add of byte pairs), and
// ((8 - yFrac) * H(r) + yFrac * H(r+1) + 32) >> 6, whose largest value, 8 *
// 2040 = 16320, fits sixteen bits: the whole formula is exact in sixteen-bit
// lanes and the result is at most 255, so the final narrowing cannot saturate.
// The row H(r+1) of one output row is the H(r) of the next, so each source row
// is read once. A kernel reads exactly (w + 1) x (h + 1) bytes of each plane
// and writes exactly w x h.
//
// Both chroma planes of a prediction share every parameter, so one call does
// both: the loop over planes is inside the kernel.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/go-asmgen/asmgen/amd64"
	"github.com/go-asmgen/asmgen/arm64"
)

var osExit = os.Exit

var widths = []int{8, 4, 2}

func name(w int, avg bool) string {
	if avg {
		return fmt.Sprintf("chromaAvg%d", w)
	}
	return fmt.Sprintf("chroma%d", w)
}

// argNames are the arguments of every kernel: two pointers, a stride, two
// pointers, then integers.
var argNames = []string{"dst0", "dst1", "dstStride", "src0", "src1", "srcStride", "h", "planes", "wx", "wy0", "wy1"}

// function renders one kernel with its Go declaration as a comment.
func function(fn string, text fmt.Stringer) string {
	return fmt.Sprintf("// func %s(dst0, dst1 *byte, dstStride int, src0, src1 *byte, srcStride, h, planes, wx, wy0, wy1 int)\n%s\n", fn, text)
}

// ---------------------------------------------------------------- amd64

var sig86 = amd64.Layout(argNames,
	[]amd64.Type{amd64.Ptr, amd64.Ptr, amd64.Int64, amd64.Ptr, amd64.Ptr, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64},
	nil, nil)

// loadH86 reads the row at SI and leaves its horizontal combination in X<d>.
func loadH86(b *amd64.Builder, w, d int) {
	switch w {
	case 8:
		b.VMOVQ(amd64.X1, "(SI)")
		b.VMOVQ(amd64.X2, "1(SI)")
	case 4:
		b.VMOVD(amd64.X1, "(SI)")
		b.VMOVD(amd64.X2, "1(SI)")
	default:
		b.Raw("MOVWLZX (SI), AX")
		b.VMOVD(amd64.X1, "AX")
		b.Raw("MOVWLZX 1(SI), AX")
		b.VMOVD(amd64.X2, "AX")
	}
	b.VPUNPCKLBW(amd64.X1, amd64.X1, amd64.X2)
	b.VPMADDUBSW(amd64.XReg(d), amd64.X1, amd64.X6)
}

// broadcast86 copies the low half of AX into every 16-bit lane of x.
func broadcast86(b *amd64.Builder, x amd64.XReg) {
	b.VMOVD(x, "AX")
	b.VPBROADCASTWReg(x, x)
}

func kernel86(w int, avg bool) string {
	fn := name(w, avg) + "AVX2"
	b := amd64.NewFuncFlags(fn, sig86, 0, "NOSPLIT")
	b.LoadArg("dst0", "DI")
	b.LoadArg("dst1", "R8")
	b.LoadArg("dstStride", "DX")
	b.LoadArg("src0", "SI")
	b.LoadArg("src1", "R9")
	b.LoadArg("srcStride", "BX")
	b.LoadArg("h", "R10")
	b.LoadArg("planes", "CX")
	b.LoadArg("wx", "AX")
	broadcast86(b, amd64.X6)
	b.LoadArg("wy0", "AX")
	broadcast86(b, amd64.X4)
	b.LoadArg("wy1", "AX")
	broadcast86(b, amd64.X7)
	b.Raw("MOVL $32, AX")
	broadcast86(b, amd64.X9)
	b.Label("plane")
	b.Raw("MOVQ R10, R11")
	loadH86(b, w, 0)
	b.Label("rows")
	b.Raw("ADDQ BX, SI")
	loadH86(b, w, 3)
	b.VPMULLW(amd64.X5, amd64.X0, amd64.X4)
	b.VPMULLW(amd64.X8, amd64.X3, amd64.X7)
	b.VPADDW(amd64.X5, amd64.X5, amd64.X8)
	b.VPADDW(amd64.X5, amd64.X5, amd64.X9)
	b.VPSRLW(amd64.X5, amd64.X5, 6)
	b.VPACKUSWB(amd64.X5, amd64.X5, amd64.X5)
	if avg {
		// (dst + p + 1) >> 1, 8-273: the second prediction of a bi-predicted block
		switch w {
		case 8:
			b.VMOVQ(amd64.X8, "(DI)")
		case 4:
			b.VMOVD(amd64.X8, "(DI)")
		default:
			b.Raw("MOVWLZX (DI), AX")
			b.VMOVD(amd64.X8, "AX")
		}
		b.VPAVGB(amd64.X5, amd64.X5, amd64.X8)
	}
	switch w {
	case 8:
		b.VMOVQStore("(DI)", amd64.X5)
	case 4:
		b.VMOVDStore("(DI)", amd64.X5)
	default:
		b.VPEXTRWStore("(DI)", amd64.X5, 0)
	}
	b.Raw("ADDQ DX, DI")
	b.VMOVDQA(amd64.X0, amd64.X3)
	b.Raw("DECQ R11")
	b.Raw("JNZ rows")
	b.Raw("DECQ CX")
	b.Raw("JZ done")
	b.Raw("MOVQ R8, DI")
	b.Raw("MOVQ R9, SI")
	b.Raw("JMP plane")
	b.Label("done")
	b.VZEROUPPER()
	b.Ret()
	return function(fn, b.Func())
}

// ---------------------------------------------------------------- arm64

var sig64 = arm64.Layout(argNames,
	[]arm64.Type{arm64.Ptr, arm64.Ptr, arm64.Int64, arm64.Ptr, arm64.Ptr, arm64.Int64, arm64.Int64, arm64.Int64, arm64.Int64, arm64.Int64, arm64.Int64},
	nil, nil)

// loadH64 reads the row at R2 and leaves its horizontal combination in V<d>.
func loadH64(b *arm64.Builder, w, d int) {
	switch w {
	case 8:
		b.VLD1x8B(1, "R2")
		b.Raw("ADD $1, R2, R6")
		b.VLD1x8B(2, "R6")
	case 4:
		b.Raw("MOVWU (R2), R7")
		b.VMOVInsS(1, 0, "R7")
		b.Raw("MOVWU 1(R2), R7")
		b.VMOVInsS(2, 0, "R7")
	default:
		b.Raw("MOVHU (R2), R7")
		b.VMOVInsH(1, 0, "R7")
		b.Raw("MOVHU 1(R2), R7")
		b.VMOVInsH(2, 0, "R7")
	}
	b.VUMULL8H(d, 1, 20)
	b.VUMLAL8H(d, 2, 21)
}

func kernel64(w int, avg bool) string {
	fn := name(w, avg) + "NEON"
	b := arm64.NewFuncFlags(fn, sig64, 0, "NOSPLIT")
	b.LoadArg("dst0", "R0")
	b.LoadArg("dst1", "R8")
	b.LoadArg("dstStride", "R1")
	b.LoadArg("src0", "R2")
	b.LoadArg("src1", "R9")
	b.LoadArg("srcStride", "R3")
	b.LoadArg("h", "R10")
	b.LoadArg("planes", "R4")
	b.LoadArg("wx", "R5")
	b.Raw("AND $255, R5, R12")
	b.Raw("LSR $8, R5, R13")
	b.VDUP8B(20, "R12")
	b.VDUP8B(21, "R13")
	b.LoadArg("wy0", "R12")
	b.VDUP8H(22, "R12")
	b.LoadArg("wy1", "R12")
	b.VDUP8H(23, "R12")
	b.Label("plane")
	b.Raw("MOVD R10, R11")
	loadH64(b, w, 0)
	b.Label("rows")
	b.Raw("ADD R3, R2, R2")
	loadH64(b, w, 3)
	b.VMUL8H(5, 0, 22)
	b.VMLA8H(5, 3, 23)
	b.VSRSHR8H(5, 5, 6)
	b.VXTN8B(5, 5)
	if avg {
		// (dst + p + 1) >> 1, 8-273: the second prediction of a bi-predicted block
		switch w {
		case 8:
			b.VLD1x8B(6, "R0")
		case 4:
			b.Raw("MOVWU (R0), R7")
			b.VMOVInsS(6, 0, "R7")
		default:
			b.Raw("MOVHU (R0), R7")
			b.VMOVInsH(6, 0, "R7")
		}
		b.VURHADD8B(5, 5, 6)
	}
	switch w {
	case 8:
		b.VST1x8B(5, "R0")
	case 4:
		b.VMOVExtS("R7", 5, 0)
		b.Raw("MOVW R7, (R0)")
	default:
		b.VMOVExtH("R7", 5, 0)
		b.Raw("MOVH R7, (R0)")
	}
	b.Raw("ADD R1, R0, R0")
	b.VORR16B(0, 3, 3)
	b.Raw("SUBS $1, R11, R11")
	b.Raw("BNE rows")
	b.Raw("SUBS $1, R4, R4")
	b.Raw("BEQ done")
	b.Raw("MOVD R8, R0")
	b.Raw("MOVD R9, R2")
	b.Raw("B plane")
	b.Label("done")
	b.Ret()
	return function(fn, b.Func())
}

// ---------------------------------------------------------------- files

// file renders the .s file of one architecture: every width, put then average.
func file(arch string, kernel func(w int, avg bool) string) string {
	var s strings.Builder
	s.WriteString("// Code generated by internal/genchroma; DO NOT EDIT.\n\n")
	s.WriteString("//go:build " + arch + " && !purego\n\n#include \"textflag.h\"\n\n")
	for _, avg := range []bool{false, true} {
		for _, w := range widths {
			s.WriteString(kernel(w, avg))
		}
	}
	return s.String()
}

func files() map[string]string {
	return map[string]string{
		"mc/chroma_amd64.s": file("amd64", kernel86),
		"mc/chroma_arm64.s": file("arm64", kernel64),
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
		fmt.Fprintln(os.Stderr, "genchroma:", err)
		osExit(1)
	}
}
