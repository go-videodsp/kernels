// Command genvp8mc writes the amd64 AVX2 assembly for the VP8 sub-pixel motion
// compensation (package mc, mc/vp8mc_amd64.s) and the Go declarations that go
// with it.
//
// Run from the repository root: go run ./internal/genvp8mc
//
// The kernels are written from the scalar specification, vp8_sixtap_predict*_c
// and vp8_bilinear_predict*_c of libvpx v1.17.0 (vp8/common/filter.c: a first
// pass over the rows the second pass needs into an intermediate block, rounding
// with 64 and shifting by 7, the six-tap pass clamping to 0..255; then a second
// pass over that block), not from any SIMD code. The instruction choice,
// VPMADDUBSW on byte pairs, is the one of vp8/common/x86/subpixel_ssse3.asm: the
// six taps are grouped as the pairs (0,5), (1,3) and (2,4), because the
// neighbouring pairs of the 4-tap-heavy VP8 kernels do not fit a signed 16-bit
// lane ((108,36) alone reaches 36720); the bilinear taps are one pair (0,1).
// The Go side proves, per kernel, that the saturating 16-bit partial sums
// cannot change the result.
//
// A kernel is one pass or the fusion of both, for a width of 4, 8 or 16 and a
// height of 1 to 16:
//
//   - H filters along the row: a load at the first tap of the pair and one at
//     the second are interleaved byte by byte (the pair VPMADDUBSW wants), the
//     products are summed in the order the proof assumes (pair 0 + pair 1, the
//     rounding constant 64, then pair 2), shifted right by 7 and packed to bytes
//     with unsigned saturation, which is the clamp.
//   - V is the same over the rows of a column: the loads are the rows of the
//     taps.
//   - HV runs H over the h + 5 (six-tap) or h + 1 (bilinear) rows the second
//     pass reads into a stack block of w-byte rows, then V over that block; the
//     intermediate never leaves the stack frame.
//
// Each kernel reads exactly the samples the taps of its outputs name and writes
// exactly the outputs.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// filter is a family of kernels: the pairs of tap indexes one VPMADDUBSW
// multiplies, and the number of rows (or columns) the taps reach beyond the
// block.
type filter struct {
	name  string
	pairs [][2]int
	extra int
}

var filters = []filter{
	{"SixTap", [][2]int{{0, 5}, {1, 3}, {2, 4}}, 5},
	{"Bil", [][2]int{{0, 1}}, 1},
}

// class is a width: the bytes of a row and the load that reads one.
type class struct {
	n    int
	load string
}

var classes = []class{{4, "VMOVD"}, {8, "VMOVQ"}, {16, "VMOVDQU"}}

// modes are the passes a kernel runs.
var modes = []string{"H", "V", "HV"}

// frame is the stack block of the intermediate of an HV kernel: 21 rows of 16.
const frame = 21 * 16

type gen struct {
	b strings.Builder
	f filter
	c class
}

func (g *gen) f1(format string, a ...any) { fmt.Fprintf(&g.b, "\t"+format+"\n", a...) }
func (g *gen) label(l string)             { fmt.Fprintf(&g.b, "%s:\n", l) }

// pass describes one pass over rows: the registers it reads, writes and counts
// with.
type pass struct {
	vertical  bool
	tapBase   int    // the first of the registers holding the tap pairs
	src       string // the row pointer, advanced by sstr per row
	sstr      string
	trip      string // three source strides (vertical)
	q         string // the fifth row (vertical)
	dst, dstr string
	cnt       string
}

// addr is the operand of tap k of the current output row.
func (g *gen) addr(p pass, k int) string {
	if !p.vertical {
		if k == 0 {
			return fmt.Sprintf("(%s)", p.src)
		}
		return fmt.Sprintf("%d(%s)", k, p.src)
	}
	return [6]string{
		fmt.Sprintf("(%s)", p.src),
		fmt.Sprintf("(%s)(%s*1)", p.src, p.sstr),
		fmt.Sprintf("(%s)(%s*2)", p.src, p.sstr),
		fmt.Sprintf("(%s)(%s*1)", p.src, p.trip),
		fmt.Sprintf("(%s)", p.q),
		fmt.Sprintf("(%s)(%s*1)", p.q, p.sstr),
	}[k]
}

// result is the register of the products of pair m: the low half in 7+2m, the
// high half (a 16-wide row only) in 8+2m.
func result(m, half int) string { return fmt.Sprintf("X%d", 7+2*m+half) }

// combine sums the products in the order the Go-side proof assumes and leaves
// the packed row in X7. X6 holds 64 in every word.
func (g *gen) combine() {
	halves := 1
	if g.c.n == 16 {
		halves = 2
	}
	for h := 0; h < halves; h++ {
		if len(g.f.pairs) == 1 {
			g.f1("VPADDSW X6, %s, %s", result(0, h), result(0, h))
		} else {
			g.f1("VPADDSW %s, %s, %s", result(1, h), result(0, h), result(0, h))
			g.f1("VPADDSW X6, %s, %s", result(0, h), result(0, h))
			g.f1("VPADDSW %s, %s, %s", result(2, h), result(0, h), result(0, h))
		}
		g.f1("VPSRAW $7, %s, %s", result(0, h), result(0, h))
	}
	if g.c.n == 16 {
		g.f1("VPACKUSWB X8, X7, X7")
	} else {
		g.f1("VPACKUSWB X7, X7, X7")
	}
}

// emit writes one pass as a loop over cnt rows.
func (g *gen) emit(p pass, lab string) {
	if p.vertical {
		g.f1("LEAQ (%s)(%s*2), %s", p.sstr, p.sstr, p.trip)
	}
	g.label(lab)
	if p.vertical {
		g.f1("LEAQ (%s)(%s*4), %s", p.src, p.sstr, p.q)
	}
	for m, pr := range g.f.pairs {
		g.f1("%s %s, X14", g.c.load, g.addr(p, pr[0]))
		g.f1("%s %s, X15", g.c.load, g.addr(p, pr[1]))
		g.f1("VPUNPCKLBW X15, X14, %s", result(m, 0))
		if g.c.n == 16 {
			g.f1("VPUNPCKHBW X15, X14, %s", result(m, 1))
		}
		for h := 0; h < 1+btoi(g.c.n == 16); h++ {
			g.f1("VPMADDUBSW X%d, %s, %s", p.tapBase+m, result(m, h), result(m, h))
		}
	}
	g.combine()
	switch g.c.n {
	case 4:
		g.f1("VMOVD X7, (%s)", p.dst)
	case 8:
		g.f1("VMOVQ X7, (%s)", p.dst)
	default:
		g.f1("VMOVDQU X7, (%s)", p.dst)
	}
	g.f1("ADDQ %s, %s", p.sstr, p.src)
	g.f1("ADDQ %s, %s", p.dstr, p.dst)
	g.f1("DECQ %s", p.cnt)
	g.f1("JNZ %s", lab)
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

const sig = "dst *byte, ds int, src *byte, ss int, hp, vp *[3]uint16, h int"

func kernelName(f filter, mode string, n int) string {
	return fmt.Sprintf("vp8%s%s%d", f.name, mode, n)
}

func (g *gen) kernel(mode string) string {
	g.b.Reset()
	name := kernelName(g.f, mode, g.c.n)
	locals := 0
	if mode == "HV" {
		locals = frame
	}
	fmt.Fprintf(&g.b, "// func %s(%s)\n", name, sig)
	fmt.Fprintf(&g.b, "TEXT ·%s(SB), NOSPLIT, $%d-56\n", name, locals)
	g.f1("MOVQ dst+0(FP), DI")
	g.f1("MOVQ ds+8(FP), R8")
	g.f1("MOVQ src+16(FP), SI")
	g.f1("MOVQ ss+24(FP), DX")
	g.f1("MOVQ hp+32(FP), AX")
	g.f1("MOVQ vp+40(FP), CX")
	g.f1("MOVQ h+48(FP), R10")
	g.f1("VMOVDQU vm8bias<>(SB), X6")
	for m := range g.f.pairs {
		if mode != "V" {
			g.f1("VPBROADCASTW %d(AX), X%d", 2*m, m)
		}
		if mode != "H" {
			g.f1("VPBROADCASTW %d(CX), X%d", 2*m, 3+m)
		}
	}
	switch mode {
	case "H":
		g.emit(pass{tapBase: 0, src: "SI", sstr: "DX", dst: "DI", dstr: "R8", cnt: "R10"}, "row")
	case "V":
		g.emit(pass{vertical: true, tapBase: 3, src: "SI", sstr: "DX", trip: "R9", q: "BX", dst: "DI", dstr: "R8", cnt: "R10"}, "row")
	default:
		g.f1("LEAQ 0(SP), R12")
		g.f1("MOVQ $%d, R13", g.c.n)
		g.f1("LEAQ %d(R10), R11", g.f.extra)
		g.emit(pass{tapBase: 0, src: "SI", sstr: "DX", dst: "R12", dstr: "R13", cnt: "R11"}, "hrow")
		g.f1("LEAQ 0(SP), R12")
		g.emit(pass{vertical: true, tapBase: 3, src: "R12", sstr: "R13", trip: "R9", q: "BX", dst: "DI", dstr: "R8", cnt: "R10"}, "vrow")
	}
	g.f1("VZEROUPPER")
	g.f1("RET")
	g.b.WriteString("\n")
	return g.b.String()
}

const header = "// Code generated by internal/genvp8mc; DO NOT EDIT.\n\n"

func generate() (string, string) {
	var s, t strings.Builder
	s.WriteString(header)
	s.WriteString("//go:build amd64 && !purego\n\n#include \"textflag.h\"\n\n")
	// Sixty-four in every 16-bit word: the rounding constant.
	for o := 0; o < 16; o += 8 {
		fmt.Fprintf(&s, "DATA vm8bias<>+%d(SB)/8, $0x%016x\n", o, uint64(64)*0x0001000100010001)
	}
	s.WriteString("GLOBL vm8bias<>(SB), RODATA|NOPTR, $16\n\n")

	t.WriteString(header)
	t.WriteString("//go:build amd64 && !purego\n\npackage mc\n\n")
	g := &gen{}
	for _, f := range filters {
		for _, mode := range modes {
			for _, c := range classes {
				g.f, g.c = f, c
				name := kernelName(f, mode, c.n)
				s.WriteString(g.kernel(mode))
				fmt.Fprintf(&t, "//go:noescape\nfunc %s(%s)\n\n", name, sig)
			}
		}
	}
	// The dispatch table: [filter][mode][class].
	t.WriteString("type vp8MCFunc func(dst *byte, ds int, src *byte, ss int, hp, vp *[3]uint16, h int)\n\n")
	t.WriteString("var vp8MCFuncs = [2][3][3]vp8MCFunc{\n")
	for _, f := range filters {
		t.WriteString("\t{\n")
		for _, mode := range modes {
			t.WriteString("\t\t{")
			for i, c := range classes {
				if i > 0 {
					t.WriteString(", ")
				}
				t.WriteString(kernelName(f, mode, c.n))
			}
			t.WriteString("},\n")
		}
		t.WriteString("\t},\n")
	}
	t.WriteString("}\n")
	return s.String(), t.String()
}

var osExit = os.Exit

// files maps each generated file, relative to the repository root, to its
// content.
func files() map[string]string {
	asm, decl := generate()
	return map[string]string{
		"mc/vp8mc_amd64.s":      asm,
		"mc/vp8mc_amd64_tab.go": decl,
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
		fmt.Fprintln(os.Stderr, "genvp8mc:", err)
		osExit(1)
	}
}
