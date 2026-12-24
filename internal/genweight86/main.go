// Command genweight86 writes the amd64 AVX2 assembly for H.264 weighted
// sample prediction (package mc: WeightUni and WeightBi) and the Go
// declarations that go with it.
//
// Run from the repository root: go run ./internal/genweight86
//
// The kernels are written from ITU-T H.264 (V16) (06/2026), clause 8.4.2.3.2,
// Equations 8-274 to 8-276, not from any decoder.
//
// Arithmetic:
//
//   - uni, Equations 8-274 and 8-275: with p in 0..255 and a weight in
//     -128..128, p*w + rnd lies in -32640..32704, and after the shift the
//     offset (-128..127) keeps the result in -32768..32767, so the whole
//     formula is exact in sixteen-bit lanes: PMULLW, PADDW rnd, PSRAW, PADDW
//     offset, then the unsigned saturating pack, which is the Clip1;
//   - bi, Equation 8-276: p0*w0 + p1*w1 needs seventeen bits, so the pair of
//     samples (p0, p1) is interleaved and multiplied by (w0, w1) with
//     PMADDWD into thirty-two-bit lanes. The offset o = (o0 + o1 + 1) >> 1 is
//     folded into the rounding constant, K = 2^logWD + (o << (logWD + 1)):
//     ((S + 2^logWD) >> (logWD + 1)) + o = (S + K) >> (logWD + 1) because
//     o << (logWD + 1) is a multiple of the divisor. The shifted value lies in
//     -32768..32767 (|S| <= 65280), so the signed pack to sixteen bits is
//     exact, then the unsigned pack clips.
//
// Rows are processed in groups that fill a vector: two rows of sixteen or
// eight samples, four rows of four (every supported height is a multiple of
// that), and a kernel reads and writes exactly the bytes of its block.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/go-asmgen/asmgen/amd64"
)

// gen writes one kernel at a time through the asmgen amd64 Builder b.
type gen struct {
	b *amd64.Builder
	w int // 4, 8 or 16
}

// rows is how many block rows one iteration handles.
func (g *gen) rows() int {
	switch g.w {
	case 16, 8:
		return 2
	}
	return 4
}

// gather loads the rows of the block at base (stride in reg) that one
// iteration handles, zero-extended to sixteen-bit lanes in Y(n), through
// scratch registers tmp (a pointer) and X(t).
func (g *gen) gather(n int, base, stride, tmp string, t int) {
	row0 := fmt.Sprintf("(%s)", base)
	row1 := fmt.Sprintf("(%s)(%s*1)", base, stride)
	x, y, xt := amd64.XReg(n), amd64.YReg(n), amd64.XReg(t)
	switch g.w {
	case 16:
		g.b.VPMOVZXBWMem(y, row0)
		g.b.VPMOVZXBWMem(amd64.YReg(t), row1)
	case 8:
		g.b.VMOVQ(x, row0)
		g.b.VPINSRQMem(x, x, row1, 1)
		g.b.VPMOVZXBW(y, x)
	default:
		g.b.VMOVD(x, row0)
		g.b.VPINSRDMem(x, x, row1, 1)
		g.b.Raw("LEAQ (%s)(%s*2), %s", base, stride, tmp)
		g.b.VMOVD(xt, fmt.Sprintf("(%s)", tmp))
		g.b.VPINSRDMem(xt, xt, fmt.Sprintf("(%s)(%s*1)", tmp, stride), 1)
		g.b.VPUNPCKLQDQ(x, x, xt)
		g.b.VPMOVZXBW(y, x)
	}
}

// scatter packs the sixteen-bit lanes (clipped to 0..255) and stores the rows
// to dst (stride DX). Width 16 has the two rows in Y0 and Y1; the others have
// all rows of the iteration in Y0.
func (g *gen) scatter() {
	x0, x1 := amd64.XReg(0), amd64.XReg(1)
	switch g.w {
	case 16:
		y2 := amd64.YReg(2)
		g.b.VPACKUSWB(y2, amd64.YReg(0), amd64.YReg(1))
		g.b.VPERMQ(0xD8, y2, y2)
		g.b.VMOVDQUStore("(DI)", amd64.XReg(2))
		g.b.VEXTRACTI128Store("(DI)(DX*1)", y2, 1)
	case 8:
		g.b.VEXTRACTI128(x1, amd64.YReg(0), 1)
		g.b.VPACKUSWB(x0, x0, x1)
		g.b.VMOVQStore("(DI)", x0)
		g.b.VPEXTRQStore("(DI)(DX*1)", x0, 1)
	default:
		g.b.VEXTRACTI128(x1, amd64.YReg(0), 1)
		g.b.VPACKUSWB(x0, x0, x1)
		g.b.VMOVDStore("(DI)", x0)
		g.b.VPEXTRDStore("(DI)(DX*1)", x0, 1)
		g.b.VPEXTRDStore("(R9)", x0, 2)
		g.b.VPEXTRDStore("(R9)(DX*1)", x0, 3)
	}
}

func (g *gen) advance(base, stride string) {
	switch g.rows() {
	case 2:
		g.b.Raw("LEAQ (%s)(%s*2), %s", base, stride, base)
	default:
		g.b.Raw("LEAQ (%s)(%s*4), %s", base, stride, base)
	}
}

func uniName(w int) string { return fmt.Sprintf("weightUni%d", w) }
func biName(w int) string  { return fmt.Sprintf("weightBi%d", w) }

var uniSig = amd64.Layout(
	[]string{"dst", "stride", "h", "weight", "rnd", "shift", "off"},
	[]amd64.Type{amd64.Ptr, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64},
	nil, nil)

var biSig = amd64.Layout(
	[]string{"dst", "dstStride", "src", "srcStride", "h", "wpair", "k", "shift"},
	[]amd64.Type{amd64.Ptr, amd64.Int64, amd64.Ptr, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64, amd64.Int64},
	nil, nil)

// broadcastW loads the argument name into every 16-bit lane of register n.
func (g *gen) broadcastW(name string, n int) {
	g.b.LoadArg(name, "AX")
	g.b.VMOVD(amd64.XReg(n), "AX")
	g.b.VPBROADCASTWReg(amd64.YReg(n), amd64.XReg(n))
}

// broadcastD is broadcastW for 32-bit lanes.
func (g *gen) broadcastD(name string, n int) {
	g.b.LoadArg(name, "AX")
	g.b.VMOVD(amd64.XReg(n), "AX")
	g.b.VPBROADCASTDReg(amd64.YReg(n), amd64.XReg(n))
}

func (g *gen) uni() string {
	g.b = amd64.NewFuncFlags(uniName(g.w), uniSig, 0, "NOSPLIT")
	g.b.LoadArg("dst", "DI")
	g.b.LoadArg("stride", "DX")
	g.b.LoadArg("h", "R8")
	g.broadcastW("weight", 10)
	g.broadcastW("rnd", 11)
	g.b.LoadArg("shift", "AX")
	g.b.VMOVQ(amd64.XReg(13), "AX")
	g.broadcastW("off", 12)
	g.b.Label("loop")
	g.gather(0, "DI", "DX", "R9", 1)
	last := 0
	if g.w == 16 {
		last = 1
	}
	for n := 0; n <= last; n++ {
		v := amd64.YReg(n)
		g.b.VPMULLW(v, v, amd64.YReg(10))
		g.b.VPADDW(v, v, amd64.YReg(11))
		g.b.VPSRAWReg(v, v, amd64.XReg(13))
		g.b.VPADDW(v, v, amd64.YReg(12))
	}
	g.scatter()
	g.advance("DI", "DX")
	g.b.Raw("SUBQ $%d, R8", g.rows())
	g.b.Raw("JNZ loop")
	g.b.VZEROUPPER()
	g.b.Ret()
	return fmt.Sprintf("// func %s(dst *byte, stride, h, weight, rnd, shift, off int)\n%s\n", uniName(g.w), g.b.Func().String())
}

func (g *gen) bi() string {
	g.b = amd64.NewFuncFlags(biName(g.w), biSig, 0, "NOSPLIT")
	g.b.LoadArg("dst", "DI")
	g.b.LoadArg("dstStride", "DX")
	g.b.LoadArg("src", "SI")
	g.b.LoadArg("srcStride", "CX")
	g.b.LoadArg("h", "R8")
	g.broadcastD("wpair", 10)
	g.broadcastD("k", 11)
	g.b.LoadArg("shift", "AX")
	g.b.VMOVQ(amd64.XReg(13), "AX")
	g.b.Label("loop")
	y0, y1, y2, y3 := amd64.YReg(0), amd64.YReg(1), amd64.YReg(2), amd64.YReg(3)
	// Rows of the iteration: width 16 is one row per pass of the body (the
	// two-row grouping gains nothing before the multiply), the others fill a
	// vector.
	if g.w == 16 {
		g.b.VPMOVZXBWMem(y0, "(DI)")
		g.b.VPMOVZXBWMem(y1, "(SI)")
	} else {
		g.gather(0, "DI", "DX", "R9", 4)
		g.gather(1, "SI", "CX", "R10", 4)
	}
	g.b.VPUNPCKLWD(y2, y0, y1)
	g.b.VPUNPCKHWD(y3, y0, y1)
	for _, v := range []amd64.YReg{y2, y3} {
		g.b.VPMADDWD(v, v, amd64.YReg(10))
		g.b.VPADDD(v, v, amd64.YReg(11))
		g.b.VPSRADReg(v, v, amd64.XReg(13))
	}
	g.b.VPACKSSDW(y0, y2, y3)
	if g.w == 16 {
		x0, x1 := amd64.XReg(0), amd64.XReg(1)
		g.b.VEXTRACTI128(x1, y0, 1)
		g.b.VPACKUSWB(x0, x0, x1)
		g.b.VMOVDQUStore("(DI)", x0)
		g.b.Raw("ADDQ DX, DI")
		g.b.Raw("ADDQ CX, SI")
		g.b.Raw("DECQ R8")
	} else {
		g.scatter()
		g.advance("DI", "DX")
		g.advance("SI", "CX")
		g.b.Raw("SUBQ $%d, R8", g.rows())
	}
	g.b.Raw("JNZ loop")
	g.b.VZEROUPPER()
	g.b.Ret()
	return fmt.Sprintf("// func %s(dst *byte, dstStride int, src *byte, srcStride, h, wpair, k, shift int)\n%s\n", biName(g.w), g.b.Func().String())
}

const header = "// Code generated by internal/genweight86; DO NOT EDIT.\n\n"

func generate() (string, string) {
	var s strings.Builder
	s.WriteString(header)
	s.WriteString("//go:build amd64 && !purego\n\n#include \"textflag.h\"\n\n")
	var t strings.Builder
	t.WriteString(header)
	t.WriteString("//go:build amd64 && !purego\n\npackage mc\n\n")
	for _, w := range []int{4, 8, 16} {
		g := &gen{w: w}
		s.WriteString(g.uni())
		s.WriteString(g.bi())
		fmt.Fprintf(&t, "//go:noescape\nfunc %s(dst *byte, stride, h, weight, rnd, shift, off int)\n\n", uniName(w))
		fmt.Fprintf(&t, "//go:noescape\nfunc %s(dst *byte, dstStride int, src *byte, srcStride, h, wpair, k, shift int)\n\n", biName(w))
	}
	return s.String(), strings.TrimRight(t.String(), "\n") + "\n"
}

var osExit = os.Exit

// files maps each generated file, relative to the repository root, to its
// content.
func files() map[string]string {
	asm, decl := generate()
	return map[string]string{
		"mc/weight_amd64.s":      asm,
		"mc/weight_amd64_tab.go": decl,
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
		fmt.Fprintln(os.Stderr, "genweight86:", err)
		osExit(1)
	}
}
