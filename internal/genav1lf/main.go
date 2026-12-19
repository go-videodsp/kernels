// Command genav1lf writes the AVX2 and NEON assembly of the AV1 deblocking
// filter (package lf: lf/av1_amd64.s and lf/av1_arm64.s).
//
// Run from the repository root: go run ./internal/genav1lf
//
// The kernels are written from the AV1 specification, section 7.14.6 (sample
// filtering, narrow filter, wide filter), not from any SIMD code. One call
// filters eight lines of an edge, one line per 16-bit lane; the fourteen
// samples p6..p0, q0..q6 of every line arrive as fourteen vectors (av1Rows in
// lf/av1_ref.go), the filtered samples leave in a second array.
//
//   - |a - b| is max - min; "x <= t" is min(x, t) == x, so every mask is an
//     unsigned minimum and an equality, and nothing here needs a saturating or
//     a signed compare. 2 * |p0 - q0| + |p1 - q1| / 2 is at most 10237 for
//     12-bit samples: no lane wraps.
//   - The narrow filter runs in signed 16-bit lanes (samples minus the offset
//     1 << (bitDepth-1)), clamped with signed minimum and maximum. The
//     arithmetic shifts are the specification's shifts of negative numbers.
//   - The wide filters keep two running sums, the window of 2n+1 samples and
//     the window of 2*n2+1 samples that counts twice; one step of the output
//     index removes the sample that leaves each window and adds the one that
//     enters (indices clamped as the specification clamps them). A sum is at
//     most 16 * 4095, it fits a lane.
//   - The three kinds of output (narrow, wide of 8, wide of 16) replace the
//     lines their masks select, with a byte blend; all three read the
//     unfiltered samples.
//
// The two architectures share one description of the algorithm: the methods of
// emitter are the vector operations, each spelled once per architecture.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

var osExit = os.Exit

// Field offsets of av1Params (lf/av1_ref.go).
const (
	fLimit  = 8
	fBlimit = 16
	fThresh = 24
	fOne    = 32
	fOff    = 40
)

type emitter struct {
	b       strings.Builder
	neon    bool
	written [14]bool
}

func (e *emitter) f(format string, args ...any) { fmt.Fprintf(&e.b, "\t"+format+"\n", args...) }

// r is the name of work register n; on arm64 the work registers follow the
// fourteen that hold the samples.
func (e *emitter) r(n int) string {
	if e.neon {
		return fmt.Sprintf("V%d.H8", 14+n)
	}
	return fmt.Sprintf("X%d", n)
}

// rb is a work register seen as bytes (arm64 logic operations).
func (e *emitter) rb(n int) string { return fmt.Sprintf("V%d.B16", 14+n) }

// tap is the operand of sample k of the input: a memory operand on amd64, a
// register on arm64.
func (e *emitter) tap(k int) string {
	if e.neon {
		return fmt.Sprintf("V%d.H8", k)
	}
	return fmt.Sprintf("%d(AX)", 16*k)
}

func (e *emitter) ld(d, k int) {
	if e.neon {
		e.f("VMOV V%d.B16, %s", k, e.rb(d))
	} else {
		e.f("VMOVDQU %s, %s", e.tap(k), e.r(d))
	}
}

// ldo loads row k of the output written so far.
func (e *emitter) ldo(d, k int) {
	if e.neon {
		e.f("ADD $%d, R1, R3", 16*k)
		e.f("VLD1 (R3), [%s]", e.r(d))
	} else {
		e.f("VMOVDQU %d(BX), %s", 16*k, e.r(d))
	}
}

func (e *emitter) sto(d, k int) {
	if e.neon {
		e.f("ADD $%d, R1, R3", 16*k)
		e.f("VST1 [%s], (R3)", e.r(d))
	} else {
		e.f("VMOVDQU %s, %d(BX)", e.r(d), 16*k)
	}
	e.written[k] = true
}

func (e *emitter) mov(d, a int) {
	if e.neon {
		e.f("VMOV %s, %s", e.rb(a), e.rb(d))
	} else {
		e.f("VMOVDQA %s, %s", e.r(a), e.r(d))
	}
}

// op3 emits "d = a op s" where s is an operand string.
func (e *emitter) op3(amd, arm string, d, a int, s string) {
	if e.neon {
		e.f("%s %s, %s, %s", arm, s, e.r(a), e.r(d))
	} else {
		e.f("%s %s, %s, %s", amd, s, e.r(a), e.r(d))
	}
}

// word3 emits an arm64 three-operand instruction that cmd/asm has no mnemonic
// for, from its encoding with the registers zero.
func (e *emitter) word3(base uint32, d, a, s int) {
	e.f("WORD $0x%08x // %s", base|uint32(14+s)<<16|uint32(14+a)<<5|uint32(14+d), "d=V"+fmt.Sprint(14+d))
}

func (e *emitter) add(d, a int, s string)  { e.op3("VPADDW", "VADD", d, a, s) }
func (e *emitter) sub(d, a int, s string)  { e.op3("VPSUBW", "VSUB", d, a, s) }
func (e *emitter) umax(d, a int, s string) { e.op3("VPMAXUW", "VUMAX", d, a, s) }
func (e *emitter) umin(d, a int, s string) { e.op3("VPMINUW", "VUMIN", d, a, s) }
func (e *emitter) eq(d, a int, s string)   { e.op3("VPCMPEQW", "VCMEQ", d, a, s) }

// smax and smin are the signed 16-bit lane maximum and minimum of registers.
func (e *emitter) smax(d, a, s int) {
	if e.neon {
		e.word3(0x4e606400, d, a, s)
	} else {
		e.f("VPMAXSW %s, %s, %s", e.r(s), e.r(a), e.r(d))
	}
}

func (e *emitter) smin(d, a, s int) {
	if e.neon {
		e.word3(0x4e606c00, d, a, s)
	} else {
		e.f("VPMINSW %s, %s, %s", e.r(s), e.r(a), e.r(d))
	}
}

func (e *emitter) and(d, a, s int) {
	if e.neon {
		e.f("VAND %s, %s, %s", e.rb(s), e.rb(a), e.rb(d))
	} else {
		e.f("VPAND %s, %s, %s", e.r(s), e.r(a), e.r(d))
	}
}

func (e *emitter) xor(d, a, s int) {
	if e.neon {
		e.f("VEOR %s, %s, %s", e.rb(s), e.rb(a), e.rb(d))
	} else {
		e.f("VPXOR %s, %s, %s", e.r(s), e.r(a), e.r(d))
	}
}

// andn is d = ^a & s.
func (e *emitter) andn(d, a, s int) {
	if e.neon {
		// BIC Vd, Vn, Vm = Vn & ^Vm
		e.f("WORD $0x%08x // BIC V%d, V%d, V%d", 0x4e601c00|uint32(14+a)<<16|uint32(14+s)<<5|uint32(14+d), 14+d, 14+s, 14+a)
	} else {
		e.f("VPANDN %s, %s, %s", e.r(s), e.r(a), e.r(d))
	}
}

func (e *emitter) srl(d, a, n int) {
	if e.neon {
		e.f("VUSHR $%d, %s, %s", n, e.r(a), e.r(d))
	} else {
		e.f("VPSRLW $%d, %s, %s", n, e.r(a), e.r(d))
	}
}

func (e *emitter) sra(d, a, n int) {
	if e.neon {
		e.f("VSSHR $%d, %s, %s", n, e.r(a), e.r(d))
	} else {
		e.f("VPSRAW $%d, %s, %s", n, e.r(a), e.r(d))
	}
}

// blend is d = sel ? v : d, lane by lane.
func (e *emitter) blend(d, v, sel int) {
	if e.neon {
		e.f("VBIT %s, %s, %s", e.rb(sel), e.rb(v), e.rb(d))
	} else {
		e.f("VPBLENDVB %s, %s, %s, %s", e.r(sel), e.r(v), e.r(d), e.r(d))
	}
}

// bcast broadcasts the 16-bit parameter at byte offset field.
func (e *emitter) bcast(d, field int) {
	if e.neon {
		e.f("MOVD %d(R2), R3", field)
		e.f("VDUP R3, %s", e.r(d))
	} else {
		e.f("VPBROADCASTW %d(CX), %s", field, e.r(d))
	}
}

func (e *emitter) imm(d, v int) {
	if e.neon {
		e.f("MOVD $%d, R3", v)
		e.f("VDUP R3, %s", e.r(d))
	} else {
		e.f("MOVL $%d, DX", v)
		e.f("VMOVD DX, %s", e.r(d))
		e.f("VPBROADCASTW %s, %s", e.r(d), e.r(d))
	}
}

func (e *emitter) ones(d int) { e.eq(d, d, e.r(d)) }

// ad is d = |tap ka - tap kb|, tmp is clobbered.
func (e *emitter) ad(d, ka, kb, tmp int) {
	if e.neon {
		e.f("VUMAX %s, %s, %s", e.tap(kb), e.tap(ka), e.r(d))
		e.f("VUMIN %s, %s, %s", e.tap(kb), e.tap(ka), e.r(tmp))
		e.f("VSUB %s, %s, %s", e.r(tmp), e.r(d), e.r(d))
		return
	}
	e.f("VMOVDQU %s, %s", e.tap(ka), e.r(d))
	e.f("VPMINUW %s, %s, %s", e.tap(kb), e.r(d), e.r(tmp))
	e.f("VPMAXUW %s, %s, %s", e.tap(kb), e.r(d), e.r(d))
	e.f("VPSUBW %s, %s, %s", e.r(tmp), e.r(d), e.r(d))
}

// Work registers.
const (
	rSelN = 0 // lanes the narrow filter writes
	rSel8 = 1 // lanes the wide filter of 8 writes (flat before the selection)
	rSelW = 2 // lanes the wide filter of 16 writes (flat2 before the selection)
	rNH   = 3 // lanes that are not high edge variance
	rT    = 13
)

// The sample k of the input is p(6-k) for k < 7 and q(k-7) otherwise.
func p(n int) int { return 6 - n }
func q(n int) int { return 7 + n }

const (
	kind4 = iota
	kind6
	kind8
	kind16
)

func clip(v, lo, hi int) int { return max(lo, min(hi, v)) }

// masks computes the lanes that are filtered at all (rSelN), flat (rSel8) and
// flat2 (rSelW), and the lanes without high edge variance (rNH).
func (e *emitter) masks(kind int) {
	// r4 = |p1-p0|, r5 = |q1-q0|, r6 = the limit accumulator.
	e.ad(4, p(1), p(0), rT)
	e.ad(5, q(1), q(0), rT)
	e.umax(6, 4, e.r(5))
	e.bcast(8, fThresh)
	e.umin(8, 8, e.r(6))
	e.eq(rNH, 8, e.r(6))
	e.mov(7, 6) // r7 = the flatness accumulator
	if kind >= kind6 {
		e.ad(4, p(2), p(1), rT)
		e.ad(5, q(2), q(1), rT)
		e.umax(6, 6, e.r(4))
		e.umax(6, 6, e.r(5))
		e.ad(4, p(2), p(0), rT)
		e.ad(5, q(2), q(0), rT)
		e.umax(7, 7, e.r(4))
		e.umax(7, 7, e.r(5))
	}
	if kind >= kind8 {
		e.ad(4, p(3), p(2), rT)
		e.ad(5, q(3), q(2), rT)
		e.umax(6, 6, e.r(4))
		e.umax(6, 6, e.r(5))
		e.ad(4, p(3), p(0), rT)
		e.ad(5, q(3), q(0), rT)
		e.umax(7, 7, e.r(4))
		e.umax(7, 7, e.r(5))
	}
	e.bcast(8, fLimit)
	e.umin(8, 8, e.r(6))
	e.eq(rSelN, 8, e.r(6))
	// 2 * |p0-q0| + |p1-q1| / 2 <= blimit
	e.ad(4, p(0), q(0), rT)
	e.add(4, 4, e.r(4))
	e.ad(5, p(1), q(1), rT)
	e.srl(5, 5, 1)
	e.add(4, 4, e.r(5))
	e.bcast(8, fBlimit)
	e.umin(8, 8, e.r(4))
	e.eq(8, 8, e.r(4))
	e.and(rSelN, rSelN, 8)
	if kind >= kind6 {
		e.bcast(9, fOne)
		e.umin(8, 9, e.r(7))
		e.eq(rSel8, 8, e.r(7))
	}
	if kind == kind16 {
		e.ad(6, p(4), p(0), rT)
		e.ad(5, q(4), q(0), rT)
		e.umax(6, 6, e.r(5))
		for _, n := range []int{5, 6} {
			e.ad(4, p(n), p(0), rT)
			e.umax(6, 6, e.r(4))
			e.ad(5, q(n), q(0), rT)
			e.umax(6, 6, e.r(5))
		}
		e.umin(8, 9, e.r(6))
		e.eq(rSelW, 8, e.r(6))
	}
	// Selections: the filtered lanes are split between the filters.
	switch kind {
	case kind6, kind8:
		e.and(4, rSelN, rSel8) // filtered and flat
		e.xor(rSelN, rSelN, 4) // filtered and not flat
		e.mov(rSel8, 4)
	case kind16:
		e.and(4, rSelN, rSel8)
		e.xor(rSelN, rSelN, 4)
		e.and(rSelW, rSelW, 4)
		e.xor(rSel8, 4, rSelW)
	}
}

// narrow computes the narrow filter (7.14.6.3) into r4..r7 (p1, p0, q0, q1)
// and writes rows p1..q1 of the output.
func (e *emitter) narrow() {
	e.ones(15)
	e.bcast(8, fOff)
	e.sub(9, 15, e.r(15)) // zero
	e.sub(9, 9, e.r(8))   // lo = -off
	e.imm(14, 1)
	e.sub(10, 8, e.r(14)) // hi = off - 1
	e.ld(4, p(1))
	e.sub(4, 4, e.r(8)) // ps1
	e.ld(5, p(0))
	e.sub(5, 5, e.r(8)) // ps0
	e.ld(6, q(0))
	e.sub(6, 6, e.r(8)) // qs0
	e.ld(7, q(1))
	e.sub(7, 7, e.r(8)) // qs1
	clipTo := func(d int) {
		e.smax(d, d, 9)
		e.smin(d, d, 10)
	}
	// filter = hev ? clip(ps1 - qs1) : 0
	e.sub(11, 4, e.r(7))
	clipTo(11)
	e.xor(12, rNH, 15) // hev
	e.and(11, 11, 12)
	// filter = clip(filter + 3 * (qs0 - ps0))
	e.sub(12, 6, e.r(5))
	e.add(13, 12, e.r(12))
	e.add(13, 13, e.r(12))
	e.add(11, 11, e.r(13))
	clipTo(11)
	// filter1 = clip(filter + 4) >> 3, filter2 = clip(filter + 3) >> 3
	e.imm(14, 4)
	e.add(12, 11, e.r(14))
	clipTo(12)
	e.sra(12, 12, 3) // filter1
	e.imm(14, 3)
	e.add(13, 11, e.r(14))
	clipTo(13)
	e.sra(13, 13, 3) // filter2
	// q0' = clip(qs0 - filter1) + off, p0' = clip(ps0 + filter2) + off
	e.sub(6, 6, e.r(12))
	clipTo(6)
	e.add(6, 6, e.r(8))
	e.add(5, 5, e.r(13))
	clipTo(5)
	e.add(5, 5, e.r(8))
	// filter = round2(filter1, 1), kept for the lanes without high variance
	e.imm(14, 1)
	e.add(12, 12, e.r(14))
	e.sra(12, 12, 1)
	e.and(12, 12, rNH)
	e.sub(7, 7, e.r(12))
	clipTo(7)
	e.add(7, 7, e.r(8))
	e.add(4, 4, e.r(12))
	clipTo(4)
	e.add(4, 4, e.r(8))
	// Blend into the output rows.
	for i, k := range []int{p(1), p(0), q(0), q(1)} {
		e.ld(11, k)
		e.blend(11, 4+i, rSelN)
		e.sto(11, k)
	}
}

// wide is the wide filter (7.14.6.4) of n, n2 and log2Size into the output
// rows of the lanes sel selects.
func (e *emitter) wide(n, n2, log2 int, sel int) {
	const a, b, t, x, rnd = 8, 9, 10, 11, 12
	tapAt := func(m int) string { return e.tap(7 + clip(m, -(n+1), n)) }
	e.imm(rnd, 1<<(log2-1))
	e.sumInit(a, -n, n, n, tapAt)
	e.sumInit(b, -n, n2, n, tapAt)
	for i := -n; i < n; i++ {
		e.add(t, a, e.r(b))
		e.add(t, t, e.r(rnd))
		e.srl(t, t, log2)
		k := 7 + i
		if e.written[k] {
			e.ldo(x, k)
		} else {
			e.ld(x, k)
		}
		e.blend(x, t, sel)
		e.sto(x, k)
		if i < n-1 {
			e.sub(a, a, tapAt(i-n))
			e.add(a, a, tapAt(i+n+1))
			e.sub(b, b, tapAt(i-n2))
			e.add(b, b, tapAt(i+n2+1))
		}
	}
}

// sumInit sets register d to the sum of the samples at i+j for j in
// [-half, half], where i is the first output index.
func (e *emitter) sumInit(d, i, half, n int, tapAt func(int) string) {
	first := true
	for j := -half; j <= half; j++ {
		if first {
			if e.neon {
				e.f("VMOV %s, %s", strings.Replace(tapAt(i+j), ".H8", ".B16", 1), e.rb(d))
			} else {
				e.f("VMOVDQU %s, %s", tapAt(i+j), e.r(d))
			}
			first = false
			continue
		}
		e.add(d, d, tapAt(i+j))
	}
}

var kindNames = []string{"K4", "K6", "K8", "K16"}

func (e *emitter) kernel(kind int) {
	e.written = [14]bool{}
	arch := "AVX2"
	if e.neon {
		arch = "NEON"
	}
	fmt.Fprintf(&e.b, "\n// func av1%s%s(in, out *av1Rows, p *av1Params)\n", kindNames[kind], arch)
	fmt.Fprintf(&e.b, "TEXT ·av1%s%s(SB), NOSPLIT, $0-24\n", kindNames[kind], arch)
	if e.neon {
		e.f("MOVD in+0(FP), R0")
		e.f("MOVD out+8(FP), R1")
		e.f("MOVD p+16(FP), R2")
		e.f("VLD1.P 64(R0), [V0.H8, V1.H8, V2.H8, V3.H8]")
		e.f("VLD1.P 64(R0), [V4.H8, V5.H8, V6.H8, V7.H8]")
		e.f("VLD1.P 64(R0), [V8.H8, V9.H8, V10.H8, V11.H8]")
		e.f("VLD1 (R0), [V12.H8, V13.H8]")
	} else {
		e.f("MOVQ in+0(FP), AX")
		e.f("MOVQ out+8(FP), BX")
		e.f("MOVQ p+16(FP), CX")
	}
	e.masks(kind)
	e.narrow()
	switch kind {
	case kind6:
		e.wide(2, 1, 3, rSel8)
	case kind8:
		e.wide(3, 0, 3, rSel8)
	case kind16:
		e.wide(3, 0, 3, rSel8)
		e.wide(6, 1, 4, rSelW)
	}
	e.f("RET")
}

func generate(neon bool) string {
	e := &emitter{neon: neon}
	tag := "amd64"
	title := "AVX2"
	if neon {
		tag, title = "arm64", "NEON"
	}
	fmt.Fprintf(&e.b, "// Code generated by internal/genav1lf; DO NOT EDIT.\n\n//go:build %s && !purego\n\n#include \"textflag.h\"\n\n", tag)
	fmt.Fprintf(&e.b, "// AV1 deblocking filter (7.14.6), %s: eight lines per call, see\n// internal/genav1lf for the description.\n", title)
	for k := kind4; k <= kind16; k++ {
		e.kernel(k)
	}
	return e.b.String()
}

func files() map[string]string {
	return map[string]string{
		"lf/av1_amd64.s": generate(false),
		"lf/av1_arm64.s": generate(true),
	}
}

func main() {
	root := "."
	if len(os.Args) > 1 {
		root = os.Args[1]
	}
	for name, content := range files() {
		if err := os.WriteFile(filepath.Join(root, name), []byte(content), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, "genav1lf:", err)
			osExit(1)
			return
		}
	}
}
