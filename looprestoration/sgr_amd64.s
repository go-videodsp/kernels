//go:build amd64 && !purego

#include "textflag.h"

// Self guided filter row kernels (AV1 7.17.3), AVX2, 8 int32 lanes. Every
// routine needs n >= 8 columns and handles the last partial chunk by
// recomputing the final 8 columns (c = n - 8): the outputs of a column do not
// depend on the outputs of another, so the overlap writes the same values and
// nothing is read or written past n (the Go wrapper checks the slices).
//
// vertArgs (checked by TestArgsLayout): vs 0, vq 8, src 16, stride 24 (bytes),
// n 32, span 40.
// abArgs: a 0, b 8, vs 16, vq 24, n 32, span 40, bd 48, bd2 56, rnd1 64,
// rnd2 72, nn 80, s 88, oneOverN 96.
// fArgs: f 0, src 8, a[3] 16, b[3] 40, n 64, sh 72, rnd 80, w[6] int32 at 88.
// mixArgs: dst 0, src 8, fa 16, fb 24, n 32, wu 40, wa 48, wb 56, max 64,
// rnd 72.

// func vertAVX2(a *vertArgs)
TEXT ·vertAVX2(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 0(AX), DI
	MOVQ 8(AX), DX
	MOVQ 16(AX), SI
	MOVQ 24(AX), R8
	MOVQ 32(AX), BX
	MOVQ 40(AX), CX
	XORQ R9, R9

vloop:
	MOVQ BX, R10
	SUBQ R9, R10
	CMPQ R10, $8
	JGE  vfull
	MOVQ BX, R9
	SUBQ $8, R9

vfull:
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	LEAQ  (SI)(R9*2), R11
	MOVQ  CX, R12

vrow:
	VPMOVZXWD (R11), Y0
	VPADDD    Y0, Y2, Y2
	VPMULLD   Y0, Y0, Y1
	VPADDD    Y1, Y3, Y3
	ADDQ      R8, R11
	DECQ      R12
	JNZ       vrow
	VMOVDQU   Y2, (DI)(R9*4)
	VMOVDQU   Y3, (DX)(R9*4)
	ADDQ      $8, R9
	CMPQ      R9, BX
	JLT       vloop
	VZEROUPPER
	RET

// func abAVX2(a *abArgs)
//
// Y8 rnd1, Y9 rnd2, Y10 n, Y11 s, Y12 oneOverN, Y13 1<<19, Y14 1<<11,
// Y15 255. a2 = (z*256 + z/2) / (z+1) is a float32 division (all operands are
// below 2^24 and the quotient is at least 1/256 away from an integer, so the
// truncated quotient is exact: TestA2Float proves it for every z); z = 0 gives
// 0 instead of 1 and z = 255 gives 255 instead of 256, both corrected by the
// two compare masks.
TEXT ·abAVX2(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 0(AX), DI
	MOVQ 8(AX), DX
	MOVQ 16(AX), SI
	MOVQ 24(AX), R8
	MOVQ 32(AX), BX
	MOVQ 40(AX), CX
	VPBROADCASTD 64(AX), Y8
	VPBROADCASTD 72(AX), Y9
	VPBROADCASTD 80(AX), Y10
	VPBROADCASTD 88(AX), Y11
	VPBROADCASTD 96(AX), Y12
	MOVL $524288, R10
	MOVQ R10, X13
	VPBROADCASTD X13, Y13
	MOVL $2048, R10
	MOVQ R10, X14
	VPBROADCASTD X14, Y14
	MOVL $255, R10
	MOVQ R10, X15
	VPBROADCASTD X15, Y15
	XORQ R9, R9

aloop:
	MOVQ BX, R10
	SUBQ R9, R10
	CMPQ R10, $8
	JGE  afull
	MOVQ BX, R9
	SUBQ $8, R9

afull:
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	LEAQ  (SI)(R9*4), R11
	LEAQ  (R8)(R9*4), R13
	MOVQ  CX, R12

asum:
	VPADDD (R11), Y0, Y0
	VPADDD (R13), Y1, Y1
	ADDQ   $4, R11
	ADDQ   $4, R13
	DECQ   R12
	JNZ    asum
	VPADDD Y9, Y1, Y1
	VPSRLD 56(AX), Y1, Y1
	VPADDD Y8, Y0, Y2
	VPSRLD 48(AX), Y2, Y2
	VPMULLD Y10, Y1, Y1
	VPMULLD Y2, Y2, Y2
	VPSUBD Y2, Y1, Y1
	VPXOR  Y3, Y3, Y3
	VPMAXSD Y3, Y1, Y1
	VPMULLD Y11, Y1, Y1
	VPADDD Y13, Y1, Y1
	VPSRLD $20, Y1, Y1
	VPMINUD Y15, Y1, Y1
	VPSLLD $8, Y1, Y4
	VPSRLD $1, Y1, Y5
	VPADDD Y5, Y4, Y4
	VPCMPEQD Y6, Y6, Y6
	VPSRLD $31, Y6, Y6
	VPADDD Y6, Y1, Y5
	VCVTDQ2PS Y4, Y4
	VCVTDQ2PS Y5, Y5
	VDIVPS Y5, Y4, Y4
	VCVTTPS2DQ Y4, Y4
	VPCMPEQD Y3, Y1, Y5
	VPSUBD Y5, Y4, Y4
	VPCMPEQD Y15, Y1, Y5
	VPSUBD Y5, Y4, Y4
	VMOVDQU Y4, (DI)(R9*4)
	VPSLLD $8, Y6, Y5
	VPSUBD Y4, Y5, Y5
	VPMULLD Y0, Y5, Y5
	VPMULLD Y12, Y5, Y5
	VPADDD Y14, Y5, Y5
	VPSRLD $12, Y5, Y5
	VMOVDQU Y5, (DX)(R9*4)
	ADDQ   $8, R9
	CMPQ   R9, BX
	JLT    aloop
	VZEROUPPER
	RET

#define FROW(AOFF, BOFF, WS, WC) \
	MOVQ AOFF(AX), R10; \
	MOVQ BOFF(AX), R11; \
	VMOVDQU (R10)(R9*4), Y2; \
	VPADDD 8(R10)(R9*4), Y2, Y2; \
	VPMULLD WS, Y2, Y2; \
	VPADDD Y2, Y0, Y0; \
	VMOVDQU 4(R10)(R9*4), Y3; \
	VPMULLD WC, Y3, Y3; \
	VPADDD Y3, Y0, Y0; \
	VMOVDQU (R11)(R9*4), Y2; \
	VPADDD 8(R11)(R9*4), Y2, Y2; \
	VPMULLD WS, Y2, Y2; \
	VPADDD Y2, Y1, Y1; \
	VMOVDQU 4(R11)(R9*4), Y3; \
	VPMULLD WC, Y3, Y3; \
	VPADDD Y3, Y1, Y1

// func fAVX2(a *fArgs)
//
// Y8..Y13 the six weights, Y14 the rounding term.
TEXT ·fAVX2(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 0(AX), DI
	MOVQ 8(AX), SI
	MOVQ 64(AX), BX
	VPBROADCASTD 88(AX), Y8
	VPBROADCASTD 92(AX), Y9
	VPBROADCASTD 96(AX), Y10
	VPBROADCASTD 100(AX), Y11
	VPBROADCASTD 104(AX), Y12
	VPBROADCASTD 108(AX), Y13
	VPBROADCASTD 80(AX), Y14
	XORQ R9, R9

floop:
	MOVQ BX, R10
	SUBQ R9, R10
	CMPQ R10, $8
	JGE  ffull
	MOVQ BX, R9
	SUBQ $8, R9

ffull:
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	FROW(16, 40, Y8, Y9)
	FROW(24, 48, Y10, Y11)
	FROW(32, 56, Y12, Y13)
	VPMOVZXWD (SI)(R9*2), Y4
	VPMULLD Y4, Y0, Y0
	VPADDD  Y1, Y0, Y0
	VPADDD  Y14, Y0, Y0
	VPSRAD  72(AX), Y0, Y0
	VMOVDQU Y0, (DI)(R9*4)
	ADDQ    $8, R9
	CMPQ    R9, BX
	JLT     floop
	VZEROUPPER
	RET

// func mixAVX2(a *mixArgs)
//
// Y8 wu, Y9 wa, Y10 wb, Y11 max, Y12 rnd, Y13 zero.
TEXT ·mixAVX2(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 0(AX), DI
	MOVQ 8(AX), SI
	MOVQ 16(AX), R10
	MOVQ 24(AX), R11
	MOVQ 32(AX), BX
	VPBROADCASTD 40(AX), Y8
	VPBROADCASTD 48(AX), Y9
	VPBROADCASTD 56(AX), Y10
	VPBROADCASTD 64(AX), Y11
	VPBROADCASTD 72(AX), Y12
	VPXOR Y13, Y13, Y13
	XORQ R9, R9

mloop:
	MOVQ BX, R12
	SUBQ R9, R12
	CMPQ R12, $8
	JGE  mfull
	MOVQ BX, R9
	SUBQ $8, R9

mfull:
	VPMOVZXWD (SI)(R9*2), Y0
	VPSLLD  $4, Y0, Y0
	VPMULLD Y8, Y0, Y0
	VMOVDQU (R10)(R9*4), Y1
	VPMULLD Y9, Y1, Y1
	VPADDD  Y1, Y0, Y0
	VMOVDQU (R11)(R9*4), Y1
	VPMULLD Y10, Y1, Y1
	VPADDD  Y1, Y0, Y0
	VPADDD  Y12, Y0, Y0
	VPSRAD  $11, Y0, Y0
	VPMAXSD Y13, Y0, Y0
	VPMINSD Y11, Y0, Y0
	VPACKUSDW Y0, Y0, Y0
	VPERMQ  $0xD8, Y0, Y0
	VMOVDQU X0, (DI)(R9*2)
	ADDQ    $8, R9
	CMPQ    R9, BX
	JLT     mloop
	VZEROUPPER
	RET
