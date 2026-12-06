//go:build amd64 && !purego

#include "textflag.h"

// CDEF filter (AV1 7.15.3), AVX2 instructions on 128-bit registers, one row of
// 8 sixteen-bit lanes at a time (a block of width 4 computes 8 lanes and
// stores 4: the tile is wide enough).
//
// args layout (checked by TestArgsLayout): dst 0, dstStride 8 (bytes), tile 16,
// h 24, w 32, off[12] 40 (byte offsets of the taps), vNA 200, vPri 216,
// vSec 232, vW 248 (four vectors), shift counts 312 (primary) and 328
// (secondary).
//
// X0 x, X1 sum, X2 max, X3 min, X4 tap, X5 unavailable mask, X6 X7 X12 scratch,
// X8 NA, X9 zero, X10 priStr, X11 secStr, X13 the constant 8.
//
// A tap that is NA adds nothing to the sum (its constrain result is masked)
// and does not count in the maximum (it is replaced by 0); NA is the largest
// signed value so the minimum ignores it by itself.
// constrain(d) = clamp(d, -lim, lim), lim = max(0, thr - (|d| >> shift)).

#define TAP(OFF, WOFF, THR, CNT) \
	MOVQ OFF(AX), R10; \
	VMOVDQU (SI)(R10*1), X4; \
	VPCMPEQW X8, X4, X5; \
	VPMINSW X4, X3, X3; \
	VPANDN X4, X5, X6; \
	VPMAXSW X6, X2, X2; \
	VPSUBW X0, X4, X6; \
	VPABSW X6, X7; \
	VPSRAW CNT(AX), X7, X7; \
	VPSUBW X7, THR, X7; \
	VPMAXSW X9, X7, X7; \
	VPSUBW X7, X9, X12; \
	VPMAXSW X12, X6, X6; \
	VPMINSW X7, X6, X6; \
	VPANDN X6, X5, X6; \
	VPMULLW WOFF(AX), X6, X6; \
	VPADDW X6, X1, X1

// func filterAVX2(a *args)
TEXT ·filterAVX2(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 0(AX), DI
	MOVQ 8(AX), DX
	MOVQ 16(AX), SI
	MOVQ 24(AX), CX
	MOVQ 32(AX), BX
	VPXOR X9, X9, X9
	VMOVDQU 200(AX), X8
	VMOVDQU 216(AX), X10
	VMOVDQU 232(AX), X11
	MOVL $8, R11
	VMOVD R11, X13
	VPBROADCASTW X13, X13
rows:
	VMOVDQU (SI), X0
	VPXOR X1, X1, X1
	VMOVDQA X0, X2
	VMOVDQA X0, X3
	TAP(40, 248, X10, 312)
	TAP(48, 248, X10, 312)
	TAP(56, 264, X10, 312)
	TAP(64, 264, X10, 312)
	TAP(72, 280, X11, 328)
	TAP(80, 280, X11, 328)
	TAP(88, 280, X11, 328)
	TAP(96, 280, X11, 328)
	TAP(104, 296, X11, 328)
	TAP(112, 296, X11, 328)
	TAP(120, 296, X11, 328)
	TAP(128, 296, X11, 328)
	// out = clip(min, max, x + ((8 + sum - (sum < 0)) >> 4))
	VPSRAW $15, X1, X6
	VPADDW X6, X1, X1
	VPADDW X13, X1, X1
	VPSRAW $4, X1, X1
	VPADDW X0, X1, X1
	VPMAXSW X3, X1, X1
	VPMINSW X2, X1, X1
	CMPQ BX, $4
	JEQ store4
	VMOVDQU X1, (DI)
	JMP next
store4:
	VMOVQ X1, (DI)
next:
	ADDQ $32, SI
	ADDQ DX, DI
	DECQ CX
	JNZ rows
	RET
