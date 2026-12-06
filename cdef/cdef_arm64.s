//go:build arm64 && !purego

#include "textflag.h"

// CDEF filter (AV1 7.15.3), NEON, one row of 8 sixteen-bit lanes at a time
// (a block of width 4 computes 8 lanes and stores 4: the tile is wide enough).
//
// args layout (checked by TestArgsLayout): dst 0, dstStride 8 (bytes), tile 16,
// h 24, w 32, off[12] 40 (byte offsets of the taps), priStr 136, secStr 144,
// priShift 152, secShift 160, wt[4] 168.
//
// V0 x, V1 sum, V2 max, V3 min, V4 tap, V5 unavailable mask, V6/V7/V8 scratch,
// V19 zero, V20 NA, V21 priStr, V23 secStr, V22 -priShift, V24 -secShift,
// V25..V28 the four weights, V18 the constant 8.
//
// A tap that is NA adds nothing to the sum (its constrain result is masked)
// and does not count in the maximum (it is replaced by 0); NA is the largest
// signed value so the minimum ignores it by itself.
// constrain(d) = clamp(d, -lim, lim), lim = max(0, thr - (|d| >> shift)).
// SSHL by a negative count is an arithmetic shift right; cmd/asm has no SSHL
// so it is a WORD: 0x4e604400 | Rm<<16 | Rn<<5 | Rd with Rn = Rd = V7.

#define TAP(OFF, W, THR, SSHLW) \
	MOVD OFF(R0), R10; \
	ADD R9, R10, R10; \
	VLD1 (R10), [V4.H8]; \
	VCMEQ V20.H8, V4.H8, V5.H8; \
	VSMIN V4.H8, V3.H8, V3.H8; \
	VBIC V5.B16, V4.B16, V6.B16; \
	VSMAX V6.H8, V2.H8, V2.H8; \
	VSUB V0.H8, V4.H8, V6.H8; \
	VABS V6.H8, V7.H8; \
	WORD $SSHLW; \
	VSUB V7.H8, THR.H8, V7.H8; \
	VSMAX V19.H8, V7.H8, V7.H8; \
	VNEG V7.H8, V8.H8; \
	VSMAX V8.H8, V6.H8, V6.H8; \
	VSMIN V7.H8, V6.H8, V6.H8; \
	VBIC V5.B16, V6.B16, V6.B16; \
	VMLA W.H8, V6.H8, V1.H8

// SSHL V7.8H, V7.8H, V22.8H and V24.8H
#define SSHL_PRI 0x4e7644e7
#define SSHL_SEC 0x4e7844e7

// func filterNEON(a *args)
TEXT ·filterNEON(SB), NOSPLIT, $0-8
	MOVD a+0(FP), R0
	MOVD 0(R0), R2   // dst
	MOVD 8(R0), R3   // dst stride, bytes
	MOVD 16(R0), R9  // tile origin
	MOVD 24(R0), R4  // h
	MOVD 32(R0), R5  // w
	VEOR V19.B16, V19.B16, V19.B16
	MOVD $0x7FFF, R6
	VDUP R6, V20.H8
	MOVD $8, R6
	VDUP R6, V18.H8
	MOVD 136(R0), R6
	VDUP R6, V21.H8
	MOVD 144(R0), R6
	VDUP R6, V23.H8
	MOVD 152(R0), R6
	NEG R6, R6
	VDUP R6, V22.H8
	MOVD 160(R0), R6
	NEG R6, R6
	VDUP R6, V24.H8
	MOVD 168(R0), R6
	VDUP R6, V25.H8
	MOVD 176(R0), R6
	VDUP R6, V26.H8
	MOVD 184(R0), R6
	VDUP R6, V27.H8
	MOVD 192(R0), R6
	VDUP R6, V28.H8
rows:
	VLD1 (R9), [V0.H8]
	VEOR V1.B16, V1.B16, V1.B16
	VMOV V0.B16, V2.B16
	VMOV V0.B16, V3.B16
	TAP(40, V25, V21, SSHL_PRI)
	TAP(48, V25, V21, SSHL_PRI)
	TAP(56, V26, V21, SSHL_PRI)
	TAP(64, V26, V21, SSHL_PRI)
	TAP(72, V27, V23, SSHL_SEC)
	TAP(80, V27, V23, SSHL_SEC)
	TAP(88, V27, V23, SSHL_SEC)
	TAP(96, V27, V23, SSHL_SEC)
	TAP(104, V28, V23, SSHL_SEC)
	TAP(112, V28, V23, SSHL_SEC)
	TAP(120, V28, V23, SSHL_SEC)
	TAP(128, V28, V23, SSHL_SEC)
	// out = clip(min, max, x + ((8 + sum - (sum < 0)) >> 4))
	VSSHR $15, V1.H8, V6.H8
	VADD V6.H8, V1.H8, V1.H8
	VADD V18.H8, V1.H8, V1.H8
	VSSHR $4, V1.H8, V1.H8
	VADD V0.H8, V1.H8, V1.H8
	VSMAX V3.H8, V1.H8, V1.H8
	VSMIN V2.H8, V1.H8, V1.H8
	CMP $4, R5
	BEQ store4
	VST1 [V1.H8], (R2)
	B next
store4:
	FMOVD F1, (R2)
next:
	ADD $32, R9
	ADD R3, R2
	SUBS $1, R4
	BNE rows
	RET
