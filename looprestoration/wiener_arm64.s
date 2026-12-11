//go:build arm64 && !purego

#include "textflag.h"

// Wiener filter (AV1 7.17.4), NEON, 8 samples at a time; the width is at least
// 8 and the end of a row is covered by a last block that starts at w-8 and so
// overlaps the previous one (it recomputes and rewrites the same values), so no
// access leaves the w+6 columns read, the w columns of tmp and the block.
//
// args layout (checked by TestArgsLayout): dst 0, dstStride 8 (bytes), src 16,
// srcStride 24 (bytes), tmp 32, w 40, h 48, shift0 120, shift1 128, rnd0 136,
// rnd1 144, lo 152, hi 160, maxV 168, hTap 176 (seven int64), vTap 232.
//
// Each pass is a sum of widening multiplies (SMULL/SMLAL and their "2" forms,
// which cmd/asm does not have: they are WORDs, 0x0e60c000 SMULL, 0x0e608000
// SMLAL, 0x4e... the upper half, | Rm<<16 | Rn<<5 | Rd) of the 8 samples (or
// rows) by the tap broadcast to a register: two int32 vectors of 4 lanes. The
// sums are int32 (the filters sum to less than 2048 in absolute value, the
// samples are below 2^15). The pass then rounds (add 1<<(r-1), SSHL by the
// negative count, a WORD 0x4ea04400 | Rm<<16 | Rn<<5 | Rd: an arithmetic shift
// right), clamps in 32 bits and keeps the low halfword of each lane (VUZP1),
// which is exact because the clamped values fit 16 bits.
//
// V16-V22 the seven taps (8H), V23 rounding, V24 lo (V27 zero in pass 2), V25
// hi (maxV in pass 2), V26 the negated shift count, V0 data, V4/V5 the sums.

#define SMULL(D, N, M)  WORD $(0x0e60c000 | (M<<16) | (N<<5) | D)
#define SMULL2(D, N, M) WORD $(0x4e60c000 | (M<<16) | (N<<5) | D)
#define SMLAL(D, N, M)  WORD $(0x0e608000 | (M<<16) | (N<<5) | D)
#define SMLAL2(D, N, M) WORD $(0x4e608000 | (M<<16) | (N<<5) | D)
#define SSHLS(D, M)     WORD $(0x4ea04400 | (M<<16) | (D<<5) | D)

// func wienerNEON(a *wienerArgs)
TEXT ·wienerNEON(SB), NOSPLIT, $0-8
	MOVD a+0(FP), R0
	MOVD 16(R0), R2    // src row
	MOVD 24(R0), R3    // src stride, bytes
	MOVD 32(R0), R4    // tmp row
	MOVD 40(R0), R10   // w
	MOVD 48(R0), R7
	ADD $6, R7, R7     // rows of pass 1
	SUB $8, R10, R9    // x of the last block
	LSL $1, R10, R14   // tmp row, bytes
	MOVD 176(R0), R6
	VDUP R6, V16.H8
	MOVD 184(R0), R6
	VDUP R6, V17.H8
	MOVD 192(R0), R6
	VDUP R6, V18.H8
	MOVD 200(R0), R6
	VDUP R6, V19.H8
	MOVD 208(R0), R6
	VDUP R6, V20.H8
	MOVD 216(R0), R6
	VDUP R6, V21.H8
	MOVD 224(R0), R6
	VDUP R6, V22.H8
	MOVD 136(R0), R6
	VDUP R6, V23.S4
	MOVD 152(R0), R6
	VDUP R6, V24.S4
	MOVD 160(R0), R6
	VDUP R6, V25.S4
	MOVD 120(R0), R6
	NEG R6, R6
	VDUP R6, V26.S4
hrow:
	MOVD ZR, R5
hblk:
	ADD R5<<1, R2, R12
	VLD1 (R12), [V0.H8]
	SMULL(4, 0, 16)
	SMULL2(5, 0, 16)
	ADD $2, R12, R13
	VLD1 (R13), [V0.H8]
	SMLAL(4, 0, 17)
	SMLAL2(5, 0, 17)
	ADD $4, R12, R13
	VLD1 (R13), [V0.H8]
	SMLAL(4, 0, 18)
	SMLAL2(5, 0, 18)
	ADD $6, R12, R13
	VLD1 (R13), [V0.H8]
	SMLAL(4, 0, 19)
	SMLAL2(5, 0, 19)
	ADD $8, R12, R13
	VLD1 (R13), [V0.H8]
	SMLAL(4, 0, 20)
	SMLAL2(5, 0, 20)
	ADD $10, R12, R13
	VLD1 (R13), [V0.H8]
	SMLAL(4, 0, 21)
	SMLAL2(5, 0, 21)
	ADD $12, R12, R13
	VLD1 (R13), [V0.H8]
	SMLAL(4, 0, 22)
	SMLAL2(5, 0, 22)
	VADD V23.S4, V4.S4, V4.S4
	VADD V23.S4, V5.S4, V5.S4
	SSHLS(4, 26)
	SSHLS(5, 26)
	VSMAX V24.S4, V4.S4, V4.S4
	VSMAX V24.S4, V5.S4, V5.S4
	VSMIN V25.S4, V4.S4, V4.S4
	VSMIN V25.S4, V5.S4, V5.S4
	VUZP1 V5.H8, V4.H8, V6.H8
	ADD R5<<1, R4, R8
	VST1 [V6.H8], (R8)
	CMP R9, R5
	BEQ hdone
	ADD $8, R5, R5
	CMP R9, R5
	BLE hblk
	MOVD R9, R5
	B hblk
hdone:
	ADD R3, R2, R2
	ADD R14, R4, R4
	SUBS $1, R7, R7
	BNE hrow

	// Pass 2.
	MOVD 0(R0), R1     // dst row
	MOVD 8(R0), R11    // dst stride, bytes
	MOVD 32(R0), R4    // tmp row
	MOVD 48(R0), R7    // rows
	MOVD 232(R0), R6
	VDUP R6, V16.H8
	MOVD 240(R0), R6
	VDUP R6, V17.H8
	MOVD 248(R0), R6
	VDUP R6, V18.H8
	MOVD 256(R0), R6
	VDUP R6, V19.H8
	MOVD 264(R0), R6
	VDUP R6, V20.H8
	MOVD 272(R0), R6
	VDUP R6, V21.H8
	MOVD 280(R0), R6
	VDUP R6, V22.H8
	MOVD 144(R0), R6
	VDUP R6, V23.S4
	VEOR V27.B16, V27.B16, V27.B16
	MOVD 168(R0), R6
	VDUP R6, V25.S4
	MOVD 128(R0), R6
	NEG R6, R6
	VDUP R6, V26.S4
vrow:
	MOVD ZR, R5
vblk:
	ADD R5<<1, R4, R12
	VLD1 (R12), [V0.H8]
	SMULL(4, 0, 16)
	SMULL2(5, 0, 16)
	ADD R14, R12, R12
	VLD1 (R12), [V0.H8]
	SMLAL(4, 0, 17)
	SMLAL2(5, 0, 17)
	ADD R14, R12, R12
	VLD1 (R12), [V0.H8]
	SMLAL(4, 0, 18)
	SMLAL2(5, 0, 18)
	ADD R14, R12, R12
	VLD1 (R12), [V0.H8]
	SMLAL(4, 0, 19)
	SMLAL2(5, 0, 19)
	ADD R14, R12, R12
	VLD1 (R12), [V0.H8]
	SMLAL(4, 0, 20)
	SMLAL2(5, 0, 20)
	ADD R14, R12, R12
	VLD1 (R12), [V0.H8]
	SMLAL(4, 0, 21)
	SMLAL2(5, 0, 21)
	ADD R14, R12, R12
	VLD1 (R12), [V0.H8]
	SMLAL(4, 0, 22)
	SMLAL2(5, 0, 22)
	VADD V23.S4, V4.S4, V4.S4
	VADD V23.S4, V5.S4, V5.S4
	SSHLS(4, 26)
	SSHLS(5, 26)
	VSMAX V27.S4, V4.S4, V4.S4
	VSMAX V27.S4, V5.S4, V5.S4
	VSMIN V25.S4, V4.S4, V4.S4
	VSMIN V25.S4, V5.S4, V5.S4
	VUZP1 V5.H8, V4.H8, V6.H8
	ADD R5<<1, R1, R8
	VST1 [V6.H8], (R8)
	CMP R9, R5
	BEQ vdone
	ADD $8, R5, R5
	CMP R9, R5
	BLE vblk
	MOVD R9, R5
	B vblk
vdone:
	ADD R11, R1, R1
	ADD R14, R4, R4
	SUBS $1, R7, R7
	BNE vrow
	RET
