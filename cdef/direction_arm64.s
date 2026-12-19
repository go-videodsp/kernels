//go:build arm64 && !purego

#include "textflag.h"

// CDEF direction search (AV1 7.15.2), NEON.
//
// The 8x8 block is held as 8 rows of 8 int16 (V0..V7: sample >> shift, minus
// 128). The partial sums of a direction are an array of 15 entries, kept as two
// vectors (entries 0..7 and 8..15, in V16..V31, direction d in V(16+2d) and
// V(17+2d)): a row added at offset i is the row shifted by i lanes (EXT with a
// zero vector, once for each half), so the diagonal directions cost one shift
// pair per row. Directions 2 and 6 are the row sums (a tree of pairwise adds)
// and the column sums (the 8 rows added); 1 and 3 add pair sums of each row,
// 5 and 7 add the sums of row pairs. The partial sums are then squared (SMULL
// is a WORD: cmd/asm has no mnemonic), weighted with Cdef_Div_Table in int32
// and reduced to the 8 costs by pairwise adds.
//
// func directionNEON(src *uint16, stride, shift int, cost *[8]int32)

// USHL V<N>.8H, V<N>.8H, V11.8H (a negative count shifts right)
#define USH(N) WORD $(0x6e604400|(11<<16)|(N<<5)|N)

// SMULL V<D1>.4S, V<N>.4H, V<N>.4H and SMULL2 V<D2>.4S, V<N>.8H, V<N>.8H
#define SQ(N, D1, D2) \
	WORD $(0x0e60c000|(N<<16)|(N<<5)|D1); \
	WORD $(0x4e60c000|(N<<16)|(N<<5)|D2)

// A row R shifted by I lanes (I in 1..7) is added to LO and its overflow to
// HI. V9 is zero.
#define SH(R, I, LO, HI, T) \
	VEXT $(16-2*I), R.B16, V9.B16, T.B16; \
	VADD T.H8, LO.H8, LO.H8; \
	VEXT $(16-2*I), V9.B16, R.B16, T.B16; \
	VADD T.H8, HI.H8, HI.H8

#define REV(R, T) \
	VREV64 R.H8, T.H8; \
	VEXT $8, T.B16, T.B16, T.B16

// partial sums P (V16..) of an entry pair, squared and weighted: the four
// products of LO and HI with the four weights into V12 (all added).
#define COST(LO, HI, WA, WB, WC, WD, LON, HIN) \
	SQ(LON, 12, 13); \
	SQ(HIN, 14, 15); \
	VMUL WA.S4, V12.S4, V12.S4; \
	VMUL WB.S4, V13.S4, V13.S4; \
	VMUL WC.S4, V14.S4, V14.S4; \
	VMUL WD.S4, V15.S4, V15.S4; \
	VADD V13.S4, V12.S4, V12.S4; \
	VADD V15.S4, V14.S4, V14.S4; \
	VADD V14.S4, V12.S4, LO.S4

#define COSTLO(LO, LON) \
	SQ(LON, 12, 13); \
	VMUL V8.S4, V12.S4, V12.S4; \
	VMUL V8.S4, V13.S4, V13.S4; \
	VADD V13.S4, V12.S4, LO.S4

TEXT ·directionNEON(SB), NOSPLIT, $0-32
	MOVD src+0(FP), R0
	MOVD stride+8(FP), R1
	LSL $1, R1, R1
	MOVD shift+16(FP), R2
	MOVD cost+24(FP), R3
	VEOR V9.B16, V9.B16, V9.B16
	NEG R2, R2
	VDUP R2, V11.H8
	MOVD $128, R5
	VDUP R5, V10.H8
	VLD1 (R0), [V0.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V1.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V2.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V3.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V4.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V5.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V6.H8]
	ADD R1, R0, R0
	VLD1 (R0), [V7.H8]
	USH(0)
	USH(1)
	USH(2)
	USH(3)
	USH(4)
	USH(5)
	USH(6)
	USH(7)
	VSUB V10.H8, V0.H8, V0.H8
	VSUB V10.H8, V1.H8, V1.H8
	VSUB V10.H8, V2.H8, V2.H8
	VSUB V10.H8, V3.H8, V3.H8
	VSUB V10.H8, V4.H8, V4.H8
	VSUB V10.H8, V5.H8, V5.H8
	VSUB V10.H8, V6.H8, V6.H8
	VSUB V10.H8, V7.H8, V7.H8

	// direction 2: the sum of each row (V20)
	VADDP V1.H8, V0.H8, V12.H8
	VADDP V3.H8, V2.H8, V13.H8
	VADDP V5.H8, V4.H8, V14.H8
	VADDP V7.H8, V6.H8, V15.H8
	VADDP V13.H8, V12.H8, V12.H8
	VADDP V15.H8, V14.H8, V14.H8
	VADDP V14.H8, V12.H8, V20.H8

	// direction 6: the sum of each column (V28)
	VADD V1.H8, V0.H8, V12.H8
	VADD V3.H8, V2.H8, V13.H8
	VADD V5.H8, V4.H8, V14.H8
	VADD V7.H8, V6.H8, V15.H8
	VADD V13.H8, V12.H8, V12.H8
	VADD V15.H8, V14.H8, V14.H8
	VADD V14.H8, V12.H8, V28.H8

	// direction 0 (V16, V17): row i added at offset i
	VORR V0.B16, V0.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	SH(V1, 1, V16, V17, V8)
	SH(V2, 2, V16, V17, V8)
	SH(V3, 3, V16, V17, V8)
	SH(V4, 4, V16, V17, V8)
	SH(V5, 5, V16, V17, V8)
	SH(V6, 6, V16, V17, V8)
	SH(V7, 7, V16, V17, V8)

	// direction 4 (V24, V25): the reversed row i added at offset i
	REV(V0, V24)
	VEOR V25.B16, V25.B16, V25.B16
	REV(V1, V12)
	SH(V12, 1, V24, V25, V8)
	REV(V2, V12)
	SH(V12, 2, V24, V25, V8)
	REV(V3, V12)
	SH(V12, 3, V24, V25, V8)
	REV(V4, V12)
	SH(V12, 4, V24, V25, V8)
	REV(V5, V12)
	SH(V12, 5, V24, V25, V8)
	REV(V6, V12)
	SH(V12, 6, V24, V25, V8)
	REV(V7, V12)
	SH(V12, 7, V24, V25, V8)

	// directions 1 (V18, V19) and 3 (V22, V23): the pair sums of row i (4
	// lanes) added at offset i, as they are for 1 and reversed for 3.
	VADDP V9.H8, V0.H8, V12.H8
	VORR V12.B16, V12.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VREV64 V12.H4, V22.H4
	VEOR V23.B16, V23.B16, V23.B16
	VADDP V9.H8, V1.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 1, V18, V19, V8)
	SH(V13, 1, V22, V23, V8)
	VADDP V9.H8, V2.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 2, V18, V19, V8)
	SH(V13, 2, V22, V23, V8)
	VADDP V9.H8, V3.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 3, V18, V19, V8)
	SH(V13, 3, V22, V23, V8)
	VADDP V9.H8, V4.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 4, V18, V19, V8)
	SH(V13, 4, V22, V23, V8)
	VADDP V9.H8, V5.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 5, V18, V19, V8)
	SH(V13, 5, V22, V23, V8)
	VADDP V9.H8, V6.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 6, V18, V19, V8)
	SH(V13, 6, V22, V23, V8)
	VADDP V9.H8, V7.H8, V12.H8
	VREV64 V12.H4, V13.H4
	SH(V12, 7, V18, V19, V8)
	SH(V13, 7, V22, V23, V8)

	// directions 5 (V26, V27) and 7 (V30, V31): the sums s0..s3 of the row
	// pairs (V12..V15), added at offset 3-m (5) and m (7).
	VADD V1.H8, V0.H8, V12.H8
	VADD V3.H8, V2.H8, V13.H8
	VADD V5.H8, V4.H8, V14.H8
	VADD V7.H8, V6.H8, V15.H8
	VORR V15.B16, V15.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	SH(V14, 1, V26, V27, V8)
	SH(V13, 2, V26, V27, V8)
	SH(V12, 3, V26, V27, V8)
	VORR V12.B16, V12.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16
	SH(V13, 1, V30, V31, V8)
	SH(V14, 2, V30, V31, V8)
	SH(V15, 3, V30, V31, V8)

	// squares and weights: the weights in V0..V7 (V0..V3 for the directions
	// 0 and 4, V4..V7 for the odd ones) and V8 (105)
	MOVD $w04<>(SB), R4
	VLD1 (R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	MOVD $wodd<>(SB), R4
	VLD1 (R4), [V4.S4, V5.S4, V6.S4, V7.S4]
	MOVD $105, R5
	VDUP R5, V8.S4
	COST(V16, V17, V0, V1, V2, V3, 16, 17)
	COST(V18, V19, V4, V5, V6, V7, 18, 19)
	COSTLO(V20, 20)
	COST(V22, V23, V4, V5, V6, V7, 22, 23)
	COST(V24, V25, V0, V1, V2, V3, 24, 25)
	COST(V26, V27, V4, V5, V6, V7, 26, 27)
	COSTLO(V28, 28)
	COST(V30, V31, V4, V5, V6, V7, 30, 31)
	// costs of 0..3 are in V16, V18, V20, V22; of 4..7 in V24, V26, V28, V30
	VADDP V18.S4, V16.S4, V12.S4
	VADDP V22.S4, V20.S4, V13.S4
	VADDP V13.S4, V12.S4, V12.S4
	VADDP V26.S4, V24.S4, V14.S4
	VADDP V30.S4, V28.S4, V15.S4
	VADDP V15.S4, V14.S4, V14.S4
	VST1 [V12.S4], (R3)
	ADD $16, R3, R3
	VST1 [V14.S4], (R3)
	RET

// Cdef_Div_Table weights by entry of the 16-entry array: directions 0 and 4
DATA w04<>+0(SB)/4, $840
DATA w04<>+4(SB)/4, $420
DATA w04<>+8(SB)/4, $280
DATA w04<>+12(SB)/4, $210
DATA w04<>+16(SB)/4, $168
DATA w04<>+20(SB)/4, $140
DATA w04<>+24(SB)/4, $120
DATA w04<>+28(SB)/4, $105
DATA w04<>+32(SB)/4, $120
DATA w04<>+36(SB)/4, $140
DATA w04<>+40(SB)/4, $168
DATA w04<>+44(SB)/4, $210
DATA w04<>+48(SB)/4, $280
DATA w04<>+52(SB)/4, $420
DATA w04<>+56(SB)/4, $840
DATA w04<>+60(SB)/4, $0
GLOBL w04<>(SB), RODATA|NOPTR, $64

// the odd directions
DATA wodd<>+0(SB)/4, $420
DATA wodd<>+4(SB)/4, $210
DATA wodd<>+8(SB)/4, $140
DATA wodd<>+12(SB)/4, $105
DATA wodd<>+16(SB)/4, $105
DATA wodd<>+20(SB)/4, $105
DATA wodd<>+24(SB)/4, $105
DATA wodd<>+28(SB)/4, $105
DATA wodd<>+32(SB)/4, $140
DATA wodd<>+36(SB)/4, $210
DATA wodd<>+40(SB)/4, $420
DATA wodd<>+44(SB)/4, $0
DATA wodd<>+48(SB)/4, $0
DATA wodd<>+52(SB)/4, $0
DATA wodd<>+56(SB)/4, $0
DATA wodd<>+60(SB)/4, $0
GLOBL wodd<>(SB), RODATA|NOPTR, $64
