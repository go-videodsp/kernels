//go:build amd64 && !purego

#include "textflag.h"

// CDEF direction search (AV1 7.15.2), AVX2 instructions on 128-bit registers
// for the partial sums and on 256-bit ones for the costs.
//
// The 8x8 block is held as 8 rows of 8 int16 (X0..X7: sample >> shift, minus
// 128). The partial sums of a direction are an array of 15 entries, kept as two
// vectors (entries 0..7 and 8..15): a row added at offset i is the row shifted
// left by i lanes (low vector) and right by 8-i lanes (high vector), so the
// diagonal directions cost one shift pair per row. Directions 2 and 6 are the
// row sums (a tree of horizontal adds) and the column sums (the 8 rows added).
// Directions 1 and 3 add pair sums of each row, 5 and 7 add the sums of row
// pairs. The 16 vectors are parked in the frame, then squared and weighted
// with Cdef_Div_Table in int32 and reduced to the 8 costs by horizontal adds.
//
// func directionAVX2(src *uint16, stride, shift int, cost *[8]int32)

// A row r, shifted by I lanes, is added to the low vector LO and its overflow
// to the high vector HI (I in 1..7).
#define SH(R, I, LO, HI, T) \
	VPSLLDQ $(2*I), R, T; \
	VPADDW T, LO, LO; \
	VPSRLDQ $(16-2*I), R, T; \
	VPADDW T, HI, HI

// The same for a vector that has no sample above lane 3 (the high vector
// receives nothing before I = 5), low vector only.
#define SHL(R, I, LO, T) \
	VPSLLDQ $(2*I), R, T; \
	VPADDW T, LO, LO

// squared and weighted partial sums of direction D into Y(D), low and high.
#define COST(D, YD, WL, WH) \
	VPMOVSXWD (D*32)(SP), Y8; \
	VPMULLD Y8, Y8, Y8; \
	VPMULLD WL, Y8, Y8; \
	VPMOVSXWD (D*32+16)(SP), Y9; \
	VPMULLD Y9, Y9, Y9; \
	VPMULLD WH, Y9, Y9; \
	VPADDD Y9, Y8, YD

#define COSTLO(D, YD, WL) \
	VPMOVSXWD (D*32)(SP), Y8; \
	VPMULLD Y8, Y8, Y8; \
	VPMULLD WL, Y8, YD

TEXT ·directionAVX2(SB), NOSPLIT, $256-32
	MOVQ src+0(FP), SI
	MOVQ stride+8(FP), DX
	SHLQ $1, DX
	MOVQ shift+16(FP), CX
	MOVQ cost+24(FP), DI
	VMOVQ CX, X13
	MOVL $128, AX
	VMOVD AX, X14
	VPBROADCASTW X14, X14
	VMOVDQU (SI), X0
	ADDQ DX, SI
	VMOVDQU (SI), X1
	ADDQ DX, SI
	VMOVDQU (SI), X2
	ADDQ DX, SI
	VMOVDQU (SI), X3
	ADDQ DX, SI
	VMOVDQU (SI), X4
	ADDQ DX, SI
	VMOVDQU (SI), X5
	ADDQ DX, SI
	VMOVDQU (SI), X6
	ADDQ DX, SI
	VMOVDQU (SI), X7
	VPSRLW X13, X0, X0
	VPSRLW X13, X1, X1
	VPSRLW X13, X2, X2
	VPSRLW X13, X3, X3
	VPSRLW X13, X4, X4
	VPSRLW X13, X5, X5
	VPSRLW X13, X6, X6
	VPSRLW X13, X7, X7
	VPSUBW X14, X0, X0
	VPSUBW X14, X1, X1
	VPSUBW X14, X2, X2
	VPSUBW X14, X3, X3
	VPSUBW X14, X4, X4
	VPSUBW X14, X5, X5
	VPSUBW X14, X6, X6
	VPSUBW X14, X7, X7

	// direction 2: the sum of each row
	VPHADDW X1, X0, X8
	VPHADDW X3, X2, X9
	VPHADDW X5, X4, X10
	VPHADDW X7, X6, X11
	VPHADDW X9, X8, X8
	VPHADDW X11, X10, X10
	VPHADDW X10, X8, X8
	VMOVDQU X8, 64(SP)

	// direction 6: the sum of each column
	VPADDW X1, X0, X8
	VPADDW X3, X2, X9
	VPADDW X5, X4, X10
	VPADDW X7, X6, X11
	VPADDW X9, X8, X8
	VPADDW X11, X10, X10
	VPADDW X10, X8, X8
	VMOVDQU X8, 192(SP)

	// direction 0: row i added at offset i
	VMOVDQA X0, X8
	VPXOR X9, X9, X9
	SH(X1, 1, X8, X9, X10)
	SH(X2, 2, X8, X9, X10)
	SH(X3, 3, X8, X9, X10)
	SH(X4, 4, X8, X9, X10)
	SH(X5, 5, X8, X9, X10)
	SH(X6, 6, X8, X9, X10)
	SH(X7, 7, X8, X9, X10)
	VMOVDQU X8, 0(SP)
	VMOVDQU X9, 16(SP)

	// direction 4: the reversed row i added at offset i
	VPSHUFB rev<>(SB), X0, X8
	VPXOR X9, X9, X9
	VPSHUFB rev<>(SB), X1, X15
	SH(X15, 1, X8, X9, X10)
	VPSHUFB rev<>(SB), X2, X15
	SH(X15, 2, X8, X9, X10)
	VPSHUFB rev<>(SB), X3, X15
	SH(X15, 3, X8, X9, X10)
	VPSHUFB rev<>(SB), X4, X15
	SH(X15, 4, X8, X9, X10)
	VPSHUFB rev<>(SB), X5, X15
	SH(X15, 5, X8, X9, X10)
	VPSHUFB rev<>(SB), X6, X15
	SH(X15, 6, X8, X9, X10)
	VPSHUFB rev<>(SB), X7, X15
	SH(X15, 7, X8, X9, X10)
	VMOVDQU X8, 128(SP)
	VMOVDQU X9, 144(SP)

	// directions 1 and 3: the pair sums of row i (4 lanes) added at offset i,
	// as they are for 1 and reversed for 3.
	VPXOR X12, X12, X12
	VPHADDW X12, X0, X13
	VMOVDQA X13, X8
	VPXOR X9, X9, X9
	VPSHUFB rev4<>(SB), X13, X10
	VPXOR X11, X11, X11
	VPHADDW X12, X1, X13
	VPSHUFB rev4<>(SB), X13, X14
	SHL(X13, 1, X8, X15)
	SHL(X14, 1, X10, X15)
	VPHADDW X12, X2, X13
	VPSHUFB rev4<>(SB), X13, X14
	SHL(X13, 2, X8, X15)
	SHL(X14, 2, X10, X15)
	VPHADDW X12, X3, X13
	VPSHUFB rev4<>(SB), X13, X14
	SHL(X13, 3, X8, X15)
	SHL(X14, 3, X10, X15)
	VPHADDW X12, X4, X13
	VPSHUFB rev4<>(SB), X13, X14
	SHL(X13, 4, X8, X15)
	SHL(X14, 4, X10, X15)
	VPHADDW X12, X5, X13
	VPSHUFB rev4<>(SB), X13, X14
	SH(X13, 5, X8, X9, X15)
	SH(X14, 5, X10, X11, X15)
	VPHADDW X12, X6, X13
	VPSHUFB rev4<>(SB), X13, X14
	SH(X13, 6, X8, X9, X15)
	SH(X14, 6, X10, X11, X15)
	VPHADDW X12, X7, X13
	VPSHUFB rev4<>(SB), X13, X14
	SH(X13, 7, X8, X9, X15)
	SH(X14, 7, X10, X11, X15)
	VMOVDQU X8, 32(SP)
	VMOVDQU X9, 48(SP)
	VMOVDQU X10, 96(SP)
	VMOVDQU X11, 112(SP)

	// directions 5 and 7: the sums s0..s3 of the row pairs, added at offset
	// 3-m (5) and m (7).
	VPADDW X1, X0, X8
	VPADDW X3, X2, X9
	VPADDW X5, X4, X10
	VPADDW X7, X6, X11
	// 5: s3 + s2<<1 + s1<<2 + s0<<3
	VMOVDQA X11, X12
	VPXOR X13, X13, X13
	SH(X10, 1, X12, X13, X15)
	SH(X9, 2, X12, X13, X15)
	SH(X8, 3, X12, X13, X15)
	VMOVDQU X12, 160(SP)
	VMOVDQU X13, 176(SP)
	// 7: s0 + s1<<1 + s2<<2 + s3<<3
	VMOVDQA X8, X12
	VPXOR X13, X13, X13
	SH(X9, 1, X12, X13, X15)
	SH(X10, 2, X12, X13, X15)
	SH(X11, 3, X12, X13, X15)
	VMOVDQU X12, 224(SP)
	VMOVDQU X13, 240(SP)

	// squares, weights, sums
	COST(0, Y0, w04lo<>(SB), w04hi<>(SB))
	COST(1, Y1, woddlo<>(SB), woddhi<>(SB))
	COSTLO(2, Y2, w26<>(SB))
	COST(3, Y3, woddlo<>(SB), woddhi<>(SB))
	COST(4, Y4, w04lo<>(SB), w04hi<>(SB))
	COST(5, Y5, woddlo<>(SB), woddhi<>(SB))
	COSTLO(6, Y6, w26<>(SB))
	COST(7, Y7, woddlo<>(SB), woddhi<>(SB))
	VPHADDD Y1, Y0, Y8
	VPHADDD Y3, Y2, Y9
	VPHADDD Y9, Y8, Y8
	VPHADDD Y5, Y4, Y10
	VPHADDD Y7, Y6, Y11
	VPHADDD Y11, Y10, Y10
	VEXTRACTI128 $1, Y8, X11
	VPADDD X11, X8, X8
	VEXTRACTI128 $1, Y10, X11
	VPADDD X11, X10, X10
	VMOVDQU X8, 0(DI)
	VMOVDQU X10, 16(DI)
	VZEROUPPER
	RET

// lane k <- lane 7-k
DATA rev<>+0(SB)/8, $0x09080B0A0D0C0F0E
DATA rev<>+8(SB)/8, $0x0100030205040706
GLOBL rev<>(SB), RODATA|NOPTR, $16

// lane k <- lane 3-k for k < 4, zero above
DATA rev4<>+0(SB)/8, $0x0100030205040706
DATA rev4<>+8(SB)/8, $0x8080808080808080
GLOBL rev4<>(SB), RODATA|NOPTR, $16

// Cdef_Div_Table weights, by entry of the 15-entry array (16 with a 0).
// directions 2 and 6: 105 for the 8 entries
DATA w26<>+0(SB)/4, $105
DATA w26<>+4(SB)/4, $105
DATA w26<>+8(SB)/4, $105
DATA w26<>+12(SB)/4, $105
DATA w26<>+16(SB)/4, $105
DATA w26<>+20(SB)/4, $105
DATA w26<>+24(SB)/4, $105
DATA w26<>+28(SB)/4, $105
GLOBL w26<>(SB), RODATA|NOPTR, $32

// directions 0 and 4, entries 0..7 then 8..15
DATA w04lo<>+0(SB)/4, $840
DATA w04lo<>+4(SB)/4, $420
DATA w04lo<>+8(SB)/4, $280
DATA w04lo<>+12(SB)/4, $210
DATA w04lo<>+16(SB)/4, $168
DATA w04lo<>+20(SB)/4, $140
DATA w04lo<>+24(SB)/4, $120
DATA w04lo<>+28(SB)/4, $105
GLOBL w04lo<>(SB), RODATA|NOPTR, $32
DATA w04hi<>+0(SB)/4, $120
DATA w04hi<>+4(SB)/4, $140
DATA w04hi<>+8(SB)/4, $168
DATA w04hi<>+12(SB)/4, $210
DATA w04hi<>+16(SB)/4, $280
DATA w04hi<>+20(SB)/4, $420
DATA w04hi<>+24(SB)/4, $840
DATA w04hi<>+28(SB)/4, $0
GLOBL w04hi<>(SB), RODATA|NOPTR, $32

// odd directions, entries 0..7 then 8..15
DATA woddlo<>+0(SB)/4, $420
DATA woddlo<>+4(SB)/4, $210
DATA woddlo<>+8(SB)/4, $140
DATA woddlo<>+12(SB)/4, $105
DATA woddlo<>+16(SB)/4, $105
DATA woddlo<>+20(SB)/4, $105
DATA woddlo<>+24(SB)/4, $105
DATA woddlo<>+28(SB)/4, $105
GLOBL woddlo<>(SB), RODATA|NOPTR, $32
DATA woddhi<>+0(SB)/4, $140
DATA woddhi<>+4(SB)/4, $210
DATA woddhi<>+8(SB)/4, $420
DATA woddhi<>+12(SB)/4, $0
DATA woddhi<>+16(SB)/4, $0
DATA woddhi<>+20(SB)/4, $0
DATA woddhi<>+24(SB)/4, $0
DATA woddhi<>+28(SB)/4, $0
GLOBL woddhi<>(SB), RODATA|NOPTR, $32
