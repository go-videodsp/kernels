//go:build amd64 && !purego

#include "textflag.h"

// Wiener filter (AV1 7.17.4), AVX2, 16 samples at a time; the width is at least
// 16 and the end of a row is covered by a last block that starts at w-16 and so
// overlaps the previous one (it recomputes and rewrites the same values), so no
// access leaves the w+6 columns read, the w columns of tmp and the block.
//
// args layout (checked by TestArgsLayout): dst 0, dstStride 8 (bytes), src 16,
// srcStride 24 (bytes), tmp 32, w 40, h 48, hPair 56 (four int16 pairs, one per
// 8 bytes), vPair 88, shift0 120, shift1 128, rnd0 136, rnd1 144, lo 152,
// hi 160, maxV 168.
//
// Each pass is a sum of VPMADDWD: the samples (or rows) t and t+1 are
// interleaved word by word and multiplied by the pair (f[t], f[t+1]) in one
// instruction; the last pair is (f[6], 0). The sums are int32 (the filters sum
// to less than 2048 in absolute value, the samples are below 2^15). The pass
// then rounds (add 1<<(r-1), arithmetic shift), clamps and packs the two
// interleaved halves back into 16 words in order (VPACKSSDW and VPACKUSDW work
// per 128-bit lane, as VPUNPCK*WD does).
//
// Pass 1 (rows h+6, from src to tmp): Y8-Y11 the four pairs of the horizontal
// filter, Y12 rnd0, Y13 lo, Y14 hi, Y15 zero, X7 the shift count.
// Pass 2 (rows h, from tmp to dst): Y8-Y11 the pairs of the vertical filter,
// Y12 rnd1, Y13 maxV, Y15 zero, X7 the shift count.

// PAIRH(OFFSET_A, OFFSET_B, PAIR): Y4:Y5 += pair . (s[x+a], s[x+b])
#define PAIRH(A, B, P) \
	VMOVDQU A(R12), Y0; \
	VMOVDQU B(R12), Y1; \
	VPUNPCKLWD Y1, Y0, Y2; \
	VPUNPCKHWD Y1, Y0, Y3; \
	VPMADDWD P, Y2, Y2; \
	VPMADDWD P, Y3, Y3; \
	VPADDD Y2, Y4, Y4; \
	VPADDD Y3, Y5, Y5

// func wienerAVX2(a *wienerArgs)
TEXT ·wienerAVX2(SB), NOSPLIT, $0-8
	MOVQ a+0(FP), AX
	MOVQ 16(AX), SI    // src row
	MOVQ 24(AX), R10   // src stride, bytes
	MOVQ 32(AX), R8    // tmp row
	MOVQ 40(AX), BX    // w
	MOVQ 48(AX), CX
	ADDQ $6, CX        // rows of pass 1
	LEAQ -16(BX), R9   // x of the last block
	LEAQ (BX)(BX*1), R14 // tmp row, bytes
	VPBROADCASTD 56(AX), Y8
	VPBROADCASTD 64(AX), Y9
	VPBROADCASTD 72(AX), Y10
	VPBROADCASTD 80(AX), Y11
	VPBROADCASTD 136(AX), Y12
	VPBROADCASTD 152(AX), Y13
	VPBROADCASTD 160(AX), Y14
	VPXOR Y15, Y15, Y15
	VMOVQ 120(AX), X7
hrow:
	XORQ DX, DX
hblk:
	LEAQ (SI)(DX*2), R12
	VMOVDQU 0(R12), Y0
	VMOVDQU 2(R12), Y1
	VPUNPCKLWD Y1, Y0, Y2
	VPUNPCKHWD Y1, Y0, Y3
	VPMADDWD Y8, Y2, Y4
	VPMADDWD Y8, Y3, Y5
	PAIRH(4, 6, Y9)
	PAIRH(8, 10, Y10)
	VMOVDQU 12(R12), Y0
	VPUNPCKLWD Y15, Y0, Y2
	VPUNPCKHWD Y15, Y0, Y3
	VPMADDWD Y11, Y2, Y2
	VPMADDWD Y11, Y3, Y3
	VPADDD Y2, Y4, Y4
	VPADDD Y3, Y5, Y5
	VPADDD Y12, Y4, Y4
	VPADDD Y12, Y5, Y5
	VPSRAD X7, Y4, Y4
	VPSRAD X7, Y5, Y5
	VPMAXSD Y13, Y4, Y4
	VPMAXSD Y13, Y5, Y5
	VPMINSD Y14, Y4, Y4
	VPMINSD Y14, Y5, Y5
	VPACKSSDW Y5, Y4, Y4
	VMOVDQU Y4, (R8)(DX*2)
	CMPQ DX, R9
	JEQ hdone
	ADDQ $16, DX
	CMPQ DX, R9
	JLE hblk
	MOVQ R9, DX
	JMP hblk
hdone:
	ADDQ R10, SI
	ADDQ R14, R8
	DECQ CX
	JNZ hrow

	// Pass 2.
	MOVQ 0(AX), DI     // dst row
	MOVQ 8(AX), R13    // dst stride, bytes
	MOVQ 32(AX), R8    // tmp row
	MOVQ 48(AX), CX    // rows
	LEAQ (R14)(R14*2), SI // 3 tmp rows, bytes
	VPBROADCASTD 88(AX), Y8
	VPBROADCASTD 96(AX), Y9
	VPBROADCASTD 104(AX), Y10
	VPBROADCASTD 112(AX), Y11
	VPBROADCASTD 144(AX), Y12
	VPBROADCASTW 168(AX), Y13
	VMOVQ 128(AX), X7
vrow:
	XORQ DX, DX
vblk:
	LEAQ (R8)(DX*2), R12
	LEAQ (R12)(R14*4), R11
	VMOVDQU (R12), Y0
	VMOVDQU (R12)(R14*1), Y1
	VPUNPCKLWD Y1, Y0, Y2
	VPUNPCKHWD Y1, Y0, Y3
	VPMADDWD Y8, Y2, Y4
	VPMADDWD Y8, Y3, Y5
	VMOVDQU (R12)(R14*2), Y0
	VMOVDQU (R12)(SI*1), Y1
	VPUNPCKLWD Y1, Y0, Y2
	VPUNPCKHWD Y1, Y0, Y3
	VPMADDWD Y9, Y2, Y2
	VPMADDWD Y9, Y3, Y3
	VPADDD Y2, Y4, Y4
	VPADDD Y3, Y5, Y5
	VMOVDQU (R11), Y0
	VMOVDQU (R11)(R14*1), Y1
	VPUNPCKLWD Y1, Y0, Y2
	VPUNPCKHWD Y1, Y0, Y3
	VPMADDWD Y10, Y2, Y2
	VPMADDWD Y10, Y3, Y3
	VPADDD Y2, Y4, Y4
	VPADDD Y3, Y5, Y5
	VMOVDQU (R11)(R14*2), Y0
	VPUNPCKLWD Y15, Y0, Y2
	VPUNPCKHWD Y15, Y0, Y3
	VPMADDWD Y11, Y2, Y2
	VPMADDWD Y11, Y3, Y3
	VPADDD Y2, Y4, Y4
	VPADDD Y3, Y5, Y5
	VPADDD Y12, Y4, Y4
	VPADDD Y12, Y5, Y5
	VPSRAD X7, Y4, Y4
	VPSRAD X7, Y5, Y5
	VPACKUSDW Y5, Y4, Y4
	VPMINUW Y13, Y4, Y4
	VMOVDQU Y4, (DI)(DX*2)
	CMPQ DX, R9
	JEQ vdone
	ADDQ $16, DX
	CMPQ DX, R9
	JLE vblk
	MOVQ R9, DX
	JMP vblk
vdone:
	ADDQ R13, DI
	ADDQ R14, R8
	DECQ CX
	JNZ vrow
	VZEROUPPER
	RET
