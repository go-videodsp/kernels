package cdef

import (
	"fmt"

	"github.com/go-videodsp/kernels/internal/bounds"
)

// divTable is Cdef_Div_Table of 7.15.2 (cdef_find_dir_process).
var divTable = [9]int32{0, 840, 420, 280, 210, 168, 140, 120, 105}

// Direction is the direction search of the AV1 CDEF (AV1 Bitstream & Decoding
// Process Specification, clause 7.15.2, cdef_find_dir_process) for the 8x8
// block of 16-bit samples whose top left sample is src[off] and whose rows are
// stride samples apart. It returns the direction (0..7, the first one of
// maximal cost) and the variance of the block. bitDepth is 8, 10 or 12.
//
// Direction panics when bitDepth is not 8, 10 or 12, stride is below 8 or the
// 8x8 block does not fit in src. It does NOT check that the samples are below
// 1<<bitDepth, the caller guarantees it (the same contract as Filter): a
// larger sample gives an unspecified result, never an access outside the
// block. NEON on arm64, AVX2 on amd64, portable Go elsewhere and with the
// purego tag; the three agree for every valid block.
func Direction(src []uint16, off, stride, bitDepth int) (dir, variance int) {
	if bitDepth != 8 && bitDepth != 10 && bitDepth != 12 {
		panic(fmt.Sprintf("cdef: bit depth %d is not 8, 10 or 12", bitDepth))
	}
	if stride < 8 {
		panic(fmt.Sprintf("cdef: stride %d is smaller than the block width 8", stride))
	}
	if _, _, ok := bounds.Window(len(src), off, stride, 0, 7, 0, 7); !ok {
		panic(fmt.Sprintf("cdef: block does not fit: offset %d stride %d length %d", off, stride, len(src)))
	}
	var cost [8]int32
	directionCosts(src, off, stride, bitDepth-8, &cost)
	return pick(&cost)
}

// pick is the end of the process: the first direction of maximal cost (a block
// whose costs are all zero is direction 0) and the variance, the cost gap to
// the orthogonal direction.
func pick(cost *[8]int32) (dir, variance int) {
	best := int32(0)
	for d, c := range cost {
		if c > best {
			best, dir = c, d
		}
	}
	return dir, int(best-cost[(dir+4)&7]) >> 10
}

// directionCostsRef is the portable form: the partial sums of the 8 directions
// of the block (the sample minus 128 after the shift to 8 bits) and their
// cost, as the clause writes them.
func directionCostsRef(src []uint16, off, stride, shift int, cost *[8]int32) {
	var partial [8][15]int32
	for i := 0; i < 8; i++ {
		row := src[off+i*stride : off+i*stride+8]
		for j := 0; j < 8; j++ {
			x := int32(row[j]>>uint(shift)) - 128
			partial[0][i+j] += x
			partial[1][i+j/2] += x
			partial[2][i] += x
			partial[3][3+i-j/2] += x
			partial[4][7+i-j] += x
			partial[5][3-i/2+j] += x
			partial[6][j] += x
			partial[7][i/2+j] += x
		}
	}
	*cost = [8]int32{}
	for i := 0; i < 8; i++ {
		cost[2] += partial[2][i] * partial[2][i]
		cost[6] += partial[6][i] * partial[6][i]
	}
	cost[2] *= divTable[8]
	cost[6] *= divTable[8]
	for i := 0; i < 7; i++ {
		cost[0] += (partial[0][i]*partial[0][i] + partial[0][14-i]*partial[0][14-i]) * divTable[i+1]
		cost[4] += (partial[4][i]*partial[4][i] + partial[4][14-i]*partial[4][14-i]) * divTable[i+1]
	}
	cost[0] += partial[0][7] * partial[0][7] * divTable[8]
	cost[4] += partial[4][7] * partial[4][7] * divTable[8]
	for d := 1; d < 8; d += 2 {
		for i := 0; i < 5; i++ {
			cost[d] += partial[d][3+i] * partial[d][3+i]
		}
		cost[d] *= divTable[8]
		for i := 0; i < 3; i++ {
			cost[d] += (partial[d][i]*partial[d][i] + partial[d][10-i]*partial[d][10-i]) * divTable[2*i+2]
		}
	}
}
