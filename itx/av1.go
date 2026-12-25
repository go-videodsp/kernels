package itx

//go:generate go run ../internal/genav1itx ..
//go:generate go run ../internal/genvp9itx ..

import (
	"math"
	"unsafe"

	"github.com/go-videodsp/kernels/internal/av1itx"
)

// AV1Kind selects the 1-D kernel of the AV1 inverse transform (7.13.2).
type AV1Kind uint8

const (
	// AV1DCT is the inverse DCT (7.13.2.3).
	AV1DCT AV1Kind = iota
	// AV1ADST is the inverse ADST of 4, 8 or 16 points (7.13.2.6-8).
	AV1ADST
	// AV1Identity is the inverse identity transform (7.13.2.15).
	AV1Identity
)

// AV1Inverse2D is the 2-D inverse transform of 7.13.3 for a block of
// 1<<log2W by 1<<log2H samples, each of log2W and log2H in 2..4, with the
// kernel rowKind along rows and colKind along columns. dq holds the
// dequantised coefficients, h rows of w entries; res receives the residual in
// the same layout, before the flips of 7.12.3. rowShift is
// Transform_Row_Shift of the transform size.
//
// It is bit-identical to the specification for every dq within
// [-2^(7+bitDepth), 2^(7+bitDepth)-1], the range Dequant produces (7.12.3), at
// bitDepth 8 and 10.
// It returns false, having written nothing, when it does not handle the call:
// a size outside 4..16, a bitDepth other than 8 or 10, a slice shorter than
// w*h, or a rowShift outside 0..2. Every combination of the three kernels at
// 4, 8 and 16 points is handled. The caller then runs its own portable path.
// It never panics and never allocates; dq and res may be the same slice.
//
// There is no lossless (Walsh-Hadamard) form: it stays with the caller.
func AV1Inverse2D(res, dq []int32, log2W, log2H int, rowKind, colKind AV1Kind, rowShift, bitDepth int) bool {
	if log2W < 2 || log2W > 4 || log2H < 2 || log2H > 4 ||
		rowKind > AV1Identity || colKind > AV1Identity ||
		rowShift < 0 || rowShift > 2 || (bitDepth != 8 && bitDepth != 10) {
		return false
	}
	w, h := 1<<log2W, 1<<log2H
	if len(res) < w*h || len(dq) < w*h {
		return false
	}
	rowR := uint(bitDepth + 8)
	colR := uint(max(bitDepth+6, 16))
	var work [256]int32
	var tmp [128]int32

	// Row pass: lanes are the h rows, points the w columns, so the block is
	// transposed to work[k*h+r] (point k of row r), scaled for 2:1 shapes.
	scale := log2W-log2H == 1 || log2H-log2W == 1
	for r := 0; r < h; r++ {
		src := dq[r*w : r*w+w]
		for k, v := range src {
			if scale {
				v = (v*2896 + 2048) >> 12
			}
			work[k*h+r] = v
		}
	}
	av1Pass(rowKind, log2W, &work[0], h*4, h, &tmp[0],
		-(1 << (rowR - 1)), 1<<(rowR-1)-1, (1<<uint(rowShift))>>1, rowShift,
		-(1 << (colR - 1)), 1<<(colR-1)-1)
	for r := 0; r < h; r++ {
		for k := 0; k < w; k++ {
			res[r*w+k] = work[k*h+r]
		}
	}
	// Column pass: lanes are the w columns, points the h rows, in place.
	av1Pass(colKind, log2H, &res[0], w*4, w, &tmp[0],
		-(1 << (colR - 1)), 1<<(colR-1)-1, 8, 4, math.MinInt32, math.MaxInt32)
	return true
}

var av1Progs [3][7]*av1itx.Prog

func init() {
	for k := av1itx.DCT; k <= av1itx.Ident; k++ {
		for n := 2; n <= 6; n++ {
			if p, ok := av1itx.Build(k, n); ok {
				av1Progs[k][n] = &p
			}
		}
	}
}

// av1PassRef is the portable 1-D pass: for each of the lanes (the columns of
// buf, 4 bytes apart) it gathers the 1<<n points (stride bytes apart), applies
// the transform with H clamped to [hlo, hhi], then stores
// clip(round2(x, shift), clo, chi). The assembly kernels are bit-identical.
func av1PassRef(k AV1Kind, n int, buf *int32, stride, lanes int, hlo, hhi, rnd, shift, clo, chi int) {
	n0 := 1 << n
	sw := stride / 4
	b := unsafe.Slice(buf, (n0-1)*sw+lanes)
	p := av1Progs[k][n]
	var t [16]int64
	for l := 0; l < lanes; l++ {
		for i := 0; i < n0; i++ {
			t[i] = int64(b[i*sw+l])
		}
		av1itx.Run(*p, t[:n0], int64(hlo), int64(hhi))
		for i := 0; i < n0; i++ {
			v := (t[i] + int64(rnd)) >> uint(shift)
			b[i*sw+l] = int32(min(max(v, int64(clo)), int64(chi)))
		}
	}
}
