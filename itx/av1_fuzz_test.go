package itx

import (
	"encoding/binary"
	"testing"
)

// FuzzAV1Inverse2D: for any bytes read as coefficients (clamped to the
// Dequant range, as the decoder guarantees) and any shape, kind and bit depth
// the kernels either refuse or equal the spec transcription.
func FuzzAV1Inverse2D(f *testing.F) {
	f.Add(uint8(0), uint8(0), uint8(0), []byte{1, 0, 0, 0, 255, 255, 0, 0})
	f.Add(uint8(4), uint8(7), uint8(1), []byte{0xff, 0x7f, 0, 0, 0, 0x80, 0xff, 0xff})
	f.Add(uint8(8), uint8(2), uint8(1), []byte{9, 9, 9, 9, 7, 7, 7, 7, 1, 2, 3, 4})
	f.Fuzz(func(t *testing.T, shape, typ, bdSel uint8, data []byte) {
		txSz := int(shape) % TxSizesAll
		txType := int(typ) % TxTypes
		bd := 8
		if bdSel&1 == 1 {
			bd = 10
		}
		lw, lh := TxWidthLog2[txSz], TxHeightLog2[txSz]
		if lw > 4 || lh > 4 {
			return
		}
		n := 1 << (lw + lh)
		lim := int32(1) << (7 + bd)
		dq := make([]int32, n)
		for i := range dq {
			if len(data) >= 4*(i+1) {
				v := int32(binary.LittleEndian.Uint32(data[4*i:]))
				dq[i] = max(-lim, min(lim-1, v))
			}
		}
		want := make([]int32, n)
		Inverse2D(want, dq, txSz, txType, false, bd)
		got := make([]int32, n)
		if !AV1Inverse2D(got, dq, lw, lh, AV1Kind(rowKind[txType]), AV1Kind(colKind[txType]), int(TransformRowShift[txSz]), bd) {
			t.Fatal("refused a supported shape")
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("res[%d]=%d, oracle %d", i, got[i], want[i])
			}
		}
	})
}
