//go:build unix

package itx

import (
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
	"unsafe"
)

// guardedInt32 is guarded (see idct8_guard_test.go) viewed as n int32.
func guardedInt32(t *testing.T, n int, atEnd bool) []int32 {
	t.Helper()
	b := guarded(t, n*4, atEnd)
	return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), n)
}

// The inputs and outputs are placed so that they end (or start) exactly at a
// PROT_NONE page: a read or write outside the w*h footprint faults. Every
// lane count of both vector widths is covered by the sizes.
func TestAV1Inverse2DGuardPages(t *testing.T) {
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	r := rand.New(rand.NewSource(31))
	for _, atEnd := range []bool{true, false} {
		for lw := 2; lw <= 4; lw++ {
			for lh := 2; lh <= 4; lh++ {
				for k := AV1DCT; k <= AV1Identity; k++ {
					t.Run(fmt.Sprintf("end=%v/%dx%d/kind%d", atEnd, 1<<lw, 1<<lh, k), func(t *testing.T) {
						n := 1 << (lw + lh)
						dq := guardedInt32(t, n, atEnd)
						res := guardedInt32(t, n, atEnd)
						fill(r, dq, 8, 0)
						txSz, txType := -1, -1
						for s := 0; s < TxSizesAll; s++ {
							if TxWidthLog2[s] == lw && TxHeightLog2[s] == lh {
								txSz = s
							}
						}
						for tt := 0; tt < TxTypes; tt++ {
							if AV1Kind(rowKind[tt]) == k && AV1Kind(colKind[tt]) == k {
								txType = tt
								break
							}
						}
						if txSz < 0 || txType < 0 {
							t.Fatal("no oracle entry")
						}
						want := make([]int32, n)
						Inverse2D(want, dq, txSz, txType, false, 8)
						if !AV1Inverse2D(res, dq, lw, lh, k, k, int(TransformRowShift[txSz]), 8) {
							t.Fatal("refused")
						}
						for i := range want {
							if res[i] != want[i] {
								t.Fatalf("res[%d]=%d, want %d", i, res[i], want[i])
							}
						}
					})
				}
			}
		}
	}
}
