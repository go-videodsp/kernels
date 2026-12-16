//go:build amd64 && !purego

package itx

import (
	"math/rand"
	"testing"

	"github.com/go-videodsp/kernels/cpu"
)

// Without AVX2 the dispatcher must run the portable passes (the assembly
// would raise SIGILL). Forced here by clearing the feature flag, so the
// fallback is exercised on hosts that have AVX2 too.
func TestAV1Inverse2DWithoutAVX2(t *testing.T) {
	old := cpu.HasAVX2
	cpu.HasAVX2 = false
	defer func() { cpu.HasAVX2 = old }()

	r := rand.New(rand.NewSource(7))
	handled := 0
	for txSz := 0; txSz < TxSizesAll; txSz++ {
		for txType := 0; txType < TxTypes; txType++ {
			for _, bd := range []int{8, 10} {
				for mode := 0; mode < 5; mode++ {
					dq := make([]int32, 1<<(TxWidthLog2[txSz]+TxHeightLog2[txSz]))
					fill(r, dq, bd, mode)
					got, want, ok := oracleCall(t, dq, txSz, txType, bd)
					if !ok {
						continue
					}
					handled++
					for i := range want {
						if got[i] != want[i] {
							t.Fatalf("txSz=%d txType=%d bd=%d mode=%d: res[%d]=%d, oracle %d", txSz, txType, bd, mode, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
	if handled == 0 {
		t.Fatal("no size was handled")
	}
}
