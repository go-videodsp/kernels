//go:build (amd64 || arm64) && !purego

package itx

import (
	"math/rand"
	"runtime"
	"testing"

	"github.com/go-videodsp/kernels/cpu"
)

// The four-lane kernels loop over lane groups; on AVX2 hosts the dispatch
// only reaches them with one group, so they are driven here with several and
// compared with the portable pass.
func TestAV1FourLaneKernelsManyGroups(t *testing.T) {
	if runtime.GOARCH == "amd64" && !cpu.HasAVX2 {
		t.Skip("no AVX2")
	}
	type fn func(buf *int32, stride, groups int, tmp *int32, hlo, hhi, rnd, shift, clo, chi int)
	kernels := map[[2]int]fn{
		{0, 4}: av1passDCT4L4, {0, 8}: av1passDCT8L4, {0, 16}: av1passDCT16L4,
		{1, 4}: av1passADST4L4, {1, 8}: av1passADST8L4, {1, 16}: av1passADST16L4,
		{2, 4}: av1passIdent4L4, {2, 8}: av1passIdent8L4, {2, 16}: av1passIdent16L4,
	}
	r := rand.New(rand.NewSource(5))
	for key, f := range kernels {
		k, pts := AV1Kind(key[0]), key[1]
		n := 2
		for 1<<n < pts {
			n++
		}
		for groups := 1; groups <= 4; groups++ {
			lanes := groups * 4
			got := make([]int32, pts*lanes)
			for i := range got {
				got[i] = int32(r.Intn(1<<16)) - 1<<15
			}
			want := append([]int32(nil), got...)
			var tmp [128]int32
			const lo, hi = -(1 << 17), 1<<17 - 1
			f(&got[0], lanes*4, groups, &tmp[0], lo, hi, 2, 2, -(1 << 15), 1<<15-1)
			av1PassRef(k, n, &want[0], lanes*4, lanes, lo, hi, 2, 2, -(1 << 15), 1<<15-1)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("kind %d %d points %d groups: [%d]=%d, want %d", k, pts, groups, i, got[i], want[i])
				}
			}
		}
	}
}
