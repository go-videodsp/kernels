//go:build amd64 && !purego

package mc

import (
	"math/rand"
	"testing"
)

// A table entry marked unprovable, or a machine without AVX2, sends the block
// to VP9Convolve8Trusted: the taps of a refused entry are never used.
func TestVP9ConvDirectRefusals(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	saved := vp9ConvPacked[1]
	avx2 := vp9ConvAVX2
	defer func() { vp9ConvPacked[1], vp9ConvAVX2 = saved, avx2 }()

	for _, bad := range [][]int{{5}, {9}, {3}, {11}} {
		for _, p := range bad {
			vp9ConvPacked[1][p] = vp9ConvPackedEntry{}
		}
		for _, sub := range [][2]int{{5, 0}, {0, 9}, {3, 11}} {
			for _, w := range []int{4, 8, 16} {
				if !directAgrees(r, w, 8, sub[0], sub[1], false) {
					t.Fatalf("refused %v, w %d sub %v: differs", bad, w, sub)
				}
			}
		}
		vp9ConvPacked[1] = saved
	}
	vp9ConvAVX2 = false
	if !directAgrees(r, 16, 8, 3, 11, true) {
		t.Fatal("without AVX2: differs")
	}
}
