package looprestoration

import (
	"fmt"
	"math/rand"
	"testing"
)

// TestA2Float: the vector kernels divide in float32; the quotient equals the
// integer division of 7.17.3 for every z, so the table ctab and the float
// path agree. The float path handles z == 0 and z == 255 apart on purpose: the
// kernels select those two with compare masks (z == 0 gives 1, z >= 255 gives
// 256) and divide only for 1..254, where the quotient is checked here; the
// formula would give 0 and 255 at the two ends, which 7.17.3 does not.
func TestA2Float(t *testing.T) {
	for z := 0; z <= 255; z++ {
		var want uint32
		switch {
		case z == 0:
			want = 1
		case z >= 255:
			want = 256
		default:
			want = uint32(((z << sgrSgrBits) + z/2) / (z + 1))
		}
		var got uint32
		switch z {
		case 0:
			got = 1
		case 255:
			got = 256
		default:
			got = uint32(float32((z<<sgrSgrBits)+z/2) / float32(z+1))
		}
		if got != want {
			t.Errorf("z=%d: float32 %d, integer %d", z, got, want)
		}
		if 256-ctab[z] != want {
			t.Errorf("z=%d: table %d, integer %d", z, 256-ctab[z], want)
		}
	}
}

// BenchmarkSGR times SelfGuided; compare "kernel" with "portable" (same code
// forced to the Go twins) with benchstat. Sets 0 (both passes), 10 (r1 only),
// 14 (r2 only).
func BenchmarkSGR(b *testing.B) {
	for _, impl := range []string{"kernel", "portable", "portable2"} {
		for _, bd := range []int{8, 10} {
			for _, w := range []int{64, 384} {
				for _, set := range []int{0, 10, 14} {
					const h = 64
					name := fmt.Sprintf("%dx%d/bd%d/set%d/%s", w, h, bd, set, impl)
					b.Run(name, func(b *testing.B) {
						rng := rand.New(rand.NewSource(1))
						src, stride := makeSrc(rng, w, h, bd, 0)
						dst := make([]uint16, w*h)
						sc := make([]int32, SelfGuidedScratch(w, h))
						p := setParams(set, bd, -20, 40)
						setPortable(impl != "kernel")
						defer setPortable(false)
						b.SetBytes(int64(w * h * 2))
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							SelfGuided(dst, w, src, stride, w, h, p, sc)
						}
					})
				}
			}
		}
	}
}
