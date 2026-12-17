//go:build amd64 && !purego

package mc

import "testing"

// BenchmarkVP9ConvKernel times the bare assembly passes (no entry, no proof),
// to separate the per-call cost of VP9Convolve8Into from the cost of the loops.
func BenchmarkVP9ConvKernel(b *testing.B) {
	if !vp9ConvAVX2 {
		b.Skip("no AVX2")
	}
	const ss = 128
	src := make([]byte, ss*(64+8))
	for i := range src {
		src[i] = byte(i*7 + i/ss*3)
	}
	dst := make([]byte, 64*64)
	pairs := &vp9ConvPacked[0][5].pairs
	b.Run("H4/4x4", func(b *testing.B) {
		for b.Loop() {
			vp9ConvH4(&dst[0], 64, &src[0], ss, pairs, 4, 4)
		}
	})
	b.Run("H4/4x11", func(b *testing.B) {
		for b.Loop() {
			vp9ConvH4(&dst[0], 64, &src[0], ss, pairs, 4, 11)
		}
	})
	b.Run("V4/4x4", func(b *testing.B) {
		for b.Loop() {
			vp9ConvV4(&dst[0], 64, &src[0], ss, pairs, 4, 4)
		}
	})
	b.Run("H8/8x8", func(b *testing.B) {
		for b.Loop() {
			vp9ConvH8(&dst[0], 64, &src[0], ss, pairs, 8, 8)
		}
	})
	b.Run("H8/8x15", func(b *testing.B) {
		for b.Loop() {
			vp9ConvH8(&dst[0], 64, &src[0], ss, pairs, 8, 15)
		}
	})
	b.Run("V8/8x8", func(b *testing.B) {
		for b.Loop() {
			vp9ConvV8(&dst[0], 64, &src[0], ss, pairs, 8, 8)
		}
	})
}
