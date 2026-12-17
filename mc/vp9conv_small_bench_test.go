package mc

import (
	"fmt"
	"testing"
)

// BenchmarkVP9ConvSmall times VP9Convolve8Into on the block shapes that
// dominate a decoded frame (4x4 .. 16x16), regular filter, phase 5, source and
// destination resident in L1. It is the Go side of the libvpx comparison (the
// same shapes through vpx_convolve8{,_horiz,_vert}); the numbers are ns/call.
func BenchmarkVP9ConvSmall(b *testing.B) {
	const ss = 128
	src := make([]byte, ss*(64+8))
	for i := range src {
		src[i] = byte(i*7 + i/ss*3)
	}
	dst := make([]byte, 64*64)
	var scratch [VP9ConvScratch]byte
	off := 3*ss + 3
	for _, dir := range []struct {
		name   string
		sx, sy int
		avg    bool
	}{
		{"v", 0, 5, false}, {"h", 5, 0, false}, {"hv", 5, 5, false},
		{"avgv", 0, 5, true}, {"avgh", 5, 0, true}, {"avghv", 5, 5, true},
	} {
		for _, n := range []int{4, 8, 16, 32, 64} {
			b.Run(fmt.Sprintf("%s/%dx%d", dir.name, n, n), func(b *testing.B) {
				for b.Loop() {
					VP9Convolve8Into(dst, 64, src, off, ss, &scratch, 0, dir.sx, dir.sy, n, n, dir.avg)
				}
			})
		}
	}
}
