package mc

import "testing"

// A pass must not allocate: the packed taps used to escape to the heap at every
// call (a pointer argument of a call through a function value).
func TestVP9ConvNoAllocs(t *testing.T) {
	src := make([]byte, 80*80)
	dst := make([]byte, 64*64)
	for i := range src {
		src[i] = byte(i * 7)
	}
	odd := [8]int16{0, 0, -32, 96, 96, -32, 0, 0} // not in any table
	for _, w := range []int{4, 8, 16, 32, 64} {
		for _, taps := range []*[8]int16{&vp9Regular[5], &vp9Sharp[9], &vp9Smooth[3], &odd} {
			n := testing.AllocsPerRun(50, func() {
				VP9Convolve8H(dst, 64, src, 0, 80, taps, w, 8)
				VP9Convolve8V(dst, 64, src, 0, 80, taps, w, 8)
				VP9Convolve8AvgH(dst, 64, src, 0, 80, taps, w, 8)
				VP9Convolve8AvgV(dst, 64, src, 0, 80, taps, w, 8)
				VP9Convolve8(dst, 64, src, 0, 80, taps, &vp9Sharp[7], w, 8)
				VP9Convolve8Avg(dst, 64, src, 0, 80, &vp9Smooth[11], taps, w, 8)
			})
			if n != 0 {
				t.Errorf("w=%d taps=%v: %v allocations per run, want 0", w, *taps, n)
			}
		}
	}
}

func BenchmarkVP9ConvPass(b *testing.B) {
	src := make([]byte, 80*80)
	dst := make([]byte, 64*64)
	for i := range src {
		src[i] = byte(i * 7)
	}
	for _, w := range []int{8, 16, 64} {
		b.Run("H"+itoa(w), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				VP9Convolve8H(dst, 64, src, 0, 80, &vp9Regular[(i&7)+1], w, 8)
			}
		})
		b.Run("2D"+itoa(w), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				VP9Convolve8(dst, 64, src, 0, 80, &vp9Sharp[(i&7)+1], &vp9Smooth[(i&7)+1], w, 8)
			}
		})
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	s := ""
	for ; n > 0; n /= 10 {
		s = string(rune('0'+n%10)) + s
	}
	return s
}
