package mc

import (
	"bytes"
	"fmt"
	"math/rand"
	"testing"
)

// fullPelWant is the full-sample prediction from the text of libvpx's
// vpx_convolve_copy and vpx_convolve_avg_c, one sample at a time.
func fullPelWant(dst []byte, ds int, src []byte, off, ss, w, h int, avg bool) {
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := int(src[off+y*ss+x])
			if avg {
				v = (int(dst[y*ds+x]) + v + 1) >> 1
			}
			dst[y*ds+x] = byte(v)
		}
	}
}

// TestVP9FullPelAllWidths: every width 1..70 (the specialised 4, 8, 16, 32 and
// 64, the odd and the over-64 ones that take the generic path), several
// heights including past 64, padded strides and an offset, copy and average;
// the bytes are the model's and the samples outside the block are untouched.
func TestVP9FullPelAllWidths(t *testing.T) {
	r := rand.New(rand.NewSource(77))
	for w := 1; w <= 70; w++ {
		for _, h := range []int{1, 2, 3, 8, 17, 64, 65} {
			for _, pad := range []int{0, 1, 13} {
				for _, avg := range []bool{false, true} {
					ds, ss, off := w+pad, w+pad+3, 5+pad
					src := make([]byte, off+(h-1)*ss+w+2)
					r.Read(src)
					dst := make([]byte, (h-1)*ds+w+4)
					r.Read(dst)
					want := append([]byte(nil), dst...)
					fullPelWant(want, ds, src, off, ss, w, h, avg)
					got := append([]byte(nil), dst...)
					var scratch [VP9ConvScratch]byte
					VP9Convolve8Into(got, ds, src, off, ss, &scratch, VP9FilterRegular, 0, 0, w, h, avg)
					if !bytes.Equal(got, want) {
						t.Fatalf("w=%d h=%d pad=%d avg=%v: differs from the model", w, h, pad, avg)
					}
				}
			}
		}
	}
}

// TestVP9FullPelExtremes: the average rounds up at every pair of samples.
func TestVP9FullPelExtremes(t *testing.T) {
	src := make([]byte, 256)
	for i := range src {
		src[i] = byte(i)
	}
	for _, w := range []int{4, 8, 16, 32, 64, 6, 66} {
		dst := make([]byte, w)
		for a := 0; a < 256; a += 5 {
			for i := range dst {
				dst[i] = byte(a)
			}
			want := append([]byte(nil), dst...)
			fullPelWant(want, w, src, 0, w, w, 1, true)
			var scratch [VP9ConvScratch]byte
			if w <= len(src) {
				VP9Convolve8Into(dst, w, src, 0, w, &scratch, 0, 0, 0, w, 1, true)
			}
			if !bytes.Equal(dst, want) {
				t.Fatalf("w=%d a=%d: %v want %v", w, a, dst, want)
			}
		}
	}
}

// TestVP9FullPelOverlappingAverage: a destination that overlaps its source is
// refused by the shared kernel; the scalar loop then gives the model's bytes
// (sample by sample, in order), so the refusal is answered, not dropped.
func TestVP9FullPelOverlappingAverage(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for _, w := range []int{12, 32, 64} {
		const h = 4
		stride := w + 7
		a := make([]byte, h*stride+w+2)
		r.Read(a)
		b := bytes.Clone(a)
		vp9FullPel(a, stride, a, 1, stride, w, h, true)
		fullPelWant(b, stride, b, 1, stride, w, h, true)
		if !bytes.Equal(a, b) {
			t.Fatalf("w=%d: overlapping average differs from the model", w)
		}
	}
}

// BenchmarkVP9FullPel: the full-sample entry per width, copy and average, on a
// 64-row block of a 256-sample-stride plane (the cache-resident case of a
// decoder's reference rows).
func BenchmarkVP9FullPel(b *testing.B) {
	src := make([]byte, 64*256+64)
	dst := make([]byte, 64*256+64)
	rand.New(rand.NewSource(1)).Read(src)
	var scratch [VP9ConvScratch]byte
	for _, w := range []int{4, 8, 16, 32, 64, 12} {
		for _, avg := range []bool{false, true} {
			name := fmt.Sprintf("w%d/copy", w)
			if avg {
				name = fmt.Sprintf("w%d/avg", w)
			}
			h := w
			if h > 64 {
				h = 64
			}
			b.Run(name, func(b *testing.B) {
				b.SetBytes(int64(w * h))
				for i := 0; i < b.N; i++ {
					VP9Convolve8Into(dst, 256, src, 0, 256, &scratch, VP9FilterRegular, 0, 0, w, h, avg)
				}
			})
		}
	}
}
