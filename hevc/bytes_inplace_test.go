package hevc

import (
	"bytes"
	"math/rand"
	"testing"
)

// TestAverageBytesInPlace: dst = (dst + src + 1) >> 1 for every even width 2..64,
// padded strides, several heights; the refusals leave dst alone.
func TestAverageBytesInPlace(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for w := 2; w <= 64; w += 2 {
		for _, h := range []int{1, 3, 8, 64} {
			ds, ss := w+3, w+7
			dst := make([]byte, (h-1)*ds+w+2)
			src := make([]byte, 4+(h-1)*ss+w)
			r.Read(dst)
			r.Read(src)
			want := append([]byte(nil), dst...)
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					want[y*ds+x] = byte((int(dst[y*ds+x]) + int(src[4+y*ss+x]) + 1) >> 1)
				}
			}
			if err := TryAverageBytesInPlace(dst, 0, ds, src, 4, ss, w, h); err != nil {
				t.Fatalf("w=%d h=%d: %v", w, h, err)
			}
			if !bytes.Equal(dst, want) {
				t.Fatalf("w=%d h=%d: differs from the model", w, h)
			}
		}
	}
	buf := make([]byte, 4096)
	before := append([]byte(nil), buf...)
	for name, err := range map[string]error{
		"odd width":  TryAverageBytesInPlace(buf, 0, 64, buf[2048:], 0, 64, 5, 4),
		"width 66":   TryAverageBytesInPlace(buf, 0, 128, buf[2048:], 0, 128, 66, 4),
		"height 65":  TryAverageBytesInPlace(buf, 0, 64, buf[2048:], 0, 64, 8, 65),
		"overlap":    TryAverageBytesInPlace(buf, 0, 64, buf, 4, 64, 8, 4),
		"same block": TryAverageBytesInPlace(buf, 0, 64, buf, 0, 64, 8, 4),
		"src fit":    TryAverageBytesInPlace(buf, 0, 64, buf[4000:], 0, 64, 8, 4),
	} {
		if err == nil {
			t.Errorf("%s: not refused", name)
		}
	}
	if !bytes.Equal(buf, before) {
		t.Fatal("a refused call wrote")
	}
}
