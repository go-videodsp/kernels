package lf

import (
	"math"
	"testing"

	"github.com/go-videodsp/kernels/internal/bounds"
)

// windowFits is the reference: the footprint check expressed with
// bounds.Window, which vp9Fits replaces in the hot path.
func windowFits(n, off, stride, before, after int, vertical bool, last int) bool {
	if stride < 16 {
		return false
	}
	var ok bool
	if vertical {
		_, _, ok = bounds.Window(n, off, stride, 0, last, before, after)
	} else {
		_, _, ok = bounds.Window(n, off, stride, before, after, 0, last)
	}
	return ok
}

// fitsLines calls the sixteen-line or the eight-line check.
func fitsLines(n, off, stride int, vertical bool, before, after, last int) bool {
	if last == 15 {
		return vp9Fits(n, off, stride, vertical, before, after)
	}
	return vp9Fits8(n, off, stride, vertical, before, after)
}

func TestVP9FitsAgreesWithWindow(t *testing.T) {
	wide := []int64{math.MinInt64, math.MinInt64 + 1, math.MinInt32, math.MinInt32 + 1, -1 << 40, -4096, -17, -16, -1, 0, 1, 3, 4, 7, 8, 9,
		15, 16, 17, 31, 32, 33, 63, 64, 100, 255, 256, 257, 1000, 4095, 4096, 65536, 1 << 20,
		math.MaxInt32 - 1, math.MaxInt32, 1 << 32, 1 << 40, 1<<47 - 1, 1 << 47, math.MaxInt64 - 1, math.MaxInt64}
	var vals []int
	for _, v := range wide {
		if int64(int(v)) == v { // the values this target's int can hold
			vals = append(vals, int(v))
		}
	}
	for _, last := range []int{15, 7} {
		for _, lv := range [][2]int{{4, 3}, {8, 7}} {
			for _, vertical := range []bool{false, true} {
				for _, n := range vals {
					// n is len(pix): a real slice, below the 2^48 bytes of any
					// address space. off and stride are the hostile arguments and
					// take every value.
					if n < 0 || int64(n) > 1<<47 {
						continue
					}
					for _, off := range vals {
						for _, stride := range vals {
							got := fitsLines(n, off, stride, vertical, lv[0], lv[1], last)
							want := windowFits(n, off, stride, lv[0], lv[1], vertical, last)
							if got != want {
								t.Fatalf("n=%d off=%d stride=%d vertical=%v levels=%v last=%d: vp9Fits=%v, Window=%v",
									n, off, stride, vertical, lv, last, got, want)
							}
						}
					}
				}
			}
		}
	}
}

// TestVP9FitsRefusesHugeN covers the n > 1<<58 refusal, which no real slice
// reaches: the arithmetic proof stops at 2^59.
func TestVP9FitsRefusesHugeN(t *testing.T) {
	if math.MaxInt == math.MaxInt32 {
		t.Skip("int is 32 bits")
	}
	pow58 := int64(1) // a variable, so the conversion below is not a constant one
	pow58 <<= 58
	huge := int(pow58 + 1)
	if vp9Fits(huge, 64, 64, false, 4, 3) || vp9Fits8(huge, 64, 64, true, 4, 3) {
		t.Fatal("n above 2^58 must be refused")
	}
	if !vp9Fits(int(pow58), 64*8, 64, false, 4, 3) {
		t.Fatal("n = 2^58 with a valid footprint must fit")
	}
}

func TestVP9FitsAgreesWithWindowDense(t *testing.T) {
	for _, lv := range [][2]int{{4, 3}, {8, 7}} {
		for _, vertical := range []bool{false, true} {
			for n := 0; n <= 80; n += 3 {
				for off := -3; off <= n+3; off++ {
					for stride := 14; stride <= n+4; stride++ {
						for _, last := range []int{15, 7} {
							got := fitsLines(n, off, stride, vertical, lv[0], lv[1], last)
							want := windowFits(n, off, stride, lv[0], lv[1], vertical, last)
							if got != want {
								t.Fatalf("n=%d off=%d stride=%d vertical=%v levels=%v last=%d: vp9Fits=%v, Window=%v",
									n, off, stride, vertical, lv, last, got, want)
							}
						}
					}
				}
			}
		}
	}
}
