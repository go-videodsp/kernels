package mc

import (
	"math"
	"math/bits"
	"testing"
)

// TestVP9IntoFitsDecidesOrdinaryBlocks: a block of a real picture is proved
// without bounds.Window, and an extreme one is handed to it.
func TestVP9IntoFitsDecidesOrdinaryBlocks(t *testing.T) {
	before := vp9IntoSlowCalls.Load()
	if !vp9IntoFits(64*64, 64, 1920*1088, 3*1920+3, 1920, 64, 64, 3, 4, 3, 4) {
		t.Fatal("an ordinary block was refused")
	}
	if vp9IntoFits(64*64, 64, 1920*1088, 3*1920+3, 1920, 64, 65, 3, 4, 3, 4) {
		t.Fatal("a destination one row too tall was accepted")
	}
	if got := vp9IntoSlowCalls.Load(); got != before {
		t.Fatalf("ordinary blocks reached bounds.Window %d times", got-before)
	}
	if vp9IntoFits(64*64, 64, 1920*1088, 3*1920+3, math.MaxInt, 64, 64, 3, 4, 3, 4) {
		t.Fatal("a huge stride was accepted")
	}
	if vp9IntoSlowCalls.Load() == before {
		t.Fatal("a huge stride was not handed to bounds.Window")
	}
}

// TestVP9IntoFitsMatchesWindow: the single proof accepts exactly what the two
// bounds.Window calls accept, on small values and on the extremes of int.
func TestVP9IntoFitsMatchesWindow(t *testing.T) {
	// pow is 2^k, saturated at MaxInt: a constant above the int range does not compile on 32 bits.
	pow := func(k uint) int {
		if k >= uint(bits.UintSize-1) {
			return math.MaxInt
		}
		return 1 << k
	}
	edge := []int{math.MinInt, math.MinInt + 1, -pow(31), -1, 0, 1, 2, 3, 4, 7, 8, 16, 63, 64, 65, 100,
		pow(8) - 1, pow(8), pow(18) - 1, pow(18), pow(21) - 1, pow(21), pow(31) - 1, pow(31),
		math.MaxInt - 5, math.MaxInt - 1, math.MaxInt}
	lens := []int{0, 1, 5, 64, 1000, 4096, 1 << 20, pow(28) - 1, pow(28), pow(40) - 1, pow(40), math.MaxInt}
	ctx := [][4]int{{0, 0, 0, 0}, {3, 4, 0, 0}, {0, 0, 3, 4}, {3, 4, 3, 4}}
	var n, accepted int
	check := func(dstLen, ds, srcLen, off, ss, w, h int, c [4]int) {
		got := vp9IntoFits(dstLen, ds, srcLen, off, ss, w, h, c[0], c[1], c[2], c[3])
		want := vp9IntoSlow(dstLen, ds, srcLen, off, ss, w, h, c[0], c[1], c[2], c[3])
		n++
		if got {
			accepted++
		}
		if got != want {
			t.Fatalf("dstLen %d ds %d srcLen %d off %d ss %d w %d h %d ctx %v: fits %v, windows %v",
				dstLen, ds, srcLen, off, ss, w, h, c, got, want)
		}
	}
	for _, c := range ctx {
		for _, dl := range lens {
			for _, sl := range lens {
				for _, ds := range edge {
					for _, ss := range edge {
						for _, wh := range edge {
							for _, off := range []int{math.MinInt, -1, 0, 3, 100, 3*40 + 3, sl - 1, sl, math.MaxInt} {
								check(dl, ds, sl, off, ss, wh, 8, c)
								check(dl, ds, sl, off, ss, 8, wh, c)
							}
						}
					}
				}
			}
		}
	}
	// A dense sweep of small shapes, where the accepted set is non-trivial.
	for _, c := range ctx {
		for dl := 0; dl <= 200; dl += 7 {
			for sl := 0; sl <= 200; sl += 5 {
				for off := -1; off <= 200; off += 3 {
					for ss := 0; ss <= 40; ss += 4 {
						for ds := 0; ds <= 20; ds += 4 {
							for w := 1; w <= 12; w += 3 {
								for h := 1; h <= 12; h += 3 {
									check(dl, ds, sl, off, ss, w, h, c)
								}
							}
						}
					}
				}
			}
		}
	}
	if accepted == 0 || accepted == n {
		t.Fatalf("degenerate sweep: %d of %d accepted", accepted, n)
	}
}
