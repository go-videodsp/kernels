package cdef

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

// oracleDirection is the direction search as the AV1 decoder of go-avkit/av1
// writes it (postfilter.cdefDirection, itself a transcription of 7.15.2), on
// plain ints and with the final choice inline: the equality oracle.
func oracleDirection(src []uint16, off, stride, bitDepth int) (yDir, variance int) {
	var cost [8]int
	var partial [8][15]int
	for i := 0; i < 8; i++ {
		for j := 0; j < 8; j++ {
			x := int(src[off+i*stride+j])>>uint(bitDepth-8) - 128
			partial[0][i+j] += x
			partial[1][i+j/2] += x
			partial[2][i] += x
			partial[3][3+i-j/2] += x
			partial[4][7+i-j] += x
			partial[5][3-i/2+j] += x
			partial[6][j] += x
			partial[7][i/2+j] += x
		}
	}
	div := [9]int{0, 840, 420, 280, 210, 168, 140, 120, 105}
	for i := 0; i < 8; i++ {
		cost[2] += partial[2][i] * partial[2][i]
		cost[6] += partial[6][i] * partial[6][i]
	}
	cost[2] *= div[8]
	cost[6] *= div[8]
	for i := 0; i < 7; i++ {
		cost[0] += (partial[0][i]*partial[0][i] + partial[0][14-i]*partial[0][14-i]) * div[i+1]
		cost[4] += (partial[4][i]*partial[4][i] + partial[4][14-i]*partial[4][14-i]) * div[i+1]
	}
	cost[0] += partial[0][7] * partial[0][7] * div[8]
	cost[4] += partial[4][7] * partial[4][7] * div[8]
	for i := 1; i < 8; i += 2 {
		for j := 0; j < 5; j++ {
			cost[i] += partial[i][3+j] * partial[i][3+j]
		}
		cost[i] *= div[8]
		for j := 0; j < 3; j++ {
			cost[i] += (partial[i][j]*partial[i][j] + partial[i][10-j]*partial[i][10-j]) * div[2*j+2]
		}
	}
	bestCost := 0
	for d := 0; d < 8; d++ {
		if cost[d] > bestCost {
			bestCost, yDir = cost[d], d
		}
	}
	return yDir, (bestCost - cost[(yDir+4)&7]) >> 10
}

// fillBlock fills the 8x8 block at off with a pattern: 0 noise, 1 constant,
// 2 horizontal ramp, 3 checkerboard of the extremes, 4 a few distinct values,
// 5 a diagonal edge.
func fillBlock(r *rand.Rand, src []uint16, off, stride, bitDepth, kind int) {
	top := 1<<uint(bitDepth) - 1
	c := r.Intn(top + 1)
	for i := 0; i < 8; i++ {
		for j := 0; j < 8; j++ {
			var v int
			switch kind {
			case 0:
				v = r.Intn(top + 1)
			case 1:
				v = c
			case 2:
				v = (j * top) / 7
			case 3:
				v = ((i + j) & 1) * top
			case 4:
				v = []int{0, top / 2, top, c}[r.Intn(4)]
			default:
				v = 0
				if i+j > 7 {
					v = top
				}
			}
			src[off+i*stride+j] = uint16(v)
		}
	}
}

func TestDirectionMatchesOracle(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, bd := range []int{8, 10, 12} {
		for _, stride := range []int{8, 9, 16, 33} {
			src := make([]uint16, 9+8*stride+8)
			for i := range src {
				src[i] = uint16(r.Intn(1 << uint(bd)))
			}
			for n := 0; n < 3000; n++ {
				off := r.Intn(9)
				fillBlock(r, src, off, stride, bd, n%6)
				wd, wv := oracleDirection(src, off, stride, bd)
				gd, gv := Direction(src, off, stride, bd)
				if gd != wd || gv != wv {
					t.Fatalf("bd %d stride %d kind %d: got (%d, %d), oracle (%d, %d)", bd, stride, n%6, gd, gv, wd, wv)
				}
				var cost [8]int32
				directionCostsRef(src, off, stride, bd-8, &cost)
				if rd, rv := pick(&cost); rd != wd || rv != wv {
					t.Fatalf("portable form: got (%d, %d), oracle (%d, %d)", rd, rv, wd, wv)
				}
			}
		}
	}
}

// The costs reach about 880 million, the int32 limit being 2147 million: the
// blocks that maximise a direction must not wrap.
func TestDirectionExtremes(t *testing.T) {
	for _, bd := range []int{8, 10, 12} {
		top := uint16(1<<uint(bd) - 1)
		src := make([]uint16, 64)
		for _, v := range []uint16{0, top} {
			for i := range src {
				src[i] = v
			}
			for _, pat := range []func(i, j int) bool{
				func(i, j int) bool { return true },
				func(i, j int) bool { return j < 4 },
				func(i, j int) bool { return i < 4 },
				func(i, j int) bool { return i+j < 8 },
				func(i, j int) bool { return i == j },
				func(i, j int) bool { return (i+j)&1 == 0 },
			} {
				for i := 0; i < 8; i++ {
					for j := 0; j < 8; j++ {
						if pat(i, j) {
							src[i*8+j] = v
						} else {
							src[i*8+j] = top - v
						}
					}
				}
				wd, wv := oracleDirection(src, 0, 8, bd)
				gd, gv := Direction(src, 0, 8, bd)
				if gd != wd || gv != wv {
					t.Fatalf("bd %d: got (%d, %d), oracle (%d, %d)", bd, gd, gv, wd, wv)
				}
			}
		}
	}
}

// A block of equal samples has all partial sums on one value: the first
// direction wins ties, and an all-128 block (after the shift) has no cost.
func TestDirectionTies(t *testing.T) {
	src := make([]uint16, 64)
	for i := range src {
		src[i] = 128
	}
	if d, v := Direction(src, 0, 8, 8); d != 0 || v != 0 {
		t.Fatalf("flat mid-grey: (%d, %d)", d, v)
	}
}

func TestDirectionPanics(t *testing.T) {
	src := make([]uint16, 64)
	for name, f := range map[string]func(){
		"bit depth":       func() { Direction(src, 0, 8, 9) },
		"stride":          func() { Direction(src, 0, 7, 8) },
		"short":           func() { Direction(src[:63], 0, 8, 8) },
		"offset":          func() { Direction(src, 1, 8, 8) },
		"negative offset": func() { Direction(src, -1, 8, 8) },
		"huge stride":     func() { Direction(src, 0, math.MaxInt, 8) },
		"huge offset":     func() { Direction(src, math.MaxInt, 8, 8) },
	} {
		func() {
			defer func() {
				v := recover()
				s, _ := v.(string)
				if !strings.HasPrefix(s, "cdef: ") {
					t.Errorf("%s: recovered %v", name, v)
				}
			}()
			f()
		}()
	}
}

func TestDirectionNoAllocation(t *testing.T) {
	src := make([]uint16, 8*16)
	fillBlock(rand.New(rand.NewSource(2)), src, 0, 16, 10, 0)
	if n := testing.AllocsPerRun(100, func() { Direction(src, 0, 16, 10) }); n != 0 {
		t.Fatalf("Direction allocates %v times", n)
	}
}

func FuzzDirection(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, uint8(0), uint8(0))
	f.Add(make([]byte, 128), uint8(1), uint8(3))
	f.Fuzz(func(t *testing.T, data []byte, bdSel, offSel uint8) {
		bd := []int{8, 10, 12}[int(bdSel)%3]
		stride := 8 + int(offSel)%9
		off := int(offSel) % 5
		src := make([]uint16, off+8*stride)
		for i := range src {
			v := 0
			if len(data) > 0 {
				v = int(data[i%len(data)]) | int(data[(i*7+1)%len(data)])<<8
			}
			src[i] = uint16(v & (1<<uint(bd) - 1))
		}
		wd, wv := oracleDirection(src, off, stride, bd)
		if gd, gv := Direction(src, off, stride, bd); gd != wd || gv != wv {
			t.Fatalf("bd %d: got (%d, %d), oracle (%d, %d)", bd, gd, gv, wd, wv)
		}
	})
}

func BenchmarkDirection(b *testing.B) {
	for _, bd := range []int{8, 10} {
		src := make([]uint16, 8*16)
		fillBlock(rand.New(rand.NewSource(3)), src, 0, 16, bd, 0)
		b.Run(map[int]string{8: "8bit", 10: "10bit"}[bd], func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Direction(src, 0, 16, bd)
			}
		})
	}
}

func BenchmarkDirectionPortable(b *testing.B) {
	src := make([]uint16, 8*16)
	fillBlock(rand.New(rand.NewSource(3)), src, 0, 16, 8, 0)
	var cost [8]int32
	for i := 0; i < b.N; i++ {
		directionCostsRef(src, 0, 16, 0, &cost)
	}
}
