package av1itx

import "testing"

// TestNoInt32Overflow is an interval analysis: with every slot at its worst
// bound, no 32-bit lane of the kernels (a butterfly sum of products before
// its shift, a Hadamard sum, the closed forms of ADST4 and the identities)
// can wrap, for the Dequant range of 8 and 10 bits and the clamp ranges of
// 7.13.3. A failure here means the kernels would not equal the int64 oracle.
func TestNoInt32Overflow(t *testing.T) {
	const lim = int64(1)<<31 - 1 - 2048
	for _, bd := range []int{8, 10} {
		rowIn := int64(1) << (7 + bd) // Dequant range, before the 2:1 scale (which only shrinks it)
		rowH := int64(1) << (bd + 8 - 1)
		colH := int64(1) << (max(bd+6, 16) - 1)
		for _, pass := range []struct {
			name      string
			in, hbits int64
		}{{"row", rowIn, rowH}, {"col", colH, colH}} {
			for k := DCT; k <= Ident; k++ {
				for n := 2; n <= 4; n++ {
					p, _ := Build(k, n)
					b := make([]int64, 1<<n)
					for i := range b {
						b[i] = pass.in
					}
					worst := int64(0)
					note := func(v int64) { worst = max(worst, v) }
					switch {
					case k == Ident:
						c := map[int]int64{2: 5793, 3: 2, 4: 11586}[n]
						note(pass.in * c)
					case k == ADST && n == 2:
						// largest absolute coefficient sum of s0, s1, x0, x3 and b7*sinpi39
						note(pass.in * (Sinpi19 + Sinpi29 + Sinpi39 + Sinpi49))
						note(pass.in * 3 * Sinpi39)
					default:
						s := make([]int64, 1<<n)
						for i, k := range p.In {
							s[i] = b[k]
						}
						for _, o := range p.Ops {
							ta, tb := s[o.A], s[o.B]
							if o.K == OpH {
								note(ta + tb)
								s[o.A], s[o.B] = min(ta+tb, pass.hbits), min(ta+tb, pass.hbits)
								continue
							}
							c, sn := abs(int64(Cos128(o.Angle))), abs(int64(Sin128(o.Angle)))
							sum := ta*c + tb*sn
							note(sum)
							sum2 := ta*sn + tb*c
							note(sum2)
							v := (max(sum, sum2) + 2048) >> 12
							s[o.A], s[o.B] = v, v
						}
					}
					if worst > lim {
						t.Errorf("%s bd=%d %v n=%d: worst intermediate %d exceeds int32", pass.name, bd, k, n, worst)
					}
				}
			}
		}
	}
}

func abs(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}
