package av1itx

import "testing"

func TestClip(t *testing.T) {
	for _, c := range []struct{ lo, hi, x, want int64 }{
		{-5, 5, -9, -5}, {-5, 5, -5, -5}, {-5, 5, 0, 0}, {-5, 5, 5, 5}, {-5, 5, 9, 5},
	} {
		if got := clip(c.lo, c.hi, c.x); got != c.want {
			t.Errorf("clip(%d,%d,%d)=%d, want %d", c.lo, c.hi, c.x, got, c.want)
		}
	}
}

// ADST4 of 7.13.2.6, transcribed independently of the closed form in ops.go.
func adst4Spec(in [4]int64) [4]int64 {
	s0 := Sinpi19 * in[0]
	s1 := Sinpi29 * in[0]
	s2 := Sinpi39 * in[1]
	s3 := Sinpi49 * in[2]
	s4 := Sinpi19 * in[2]
	s5 := Sinpi29 * in[3]
	s6 := Sinpi49 * in[3]
	a7 := in[0] - in[2]
	b7 := a7 + in[3]
	s0 += s3
	s1 -= s4
	s3 = s2
	s2 = Sinpi39 * b7
	s0 += s5
	s1 -= s6
	x0 := s0 + s3
	x1 := s1 + s3
	x2 := s2
	x3 := s0 + s1 - s3
	return [4]int64{round2(x0, 12), round2(x1, 12), round2(x2, 12), round2(x3, 12)}
}

func TestRunADST4(t *testing.T) {
	p, ok := Build(ADST, 2)
	if !ok {
		t.Fatal("no ADST4")
	}
	for _, in := range [][4]int64{{1, 2, 3, 4}, {-900, 5000, -77, 123}, {0, 0, 0, 0}, {32767, -32768, 32767, -32768}} {
		got := in
		Run(p, got[:], -1<<20, 1<<20)
		if want := adst4Spec(in); got != want {
			t.Errorf("ADST4(%v)=%v, want %v", in, got, want)
		}
	}
}

// A Hadamard step clamps both sums to [lo, hi].
func TestRunClampsHadamard(t *testing.T) {
	p, ok := Build(DCT, 3)
	if !ok {
		t.Fatal("no DCT8")
	}
	big := []int64{1 << 20, 1 << 20, -(1 << 20), 1 << 20, 1 << 20, -(1 << 20), 1 << 20, 1 << 20}
	tight := append([]int64(nil), big...)
	Run(p, big, -(1 << 40), 1<<40)
	Run(p, tight, -(1 << 19), 1<<19-1)
	same := true
	for i := range big {
		if big[i] != tight[i] {
			same = false
		}
	}
	if same {
		t.Error("a tight clamp changed nothing")
	}
}

// Identity scaling of 7.13.2.15: sqrt2 (4), 2 (8), 2*sqrt2 (16), 4 (32).
func TestRunIdentityScales(t *testing.T) {
	for _, c := range []struct {
		n    int
		want func(x int64) int64
	}{
		{2, func(x int64) int64 { return (x*5793 + 2048) >> 12 }},
		{3, func(x int64) int64 { return x * 2 }},
		{4, func(x int64) int64 { return (x*11586 + 2048) >> 12 }},
		{5, func(x int64) int64 { return x * 4 }},
	} {
		n0 := 1 << c.n
		p := Prog{Kind: Ident, N: c.n}
		if c.n <= 4 {
			var ok bool
			if p, ok = Build(Ident, c.n); !ok {
				t.Fatalf("no identity %d", n0)
			}
		}
		in := make([]int64, n0)
		for i := range in {
			in[i] = int64(i*37 - 400)
		}
		got := append([]int64(nil), in...)
		Run(p, got, -1<<20, 1<<20)
		for i, x := range in {
			if got[i] != c.want(x) {
				t.Errorf("identity%d(%d)=%d, want %d", n0, x, got[i], c.want(x))
			}
		}
	}
}

// ADST8 and ADST16 negate some outputs: a flat positive input has the lowest
// basis function (a quarter sine) as its dominant term, so every output stays
// positive and falls with the index; a lost negation would flip a sign.
func TestRunADSTNegatesOutputs(t *testing.T) {
	for _, n := range []int{3, 4} {
		p, ok := Build(ADST, n)
		if !ok {
			t.Fatalf("no ADST%d", 1<<n)
		}
		got := make([]int64, 1<<n)
		for i := range got {
			got[i] = int64(1000 + 10*i)
		}
		Run(p, got, -1<<20, 1<<20)
		for i, v := range got {
			if v <= 0 || (i > 0 && v > got[i-1]) {
				t.Errorf("ADST%d output %v: want positive and non-increasing", 1<<n, got)
				break
			}
		}
	}
}
