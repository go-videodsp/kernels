// Package av1itx holds the AV1 1-D inverse transforms of section 7.13.2 of
// the AV1 bitstream specification as data: a program of butterfly (B) and
// Hadamard (H) operations over a slot array T, written once and used both by
// the assembly generator (internal/genav1itx) and by the portable reference
// of package itx. The test oracle is an independent literal copy of the
// specification text (oracle_test.go), so a mistake here cannot hide itself.
package av1itx

// Kind selects the 1-D transform.
type Kind int

const (
	DCT Kind = iota
	ADST
	Ident
)

// OpKind is a butterfly rotation or a Hadamard rotation.
type OpKind uint8

const (
	// OpB is B(a, b, angle, flip) of 7.13.2.1.
	OpB OpKind = iota
	// OpH is H(a, b, flip) of 7.13.2.2 (flip already applied: u = T[A], v = T[B]).
	OpH
)

// Op is one operation on the slots.
type Op struct {
	K     OpKind
	A, B  int
	Angle int  // OpB only
	Flip  bool // OpB only; OpH has it folded into A and B
}

// Prog is a 1-D transform of 1<<N points. DCT and ADST8/16 are an input
// permutation, Ops, then an output permutation with optional negation.
// ADST4 (N==2) and Ident carry no Ops: they are closed forms.
type Prog struct {
	Kind Kind
	N    int
	In   []int  // slot i receives input point In[i]
	Ops  []Op   // applied in order on the slots
	Out  []int  // output point i is slot Out[i]
	Neg  []bool // ... negated when Neg[i]
}

var cos128Lookup = [65]int32{
	4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
	3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
	2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
	1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
}

// Cos128 is cos128 of 7.13.2.3 (the spec table Cos128_Lookup).
func Cos128(angle int) int32 {
	a := angle & 255
	switch {
	case a <= 64:
		return cos128Lookup[a]
	case a <= 128:
		return -cos128Lookup[128-a]
	case a <= 192:
		return -cos128Lookup[a-128]
	}
	return cos128Lookup[256-a]
}

// Sin128 is sin128 of 7.13.2.3.
func Sin128(angle int) int32 { return Cos128(angle - 64) }

func brev(numBits, x int) int {
	t := 0
	for i := 0; i < numBits; i++ {
		t += ((x >> i) & 1) << (numBits - 1 - i)
	}
	return t
}

type builder struct{ ops []Op }

func (g *builder) b(a, b, angle int, flip bool) {
	g.ops = append(g.ops, Op{K: OpB, A: a, B: b, Angle: angle, Flip: flip})
}

func (g *builder) h(a, b int, flip bool) {
	if flip {
		a, b = b, a
	}
	g.ops = append(g.ops, Op{K: OpH, A: a, B: b})
}

func identity(n int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	return p
}

// Build returns the program of kind k over 1<<n points: DCT n in 2..6,
// ADST n in 2..4, Ident n in 2..5. ok is false otherwise.
func Build(k Kind, n int) (p Prog, ok bool) {
	n0 := 1 << n
	switch {
	case k == DCT && n >= 2 && n <= 6:
		g := &builder{}
		g.dct(n)
		p = Prog{Kind: DCT, N: n, Ops: g.ops, Out: identity(n0), Neg: make([]bool, n0)}
		p.In = make([]int, n0)
		for i := range p.In {
			p.In[i] = brev(n, i)
		}
		return p, true
	case k == ADST && n >= 2 && n <= 4:
		p = Prog{Kind: ADST, N: n, Neg: make([]bool, n0)}
		if n == 2 {
			p.In, p.Out = identity(n0), identity(n0)
			return p, true
		}
		g := &builder{}
		p.In = make([]int, n0)
		for i := range p.In {
			idx := n0 - i - 1
			if i&1 != 0 {
				idx = i - 1
			}
			p.In[i] = idx
		}
		if n == 3 {
			g.adst8()
		} else {
			g.adst16()
		}
		p.Ops = g.ops
		p.Out = make([]int, n0)
		for i := range p.Out {
			a := (i >> 3) & 1
			b := ((i >> 2) & 1) ^ ((i >> 3) & 1)
			c := ((i >> 1) & 1) ^ ((i >> 2) & 1)
			d := (i & 1) ^ ((i >> 1) & 1)
			p.Out[i] = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n)
			p.Neg[i] = i&1 != 0
		}
		return p, true
	case k == Ident && n >= 2 && n <= 5:
		p = Prog{Kind: Ident, N: n, In: identity(n0), Out: identity(n0), Neg: make([]bool, n0)}
		return p, true
	}
	return Prog{}, false
}

func (g *builder) dct(n int) {
	b := func(a, bb, angle int, flip int) { g.b(a, bb, angle, flip != 0) }
	h := func(a, bb, flip int) { g.h(a, bb, flip != 0) }
	if n == 6 {
		for i := 0; i < 16; i++ {
			b(32+i, 63-i, 63-4*brev(4, i), 0)
		}
	}
	if n >= 5 {
		for i := 0; i < 8; i++ {
			b(16+i, 31-i, 6+(brev(3, 7-i)<<3), 0)
		}
	}
	if n == 6 {
		for i := 0; i < 16; i++ {
			h(32+i*2, 33+i*2, i&1)
		}
	}
	if n >= 4 {
		for i := 0; i < 4; i++ {
			b(8+i, 15-i, 12+(brev(2, 3-i)<<4), 0)
		}
	}
	if n >= 5 {
		for i := 0; i < 8; i++ {
			h(16+2*i, 17+2*i, i&1)
		}
	}
	if n == 6 {
		for i := 0; i < 4; i++ {
			for j := 0; j < 2; j++ {
				b(62-i*4-j, 33+i*4+j, 60-16*brev(2, i)+64*j, 1)
			}
		}
	}
	if n >= 3 {
		for i := 0; i < 2; i++ {
			b(4+i, 7-i, 56-32*i, 0)
		}
	}
	if n >= 4 {
		for i := 0; i < 4; i++ {
			h(8+2*i, 9+2*i, i&1)
		}
	}
	if n >= 5 {
		for i := 0; i < 2; i++ {
			for j := 0; j < 2; j++ {
				b(30-4*i-j, 17+4*i+j, 24+(j<<6)+((1-i)<<5), 1)
			}
		}
	}
	if n == 6 {
		for i := 0; i < 8; i++ {
			for j := 0; j < 2; j++ {
				h(32+i*4+j, 35+i*4-j, i&1)
			}
		}
	}
	for i := 0; i < 2; i++ {
		b(2*i, 2*i+1, 32+16*i, 1-i)
	}
	if n >= 3 {
		for i := 0; i < 2; i++ {
			h(4+2*i, 5+2*i, i)
		}
	}
	if n >= 4 {
		for i := 0; i < 2; i++ {
			b(14-i, 9+i, 48+64*i, 1)
		}
	}
	if n >= 5 {
		for i := 0; i < 4; i++ {
			for j := 0; j < 2; j++ {
				h(16+4*i+j, 19+4*i-j, i&1)
			}
		}
	}
	if n == 6 {
		for i := 0; i < 2; i++ {
			for j := 0; j < 4; j++ {
				b(61-i*8-j, 34+i*8+j, 56-i*32+(j>>1)*64, 1)
			}
		}
	}
	for i := 0; i < 2; i++ {
		h(i, 3-i, 0)
	}
	if n >= 3 {
		b(6, 5, 32, 1)
	}
	if n >= 4 {
		for i := 0; i < 2; i++ {
			for j := 0; j < 2; j++ {
				h(8+4*i+j, 11+4*i-j, i)
			}
		}
	}
	if n >= 5 {
		for i := 0; i < 4; i++ {
			b(29-i, 18+i, 48+(i>>1)*64, 1)
		}
	}
	if n == 6 {
		for i := 0; i < 4; i++ {
			for j := 0; j < 4; j++ {
				h(32+8*i+j, 39+8*i-j, i&1)
			}
		}
	}
	if n >= 3 {
		for i := 0; i < 4; i++ {
			h(i, 7-i, 0)
		}
	}
	if n >= 4 {
		for i := 0; i < 2; i++ {
			b(13-i, 10+i, 32, 1)
		}
	}
	if n >= 5 {
		for i := 0; i < 2; i++ {
			for j := 0; j < 4; j++ {
				h(16+i*8+j, 23+i*8-j, i)
			}
		}
	}
	if n == 6 {
		for i := 0; i < 8; i++ {
			a := 112
			if i < 4 {
				a = 48
			}
			b(59-i, 36+i, a, 1)
		}
	}
	if n >= 4 {
		for i := 0; i < 8; i++ {
			h(i, 15-i, 0)
		}
	}
	if n >= 5 {
		for i := 0; i < 4; i++ {
			b(27-i, 20+i, 32, 1)
		}
	}
	if n == 6 {
		for i := 0; i < 8; i++ {
			h(32+i, 47-i, 0)
			h(48+i, 63-i, 1)
		}
	}
	if n >= 5 {
		for i := 0; i < 16; i++ {
			h(i, 31-i, 0)
		}
	}
	if n == 6 {
		for i := 0; i < 8; i++ {
			b(55-i, 40+i, 32, 1)
		}
	}
	if n == 6 {
		for i := 0; i < 32; i++ {
			h(i, 63-i, 0)
		}
	}
}

func (g *builder) adst8() {
	b := func(a, bb, angle int) { g.b(a, bb, angle, true) }
	h := func(a, bb int) { g.h(a, bb, false) }
	for i := 0; i < 4; i++ {
		b(2*i, 2*i+1, 60-16*i)
	}
	for i := 0; i < 4; i++ {
		h(i, 4+i)
	}
	for i := 0; i < 2; i++ {
		b(4+3*i, 5+i, 48-32*i)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			h(4*j+i, 2+4*j+i)
		}
	}
	for i := 0; i < 2; i++ {
		b(2+4*i, 3+4*i, 32)
	}
}

func (g *builder) adst16() {
	b := func(a, bb, angle int) { g.b(a, bb, angle, true) }
	h := func(a, bb int) { g.h(a, bb, false) }
	for i := 0; i < 8; i++ {
		b(2*i, 2*i+1, 62-8*i)
	}
	for i := 0; i < 8; i++ {
		h(i, 8+i)
	}
	for i := 0; i < 2; i++ {
		b(8+2*i, 9+2*i, 56-32*i)
		b(13+2*i, 12+2*i, 8+32*i)
	}
	for i := 0; i < 4; i++ {
		for j := 0; j < 2; j++ {
			h(8*j+i, 4+8*j+i)
		}
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			b(4+8*j+3*i, 5+8*j+i, 48-32*i)
		}
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 4; j++ {
			h(4*j+i, 2+4*j+i)
		}
	}
	for i := 0; i < 4; i++ {
		b(2+4*i, 3+4*i, 32)
	}
}

func round2(x int64, n uint) int64 { return (x + (1<<n)>>1) >> n }

// Run applies p to t (len 1<<N, the input points) in place with the clamp
// range [lo, hi] for H, in int64 arithmetic: the exact semantics, with no
// 32-bit assumption. It is the portable reference of the kernels.
func Run(p Prog, t []int64, lo, hi int64) {
	n0 := 1 << p.N
	switch p.Kind {
	case Ident:
		for i := 0; i < n0; i++ {
			switch p.N {
			case 2:
				t[i] = round2(t[i]*5793, 12)
			case 3:
				t[i] *= 2
			case 4:
				t[i] = round2(t[i]*11586, 12)
			default:
				t[i] *= 4
			}
		}
		return
	case ADST:
		if p.N == 2 {
			adst4(t)
			return
		}
	}
	var buf [64]int64
	s := buf[:n0]
	for i, k := range p.In {
		s[i] = t[k]
	}
	for _, o := range p.Ops {
		ta, tb := s[o.A], s[o.B]
		if o.K == OpH {
			s[o.A], s[o.B] = clip(lo, hi, ta+tb), clip(lo, hi, ta-tb)
			continue
		}
		c, sn := int64(Cos128(o.Angle)), int64(Sin128(o.Angle))
		u := round2(ta*c-tb*sn, 12)
		v := round2(ta*sn+tb*c, 12)
		if o.Flip {
			u, v = v, u
		}
		s[o.A], s[o.B] = u, v
	}
	for i := 0; i < n0; i++ {
		if p.Neg[i] {
			t[i] = -s[p.Out[i]]
		} else {
			t[i] = s[p.Out[i]]
		}
	}
}

func clip(lo, hi, x int64) int64 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

// ADST4 constants of 7.13.2.6.
const (
	Sinpi19 = 1321
	Sinpi29 = 2482
	Sinpi39 = 3344
	Sinpi49 = 3803
)

func adst4(t []int64) {
	t0, t1, t2, t3 := t[0], t[1], t[2], t[3]
	s0 := Sinpi19*t0 + Sinpi49*t2 + Sinpi29*t3
	s1 := Sinpi29*t0 - Sinpi19*t2 - Sinpi49*t3
	s3 := Sinpi39 * t1
	s2 := Sinpi39 * (t0 - t2 + t3)
	t[0] = round2(s0+s3, 12)
	t[1] = round2(s1+s3, 12)
	t[2] = round2(s2, 12)
	t[3] = round2(s0+s1-s3, 12)
}
