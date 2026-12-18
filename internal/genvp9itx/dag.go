package main

import "fmt"

// A Node is one vector instruction of a straight-line kernel. A nil *Node is a
// vector known to be all zero: every builder folds it away.
type Node struct {
	id   int
	op   string
	a, b *Node
	imm  int // constant index, byte offset, immediate or row, by op
	aux  int // width or second immediate
}

type nkey struct {
	op       string
	a, b     *Node
	imm, aux int
}

// Dag collects the nodes of one kernel, in creation order (a topological one),
// and shares equal nodes.
type Dag struct {
	nodes []*Node
	cse   map[nkey]*Node
	pool  *Pool
}

// Pool is the constant table shared by every kernel: dword pairs (lo | hi<<16
// of a madd constant) or plain dwords, each repeated eight times (32 bytes).
type Pool struct {
	consts []int32
	idx    map[int32]int
}

func newPool() *Pool { return &Pool{idx: map[int32]int{}} }

func newDag(p *Pool) *Dag {
	return &Dag{cse: map[nkey]*Node{}, pool: p}
}

func (d *Dag) mk(op string, a, b *Node, imm, aux int) *Node {
	k := nkey{op, a, b, imm, aux}
	if n, ok := d.cse[k]; ok {
		return n
	}
	n := &Node{id: len(d.nodes), op: op, a: a, b: b, imm: imm, aux: aux}
	d.nodes = append(d.nodes, n)
	d.cse[k] = n
	return n
}

// konst interns a 32-byte constant made of one dword repeated, and returns its
// index.
func (d *Dag) konst(v int32) int {
	p := d.pool
	if i, ok := p.idx[v]; ok {
		return i
	}
	i := len(p.consts)
	p.consts = append(p.consts, v)
	p.idx[v] = i
	return i
}

func pair(c1, c2 int) int32 { return int32(uint32(uint16(int16(c1))) | uint32(uint16(int16(c2)))<<16) }

func (d *Dag) zero() *Node { return d.mk("zero", nil, nil, 0, 0) }

// z returns n, or a materialised zero vector if n is nil.
func (d *Dag) z(n *Node) *Node {
	if n == nil {
		return d.zero()
	}
	return n
}

// ---- 16-bit lane arithmetic (wrapping, as WRAPLOW).

func (d *Dag) Add(a, b *Node) *Node {
	switch {
	case a == nil:
		return b
	case b == nil:
		return a
	}
	if a.id > b.id {
		a, b = b, a
	}
	return d.mk("paddw", a, b, 0, 0)
}

func (d *Dag) Sub(a, b *Node) *Node {
	switch {
	case b == nil:
		return a
	case a == nil:
		return d.mk("psubw", d.zero(), b, 0, 0)
	}
	return d.mk("psubw", a, b, 0, 0)
}

func (d *Dag) Neg(a *Node) *Node { return d.Sub(nil, a) }

// ---- wide (32-bit) values: a W is the low and high halves of the lanes of a
// 128-bit lane, after the interleave of two vectors.

type W struct{ lo, hi *Node }

func (w W) zero() bool { return w.lo == nil }

// Madd is a*c1 + b*c2 per lane, exact in 32 bits. A nil b is the one-term
// product a*c1.
func (d *Dag) Madd(a *Node, c1 int, b *Node, c2 int) W {
	if a == nil || c1 == 0 {
		a, c1 = b, c2
		b, c2 = nil, 0
	}
	if b == nil || c2 == 0 {
		b, c2 = nil, 0
	}
	if a == nil || c1 == 0 {
		return W{}
	}
	if b == nil {
		b = a
	}
	k := d.konst(pair(c1, c2))
	lo := d.mk("unpcklwd", a, b, 0, 0)
	hi := d.mk("unpckhwd", a, b, 0, 0)
	return W{d.mk("madd", lo, nil, k, 0), d.mk("madd", hi, nil, k, 0)}
}

func (d *Dag) WAdd(x, y W) W {
	switch {
	case x.zero():
		return y
	case y.zero():
		return x
	}
	return W{d.mk("paddd", x.lo, y.lo, 0, 0), d.mk("paddd", x.hi, y.hi, 0, 0)}
}

func (d *Dag) WSub(x, y W) W {
	switch {
	case y.zero():
		return x
	case x.zero():
		panic("0 - wide")
	}
	return W{d.mk("psubd", x.lo, y.lo, 0, 0), d.mk("psubd", x.hi, y.hi, 0, 0)}
}

// Narrow is WRAPLOW(dct_const_round_shift(w)): add 8192, shift right 14, keep
// the low 16 bits of every lane (the wrap), and pack the halves back.
func (d *Dag) Narrow(w W) *Node {
	if w.zero() {
		return nil
	}
	rnd := d.konst(8192)
	msk := d.konst(0xffff)
	half := func(x *Node) *Node {
		x = d.mk("paddd", x, nil, rnd, 1) // immediate-constant form
		x = d.mk("psrad14", x, nil, 0, 0)
		return d.mk("pand", x, nil, msk, 0)
	}
	return d.mk("packusdw", half(w.lo), half(w.hi), 0, 0)
}

// ---- transposes and the final stage.

func (d *Dag) unpack(op string, a, b *Node) *Node {
	if a == nil && b == nil {
		return nil
	}
	return d.mk(op, d.z(a), d.z(b), 0, 0)
}

// transpose8 transposes eight vectors of eight 16-bit lanes (per 128-bit lane).
func (d *Dag) transpose8(r []*Node) []*Node {
	a := make([]*Node, 8)
	for i := 0; i < 4; i++ {
		a[2*i] = d.unpack("unpcklwd", r[2*i], r[2*i+1])
		a[2*i+1] = d.unpack("unpckhwd", r[2*i], r[2*i+1])
	}
	b := make([]*Node, 8)
	b[0] = d.unpack("unpckldq", a[0], a[2])
	b[1] = d.unpack("unpckhdq", a[0], a[2])
	b[2] = d.unpack("unpckldq", a[1], a[3])
	b[3] = d.unpack("unpckhdq", a[1], a[3])
	b[4] = d.unpack("unpckldq", a[4], a[6])
	b[5] = d.unpack("unpckhdq", a[4], a[6])
	b[6] = d.unpack("unpckldq", a[5], a[7])
	b[7] = d.unpack("unpckhdq", a[5], a[7])
	c := make([]*Node, 8)
	for i := 0; i < 4; i++ {
		c[2*i] = d.unpack("unpcklqdq", b[i], b[i+4])
		c[2*i+1] = d.unpack("unpckhqdq", b[i], b[i+4])
	}
	return c
}

// transpose16 transposes sixteen vectors of sixteen lanes.
func (d *Dag) transpose16(r []*Node) []*Node {
	t := d.transpose8(r[:8])
	u := d.transpose8(r[8:])
	c := make([]*Node, 16)
	for i := 0; i < 8; i++ {
		if t[i] == nil && u[i] == nil {
			continue
		}
		c[i] = d.mk("perm2i128", d.z(t[i]), d.z(u[i]), 0x20, 0)
		c[i+8] = d.mk("perm2i128", d.z(t[i]), d.z(u[i]), 0x31, 0)
	}
	return c
}

func (d *Dag) transpose(lanes int, r []*Node) []*Node {
	if len(r) != lanes {
		panic(fmt.Sprintf("transpose %d of %d", lanes, len(r)))
	}
	if lanes == 8 {
		return d.transpose8(r)
	}
	return d.transpose16(r)
}
