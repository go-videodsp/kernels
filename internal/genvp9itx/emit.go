package main

import (
	"fmt"
	"sort"
	"strings"
)

// emitter turns the dag of one kernel into Go assembler: dead nodes are
// dropped, then the nodes run in creation order with sixteen vector registers.
// When a value must leave its register the one used furthest ahead goes (Belady
// again): inputs and zeros are recomputed, anything else is stored in a stack
// slot once and reloaded.
type emitter struct {
	s     spec
	d     *Dag
	sched []*Node
	pos   map[*Node]int
	uses  map[*Node][]int
	cur   map[*Node]int // next-use cursor
	reg   map[*Node]int
	in    [16]*Node
	slot  map[*Node]int
	nslot int
	out   []string
	y     bool
}

func isRoot(n *Node) bool { return n.op == "stlo" || n.op == "sthi" }

func remat(n *Node) bool { return n.op == "load" || n.op == "zero" }

func (e *emitter) v(r int) string {
	if e.y {
		return fmt.Sprintf("Y%d", r)
	}
	return fmt.Sprintf("X%d", r)
}

func (e *emitter) x(r int) string { return fmt.Sprintf("X%d", r) }

func (e *emitter) line(f string, a ...any) { e.out = append(e.out, "\t"+fmt.Sprintf(f, a...)) }

func constMem(i int) string { return fmt.Sprintf("vp9k<>+%d(SB)", 32*i) }

func schedule(d *Dag) []*Node {
	live := map[*Node]bool{}
	var mark func(n *Node)
	mark = func(n *Node) {
		if n == nil || live[n] {
			return
		}
		live[n] = true
		mark(n.a)
		mark(n.b)
	}
	for _, n := range d.nodes {
		if isRoot(n) {
			mark(n)
		}
	}
	var s []*Node
	for _, n := range d.nodes {
		if live[n] {
			s = append(s, n)
		}
	}
	return s
}

func newEmitter(s spec, d *Dag) *emitter {
	e := &emitter{s: s, d: d, pos: map[*Node]int{}, uses: map[*Node][]int{}, cur: map[*Node]int{},
		reg: map[*Node]int{}, slot: map[*Node]int{}, y: s.lanes() == 16}
	e.sched = schedule(d)
	for i, n := range e.sched {
		e.pos[n] = i
	}
	for i, n := range e.sched {
		for _, o := range []*Node{n.a, n.b} {
			if o == nil {
				continue
			}
			u := e.uses[o]
			if len(u) == 0 || u[len(u)-1] != i {
				e.uses[o] = append(u, i)
			}
		}
	}
	return e
}

// next is the position of the first use of n after position i, or a large
// number if there is none.
func (e *emitter) next(n *Node, i int) int {
	u := e.uses[n]
	c := e.cur[n]
	for c < len(u) && u[c] <= i {
		c++
	}
	e.cur[n] = c
	if c == len(u) {
		return 1 << 30
	}
	return u[c]
}

// freeReg returns a register not holding a pinned value, evicting if needed.
func (e *emitter) freeReg(i int, pinned map[*Node]bool) int {
	for r := 0; r < 16; r++ {
		if e.in[r] == nil {
			return r
		}
	}
	best, bestUse := -1, -1
	for r := 0; r < 16; r++ {
		n := e.in[r]
		if pinned[n] {
			continue
		}
		u := e.next(n, i)
		// Prefer a value that needs no store when the uses are equally far.
		if u > bestUse || (u == bestUse && (remat(n) || e.hasSlot(n))) {
			best, bestUse = r, u
		}
	}
	if best < 0 {
		panic("no register to evict")
	}
	e.evict(best)
	return best
}

func (e *emitter) hasSlot(n *Node) bool { _, ok := e.slot[n]; return ok }

func (e *emitter) evict(r int) {
	n := e.in[r]
	if !remat(n) && !e.hasSlot(n) {
		e.slot[n] = e.nslot
		e.nslot++
		e.line("VMOVDQU %s, %d(SP)", e.v(r), 32*e.slot[n])
	}
	delete(e.reg, n)
	e.in[r] = nil
}

func (e *emitter) place(n *Node, r int) {
	e.reg[n] = r
	e.in[r] = n
}

func (e *emitter) release(n *Node) {
	r := e.reg[n]
	delete(e.reg, n)
	e.in[r] = nil
}

func (e *emitter) loadText(n *Node, r int) string {
	switch n.op {
	case "zero":
		return fmt.Sprintf("VPXOR %s, %s, %s", e.v(r), e.v(r), e.v(r))
	case "load":
		switch n.aux {
		case 8:
			return fmt.Sprintf("VMOVQ %d(SI), %s", n.imm, e.x(r))
		case 16:
			return fmt.Sprintf("VMOVDQU %d(SI), %s", n.imm, e.x(r))
		}
		return fmt.Sprintf("VMOVDQU %d(SI), %s", n.imm, e.v(r))
	}
	panic("not rematerialisable: " + n.op)
}

func (e *emitter) reload(n *Node, i int, pinned map[*Node]bool) {
	r := e.freeReg(i, pinned)
	if remat(n) {
		e.line("%s", e.loadText(n, r))
	} else {
		e.line("VMOVDQU %d(SP), %s", 32*e.slot[n], e.v(r))
	}
	e.place(n, r)
}

func (e *emitter) dstMem(row, col int) string {
	e.line("IMUL3Q $%d, DX, R10", row)
	return fmt.Sprintf("%d(DI)(R10*1)", col)
}

var binop = map[string]string{
	"paddw": "VPADDW", "psubw": "VPSUBW", "paddd": "VPADDD", "psubd": "VPSUBD",
	"unpcklwd": "VPUNPCKLWD", "unpckhwd": "VPUNPCKHWD", "unpckldq": "VPUNPCKLDQ",
	"unpckhdq": "VPUNPCKHDQ", "unpcklqdq": "VPUNPCKLQDQ", "unpckhqdq": "VPUNPCKHQDQ",
	"packusdw": "VPACKUSDW", "packub": "VPACKUSWB",
}

func (e *emitter) run() string {
	for i, n := range e.sched {
		pinned := map[*Node]bool{}
		for _, o := range []*Node{n.a, n.b} {
			if o != nil {
				pinned[o] = true
			}
		}
		for _, o := range []*Node{n.a, n.b} {
			if o != nil {
				if _, ok := e.reg[o]; !ok {
					e.reload(o, i, pinned)
				}
			}
		}
		ra, rb := -1, -1
		if n.a != nil {
			ra = e.reg[n.a]
		}
		if n.b != nil {
			rb = e.reg[n.b]
		}
		// The operands that die here free their registers before the result
		// is placed.
		dead := map[*Node]bool{}
		for _, o := range []*Node{n.a, n.b} {
			if o != nil && e.next(o, i) == 1<<30 {
				dead[o] = true
			}
		}
		if isRoot(n) {
			e.store(n, ra)
			for o := range dead {
				e.release(o)
			}
			continue
		}
		for o := range dead {
			e.release(o)
		}
		live := map[*Node]bool{}
		for _, o := range []*Node{n.a, n.b} {
			if o != nil && !dead[o] {
				live[o] = true
			}
		}
		rd := e.freeReg(i, live)
		e.place(n, rd)
		e.op(n, rd, ra, rb)
	}
	return e.text()
}

func (e *emitter) store(n *Node, r int) {
	mem := e.dstMem(n.imm, n.aux)
	switch {
	case n.op == "stlo" && !e.y:
		e.line("VMOVQ %s, %s", e.x(r), mem)
	case n.op == "stlo":
		e.line("VMOVDQU %s, %s", e.x(r), mem)
	case n.op == "sthi" && !e.y:
		e.line("VPEXTRQ $1, %s, %s", e.x(r), mem)
	default:
		e.line("VEXTRACTI128 $1, %s, %s", e.v(r), mem)
	}
}

func (e *emitter) op(n *Node, rd, ra, rb int) {
	switch n.op {
	case "zero", "load":
		e.line("%s", e.loadText(n, rd))
	case "loadd":
		mem := e.dstMem(n.imm, n.aux)
		e.line("VPMOVZXBW %s, %s", mem, e.v(rd))
	case "madd":
		e.line("VPMADDWD %s, %s, %s", constMem(n.imm), e.v(ra), e.v(rd))
	case "pmulhrsw":
		e.line("VPMULHRSW %s, %s, %s", constMem(n.imm), e.v(ra), e.v(rd))
	case "pand":
		e.line("VPAND %s, %s, %s", constMem(n.imm), e.v(ra), e.v(rd))
	case "psrad14":
		e.line("VPSRAD $14, %s, %s", e.v(ra), e.v(rd))
	case "permq":
		e.line("VPERMQ $0x%x, %s, %s", n.imm, e.v(ra), e.v(rd))
	case "perm2i128":
		e.line("VPERM2I128 $0x%x, %s, %s, %s", n.imm, e.v(rb), e.v(ra), e.v(rd))
	case "paddd":
		if n.aux == 1 {
			e.line("VPADDD %s, %s, %s", constMem(n.imm), e.v(ra), e.v(rd))
			return
		}
		fallthrough
	default:
		m, ok := binop[n.op]
		if !ok {
			panic("no emission for " + n.op)
		}
		e.line("%s %s, %s, %s", m, e.v(rb), e.v(ra), e.v(rd))
	}
}

func (e *emitter) text() string {
	var b strings.Builder
	frame := 32 * e.nslot
	fmt.Fprintf(&b, "// func %s(input *int16, dst *byte, stride int)\n", e.s.name())
	fmt.Fprintf(&b, "TEXT ·%s(SB), 0, $%d-24\n", e.s.name(), frame)
	b.WriteString("\tMOVQ input+0(FP), SI\n\tMOVQ dst+8(FP), DI\n\tMOVQ stride+16(FP), DX\n")
	for _, l := range e.out {
		b.WriteString(l + "\n")
	}
	b.WriteString("\tVZEROUPPER\n\tRET\n\n")
	return b.String()
}

func rodata(p *Pool) string {
	var b strings.Builder
	for i, c := range p.consts {
		q := uint64(uint32(c))
		q |= q << 32
		for o := 0; o < 32; o += 8 {
			fmt.Fprintf(&b, "DATA vp9k<>+%d(SB)/8, $0x%016x\n", 32*i+o, q)
		}
	}
	fmt.Fprintf(&b, "GLOBL vp9k<>(SB), RODATA|NOPTR, $%d\n\n", 32*len(p.consts))
	return b.String()
}

var _ = sort.Ints
