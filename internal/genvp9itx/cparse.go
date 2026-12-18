package main

import (
	_ "embed"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// The 1-D transforms are read from libvpx v1.17.0's own source text
// (ref/inv_txfm.c, constants in ref/txfm_common.h), never retyped: the same
// text is traced into vector code (Tracer) and printed as a scalar Go
// reference for the tests (goRef).

//go:embed ref/inv_txfm.c
var invTxfmC string

//go:embed ref/txfm_common.h
var txfmCommonH string

var constRE = regexp.MustCompile(`static const tran_coef_t (\w+) = (-?\d+);`)

func constants() map[string]int {
	m := map[string]int{}
	for _, s := range constRE.FindAllStringSubmatch(txfmCommonH, -1) {
		v, _ := strconv.Atoi(s[2])
		m[s[1]] = v
	}
	return m
}

var typeNames = map[string]bool{
	"tran_high_t": true, "tran_low_t": true, "int16_t": true, "int32_t": true,
	"int": true, "int64_t": true,
}

// tokens splits C text, dropping comments.
func tokens(src string) []string {
	var out []string
	for i := 0; i < len(src); {
		c := src[i]
		switch {
		case c == ' ' || c == '\n' || c == '\t' || c == '\r':
			i++
		case strings.HasPrefix(src[i:], "//"):
			for i < len(src) && src[i] != '\n' {
				i++
			}
		case strings.HasPrefix(src[i:], "/*"):
			i += 2
			for !strings.HasPrefix(src[i:], "*/") {
				i++
			}
			i += 2
		case c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z':
			j := i
			for j < len(src) && (src[j] == '_' || src[j] >= 'a' && src[j] <= 'z' || src[j] >= 'A' && src[j] <= 'Z' || src[j] >= '0' && src[j] <= '9') {
				j++
			}
			out = append(out, src[i:j])
			i = j
		case c >= '0' && c <= '9':
			j := i
			for j < len(src) && src[j] >= '0' && src[j] <= '9' {
				j++
			}
			out = append(out, src[i:j])
			i = j
		default:
			out = append(out, string(c))
			i++
		}
	}
	return out
}

// body returns the tokens between the braces of function name.
func body(name string) []string {
	i := strings.Index(invTxfmC, "void "+name+"(")
	if i < 0 {
		panic("no function " + name)
	}
	t := tokens(invTxfmC[i:])
	j := 0
	for t[j] != "{" {
		j++
	}
	depth := 0
	for k := j; k < len(t); k++ {
		switch t[k] {
		case "{":
			depth++
		case "}":
			depth--
			if depth == 0 {
				return t[j+1 : k]
			}
		}
	}
	panic("unbalanced " + name)
}

// skipIf returns the index after an if statement starting at t[i]. The
// zero-input early exits are the only ifs of the 1-D transforms; their result
// (zeros) is what the straight-line code computes anyway.
func skipIf(t []string, i int) int {
	i++ // if
	for depth := 0; ; i++ {
		if t[i] == "(" {
			depth++
		} else if t[i] == ")" {
			depth--
			if depth == 0 {
				i++
				break
			}
		}
	}
	if t[i] != "{" {
		panic("if without a block")
	}
	for depth := 0; ; i++ {
		if t[i] == "{" {
			depth++
		} else if t[i] == "}" {
			depth--
			if depth == 0 {
				return i + 1
			}
		}
	}
}

// ---- the traced value.

type lt struct {
	n *Node
	c int
}

// A group is a linear form of narrow vectors (kept as one madd group), or a
// wide value already built. A frozen group came from a named product and keeps
// its identity, so s0+s4 and s0-s4 share the products of s0 and s4.
type group struct {
	terms  []lt
	w      *W
	frozen bool
	neg    bool
}

// Val is a sum of groups, or a constant.
type Val struct {
	groups []group
	isC    bool
	cv     int
}

type tracer struct {
	d     *Dag
	k     map[string]int
	vars  map[string]Val
	arrs  map[string][]Val
	t     []string
	p     int
	input []*Node
}

func narrowVal(n *Node) Val {
	if n == nil {
		return Val{}
	}
	return Val{groups: []group{{terms: []lt{{n, 1}}}}}
}

func constVal(c int) Val { return Val{isC: true, cv: c} }

func mergeTerms(a, b []lt) []lt {
	m := map[*Node]int{}
	for _, x := range a {
		m[x.n] += x.c
	}
	for _, x := range b {
		m[x.n] += x.c
	}
	var out []lt
	for n, c := range m {
		if c != 0 {
			out = append(out, lt{n, c})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].n.id < out[j].n.id })
	return out
}

func (tr *tracer) add(x, y Val) Val {
	if x.isC && y.isC {
		return constVal(x.cv + y.cv)
	}
	if x.isC || y.isC {
		panic("constant in a vector sum")
	}
	var merged []lt
	var out []group
	for _, g := range append(append([]group{}, x.groups...), y.groups...) {
		if g.frozen || g.w != nil {
			out = append(out, g)
		} else {
			merged = mergeTerms(merged, g.terms)
		}
	}
	if len(merged) > 0 {
		out = append([]group{{terms: merged}}, out...)
	}
	return Val{groups: out}
}

func (tr *tracer) neg(x Val) Val {
	if x.isC {
		return constVal(-x.cv)
	}
	out := make([]group, len(x.groups))
	for i, g := range x.groups {
		if g.frozen || g.w != nil {
			g.neg = !g.neg
		} else {
			ts := make([]lt, len(g.terms))
			for j, t := range g.terms {
				ts[j] = lt{t.n, -t.c}
			}
			g.terms = ts
		}
		out[i] = g
	}
	return Val{groups: out}
}

func (tr *tracer) mul(x, y Val) Val {
	if x.isC && y.isC {
		return constVal(x.cv * y.cv)
	}
	if y.isC {
		x, y = y, x
	}
	if !x.isC {
		panic("product of two vectors")
	}
	k := x.cv
	out := make([]group, 0, len(y.groups))
	for _, g := range y.groups {
		if g.w != nil {
			if k != 1 && k != -1 {
				panic("scaled wide value")
			}
			if k == -1 {
				g.neg = !g.neg
			}
			out = append(out, g)
			continue
		}
		ts := make([]lt, 0, len(g.terms))
		s := k
		if g.neg {
			s = -s
		}
		for _, t := range g.terms {
			if t.c*s != 0 {
				ts = append(ts, lt{t.n, t.c * s})
			}
		}
		out = append(out, group{terms: ts})
	}
	return Val{groups: out}
}

func (tr *tracer) freeze(v Val) Val {
	if v.isC {
		return v
	}
	out := make([]group, len(v.groups))
	for i, g := range v.groups {
		for _, t := range g.terms {
			if t.c != 1 && t.c != -1 {
				g.frozen = true
			}
		}
		out[i] = g
	}
	return Val{groups: out}
}

// lowerWide builds the 32-bit sum of v.
func (tr *tracer) lowerWide(v Val) W {
	var pos, negs []W
	for _, g := range v.groups {
		var w W
		if g.w != nil {
			w = *g.w
		} else {
			for i := 0; i < len(g.terms); i += 2 {
				a := g.terms[i]
				var b lt
				if i+1 < len(g.terms) {
					b = g.terms[i+1]
				}
				w = tr.d.WAdd(w, tr.d.Madd(a.n, a.c, b.n, b.c))
			}
		}
		if w.zero() {
			continue
		}
		if g.neg {
			negs = append(negs, w)
		} else {
			pos = append(pos, w)
		}
	}
	var s W
	for _, w := range pos {
		s = tr.d.WAdd(s, w)
	}
	for _, w := range negs {
		s = tr.d.WSub(s, w)
	}
	return s
}

// lowerNarrow is the wrapping 16-bit sum of a value made of unit terms only.
func (tr *tracer) lowerNarrow(v Val) *Node {
	var pos, negs []*Node
	for _, g := range v.groups {
		if g.w != nil {
			panic("narrow sum of a wide value")
		}
		for _, t := range g.terms {
			c := t.c
			if g.neg {
				c = -c
			}
			switch c {
			case 1:
				pos = append(pos, t.n)
			case -1:
				negs = append(negs, t.n)
			default:
				panic("narrow sum with a scaled term")
			}
		}
	}
	var s *Node
	for _, n := range pos {
		s = tr.d.Add(s, n)
	}
	for _, n := range negs {
		s = tr.d.Sub(s, n)
	}
	return s
}

// ---- the evaluator.

func (tr *tracer) peek() string { return tr.t[tr.p] }
func (tr *tracer) next() string { s := tr.t[tr.p]; tr.p++; return s }
func (tr *tracer) expect(s string) {
	if g := tr.next(); g != s {
		panic(fmt.Sprintf("expected %q, got %q at %d", s, g, tr.p))
	}
}

func (tr *tracer) expr() Val {
	v := tr.term()
	for tr.peek() == "+" || tr.peek() == "-" {
		if tr.next() == "+" {
			v = tr.add(v, tr.term())
		} else {
			v = tr.add(v, tr.neg(tr.term()))
		}
	}
	return v
}

func (tr *tracer) term() Val {
	v := tr.unary()
	for tr.peek() == "*" || tr.peek() == "/" {
		if tr.next() == "/" {
			y := tr.unary()
			if !v.isC || !y.isC || y.cv == 0 {
				panic("division of a vector")
			}
			v = constVal(v.cv / y.cv)
			continue
		}
		v = tr.mul(v, tr.unary())
	}
	return v
}

func (tr *tracer) unary() Val {
	if tr.peek() == "-" {
		tr.next()
		return tr.neg(tr.unary())
	}
	// a cast
	if tr.peek() == "(" && typeNames[tr.t[tr.p+1]] && tr.t[tr.p+2] == ")" {
		tr.p += 3
		return tr.unary()
	}
	return tr.primary()
}

func (tr *tracer) primary() Val {
	s := tr.next()
	switch {
	case s == "(":
		v := tr.expr()
		tr.expect(")")
		return v
	case s[0] >= '0' && s[0] <= '9':
		n, _ := strconv.Atoi(s)
		return constVal(n)
	case s == "WRAPLOW":
		tr.expect("(")
		v := tr.expr()
		tr.expect(")")
		return tr.wraplow(v)
	case s == "dct_const_round_shift":
		tr.expect("(")
		v := tr.expr()
		tr.expect(")")
		return narrowVal(tr.d.Narrow(tr.lowerWide(v)))
	}
	if tr.peek() == "[" {
		tr.next()
		i := tr.expr()
		tr.expect("]")
		if !i.isC {
			panic("non-constant index")
		}
		a, ok := tr.arrs[s]
		if !ok || i.cv >= len(a) {
			panic("bad array " + s)
		}
		return a[i.cv]
	}
	if c, ok := tr.k[s]; ok {
		return constVal(c)
	}
	v, ok := tr.vars[s]
	if !ok {
		panic("unknown name " + s)
	}
	return v
}

func (tr *tracer) wraplow(v Val) Val {
	if v.isC {
		panic("WRAPLOW of a constant")
	}
	if len(v.groups) == 1 && v.groups[0].w == nil && len(v.groups[0].terms) == 1 && v.groups[0].terms[0].c == 1 && !v.groups[0].neg {
		return v
	}
	return narrowVal(tr.lowerNarrow(v))
}

// run evaluates the body of the named 1-D transform on the given inputs (nil
// is a zero vector) and returns its n outputs.
func trace(d *Dag, name string, n int, in []*Node) []*Node {
	tr := &tracer{d: d, k: constants(), vars: map[string]Val{}, arrs: map[string][]Val{}, t: body(name)}
	ia := make([]Val, n)
	for i := range ia {
		ia[i] = narrowVal(in[i])
	}
	tr.arrs["input"] = ia
	tr.arrs["output"] = make([]Val, n)
	for tr.p < len(tr.t) {
		switch s := tr.peek(); {
		case s == ";":
			tr.p++
		case s == "if":
			tr.p = skipIf(tr.t, tr.p)
		case typeNames[s]:
			tr.p++
			tr.decl()
		default:
			tr.assign()
		}
	}
	out := make([]*Node, n)
	for i, v := range tr.arrs["output"] {
		out[i] = tr.lowerNarrow(v)
	}
	return out
}

func (tr *tracer) decl() {
	for {
		name := tr.next()
		switch tr.peek() {
		case "[":
			tr.next()
			n := tr.expr()
			tr.expect("]")
			tr.arrs[name] = make([]Val, n.cv)
		case "=":
			tr.next()
			tr.vars[name] = tr.freeze(tr.expr())
		default:
			tr.vars[name] = Val{}
		}
		if tr.peek() == "," {
			tr.next()
			continue
		}
		tr.expect(";")
		return
	}
}

func (tr *tracer) assign() {
	name := tr.next()
	idx := -1
	if tr.peek() == "[" {
		tr.next()
		i := tr.expr()
		tr.expect("]")
		idx = i.cv
	}
	tr.expect("=")
	v := tr.freeze(tr.expr())
	tr.expect(";")
	if idx >= 0 {
		tr.arrs[name][idx] = v
	} else {
		tr.vars[name] = v
	}
}

// ---- the scalar Go reference.

var kindOfType = map[string]bool{}

// goRef prints the named 1-D transform as a Go function over int64.
func goRef(name, goName string) string {
	k := constants()
	t := body(name)
	var b strings.Builder
	fmt.Fprintf(&b, "func %s(input, output []int64) {\n", goName)
	for i := 0; i < len(t); {
		switch s := t[i]; {
		case s == ";":
			i++
		case s == "if":
			i = skipIf(t, i)
		case typeNames[s]:
			i++
			for {
				name := t[i]
				i++
				switch {
				case t[i] == "[":
					fmt.Fprintf(&b, "\tvar %s [%s]int64\n", name, t[i+1])
					i += 3
				case t[i] == "=":
					j := i + 1
					for t[j] != ";" && t[j] != "," {
						j++
					}
					fmt.Fprintf(&b, "\tvar %s int64 = %s\n", name, goExpr(t[i+1:j], k))
					i = j
				default:
					fmt.Fprintf(&b, "\tvar %s int64\n", name)
				}
				if t[i] == "," {
					i++
					continue
				}
				i++ // ;
				break
			}
		default:
			j := i
			for t[j] != ";" {
				j++
			}
			fmt.Fprintf(&b, "\t%s\n", goExpr(t[i:j], k))
			i = j + 1
		}
	}
	b.WriteString("}\n")
	return b.String()
}

func goExpr(t []string, k map[string]int) string {
	var out []string
	for i := 0; i < len(t); i++ {
		s := t[i]
		switch {
		case s == "(" && i+2 < len(t) && typeNames[t[i+1]] && t[i+2] == ")":
			i += 2
		case s == "WRAPLOW":
			out = append(out, "wl")
		case s == "dct_const_round_shift":
			out = append(out, "rs")
		default:
			if c, ok := k[s]; ok {
				s = strconv.Itoa(c)
			}
			out = append(out, s)
		}
	}
	return strings.Join(out, " ")
}
