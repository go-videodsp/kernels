package main

import (
	"strings"
	"testing"
)

// mustPanic fails unless f panics with a message containing want: every guard
// of the generator refuses an input it cannot lower, instead of emitting wrong
// code.
func mustPanic(t *testing.T, want string, f func()) {
	t.Helper()
	defer func() {
		t.Helper()
		r := recover()
		if r == nil {
			t.Errorf("no panic, want %q", want)
			return
		}
		if s, ok := r.(string); ok && !strings.Contains(s, want) {
			t.Errorf("panic %q, want %q", s, want)
		}
	}()
	f()
}

func wideVal(d *Dag) Val {
	a := d.mk("load", nil, nil, 0, 16)
	b := d.mk("load", nil, nil, 16, 16)
	w := d.Madd(a, 3, b, 5)
	return Val{groups: []group{{w: &w}}}
}

func TestParserRefusals(t *testing.T) {
	mustPanic(t, "no function", func() { body("nosuch_c") })

	saved := invTxfmC
	invTxfmC = "void unbalanced_c(void) { {"
	defer func() { invTxfmC = saved }()
	mustPanic(t, "unbalanced", func() { body("unbalanced_c") })
	invTxfmC = saved

	mustPanic(t, "if without a block", func() { skipIf(tokens("if ( x ) y ;"), 0) })
}

func TestTracerRefusals(t *testing.T) {
	tr, d := newTestTracer()
	v := narrowVal(d.mk("load", nil, nil, 0, 16))

	mustPanic(t, "constant in a vector sum", func() { tr.add(constVal(1), v) })
	mustPanic(t, "constant in a vector sum", func() { tr.add(v, constVal(1)) })
	mustPanic(t, "product of two vectors", func() { tr.mul(v, v) })
	mustPanic(t, "scaled wide value", func() { tr.mul(constVal(3), wideVal(d)) })
	mustPanic(t, "narrow sum of a wide value", func() { tr.lowerNarrow(wideVal(d)) })
	mustPanic(t, "scaled term", func() { tr.lowerNarrow(tr.mul(constVal(3), v)) })
	mustPanic(t, "WRAPLOW of a constant", func() { tr.wraplow(constVal(1)) })

	run := func(src string, setup func(*tracer)) func() {
		return func() {
			u, _ := newTestTracer()
			u.t = tokens(src)
			if setup != nil {
				setup(u)
			}
			u.expr()
		}
	}
	mustPanic(t, "expected", func() { u, _ := newTestTracer(); u.t = tokens("a ;"); u.expect("b") })
	withX := func(u *tracer) { u.vars["x"] = v }
	mustPanic(t, "division of a vector", run("4 / x ;", withX))
	mustPanic(t, "non-constant index", run("a [ x ] ;", func(u *tracer) { withX(u); u.arrs["a"] = make([]Val, 2) }))
	mustPanic(t, "bad array", run("b [ 0 ] ;", nil))
	mustPanic(t, "bad array", run("a [ 5 ] ;", func(u *tracer) { u.arrs["a"] = make([]Val, 2) }))
	mustPanic(t, "unknown name", run("zz ;", nil))
}

func TestTracerWideGroups(t *testing.T) {
	tr, d := newTestTracer()
	w := wideVal(d)
	// Times 1 and -1 keep the wide group, the second flipping its sign.
	if m := tr.mul(constVal(1), w); m.groups[0].neg {
		t.Error("1 * wide is negated")
	}
	if m := tr.mul(w, constVal(-1)); !m.groups[0].neg {
		t.Error("-1 * wide is not negated")
	}
	if s := tr.lowerWide(w); s.zero() {
		t.Error("a wide group lowers to zero")
	}
	// A lone subtracted group would be 0 - wide, which is refused.
	mustPanic(t, "0 - wide", func() { tr.lowerWide(tr.neg(w)) })
}

func TestTracerNegatedFrozenGroups(t *testing.T) {
	tr, d := newTestTracer()
	n := d.mk("load", nil, nil, 0, 16)
	v := narrowVal(n)
	f := tr.neg(tr.freeze(tr.mul(constVal(3), v)))
	if !f.groups[0].neg {
		t.Fatal("negated frozen group is not marked")
	}
	if m := tr.mul(constVal(2), f); m.groups[0].terms[0].c != -6 {
		t.Errorf("2 * -(3v) = %+v", m.groups[0].terms)
	}
	// An empty group lowers to nothing.
	if s := tr.lowerWide(Val{groups: []group{{}}}); !s.zero() {
		t.Error("an empty group lowers to a value")
	}
	// Unit terms with the group sign: neg(+1) and neg(-1).
	if tr.lowerNarrow(Val{groups: []group{{terms: []lt{{n, 1}}, neg: true}}}) == nil ||
		tr.lowerNarrow(Val{groups: []group{{terms: []lt{{n, -1}}, neg: true}}}) == nil {
		t.Error("a signed unit group lowers to nothing")
	}
}

func TestDagDegenerateOperands(t *testing.T) {
	d := newDag(newPool())
	a := d.mk("load", nil, nil, 0, 16)
	b := d.mk("load", nil, nil, 16, 16)
	if d.Add(a, nil) != a || d.Add(nil, b) != b {
		t.Error("Add with a nil operand")
	}
	if d.Add(b, a) != d.Add(a, b) {
		t.Error("Add is not commutative in the node it builds")
	}
	if d.Sub(a, nil) != a {
		t.Error("Sub(a, nil)")
	}
	if n := d.Neg(a); n.op != "psubw" || n.a.op != "zero" {
		t.Errorf("Neg = %+v", n)
	}
	w := d.Madd(a, 3, b, 5)
	if d.WAdd(w, W{}) != w || d.WAdd(W{}, w) != w || d.WSub(w, W{}) != w {
		t.Error("a zero wide operand changes the sum")
	}
	mustPanic(t, "0 - wide", func() { d.WSub(W{}, w) })
	mustPanic(t, "transpose", func() { d.transpose(8, make([]*Node, 3)) })
}

func TestEmitterRefusals(t *testing.T) {
	d := newDag(newPool())
	e := newEmitter(spec{8, 8, 0}, d)
	bogus := d.mk("bogus", nil, nil, 0, 0)
	mustPanic(t, "not rematerialisable", func() { e.loadText(bogus, 0) })
	mustPanic(t, "no emission", func() { e.op(bogus, 0, 0, 0) })

	pinned := map[*Node]bool{}
	for r := range e.in {
		n := d.mk("load", nil, nil, 8*r, 16)
		e.place(n, r)
		pinned[n] = true
	}
	mustPanic(t, "no register to evict", func() { e.freeReg(0, pinned) })
}

func TestSpecShiftAndGofmt(t *testing.T) {
	for n, want := range map[int]int{4: 4, 8: 5, 16: 6, 32: 6} {
		if got := (spec{n, n, 0}).shift(); got != want {
			t.Errorf("shift of %d = %d, want %d", n, got, want)
		}
	}
	mustPanic(t, "", func() { gofmt("not go") })
}
