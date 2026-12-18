package main

import "testing"

func newTestTracer() (*tracer, *Dag) {
	d := newDag(newPool())
	return &tracer{d: d, vars: map[string]Val{}, arrs: map[string][]Val{}}, d
}

func TestTracerConstantArithmetic(t *testing.T) {
	tr, d := newTestTracer()
	n := d.mk("load", nil, nil, 0, 16)
	v := narrowVal(n)

	if s := tr.add(constVal(2), constVal(3)); !s.isC || s.cv != 5 {
		t.Errorf("2+3 = %+v", s)
	}
	if s := tr.neg(constVal(4)); !s.isC || s.cv != -4 {
		t.Errorf("-4 = %+v", s)
	}
	if s := tr.mul(constVal(3), constVal(4)); !s.isC || s.cv != 12 {
		t.Errorf("3*4 = %+v", s)
	}
	// A constant times a vector scales its terms, whichever side it is on.
	for _, s := range []Val{tr.mul(constVal(3), v), tr.mul(v, constVal(3))} {
		if s.isC || len(s.groups) != 1 || len(s.groups[0].terms) != 1 || s.groups[0].terms[0].c != 3 {
			t.Errorf("3*v = %+v", s)
		}
	}
	// freeze leaves a constant alone, and freezes a vector scaled by 3 but not
	// one scaled by 1 or -1.
	if f := tr.freeze(constVal(7)); !f.isC || f.cv != 7 {
		t.Errorf("freeze(7) = %+v", f)
	}
	if f := tr.freeze(tr.mul(constVal(3), v)); !f.groups[0].frozen {
		t.Error("a x3 group is not frozen")
	}
	if f := tr.freeze(tr.neg(v)); f.groups[0].frozen {
		t.Error("a x-1 group is frozen")
	}
}

// WRAPLOW of a bare vector is that vector (no node is added); of a sum it
// builds the narrowing.
func TestWraplowShortcut(t *testing.T) {
	tr, d := newTestTracer()
	a := narrowVal(d.mk("load", nil, nil, 0, 16))
	b := narrowVal(d.mk("load", nil, nil, 16, 16))
	before := len(d.nodes)
	if w := tr.wraplow(a); len(d.nodes) != before || len(w.groups) != 1 || w.groups[0].terms[0].n != a.groups[0].terms[0].n {
		t.Errorf("WRAPLOW of a bare vector added %d nodes", len(d.nodes)-before)
	}
	// The bare vector is returned as it is: nothing is allocated.
	if n := testing.AllocsPerRun(100, func() { tr.wraplow(a) }); n != 0 {
		t.Errorf("WRAPLOW of a bare vector allocates %v times", n)
	}
	if tr.wraplow(tr.add(a, b)); len(d.nodes) == before {
		t.Error("WRAPLOW of a sum added no node")
	}
	before = len(d.nodes)
	if w := tr.wraplow(tr.neg(a)); len(d.nodes) == before || w.groups[0].terms[0].c != 1 {
		t.Errorf("WRAPLOW of -a = %+v", w)
	}
}

func TestMaddDegenerateOperands(t *testing.T) {
	d := newDag(newPool())
	a := d.mk("load", nil, nil, 0, 16)
	b := d.mk("load", nil, nil, 16, 16)
	if !d.Madd(nil, 0, nil, 0).zero() || !d.Madd(a, 0, nil, 0).zero() || !d.Madd(nil, 3, b, 0).zero() || !d.Madd(a, 0, b, 0).zero() {
		t.Error("a product with no non-zero term is not zero")
	}
	if d.Madd(a, 3, nil, 0).zero() || d.Madd(nil, 0, b, 5).zero() || d.Madd(a, 0, b, 5).zero() {
		t.Error("a product with a non-zero term is zero")
	}
	// A leading zero term is dropped: the same nodes as the one-term product.
	if x, y := d.Madd(a, 0, b, 5), d.Madd(b, 5, nil, 0); x != y {
		t.Error("Madd(a,0,b,5) differs from Madd(b,5)")
	}
	if x, y := d.Madd(nil, 0, b, 5), d.Madd(b, 5, nil, 0); x != y {
		t.Error("Madd(nil,0,b,5) differs from Madd(b,5)")
	}
	// A trailing zero term is dropped the same way.
	if x, y := d.Madd(a, 3, b, 0), d.Madd(a, 3, nil, 0); x != y {
		t.Error("Madd(a,3,b,0) differs from Madd(a,3)")
	}
}
