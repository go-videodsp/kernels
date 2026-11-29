//go:build amd64 && !purego

package lf

import "github.com/go-videodsp/kernels/cpu"

// The kernels filter the sixteen lines of an edge (U's eight and V's eight for
// the UV ones). They need AVX2; elsewhere the reference runs.

var vp8AVX2 bool

func init() { vp8AVX2 = cpu.HasAVX2 }

func vp8Edge(pix []byte, off, stride int, vertical bool, kind vp8Kind, t vp8Thr) {
	// The saturating sum of the blimit test is exact for blimit below 255 (VP8
	// never uses more than 193); the reference takes the rest.
	if !vp8AVX2 || t.blimit == 255 {
		vp8RefEdge(pix, off, stride, vertical, kind, 16, t)
		return
	}
	p := &pix[off]
	b, l, h := int(t.blimit), int(t.limit), int(t.thresh)
	switch {
	case kind == vp8Inner && !vertical:
		vp8LfH(p, stride, b, l, h)
	case kind == vp8Inner:
		vp8LfV(p, stride, b, l, h)
	case kind == vp8MB && !vertical:
		vp8MbH(p, stride, b, l, h)
	case kind == vp8MB:
		vp8MbV(p, stride, b, l, h)
	case !vertical:
		vp8SimpleH(p, stride, b)
	default:
		vp8SimpleV(p, stride, b)
	}
}

func vp8EdgeUV(u, v []byte, uoff, voff, stride int, vertical bool, kind vp8Kind, t vp8Thr) {
	if !vp8AVX2 || t.blimit == 255 {
		vp8RefEdge(u, uoff, stride, vertical, kind, 8, t)
		vp8RefEdge(v, voff, stride, vertical, kind, 8, t)
		return
	}
	pu, pv := &u[uoff], &v[voff]
	b, l, h := int(t.blimit), int(t.limit), int(t.thresh)
	switch {
	case kind == vp8Inner && !vertical:
		vp8LfUVH(pu, pv, stride, b, l, h)
	case kind == vp8Inner:
		vp8LfUVV(pu, pv, stride, b, l, h)
	case !vertical:
		vp8MbUVH(pu, pv, stride, b, l, h)
	default:
		vp8MbUVV(pu, pv, stride, b, l, h)
	}
}
