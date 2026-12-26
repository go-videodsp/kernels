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

// vp8Row runs the kernels edge by edge; VP8FilterRow has proved the windows of
// the whole row.
func vp8Row(y, u, v []byte, yo, uo, vo, ys, cs int, mbs []VP8MBFilter) {
	for i := range mbs {
		m := &mbs[i]
		if m.Edges == 0 {
			continue
		}
		yk, uk, vk := yo+16*i, uo+8*i, vo+8*i
		// 255: see vp8Edge.
		if !vp8AVX2 || m.MBLimit == 255 || m.BLimit == 255 {
			vp8RefMB(y, u, v, yk, uk, vk, ys, cs, m)
			continue
		}
		mb, in, l, h := int(m.MBLimit), int(m.BLimit), int(m.Limit), int(m.Thresh)
		if m.Edges&VP8Left != 0 {
			vp8MbV(&y[yk], ys, mb, l, h)
			vp8MbUVV(&u[uk], &v[vk], cs, mb, l, h)
		}
		if m.Edges&VP8Inner != 0 {
			vp8LfV(&y[yk+4], ys, in, l, h)
			vp8LfV(&y[yk+8], ys, in, l, h)
			vp8LfV(&y[yk+12], ys, in, l, h)
			vp8LfUVV(&u[uk+4], &v[vk+4], cs, in, l, h)
		}
		if m.Edges&VP8Top != 0 {
			vp8MbH(&y[yk], ys, mb, l, h)
			vp8MbUVH(&u[uk], &v[vk], cs, mb, l, h)
		}
		if m.Edges&VP8Inner != 0 {
			vp8LfH(&y[yk+4*ys], ys, in, l, h)
			vp8LfH(&y[yk+8*ys], ys, in, l, h)
			vp8LfH(&y[yk+12*ys], ys, in, l, h)
			vp8LfUVH(&u[uk+4*cs], &v[vk+4*cs], cs, in, l, h)
		}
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
