//go:build !amd64 || purego

package lf

func vp8Edge(pix []byte, off, stride int, vertical bool, kind vp8Kind, t vp8Thr) {
	vp8RefEdge(pix, off, stride, vertical, kind, 16, t)
}

func vp8Row(y, u, v []byte, yo, uo, vo, ys, cs int, mbs []VP8MBFilter) {
	for i := range mbs {
		vp8RefMB(y, u, v, yo+16*i, uo+8*i, vo+8*i, ys, cs, &mbs[i])
	}
}

func vp8EdgeUV(u, v []byte, uoff, voff, stride int, vertical bool, kind vp8Kind, t vp8Thr) {
	vp8RefEdge(u, uoff, stride, vertical, kind, 8, t)
	vp8RefEdge(v, voff, stride, vertical, kind, 8, t)
}
