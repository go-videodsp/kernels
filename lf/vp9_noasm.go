//go:build !amd64 || purego

package lf

// vp9Accel is false: no vector kernel, the row entries decline.
func vp9Accel() bool { return false }

func vp9Edge8(pix []byte, off, stride int, vertical bool, level vp9Level, t vp9Thr) {
	vp9RefEdge(pix, off, stride, vertical, level, 8, t, t)
}

func vp9Edge(pix []byte, off, stride int, vertical bool, level vp9Level, t0, t1 vp9Thr) {
	vp9RefEdge(pix, off, stride, vertical, level, 16, t0, t1)
}
