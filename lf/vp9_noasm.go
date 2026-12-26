//go:build !amd64 || purego

package lf

// vp9Accel is false: no vector kernel, the row entries decline.
func vp9Accel() bool { return false }

// No row walk in assembly: the Go loops take the row from its first column.
func vp9RowV([]byte, int, int, uint64, int, int, *[64]VP9Thr, []uint8) int { return 0 }

func vp9RowH([]byte, int, int, uint64, int, *[64]VP9Thr, []uint8) int { return 0 }

func vp9Edge8(pix []byte, off, stride int, vertical bool, level vp9Level, t *VP9Thr) {
	vp9RefEdge(pix, off, stride, vertical, level, 8, t.v(), t.v())
}

func vp9Edge(pix []byte, off, stride int, vertical bool, level vp9Level, t0, t1 *VP9Thr) {
	vp9RefEdge(pix, off, stride, vertical, level, 16, t0.v(), t1.v())
}
