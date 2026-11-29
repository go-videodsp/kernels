//go:build !amd64 || purego

package mc

func vp9ConvPass(dst []byte, ds int, src []byte, off, ss int, taps *[8]int16, w, h int, vertical, avg bool) {
	vp9ConvRef(dst, ds, src, off, ss, taps, w, h, vertical, avg)
}
