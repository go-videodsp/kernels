//go:build !amd64 || purego

package mc

func vp9ConvPass(dst []byte, ds int, src []byte, off, ss int, taps *[8]int16, w, h int, vertical, avg bool) {
	vp9ConvRef(dst, ds, src, off, ss, taps, w, h, vertical, avg)
}

// vp9ConvFast has no assembly here: it never handles a block.
func vp9ConvFast(dst *byte, ds int, src *byte, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) bool {
	return false
}
