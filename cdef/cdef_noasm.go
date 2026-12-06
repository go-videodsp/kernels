//go:build (!arm64 && !amd64) || purego

package cdef

func filterDispatch(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) {
	filterRef(dst, dstOff, dstStride, tile, w, h, p)
}
