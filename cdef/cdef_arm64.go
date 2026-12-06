//go:build arm64 && !purego

package cdef

// filterNEON filters a block with the arguments of args (see cdef_arm64.s).
//
//go:noescape
func filterNEON(a *args)

func filterDispatch(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) {
	var a args
	fillArgs(&a, dst, dstOff, dstStride, tile, w, h, p)
	filterNEON(&a)
}
