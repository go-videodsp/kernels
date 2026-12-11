//go:build arm64 && !purego

package looprestoration

// wienerNEON filters a block at least 8 samples wide with the arguments of
// wienerArgs (see wiener_arm64.s).
//
//go:noescape
func wienerNEON(a *wienerArgs)

// wienerDispatch takes the kernel from 8 columns: it works on 8 samples at a
// time and covers the end of a row by overlapping its last block with the
// previous one, which needs a full block in the row; narrower blocks run the
// portable code.
func wienerDispatch(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) {
	if w < 8 {
		wienerRef(dst, dstStride, src, srcStride, w, h, p, tmp)
		return
	}
	a := makeWienerArgs(dst, dstStride, src, srcStride, w, h, p, tmp)
	wienerNEON(&a)
}
