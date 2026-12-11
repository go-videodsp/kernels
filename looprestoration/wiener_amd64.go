//go:build amd64 && !purego

package looprestoration

import "github.com/go-videodsp/kernels/cpu"

// wienerAVX2 filters a block at least 16 samples wide with the arguments of
// wienerArgs (see wiener_amd64.s).
//
//go:noescape
func wienerAVX2(a *wienerArgs)

// wienerDispatch takes the kernel from 16 columns: it works on 16 samples at a
// time and covers the end of a row by overlapping its last block with the
// previous one, which needs a full block in the row; narrower blocks run the
// portable code.
func wienerDispatch(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) {
	if !cpu.HasAVX2 || w < 16 {
		wienerRef(dst, dstStride, src, srcStride, w, h, p, tmp)
		return
	}
	a := makeWienerArgs(dst, dstStride, src, srcStride, w, h, p, tmp)
	wienerAVX2(&a)
}
