//go:build amd64 && !purego

package cdef

import "github.com/go-videodsp/kernels/cpu"

// filterAVX2 filters a block with the arguments of args (see cdef_amd64.s).
//
//go:noescape
func filterAVX2(a *args)

func filterDispatch(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) {
	if !cpu.HasAVX2 {
		filterRef(dst, dstOff, dstStride, tile, w, h, p)
		return
	}
	var a args
	fillArgs(&a, dst, dstOff, dstStride, tile, w, h, p)
	for i := 0; i < 8; i++ {
		a.vNA[i] = NA
		a.vPri[i] = int16(a.priStr)
		a.vSec[i] = int16(a.secStr)
		for k := range a.vW {
			a.vW[k][i] = int16(a.wt[k])
		}
	}
	a.cnt[0][0], a.cnt[1][0] = int64(a.priShift), int64(a.secShift)
	filterAVX2(&a)
}
