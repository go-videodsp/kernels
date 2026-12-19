//go:build amd64 && !purego

package cdef

import "github.com/go-videodsp/kernels/cpu"

// directionAVX2 writes the 8 direction costs of the 8x8 block at src (see
// direction_amd64.s). stride is in samples, shift is bitDepth-8.
//
//go:noescape
func directionAVX2(src *uint16, stride, shift int, cost *[8]int32)

func directionCosts(src []uint16, off, stride, shift int, cost *[8]int32) {
	if !cpu.HasAVX2 {
		directionCostsRef(src, off, stride, shift, cost)
		return
	}
	directionAVX2(&src[off], stride, shift, cost)
}
