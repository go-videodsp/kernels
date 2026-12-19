//go:build arm64 && !purego

package cdef

// directionNEON writes the 8 direction costs of the 8x8 block at src (see
// direction_arm64.s). stride is in samples, shift is bitDepth-8.
//
//go:noescape
func directionNEON(src *uint16, stride, shift int, cost *[8]int32)

func directionCosts(src []uint16, off, stride, shift int, cost *[8]int32) {
	directionNEON(&src[off], stride, shift, cost)
}
