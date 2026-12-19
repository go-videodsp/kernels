//go:build (!arm64 && !amd64) || purego

package cdef

func directionCosts(src []uint16, off, stride, shift int, cost *[8]int32) {
	directionCostsRef(src, off, stride, shift, cost)
}
