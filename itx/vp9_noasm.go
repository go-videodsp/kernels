//go:build !amd64 || purego

package itx

func vp9Have() bool { return false }

// vp9Kernels is empty: there are no VP9 kernels on this build.
var vp9Kernels [][3]int

func vp9asm(n, k, tx int, input *int16, dst *byte, stride int) bool { return false }
