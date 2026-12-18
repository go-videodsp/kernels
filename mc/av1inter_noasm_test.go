//go:build !(amd64 || arm64) || purego

package mc

// av1KernelsActive reports whether AV1Inter has kernels on this build: none.
func av1KernelsActive() bool { return false }
