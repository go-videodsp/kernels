//go:build amd64 && !purego

package cdef

import (
	"testing"

	"github.com/go-videodsp/kernels/cpu"
)

// The AVX2 kernel is the one under test only when the CPU has it: say which.
func TestWhichKernel(t *testing.T) {
	t.Logf("AVX2 kernel in use: %v", cpu.HasAVX2)
}
