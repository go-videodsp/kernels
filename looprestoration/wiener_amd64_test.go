//go:build amd64 && !purego

package looprestoration

import (
	"testing"

	"github.com/go-videodsp/kernels/cpu"
)

var kernelExpected = cpu.HasAVX2

func TestWhichKernel(t *testing.T) {
	t.Logf("AVX2 kernel expected: %v", kernelExpected)
}
