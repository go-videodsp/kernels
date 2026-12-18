//go:build amd64 && !purego

package mc

import "testing"

// disableAV1Kernels clears the feature flag so that AV1Inter runs the scalar
// path (the assembly would raise SIGILL without AVX2); it returns the restore.
func disableAV1Kernels() func() {
	old := av1AVX2
	av1AVX2 = false
	return func() { av1AVX2 = old }
}

func av1KernelsActive() bool { return av1AVX2 }

func TestAV1WarpWithoutKernels(t *testing.T) {
	defer disableAV1Kernels()()
	TestAV1WarpMatchesOracle(t)
}

// Without AVX2 the dispatcher must take the scalar path, on hosts that have
// AVX2 too.
func TestAV1InterWithoutAVX2(t *testing.T) {
	defer disableAV1Kernels()()
	if av1Fast(make([]int32, 16), 4, 4, make([]uint16, 200), 20, &[8]int16{}, &[8]int16{}, 3, 11, make([]int16, 100)) {
		t.Fatal("the kernels ran without AVX2")
	}
	TestAV1InterMatchesOracle(t)
}
