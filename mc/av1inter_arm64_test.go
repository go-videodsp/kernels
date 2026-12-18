//go:build arm64 && !purego

package mc

import "testing"

// disableAV1Kernels clears the gate so that AV1Inter runs the scalar path; it
// returns the restore.
func disableAV1Kernels() func() {
	old := av1NEON
	av1NEON = false
	return func() { av1NEON = old }
}

func av1KernelsActive() bool { return av1NEON }

func TestAV1WarpWithoutKernels(t *testing.T) {
	defer disableAV1Kernels()()
	TestAV1WarpMatchesOracle(t)
}

func TestAV1InterWithoutNEON(t *testing.T) {
	defer disableAV1Kernels()()
	if av1Fast(make([]int32, 16), 4, 4, make([]uint16, 200), 20, &[8]int16{}, &[8]int16{}, 3, 11, make([]int16, 100)) {
		t.Fatal("the kernels ran with the gate cleared")
	}
	TestAV1InterMatchesOracle(t)
}
