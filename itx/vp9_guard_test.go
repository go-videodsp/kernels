//go:build unix

package itx

import (
	"bytes"
	"fmt"
	"math/rand"
	"runtime/debug"
	"testing"
	"unsafe"
)

// Both buffers are placed against a PROT_NONE page: the kernel writes only the
// n rows of n bytes of dst (row r at r*stride), and reads only the first k
// coefficients of the first k rows (len (k-1)*n+k), so any access outside
// faults (SetPanicOnFault turns it into a panic).
func TestVP9InverseAddGuardPages(t *testing.T) {
	if !vp9Have() {
		t.Skip("no VP9 kernels on this CPU/build")
	}
	old := debug.SetPanicOnFault(true)
	defer debug.SetPanicOnFault(old)
	rng := rand.New(rand.NewSource(7))
	for _, atEnd := range []bool{true, false} {
		for _, kt := range vp9Kernels {
			n, k, tx := kt[0], kt[1], kt[2]
			for _, stride := range []int{n, n + 5, 64} {
				t.Run(fmt.Sprintf("end=%v/n=%d/k=%d/tx=%d/stride=%d", atEnd, n, k, tx, stride), func(t *testing.T) {
					full := vp9Gen(rng, n, k, 1)
					clen := (k-1)*n + k
					cb := guarded(t, 2*clen, atEnd)
					coef := unsafe.Slice((*int16)(unsafe.Pointer(&cb[0])), clen)
					copy(coef, full[:clen])
					plane := (n-1)*stride + n
					init := randomPlane(rng, plane)
					d := guarded(t, plane, atEnd)
					copy(d, init)
					if !VP9InverseAdd(coef, d, stride, n, k, tx) {
						t.Fatal("kernel refused")
					}
					want := append([]byte(nil), init...)
					vp9Ref2D(full, want, stride, n, tx)
					if !bytes.Equal(d, want) {
						t.Fatalf("first difference at %d", firstDiff(d, want))
					}
				})
			}
		}
	}
}
