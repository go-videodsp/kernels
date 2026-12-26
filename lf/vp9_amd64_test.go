//go:build amd64 && !purego

package lf

import (
	"bytes"
	"math/rand"
	"testing"
)

// On a host without AVX2 the walks run no vector instruction: they leave the
// whole row, untouched, to the Go loop, which writes the per-edge sequence.
func TestVP9RowsWithoutAVX2(t *testing.T) {
	old := vp9AVX2
	vp9AVX2 = false
	t.Cleanup(func() { vp9AVX2 = old })
	forceRows(t)
	rng := rand.New(rand.NewSource(25))
	const stride = 160
	const off = 8*stride + 16
	for it := range 300 {
		thr, lfl := flatThr(rng), rowLfl(rng, 32)
		m := rowMasks(rng, 0x7fff)
		a := rowPlane(rng, stride*32)
		b := bytes.Clone(a)
		masks := vp9PackMasks(m[0], m[1], m[2], m[3])
		if col := vp9RowV(b, off, stride, masks, 8, 8, thr, lfl); col != 0 {
			t.Fatalf("vertical: column %d reached without AVX2", col)
		}
		if col := vp9RowH(b, off, stride, masks, 15, thr, lfl); col != 0 {
			t.Fatalf("horizontal: column %d reached without AVX2", col)
		}
		if !bytes.Equal(a, b) {
			t.Fatal("a walk that took no column wrote pixels")
		}
		if !VP9LpfVertRow2(b, off, stride, m[0], m[1], m[2], m[3], false, thr, lfl) ||
			!VP9LpfHorizRow(b, off, stride, m[0], m[1], m[2], m[3], thr, lfl) {
			t.Fatal("declined a row that fits")
		}
		refVertRow2(a, off, stride, m[0], m[1], m[2], m[3], false, thr, lfl)
		refHorizRow(a, off, stride, m[0], m[1], m[2], m[3], thr, lfl)
		if !bytes.Equal(a, b) {
			t.Fatalf("iteration %d: masks %x: differs from the per-edge sequence", it, m)
		}
	}
}
