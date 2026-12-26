package lf

import (
	"bytes"
	"math/bits"
	"math/rand"
	"testing"
)

// flatThr is a table with no blimit of 255, so the assembly walks never stop.
func flatThr(rng *rand.Rand) *[64]VP9Thr {
	t := rowThrTable(rng)
	for i := range t {
		t[i].Mblim = min(t[i].Mblim, 254)
	}
	return t
}

func rowMasks(rng *rand.Rand, keep uint32) (m [4]uint32) {
	for i := range m {
		if rng.Intn(4) != 0 {
			m[i] = rng.Uint32() & rng.Uint32() & keep
		}
	}
	return m
}

// The walk in assembly takes the whole row when nothing stops it, and writes
// what the Go loop writes. On a target without it the entries return 0.
func TestVP9RowWalkMatchesGoLoop(t *testing.T) {
	rng := rand.New(rand.NewSource(21))
	const stride = 160
	const off = 8*stride + 16
	for it := range 3000 {
		thr, lfl := flatThr(rng), rowLfl(rng, 32)
		a := rowPlane(rng, stride*32)
		b := bytes.Clone(a)

		m := rowMasks(rng, 0xffff)
		all := m[0] | m[1] | m[2] | m[3]
		cols := bits.Len32((all | all>>8) & 0xff)
		if cols > 0 {
			col := vp9RowV(b, off, stride, vp9PackMasks(m[0], m[1], m[2], m[3]), cols, 8, thr, lfl)
			if !vp9Accel() {
				if col != 0 {
					t.Fatalf("vertical: no accelerated kernel, yet column %d was reached", col)
				}
			} else {
				if col != cols {
					t.Fatalf("vertical %d: masks %x: stopped at column %d of %d", it, m, col, cols)
				}
				vp9VertRow2(a, off, stride, m[0], m[1], m[2], m[3], all, cols, 8, thr, lfl)
				if !bytes.Equal(a, b) {
					t.Fatalf("vertical %d: masks %x: the walk differs from the Go loop", it, m)
				}
			}
		}

		m = rowMasks(rng, 0x7fff)
		cols = bits.Len32(m[0] | m[1] | m[2] | m[3])
		if cols == 0 {
			continue
		}
		col := vp9RowH(b, off, stride, vp9PackMasks(m[0], m[1], m[2], m[3]), cols, thr, lfl)
		if !vp9Accel() {
			if col != 0 {
				t.Fatalf("horizontal: no accelerated kernel, yet column %d was reached", col)
			}
			continue
		}
		if col < cols {
			t.Fatalf("horizontal %d: masks %x: stopped at column %d of %d", it, m, col, cols)
		}
		vp9HorizRow(a, off, stride, m[0], m[1], m[2], m[3], thr, lfl)
		if !bytes.Equal(a, b) {
			t.Fatalf("horizontal %d: masks %x: the walk differs from the Go loop", it, m)
		}
	}
}

// One block of the row has a blimit of 255, which the walk leaves to the Go
// loop: whichever block it is, the row is the per-edge sequence.
func TestVP9RowsResumeOnBlimit255(t *testing.T) {
	forceRows(t)
	rng := rand.New(rand.NewSource(22))
	const stride = 160
	const off = 8*stride + 16
	for it := range 200 {
		thr := flatThr(rng)
		thr[63].Mblim = 255
		narrow := it&1 != 0
		mv, mh := rowMasks(rng, 0xffff), rowMasks(rng, 0xffff)
		plane := rowPlane(rng, stride*32)
		for block := range 16 {
			lfl := make([]uint8, 32)
			for i := range lfl {
				lfl[i] = uint8(rng.Intn(63))
			}
			lfl[block] = 63
			a, b := bytes.Clone(plane), bytes.Clone(plane)
			if !VP9LpfVertRow2(b, off, stride, mv[0], mv[1], mv[2], mv[3], narrow, thr, lfl) ||
				!VP9LpfHorizRow(b, off, stride, mh[0], mh[1], mh[2], mh[3], thr, lfl) {
				t.Fatal("declined a row that fits")
			}
			refVertRow2(a, off, stride, mv[0], mv[1], mv[2], mv[3], narrow, thr, lfl)
			refHorizRow(a, off, stride, mh[0], mh[1], mh[2], mh[3], thr, lfl)
			if !bytes.Equal(a, b) {
				t.Fatalf("iteration %d, block %d: masks %x %x narrow %v: differs from the per-edge sequence", it, block, mv, mh, narrow)
			}
		}
	}
}

// panics runs f and says whether it panicked.
func panics(f func()) (did bool) {
	defer func() { did = recover() != nil }()
	f()
	return
}

// A level above 63 panics when, and only when, the per-edge loop reads it, with
// the same edges filtered before it.
func TestVP9RowsLevelOutOfTable(t *testing.T) {
	forceRows(t)
	rng := rand.New(rand.NewSource(23))
	const stride = 160
	const off = 8*stride + 16
	fired := 0
	for it := range 200 {
		thr := flatThr(rng)
		m := rowMasks(rng, 0xffff)
		plane := rowPlane(rng, stride*32)
		for block := range 16 {
			lfl := rowLfl(rng, 32)
			lfl[block] = uint8(64 + rng.Intn(192))
			for _, c := range []struct {
				name     string
				row, ref func(p []byte)
			}{
				{"vertical", func(p []byte) {
					VP9LpfVertRow2(p, off, stride, m[0], m[1], m[2], m[3], false, thr, lfl)
				}, func(p []byte) { refVertRow2(p, off, stride, m[0], m[1], m[2], m[3], false, thr, lfl) }},
				{"horizontal", func(p []byte) {
					VP9LpfHorizRow(p, off, stride, m[0], m[1], m[2], m[3], thr, lfl)
				}, func(p []byte) { refHorizRow(p, off, stride, m[0], m[1], m[2], m[3], thr, lfl) }},
			} {
				a, b := bytes.Clone(plane), bytes.Clone(plane)
				want := panics(func() { c.ref(a) })
				if got := panics(func() { c.row(b) }); got != want {
					t.Fatalf("%s %d, block %d: masks %x: panicked %v, want %v", c.name, it, block, m, got, want)
				}
				if !bytes.Equal(a, b) {
					t.Fatalf("%s %d, block %d: masks %x: differs from the per-edge sequence", c.name, it, block, m)
				}
				if want {
					fired++
				}
			}
		}
	}
	if fired == 0 {
		t.Fatal("no level out of the table was ever read")
	}
}

// Horizontal masks reaching bit 15 and beyond do not fit the packed masks of
// the walk: the row is still the per-edge sequence, up to the 32 columns.
func TestVP9HorizRowWideMasks(t *testing.T) {
	forceRows(t)
	rng := rand.New(rand.NewSource(24))
	const stride = 320
	const off = 8*stride + 16
	for it := range 1000 {
		m := rowMasks(rng, 0xffffffff)
		top := uint32(1) << uint(14+rng.Intn(18))
		m[rng.Intn(4)] |= top
		for i := range m {
			m[i] &= top<<1 - 1
		}
		thr, lfl := rowThrTable(rng), rowLfl(rng, 32)
		a := rowPlane(rng, stride*32)
		b := bytes.Clone(a)
		if !VP9LpfHorizRow(b, off, stride, m[0], m[1], m[2], m[3], thr, lfl) {
			t.Fatalf("iteration %d: declined a row that fits", it)
		}
		refHorizRow(a, off, stride, m[0], m[1], m[2], m[3], thr, lfl)
		if !bytes.Equal(a, b) {
			t.Fatalf("iteration %d: masks %x: differs from the per-edge sequence", it, m)
		}
	}
}
