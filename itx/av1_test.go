package itx

import (
	"fmt"
	"math/rand"
	"testing"
)

// oracleCall maps a spec transform size and type onto the kernel call and
// runs both; ok is false when the kernels do not handle the size.
func oracleCall(t testing.TB, dq []int32, txSz, txType, bd int) (got, want []int32, ok bool) {
	lw, lh := TxWidthLog2[txSz], TxHeightLog2[txSz]
	if lw > 4 || lh > 4 {
		return nil, nil, false
	}
	n := 1 << (lw + lh)
	want = make([]int32, n)
	Inverse2D(want, dq, txSz, txType, false, bd)
	got = make([]int32, n)
	ok = AV1Inverse2D(got, dq, lw, lh, AV1Kind(rowKind[txType]), AV1Kind(colKind[txType]), int(TransformRowShift[txSz]), bd)
	return got, want, ok
}

// fill makes dq within the Dequant range: random magnitudes, extremes, sparse.
func fill(r *rand.Rand, dq []int32, bd, mode int) {
	lim := int32(1) << (7 + bd)
	for i := range dq {
		switch mode {
		case 0: // full range
			dq[i] = int32(r.Int63n(int64(2*lim))) - lim
		case 1: // extremes only
			dq[i] = lim - 1
			if r.Intn(2) == 0 {
				dq[i] = -lim
			}
		case 2: // sparse, large
			dq[i] = 0
			if r.Intn(6) == 0 {
				dq[i] = int32(r.Int63n(int64(2*lim))) - lim
			}
		case 3: // small, as real streams
			dq[i] = int32(r.Intn(1025)) - 512
		default: // DC only
			dq[i] = 0
			if i == 0 {
				dq[i] = int32(r.Int63n(int64(2*lim))) - lim
			}
		}
	}
}

func TestAV1Inverse2DAgainstOracle(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	handled := 0
	for txSz := 0; txSz < TxSizesAll; txSz++ {
		for txType := 0; txType < TxTypes; txType++ {
			for _, bd := range []int{8, 10} {
				for mode := 0; mode < 5; mode++ {
					for rep := 0; rep < 60; rep++ {
						lw, lh := TxWidthLog2[txSz], TxHeightLog2[txSz]
						dq := make([]int32, 1<<(lw+lh))
						fill(r, dq, bd, mode)
						got, want, ok := oracleCall(t, dq, txSz, txType, bd)
						if !ok {
							continue
						}
						handled++
						for i := range want {
							if got[i] != want[i] {
								t.Fatalf("txSz=%d txType=%d bd=%d mode=%d: res[%d]=%d, oracle %d", txSz, txType, bd, mode, i, got[i], want[i])
							}
						}
					}
				}
			}
		}
	}
	if handled == 0 {
		t.Fatal("no size was handled")
	}
}

func TestAV1Inverse2DExhaustiveSigns(t *testing.T) {
	// Every transform of 4 points both ways, with every sign pattern of the
	// extreme values: the worst case of the clamps.
	for _, bd := range []int{8, 10} {
		lim := int32(1) << (7 + bd)
		for txType := 0; txType < TxTypes; txType++ {
			dq := make([]int32, 16)
			for m := 0; m < 1<<16; m++ {
				for i := range dq {
					dq[i] = lim - 1
					if m>>i&1 == 1 {
						dq[i] = -lim
					}
				}
				got, want, _ := oracleCall(t, dq, 0, txType, bd)
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("txType=%d bd=%d m=%#x: res[%d]=%d, oracle %d", txType, bd, m, i, got[i], want[i])
					}
				}
			}
		}
	}
}

func TestAV1Inverse2DRefuses(t *testing.T) {
	res, dq := make([]int32, 256), make([]int32, 256)
	cases := []struct {
		name                string
		lw, lh              int
		rk, ck              AV1Kind
		shift, bd, nres, nq int
	}{
		{"width 32", 5, 2, 0, 0, 0, 8, 256, 256},
		{"width 2", 1, 2, 0, 0, 0, 8, 256, 256},
		{"height 64", 2, 6, 0, 0, 0, 8, 256, 256},
		{"bad kind", 2, 2, 3, 0, 0, 8, 256, 256},
		{"12 bits", 2, 2, 0, 0, 0, 12, 256, 256},
		{"shift 3", 2, 2, 0, 0, 3, 8, 256, 256},
		{"short res", 3, 3, 0, 0, 1, 8, 63, 256},
		{"short dq", 3, 3, 0, 0, 1, 8, 256, 63},
	}
	for _, c := range cases {
		for i := range res {
			res[i] = 77
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panicked: %v", c.name, r)
				}
			}()
			if AV1Inverse2D(res[:c.nres], dq[:c.nq], c.lw, c.lh, c.rk, c.ck, c.shift, c.bd) {
				t.Errorf("%s: handled", c.name)
			}
		}()
		for i := range res {
			if res[i] != 77 {
				t.Errorf("%s: wrote res[%d]", c.name, i)
				break
			}
		}
	}
}

func TestAV1Inverse2DNoAlloc(t *testing.T) {
	res, dq := make([]int32, 256), make([]int32, 256)
	for i := range dq {
		dq[i] = int32(i - 100)
	}
	if n := testing.AllocsPerRun(50, func() { AV1Inverse2D(res, dq, 4, 4, AV1DCT, AV1ADST, 2, 8) }); n != 0 {
		t.Errorf("%v allocations", n)
	}
}

func TestAV1Inverse2DInPlace(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	dq := make([]int32, 64)
	fill(r, dq, 8, 0)
	want := make([]int32, 64)
	AV1Inverse2D(want, dq, 3, 3, AV1ADST, AV1DCT, 1, 8)
	AV1Inverse2D(dq, dq, 3, 3, AV1ADST, AV1DCT, 1, 8)
	for i := range want {
		if dq[i] != want[i] {
			t.Fatalf("in place differs at %d", i)
		}
	}
}

func BenchmarkAV1Inverse2D(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	for _, c := range []struct{ lw, lh, sh int }{{2, 2, 0}, {3, 3, 1}, {4, 4, 2}, {4, 3, 1}, {2, 4, 1}} {
		for _, k := range []AV1Kind{AV1DCT, AV1ADST, AV1Identity} {
			dq := make([]int32, 1<<(c.lw+c.lh))
			fill(r, dq, 8, 3)
			res := make([]int32, len(dq))
			b.Run(fmt.Sprintf("%dx%d/kind%d", 1<<c.lw, 1<<c.lh, k), func(b *testing.B) {
				b.SetBytes(int64(len(dq)) * 4)
				for i := 0; i < b.N; i++ {
					AV1Inverse2D(res, dq, c.lw, c.lh, k, k, c.sh, 8)
				}
			})
		}
	}
}

func BenchmarkAV1Oracle(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	for _, c := range []struct{ txSz int }{{TX4X4}, {TX8X8}, {TX16X16}} {
		dq := make([]int32, 1<<(TxWidthLog2[c.txSz]+TxHeightLog2[c.txSz]))
		fill(r, dq, 8, 3)
		res := make([]int32, len(dq))
		b.Run(fmt.Sprintf("DCT%d", 1<<TxWidthLog2[c.txSz]), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				Inverse2D(res, dq, c.txSz, DCT_DCT, false, 8)
			}
		})
	}
}
