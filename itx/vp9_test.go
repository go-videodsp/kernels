package itx

import (
	"math/rand"
	"testing"
)

// wl wraps to int16 (WRAPLOW of libvpx built with CONFIG_EMULATE_HARDWARE,
// and what the 16-bit SIMD lanes do); rs is ROUND_POWER_OF_TWO(x, 14).
func wl(x int64) int64 { return int64(int16(x)) }
func rs(x int64) int64 { return (x + 8192) >> 14 }

func vp9Clip(x int64) byte {
	if x < 0 {
		return 0
	}
	if x > 255 {
		return 255
	}
	return byte(x)
}

func vp9Ref1D(n int, adst bool, in, out []int64) {
	switch {
	case n == 8 && adst:
		vp9RefIadst8(in, out)
	case n == 8:
		vp9RefIdct8(in, out)
	case n == 16 && adst:
		vp9RefIadst16(in, out)
	case n == 16:
		vp9RefIdct16(in, out)
	default:
		vp9RefIdct32(in, out)
	}
}

// vp9Ref2D mirrors vpx_idct{8,16,32}x*_add_c and vp9_iht*_add_c: rows first,
// then columns; tx 1 = ADST on columns, 2 = ADST on rows, 3 = both.
func vp9Ref2D(coef []int16, dst []byte, stride, n, tx int) {
	shift := 5
	if n > 8 {
		shift = 6
	}
	rowsADST := tx == 2 || tx == 3
	colsADST := tx == 1 || tx == 3
	mid := make([]int64, n*n)
	in := make([]int64, n)
	out := make([]int64, n)
	for r := 0; r < n; r++ {
		for c := 0; c < n; c++ {
			in[c] = int64(coef[r*n+c])
		}
		vp9Ref1D(n, rowsADST, in, out)
		copy(mid[r*n:], out)
	}
	for c := 0; c < n; c++ {
		for r := 0; r < n; r++ {
			in[r] = mid[r*n+c]
		}
		vp9Ref1D(n, colsADST, in, out)
		for r := 0; r < n; r++ {
			p := &dst[r*stride+c]
			*p = vp9Clip(int64(*p) + ((out[r] + int64(1)<<(shift-1)) >> shift))
		}
	}
}

func vp9Gen(rng *rand.Rand, n, k, mode int) []int16 {
	c := make([]int16, n*n)
	for r := 0; r < k; r++ {
		for q := 0; q < k; q++ {
			var v int16
			switch mode {
			case 0: // small, realistic
				v = int16(rng.Intn(513) - 256)
			case 1: // mid
				v = int16(rng.Intn(8193) - 4096)
			case 2: // full int16 range (wraps)
				v = int16(rng.Intn(65536) - 32768)
			case 3: // extremes
				v = []int16{-32768, 32767, 0, -1, 1}[rng.Intn(5)]
			default: // sparse
				if rng.Intn(6) == 0 {
					v = int16(rng.Intn(2001) - 1000)
				}
			}
			c[r*n+q] = v
		}
	}
	return c
}

func TestVP9InverseAddMatchesReference(t *testing.T) {
	if !vp9Have() {
		t.Skip("no VP9 kernels on this CPU/build")
	}
	rng := rand.New(rand.NewSource(1))
	for _, kt := range vp9Kernels {
		n, k, tx := kt[0], kt[1], kt[2]
		for mode := 0; mode < 5; mode++ {
			for it := 0; it < 300; it++ {
				coef := vp9Gen(rng, n, k, mode)
				stride := n + rng.Intn(40)
				size := (n-1)*stride + n
				want := make([]byte, size)
				for i := range want {
					want[i] = byte(rng.Intn(256))
				}
				got := append([]byte(nil), want...)
				vp9Ref2D(coef, want, stride, n, tx)
				if !VP9InverseAdd(coef, got, stride, n, k, tx) {
					t.Fatalf("n=%d k=%d tx=%d: kernel refused", n, k, tx)
				}
				for i := range want {
					if want[i] != got[i] {
						t.Fatalf("n=%d k=%d tx=%d mode=%d it=%d: byte %d got %d want %d", n, k, tx, mode, it, i, got[i], want[i])
					}
				}
			}
		}
	}
}

func TestVP9InverseAddRefuses(t *testing.T) {
	coef := make([]int16, 64)
	dst := make([]byte, 8*8)
	if VP9InverseAdd(coef, dst, 8, 7, 4, 0) {
		t.Fatal("n=7 accepted")
	}
	if VP9InverseAdd(coef, dst, 8, 8, 9, 0) {
		t.Fatal("k>n accepted")
	}
	if VP9InverseAdd(coef, dst, 4, 8, 8, 0) {
		t.Fatal("stride<n accepted")
	}
	if VP9InverseAdd(coef[:63], dst, 8, 8, 8, 0) {
		t.Fatal("short coef accepted")
	}
	if VP9InverseAdd(coef, dst[:63], 8, 8, 8, 0) {
		t.Fatal("short dst accepted")
	}
}

// The bounds proof, on every build: each condition is exercised on both sides
// of its boundary.
func TestVP9Fits(t *testing.T) {
	for _, c := range []struct {
		lc, ld, stride, n, k int
		want                 bool
	}{
		{64, 64, 8, 8, 8, true},
		{64, 63, 8, 8, 8, false},     // one byte short
		{63, 64, 8, 8, 8, false},     // one coefficient short
		{4*8 + 4, 64, 8, 8, 4, true}, // (k-1)*n+k = 28
		{27, 64, 8, 8, 4, false},
		{28, 64, 8, 8, 4, true},
		{64, 7*9 + 8, 9, 8, 8, true},
		{64, 7*9 + 7, 9, 8, 8, false},
		{64, 64, 7, 8, 8, false},       // stride < n
		{64, 64, 8, 7, 4, false},       // n < 8
		{1089, 1089, 33, 33, 8, false}, // n > 32
		{1024, 1024, 32, 32, 32, true},
		{1024, 1024, 32, 32, 33, false}, // k > n
		{64, 64, 8, 8, 0, false},        // k < 1
		{64, 8, 8, 8, 8, false},         // dst of one row only
	} {
		if got := vp9Fits(c.lc, c.ld, c.stride, c.n, c.k); got != c.want {
			t.Errorf("vp9Fits(%d,%d,%d,%d,%d) = %v, want %v", c.lc, c.ld, c.stride, c.n, c.k, got, c.want)
		}
	}
}

// The entry runs the kernel only on a CPU that has them and for a block that
// fits, and hands it the first coefficient, the first byte and the arguments.
func TestVP9Entry(t *testing.T) {
	coef := make([]int16, 64)
	dst := make([]byte, 64)
	calls := 0
	var gotIn *int16
	var gotDst *byte
	run := func(n, k, tx int, input *int16, d *byte, stride int) bool {
		calls++
		gotIn, gotDst = input, d
		return n == 8 && k == 8 && tx == 2 && stride == 8
	}
	if vp9Entry(false, run, coef, dst, 8, 8, 8, 2) || calls != 0 {
		t.Fatal("ran without the CPU feature")
	}
	if vp9Entry(true, run, coef, dst[:63], 8, 8, 8, 2) || calls != 0 {
		t.Fatal("ran on a short destination")
	}
	if !vp9Entry(true, run, coef, dst, 8, 8, 8, 2) || calls != 1 || gotIn != &coef[0] || gotDst != &dst[0] {
		t.Fatal("did not run with the right arguments")
	}
	if vp9Entry(true, run, coef, dst, 8, 8, 8, 1) || calls != 2 {
		t.Fatal("did not return the kernel's refusal")
	}
}

func FuzzVP9InverseAdd(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8}, uint8(0), uint8(8), uint8(0))
	f.Add([]byte{0xff, 0x7f, 0, 0x80}, uint8(1), uint8(16), uint8(3))
	f.Fuzz(func(t *testing.T, raw []byte, nsel, k8, tx8 uint8) {
		if !vp9Have() {
			t.Skip()
		}
		n := []int{8, 16, 32}[int(nsel)%3]
		k := int(k8)%n + 1
		tx := int(tx8) % 4
		coef := make([]int16, n*n)
		for i := 0; i+1 < len(raw) && i/2 < k*k; i += 2 {
			j := i / 2
			coef[(j/k)*n+j%k] = int16(uint16(raw[i]) | uint16(raw[i+1])<<8)
		}
		stride := n + 3
		want := make([]byte, (n-1)*stride+n)
		for i := range want {
			want[i] = byte(i * 7)
		}
		got := append([]byte(nil), want...)
		if !VP9InverseAdd(coef, got, stride, n, k, tx) {
			return // no kernel for this (n,k,tx): refused, nothing written
		}
		vp9Ref2D(coef, want, stride, n, tx)
		for i := range want {
			if want[i] != got[i] {
				t.Fatalf("n=%d k=%d tx=%d byte %d got %d want %d", n, k, tx, i, got[i], want[i])
			}
		}
	})
}

func BenchmarkVP9InverseAdd(b *testing.B) {
	if !vp9Have() {
		b.Skip()
	}
	rng := rand.New(rand.NewSource(2))
	for _, kt := range vp9Kernels {
		n, k, tx := kt[0], kt[1], kt[2]
		coef := vp9Gen(rng, n, k, 0)
		dst := make([]byte, n*n)
		b.Run(vp9Name(n, k, tx), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				VP9InverseAdd(coef, dst, n, n, k, tx)
			}
		})
	}
}

func vp9Name(n, k, tx int) string {
	d := func(x int) string {
		s := ""
		for x > 0 {
			s = string(rune('0'+x%10)) + s
			x /= 10
		}
		return s
	}
	return "n" + d(n) + "k" + d(k) + "t" + d(tx)
}
