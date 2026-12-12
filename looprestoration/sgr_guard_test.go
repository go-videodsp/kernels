//go:build unix

package looprestoration

import (
	"math/rand"
	"syscall"
	"testing"
	"unsafe"
)

// guardAtStart picks which end of the buffers of sgrGuarded touches an
// inaccessible page.
var guardAtStart bool

// sgrGuarded returns n bytes ending exactly at an inaccessible page (or, with
// guardAtStart, starting right after one), so that one access past that end
// faults.
func sgrGuarded(t *testing.T, n int) []byte {
	t.Helper()
	ps := syscall.Getpagesize()
	size := (n+ps-1)/ps*ps + 2*ps
	m, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { syscall.Munmap(m) })
	if err := syscall.Mprotect(m[size-ps:], syscall.PROT_NONE); err != nil {
		t.Skip(err)
	}
	if err := syscall.Mprotect(m[:ps], syscall.PROT_NONE); err != nil {
		t.Skip(err)
	}
	if guardAtStart {
		return m[ps : ps+n]
	}
	return m[size-ps-n : size-ps]
}

func guardedU16(t *testing.T, n int) []uint16 {
	b := sgrGuarded(t, n*2)
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n)
}

func guardedI32(t *testing.T, n int, rng *rand.Rand, mod int) []int32 {
	b := sgrGuarded(t, n*4)
	s := unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), n)
	for i := range s {
		s[i] = int32(rng.Intn(mod))
	}
	return s
}

// TestShortRows calls the row wrappers with fewer columns than a vector, on
// buffers that end at a guard page: the vector kernels must not be reached
// (their last vector would start before the row) and the result is the
// portable one.
func TestShortRows(t *testing.T) {
	defer func() { guardAtStart = false }()
	rng := rand.New(rand.NewSource(5))
	for i := 0; i < 16; i++ {
		guardAtStart = i >= 8
		n := i%8 + 1
		const span = 3
		stride := n + 2
		src := guardedU16(t, (span-1)*stride+n)
		for i := range src {
			src[i] = uint16(rng.Intn(1024))
		}
		vs, vq := guardedI32(t, n, rng, 1), guardedI32(t, n, rng, 1)
		wvs, wvq := make([]int32, n), make([]int32, n)
		rowVert(vs, vq, src, stride, n, span)
		goRowVert(wvs, wvq, src, stride, n, span)
		for i := 0; i < n; i++ {
			if vs[i] != wvs[i] || vq[i] != wvq[i] {
				t.Fatalf("rowVert n=%d [%d]", n, i)
			}
		}

		sv, sq := guardedI32(t, n+span-1, rng, 3000), guardedI32(t, n+span-1, rng, 1<<20)
		c := &abArgs{span: span, bd: 2, bd2: 4, rnd1: 2, rnd2: 8, nn: 9, s: 140, oneOverN: 455}
		a, b := guardedI32(t, n, rng, 1), guardedI32(t, n, rng, 1)
		wa, wb := make([]int32, n), make([]int32, n)
		rowAB(a, b, sv, sq, n, c)
		goRowAB(wa, wb, sv, sq, n, c)
		for i := 0; i < n; i++ {
			if a[i] != wa[i] || b[i] != wb[i] {
				t.Fatalf("rowAB n=%d [%d]", n, i)
			}
		}

		var ga, gb [3][]int32
		for k := range ga {
			ga[k], gb[k] = guardedI32(t, n+2, rng, 256), guardedI32(t, n+2, rng, 1<<16)
		}
		wt := [6]int32{5, 6, 5, 6, 5, 6}
		fs := guardedU16(t, n)
		for i := range fs {
			fs[i] = uint16(rng.Intn(1024))
		}
		f, wf := guardedI32(t, n, rng, 1), make([]int32, n)
		rowF(f, fs, &ga, &gb, &wt, 9)
		goRowF(wf, fs, &ga, &gb, &wt, 9)
		for i := 0; i < n; i++ {
			if f[i] != wf[i] {
				t.Fatalf("rowF n=%d [%d]", n, i)
			}
		}

		fa, fb := guardedI32(t, n, rng, 1<<12), guardedI32(t, n, rng, 1<<12)
		m := &mixArgs{wu: 16, wa: -3, wb: 9, max: 1023, rnd: 1 << 10}
		d, wd := guardedU16(t, n), make([]uint16, n)
		rowMix(d, fs, fa, fb, m)
		goRowMix(wd, fs, fa, fb, m)
		for i := 0; i < n; i++ {
			if d[i] != wd[i] {
				t.Fatalf("rowMix n=%d [%d]", n, i)
			}
		}
	}
}

// TestGuardPage runs the filter on buffers that end at a guard page: any
// out-of-bounds access of a kernel (the overlapping last vector, the row
// windows) faults instead of reading stale memory.
func TestGuardPage(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for _, w := range []int{1, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100, 384} {
		for _, h := range []int{1, 2, 3, 8} {
			for _, set := range []int{0, 10, 14} {
				bd := 8 + 2*(w%2)
				stride := w + 6
				ref, _ := makeSrc(rng, w, h, bd, 0)
				sb := sgrGuarded(t, stride*(h+6)*2)
				src := unsafe.Slice((*uint16)(unsafe.Pointer(&sb[0])), stride*(h+6))
				for i := range src {
					src[i] = ref[i%len(ref)]
				}
				db := sgrGuarded(t, w*h*2)
				dst := unsafe.Slice((*uint16)(unsafe.Pointer(&db[0])), w*h)
				cb := sgrGuarded(t, SelfGuidedScratch(w, h)*4)
				sc := unsafe.Slice((*int32)(unsafe.Pointer(&cb[0])), SelfGuidedScratch(w, h))
				p := setParams(set, bd, -20, 40)
				SelfGuided(dst, w, src, stride, w, h, p, sc)
				want := oracle(src, stride, w, h, p)
				for i := range want {
					if dst[i] != want[i] {
						t.Fatalf("%dx%d set %d: [%d] got %d want %d", w, h, set, i, dst[i], want[i])
					}
				}
			}
		}
	}
}
