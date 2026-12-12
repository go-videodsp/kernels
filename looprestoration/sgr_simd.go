//go:build (amd64 || arm64) && !purego

package looprestoration

// The wrappers check the slices the assembly reads and writes (every access
// stays below n columns of each) and fall back to the portable code for a row
// shorter than one vector or a CPU without the instructions.

// forcePortable makes the wrappers take the portable code; tests set it to
// time and compare the two implementations.
var forcePortable bool

func useSIMD() bool { return !forcePortable && simdOK() }

func rowVert(vs, vq []int32, src []uint16, stride, n, span int) {
	if n < simdWidth || !useSIMD() {
		goRowVert(vs, vq, src, stride, n, span)
		return
	}
	_, _, _ = vs[n-1], vq[n-1], src[(span-1)*stride+n-1]
	a := vertArgs{vs: &vs[0], vq: &vq[0], src: &src[0], stride: stride * 2, n: n, span: span}
	vertSIMD(&a)
}

func rowAB(a, b, vs, vq []int32, n int, c *abArgs) {
	if n < simdWidth || !useSIMD() {
		goRowAB(a, b, vs, vq, n, c)
		return
	}
	_, _, _, _ = a[n-1], b[n-1], vs[n+c.span-2], vq[n+c.span-2]
	t := *c
	t.a, t.b, t.vs, t.vq, t.n = &a[0], &b[0], &vs[0], &vq[0], n
	abSIMD(&t)
}

func rowF(f []int32, src []uint16, a, b *[3][]int32, wt *[6]int32, sh int) {
	n := len(f)
	if n < simdWidth || !useSIMD() {
		goRowF(f, src, a, b, wt, sh)
		return
	}
	_ = src[n-1]
	t := fArgs{f: &f[0], src: &src[0], n: n, sh: sh, rnd: 1 << (sh - 1), w: *wt}
	for k := 0; k < 3; k++ {
		_, _ = a[k][n+1], b[k][n+1]
		t.a[k], t.b[k] = &a[k][0], &b[k][0]
	}
	fSIMD(&t)
}

func rowMix(dst, src []uint16, fa, fb []int32, m *mixArgs) {
	n := len(dst)
	if n < simdWidth || !useSIMD() {
		goRowMix(dst, src, fa, fb, m)
		return
	}
	_, _, _ = src[n-1], fa[n-1], fb[n-1]
	t := *m
	t.dst, t.src, t.fa, t.fb, t.n = &dst[0], &src[0], &fa[0], &fb[0], n
	mixSIMD(&t)
}
