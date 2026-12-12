//go:build (!arm64 && !amd64) || purego

package looprestoration

func rowVert(vs, vq []int32, src []uint16, stride, n, span int) {
	goRowVert(vs, vq, src, stride, n, span)
}

func rowAB(a, b, vs, vq []int32, n int, c *abArgs) { goRowAB(a, b, vs, vq, n, c) }

func rowF(f []int32, src []uint16, a, b *[3][]int32, wt *[6]int32, sh int) {
	goRowF(f, src, a, b, wt, sh)
}

func rowMix(dst, src []uint16, fa, fb []int32, m *mixArgs) { goRowMix(dst, src, fa, fb, m) }
