//go:build (!arm64 && !amd64) || purego

package looprestoration

func wienerDispatch(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) {
	wienerRef(dst, dstStride, src, srcStride, w, h, p, tmp)
}
