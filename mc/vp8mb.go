package mc

import "fmt"

// VP8Planes is the three planes of a VP8 frame. U and V have one stride.
type VP8Planes struct {
	Y, U, V           []byte
	YStride, UVStride int
}

// vp8MBMaxStride bounds the strides of VP8SixTapMB. The most rows a window
// spans is 21, so no product of a stride wraps, on a 32-bit int either.
const vp8MBMaxStride = 1 << 20

// vp8MBBefore and vp8MBAfter are the samples the six-tap filter of a position
// reaches before and after the block: none for position 0, the skipped pass.
var (
	vp8MBBefore = [8]uint8{0, 2, 2, 2, 2, 2, 2, 2}
	vp8MBAfter  = [8]uint8{0, 3, 3, 3, 3, 3, 3, 3}
)

// VP8SixTapMB predicts a whole macroblock that has one motion vector: the
// 16x16 block of Y at the positions yx, yy, and the 8x8 blocks of U and V at
// the positions uvx, uvy. Each block is what VP8SixTap gives for it. The
// bounds of the three are proved once, before the first write, which is what
// this call saves over three of VP8SixTap.
//
// dstY and dstUV are the indexes of the first sample of the blocks in the
// planes of dst; srcY and srcUV those, in the planes of src, of the samples at
// the origin of the blocks (the pointer libvpx takes as src_ptr), as off is for
// VP8SixTap. The samples read around the origin are those VP8SixTap reads.
//
// It panics, before writing, when a block or its source window does not fit in
// its plane, when a position is outside 0..7, when a destination stride is
// smaller than the block (16 for Y, 8 for U and V), when a source stride is
// negative, or when any stride is above 1<<20. The planes of dst must not
// overlap each other nor those of src; this is not checked.
func VP8SixTapMB(dst *VP8Planes, dstY, dstUV int, src *VP8Planes, srcY, srcUV, yx, yy, uvx, uvy int) {
	if uint(yx|yy|uvx|uvy) > 7 {
		panic(fmt.Sprintf("mc: VP8 macroblock positions %d, %d and %d, %d are not in 0..7", yx, yy, uvx, uvy))
	}
	if uint(dst.YStride-16) > vp8MBMaxStride-16 || uint(dst.UVStride-8) > vp8MBMaxStride-8 {
		panic(fmt.Sprintf("mc: VP8 macroblock destination strides %d and %d are not in 16..%d and 8..%[3]d", dst.YStride, dst.UVStride, vp8MBMaxStride))
	}
	if uint(src.YStride) > vp8MBMaxStride || uint(src.UVStride) > vp8MBMaxStride {
		panic(fmt.Sprintf("mc: VP8 macroblock source strides %d and %d are not in 0..%d", src.YStride, src.UVStride, vp8MBMaxStride))
	}
	if !vp8MBFits(len(dst.Y), dstY, dst.YStride, 0, 0, 16) {
		panic(fmt.Sprintf("mc: VP8 macroblock does not fit in the destination Y: origin %d stride %d length %d", dstY, dst.YStride, len(dst.Y)))
	}
	if !vp8MBFits(min(len(dst.U), len(dst.V)), dstUV, dst.UVStride, 0, 0, 8) {
		panic(fmt.Sprintf("mc: VP8 macroblock does not fit in the destination U and V: origin %d stride %d lengths %d and %d", dstUV, dst.UVStride, len(dst.U), len(dst.V)))
	}
	if !vp8MBFits(len(src.Y), srcY, src.YStride, yx, yy, 16) {
		panic(fmt.Sprintf("mc: VP8 macroblock window does not fit in the source Y: origin %d stride %d length %d, positions %d, %d", srcY, src.YStride, len(src.Y), yx, yy))
	}
	if !vp8MBFits(min(len(src.U), len(src.V)), srcUV, src.UVStride, uvx, uvy, 8) {
		panic(fmt.Sprintf("mc: VP8 macroblock window does not fit in the source U and V: origin %d stride %d lengths %d and %d, positions %d, %d", srcUV, src.UVStride, len(src.U), len(src.V), uvx, uvy))
	}
	if yx|yy == 0 {
		vp8MBCopy16(dst.Y[dstY:], dst.YStride, src.Y[srcY:], src.YStride)
	} else {
		vp8SixTapSquare(dst.Y[dstY:], dst.YStride, src.Y, srcY, src.YStride, yx, yy, 2)
	}
	if uvx|uvy == 0 {
		vp8MBCopy8(dst.U[dstUV:], dst.UVStride, src.U[srcUV:], src.UVStride)
		vp8MBCopy8(dst.V[dstUV:], dst.UVStride, src.V[srcUV:], src.UVStride)
	} else {
		vp8SixTapSquare(dst.U[dstUV:], dst.UVStride, src.U, srcUV, src.UVStride, uvx, uvy, 1)
		vp8SixTapSquare(dst.V[dstUV:], dst.UVStride, src.V, srcUV, src.UVStride, uvx, uvy, 1)
	}
}

// vp8MBFits reports whether the window of the size x size block at off, with
// the reach of the positions x and y, lies in a plane of n samples. stride is
// in 0..vp8MBMaxStride, so neither sum wraps; back is not negative, so an off
// that passes the first test is not either, and n-off does not wrap.
func vp8MBFits(n, off, stride, x, y, size int) bool {
	back := int(vp8MBBefore[y&7])*stride + int(vp8MBBefore[x&7])
	last := (size-1+int(vp8MBAfter[y&7]))*stride + size - 1 + int(vp8MBAfter[x&7])
	return off >= back && last < n-off
}

func vp8MBCopy16(dst []byte, ds int, src []byte, ss int) {
	for y := 0; y < 16; y++ {
		*(*[16]byte)(dst[y*ds:]) = *(*[16]byte)(src[y*ss:])
	}
}

func vp8MBCopy8(dst []byte, ds int, src []byte, ss int) {
	for y := 0; y < 8; y++ {
		*(*[8]byte)(dst[y*ds:]) = *(*[8]byte)(src[y*ss:])
	}
}
