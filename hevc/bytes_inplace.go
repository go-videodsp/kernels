package hevc

// TryAverageBytesInPlace is the accumulating form of TryAverageBytes:
//
//	dst[dstOff + y*dstStride + x] = (dst[dstOff + y*dstStride + x] + src[srcOff + y*srcStride + x] + 1) >> 1
//
// the average of a block with the one already in dst (the compound form of the
// VP9 full-sample prediction, vpx_convolve_avg). It runs the kernel of
// TryAverageBytes with a = dst, so the width is even from 2 to 64 and the
// height from 1 to 64, and dst must not share memory with src. It returns the
// refusal as an error, with nothing written.
func TryAverageBytesInPlace(dst []uint8, dstOff, dstStride int, src []uint8, srcOff, srcStride, w, h int) error {
	// The check of TryAverageBytes with src as both operands: bounds of both
	// blocks and the refusal of a src that overlaps dst; a = dst is the same
	// block as the destination, which the kernel reads before it writes.
	if err := checkAverage(dst, dstOff, dstStride, src, srcOff, srcStride, src, srcOff, srcStride, w, h); err != nil {
		return err
	}
	averageBDispatch(dst, dstOff, dstStride, dst, dstOff, dstStride, src, srcOff, srcStride, w, h)
	return nil
}
