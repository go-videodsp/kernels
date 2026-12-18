package itx

// VP9InverseAdd runs the VP9 inverse transform of an n x n block and adds the
// result to dst, bit for bit as libvpx's C reference does
// (vpx_idct{8x8,16x16,32x32}_*_add_c and vp9_iht{8x8,16x16}_256_add_c of
// v1.17.0): 16-bit lanes with the wrap-around of WRAPLOW, the rounding shift
// of the size, and saturation to 0..255.
//
// coef holds the coefficients row by row with a row stride of n. Only the
// top-left k x k of them are read; the others are taken as zero, which is what
// the eob tiers of libvpx (idct8x8_12, idct16x16_38, idct32x32_135, ...)
// promise. tx is libvpx's TX_TYPE: 0 DCT_DCT, 1 ADST_DCT (ADST on the
// columns), 2 DCT_ADST (ADST on the rows), 3 ADST_ADST. dst is written for n
// rows of n bytes at the given stride and read for the same bytes.
//
// It reports false, having touched nothing, when no kernel exists: the CPU has
// no AVX2, or (n, k, tx) is not one of the supported ones (n is 8, 16 or 32;
// k is 4 or 8 for n = 8, 4, 8 or 16 for n = 16, 8, 16 or 32 for n = 32 with
// tx = 0; every ADST type exists for k = n with n = 8 or 16), or a slice is too
// short for the block, or stride is smaller than n.
func VP9InverseAdd(coef []int16, dst []byte, stride, n, k, tx int) bool {
	if !vp9Have() || n < 8 || n > 32 || k < 1 || k > n || stride < n {
		return false
	}
	if len(coef) < (k-1)*n+k || len(dst) < n || (len(dst)-n)/(n-1) < stride {
		return false
	}
	return vp9asm(n, k, tx, &coef[0], &dst[0], stride)
}
