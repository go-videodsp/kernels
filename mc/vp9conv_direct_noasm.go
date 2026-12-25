//go:build !amd64 || purego

package mc

// VP9Convolve8Direct is VP9Convolve8Trusted where there is no assembly: the
// same preconditions and the same bytes.
func VP9Convolve8Direct(dst *byte, ds int, src *byte, ss int, scratch *[VP9ConvScratch]byte, filter, subX, subY, w, h int, avg bool) {
	VP9Convolve8Trusted(dst, ds, src, ss, scratch, filter, subX, subY, w, h, avg)
}
