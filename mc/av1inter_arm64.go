//go:build arm64 && !purego

package mc

//go:noescape
func av1HN4(inter *int16, src *uint16, ss, rows, w int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1HN8(inter *int16, src *uint16, ss, rows, w int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1VN4(dst *int32, inter *int16, w, h int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1VN8(dst *int32, inter *int16, w, h int, taps *[8]int16, rnd, shift int)

// av1NEON gates the kernels; a test clears it to reach the scalar path.
var av1NEON = true

func av1FastWidth(w int) bool { return av1NEON && (w == 4 || w > 0 && w%8 == 0) }

// av1Fast runs the two passes with NEON for the width 4 and the multiples of
// 8; it reports false, having written nothing, for any other width. The
// footprint was proved by the caller.
func av1Fast(dst []int32, w, h int, src []uint16, ss int, fh, fv *[8]int16, round0, round1 uint, scratch []int16) bool {
	if !av1NEON || (w != 4 && w%8 != 0) {
		return false
	}
	inter := &scratch[0]
	rnd0, rnd1 := int(1)<<round0>>1, int(1)<<round1>>1
	if w == 4 {
		av1HN4(inter, &src[0], ss, h+7, w, fh, rnd0, int(round0))
		av1VN4(&dst[0], inter, w, h, fv, rnd1, int(round1))
		return true
	}
	av1HN8(inter, &src[0], ss, h+7, w, fh, rnd0, int(round0))
	av1VN8(&dst[0], inter, w, h, fv, rnd1, int(round1))
	return true
}
