//go:build amd64 && !purego

package mc

import "github.com/go-videodsp/kernels/cpu"

// av1AVX2 gates the kernels; a test clears it to reach the scalar path.
var av1AVX2 = cpu.HasAVX2

//go:noescape
func av1HX4(inter *int16, src *uint16, ss, rows, w int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1HX8(inter *int16, src *uint16, ss, rows, w int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1HY16(inter *int16, src *uint16, ss, rows, w int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1VX4(dst *int32, inter *int16, w, h int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1VX8(dst *int32, inter *int16, w, h int, taps *[8]int16, rnd, shift int)

//go:noescape
func av1VY16(dst *int32, inter *int16, w, h int, taps *[8]int16, rnd, shift int)

func av1FastWidth(w int) bool { return av1AVX2 && (w == 4 || w == 8 || w > 0 && w%16 == 0) }

// av1Fast runs the two passes with AVX2 for the widths 4, 8 and the multiples
// of 16; it reports false, having written nothing, for any other width or
// without AVX2. The footprint was proved by the caller.
func av1Fast(dst []int32, w, h int, src []uint16, ss int, fh, fv *[8]int16, round0, round1 uint, scratch []int16) bool {
	if !av1AVX2 {
		return false
	}
	var hp, vp int
	switch {
	case w == 4:
	case w == 8:
		hp, vp = 1, 1
	case w%16 == 0:
		hp, vp = 2, 2
	default:
		return false
	}
	inter := &scratch[0]
	rnd0, rnd1 := int(1)<<round0>>1, int(1)<<round1>>1
	switch hp {
	case 0:
		av1HX4(inter, &src[0], ss, h+7, w, fh, rnd0, int(round0))
	case 1:
		av1HX8(inter, &src[0], ss, h+7, w, fh, rnd0, int(round0))
	default:
		av1HY16(inter, &src[0], ss, h+7, w, fh, rnd0, int(round0))
	}
	d := &dst[0]
	switch vp {
	case 0:
		av1VX4(d, inter, w, h, fv, rnd1, int(round1))
	case 1:
		av1VX8(d, inter, w, h, fv, rnd1, int(round1))
	default:
		av1VY16(d, inter, w, h, fv, rnd1, int(round1))
	}
	return true
}
