//go:build arm64 && !purego

package mc

//go:noescape
func av1WarpNEON(dst *int32, ds int, src *uint16, ss int, tab *int16, sx4, sy4, alpha, beta, gamma, delta, rnd0, shift0, rnd1, shift1 int, scr *int16)

func av1WarpSIMD() bool { return av1NEON }

func av1WarpKernel(dst *int32, ds int, src *uint16, ss int, tab *int16, sx4, sy4, alpha, beta, gamma, delta, rnd0, shift0, rnd1, shift1 int, scr *int16) {
	av1WarpNEON(dst, ds, src, ss, tab, sx4, sy4, alpha, beta, gamma, delta, rnd0, shift0, rnd1, shift1, scr)
}
