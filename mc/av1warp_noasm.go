//go:build !(amd64 || arm64) || purego

package mc

func av1WarpSIMD() bool { return false }

// av1WarpKernel has no assembly here: it is never reached.
func av1WarpKernel(dst *int32, ds int, src *uint16, ss int, tab *int16, sx4, sy4, alpha, beta, gamma, delta, rnd0, shift0, rnd1, shift1 int, scr *int16) {
	panic("mc: no warp kernel")
}
