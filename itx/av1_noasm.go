//go:build (!arm64 && !amd64) || purego

package itx

// av1Pass is the portable pass where there is no assembly.
func av1Pass(k AV1Kind, n int, buf *int32, stride, lanes int, tmp *int32, hlo, hhi, rnd, shift, clo, chi int) {
	av1PassRef(k, n, buf, stride, lanes, hlo, hhi, rnd, shift, clo, chi)
}
