//go:build (!amd64 && !arm64) || purego

package lf

// av1Run filters eight lines with the portable code.
func av1Run(in, out *av1Rows, p *av1Params) { av1RefRows(in, out, p) }
