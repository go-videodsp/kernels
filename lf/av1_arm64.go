//go:build arm64 && !purego

package lf

// The NEON kernels (lf/av1_arm64.s, from internal/genav1lf) filter eight
// lines from av1Rows.

//go:noescape
func av1K4NEON(in, out *av1Rows, p *av1Params)

//go:noescape
func av1K6NEON(in, out *av1Rows, p *av1Params)

//go:noescape
func av1K8NEON(in, out *av1Rows, p *av1Params)

//go:noescape
func av1K16NEON(in, out *av1Rows, p *av1Params)

func av1Run(in, out *av1Rows, p *av1Params) {
	switch p.kind {
	case av1K4:
		av1K4NEON(in, out, p)
	case av1K6:
		av1K6NEON(in, out, p)
	case av1K8:
		av1K8NEON(in, out, p)
	default:
		av1K16NEON(in, out, p)
	}
}
