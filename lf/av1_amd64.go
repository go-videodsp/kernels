//go:build amd64 && !purego

package lf

import "github.com/go-videodsp/kernels/cpu"

// The AVX2 kernels (lf/av1_amd64.s, from internal/genav1lf) filter eight
// lines from av1Rows; without AVX2 the portable code runs.

var av1AVX2 bool

func init() { av1AVX2 = cpu.HasAVX2 }

//go:noescape
func av1K4AVX2(in, out *av1Rows, p *av1Params)

//go:noescape
func av1K6AVX2(in, out *av1Rows, p *av1Params)

//go:noescape
func av1K8AVX2(in, out *av1Rows, p *av1Params)

//go:noescape
func av1K16AVX2(in, out *av1Rows, p *av1Params)

func av1Run(in, out *av1Rows, p *av1Params) {
	if !av1AVX2 {
		av1RefRows(in, out, p)
		return
	}
	switch p.kind {
	case av1K4:
		av1K4AVX2(in, out, p)
	case av1K6:
		av1K6AVX2(in, out, p)
	case av1K8:
		av1K8AVX2(in, out, p)
	default:
		av1K16AVX2(in, out, p)
	}
}
