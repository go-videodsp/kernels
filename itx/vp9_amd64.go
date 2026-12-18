//go:build amd64 && !purego

package itx

import "github.com/go-videodsp/kernels/cpu"

func vp9Have() bool { return cpu.HasAVX2 }
