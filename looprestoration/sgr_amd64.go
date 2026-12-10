//go:build amd64 && !purego

package looprestoration

import "github.com/go-videodsp/kernels/cpu"

// simdWidth is the number of int32 lanes of the kernels: a row shorter than
// this goes to the portable code.
const simdWidth = 8

func simdOK() bool { return cpu.HasAVX2 }

//go:noescape
func vertAVX2(a *vertArgs)

//go:noescape
func abAVX2(a *abArgs)

//go:noescape
func fAVX2(a *fArgs)

//go:noescape
func mixAVX2(a *mixArgs)

func vertSIMD(a *vertArgs) { vertAVX2(a) }
func abSIMD(a *abArgs)     { abAVX2(a) }
func fSIMD(a *fArgs)       { fAVX2(a) }
func mixSIMD(a *mixArgs)   { mixAVX2(a) }
