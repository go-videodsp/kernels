//go:build arm64 && !purego

package looprestoration

// simdWidth is the number of int32 lanes of the kernels: a row shorter than
// this goes to the portable code.
const simdWidth = 4

func simdOK() bool { return true }

//go:noescape
func vertNEON(a *vertArgs)

//go:noescape
func abNEON(a *abArgs)

//go:noescape
func fNEON(a *fArgs)

//go:noescape
func mixNEON(a *mixArgs)

func vertSIMD(a *vertArgs) { vertNEON(a) }
func abSIMD(a *abArgs)     { abNEON(a) }
func fSIMD(a *fArgs)       { fNEON(a) }
func mixSIMD(a *mixArgs)   { mixNEON(a) }
