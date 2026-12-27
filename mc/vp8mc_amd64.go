//go:build amd64 && !purego

package mc

import "github.com/go-videodsp/kernels/cpu"

// vp8MCAVX2 is set when the kernels may run: AVX2, and the exactness proof of
// every filter of the two tables.
var vp8MCAVX2 = cpu.HasAVX2 && vp8MCExact

// vp8SixTapPredict runs the vector kernel of the block when there is one (a
// width of 4, 8 or 16, a height of 1 to 16), the reference otherwise. first is
// the index of the first sample of the source window.
func vp8SixTapPredict(dst []byte, ds int, src []byte, o, ss, xo, yo, w, h, first int) {
	vp8MCPredict(0, dst, ds, src, o, ss, xo, yo, w, h, first)
}

func vp8BilinearPredict(dst []byte, ds int, src []byte, o, ss, xo, yo, w, h, first int) {
	vp8MCPredict(1, dst, ds, src, o, ss, xo, yo, w, h, first)
}

// vp8SixTapSquare predicts the square block of 4<<class samples a side at
// positions that are not both 0. The caller has proved the window.
func vp8SixTapSquare(dst []byte, ds int, src []byte, o, ss, xo, yo, class int) {
	if !vp8MCAVX2 {
		vp8SixTapRef(dst, ds, src, o, ss, xo, yo, 4<<class, 4<<class)
		return
	}
	mode := 2
	switch {
	case yo == 0:
		mode = 0
	case xo == 0:
		mode = 1
	}
	first := o - int(vp8MBBefore[yo&7])*ss - int(vp8MBBefore[xo&7])
	vp8MCFuncs[0][mode][class](&dst[0], ds, &src[first], ss, &vp8MCPairs[0][xo], &vp8MCPairs[0][yo], 4<<class)
}

func vp8MCPredict(fam int, dst []byte, ds int, src []byte, o, ss, xo, yo, w, h, first int) {
	class := 0
	switch w {
	case 4:
	case 8:
		class = 1
	case 16:
		class = 2
	default:
		class = -1
	}
	if !vp8MCAVX2 || class < 0 || h > vp8MCRows {
		if fam == 0 {
			vp8SixTapRef(dst, ds, src, o, ss, xo, yo, w, h)
		} else {
			vp8BilinearRef(dst, ds, src, o, ss, xo, yo, w, h)
		}
		return
	}
	// The pass whose position is 0 is skipped: H alone, V alone or both.
	mode := 2
	switch {
	case yo == 0:
		mode = 0
	case xo == 0:
		mode = 1
	}
	vp8MCFuncs[fam][mode][class](&dst[0], ds, &src[first], ss, &vp8MCPairs[fam][xo], &vp8MCPairs[fam][yo], h)
}
