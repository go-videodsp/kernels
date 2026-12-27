//go:build !amd64 || purego

package mc

func vp8SixTapPredict(dst []byte, ds int, src []byte, o, ss, xo, yo, w, h, first int) {
	vp8SixTapRef(dst, ds, src, o, ss, xo, yo, w, h)
}

func vp8SixTapSquare(dst []byte, ds int, src []byte, o, ss, xo, yo, class int) {
	vp8SixTapRef(dst, ds, src, o, ss, xo, yo, 4<<class, 4<<class)
}

func vp8BilinearPredict(dst []byte, ds int, src []byte, o, ss, xo, yo, w, h, first int) {
	vp8BilinearRef(dst, ds, src, o, ss, xo, yo, w, h)
}
