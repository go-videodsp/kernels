package mc

import (
	"encoding/binary"
	"unsafe"

	"github.com/go-videodsp/kernels/hevc"
)

// vp9FullPel is the full-sample case of VP9Convolve8Into (vpx_convolve_copy and
// vpx_convolve_avg): dst = src, or the rounding average (dst + src + 1) >> 1
// with avg. The footprints (src from off, dst from 0, w x h, strides ds, ss)
// are proved by the caller, once, so the rows are moved without a bounds check
// each: a fixed-size array copy per row for the VP9 widths (the compiler turns
// it into the vector moves of the target), the copy builtin otherwise. Every
// row address is the base plus y times the stride, inside the proved block.
//
// The average of the widths the shared kernel takes (even, up to 64, and h up
// to 64: every VP9 block) is hevc.TryAverageBytesInPlace's, one implementation
// of the byte-wise average (VPAVGB / URHADD); everything else is the scalar
// loop. All give the bytes of the scalar reference.
func vp9FullPel(dst []byte, ds int, src []byte, off, ss, w, h int, avg bool) {
	if avg {
		switch w {
		case 4, 8, 16:
			// Too narrow to pay for the checks of the shared kernel (they are
			// as long as the rows): the average of eight bytes in a word.
			vp9AvgSWAR(unsafe.Pointer(unsafe.SliceData(dst)), ds, unsafe.Pointer(unsafe.SliceData(src[off:])), ss, w, h)
			return
		}
		if w&1 == 0 && w <= vp9ConvMax && h <= vp9ConvMax {
			if hevc.TryAverageBytesInPlace(dst, 0, ds, src, off, ss, w, h) == nil {
				return
			}
			// A refusal here is an overlap of dst and src, which the
			// contract forbids; the scalar loop below is the reference.
		}
		vp9AvgRef(dst, ds, src, off, ss, w, h)
		return
	}
	d, s := unsafe.Pointer(unsafe.SliceData(dst)), unsafe.Pointer(unsafe.SliceData(src[off:]))
	switch w {
	case 4:
		for y := 0; y < h; y++ {
			*(*[4]byte)(unsafe.Add(d, y*ds)) = *(*[4]byte)(unsafe.Add(s, y*ss))
		}
	case 8:
		for y := 0; y < h; y++ {
			*(*[8]byte)(unsafe.Add(d, y*ds)) = *(*[8]byte)(unsafe.Add(s, y*ss))
		}
	case 16:
		for y := 0; y < h; y++ {
			*(*[16]byte)(unsafe.Add(d, y*ds)) = *(*[16]byte)(unsafe.Add(s, y*ss))
		}
	case 32:
		for y := 0; y < h; y++ {
			*(*[32]byte)(unsafe.Add(d, y*ds)) = *(*[32]byte)(unsafe.Add(s, y*ss))
		}
	case 64:
		for y := 0; y < h; y++ {
			*(*[64]byte)(unsafe.Add(d, y*ds)) = *(*[64]byte)(unsafe.Add(s, y*ss))
		}
	default:
		for y := 0; y < h; y++ {
			copy(unsafe.Slice((*byte)(unsafe.Add(d, y*ds)), w), unsafe.Slice((*byte)(unsafe.Add(s, y*ss)), w))
		}
	}
}

// vp9AvgSWAR averages w = 4, 8 or 16 samples per row, eight to a word: for
// bytes a and b, (a + b + 1) >> 1 = (a | b) - ((a ^ b) >> 1), and the shift
// with the top bit of every byte masked off keeps the lanes apart; no lane of
// the subtraction borrows, as (a ^ b) >> 1 never exceeds a | b. The words are
// byte arrays read as little-endian, a single load each (and no alignment
// requirement).
func vp9AvgSWAR(d unsafe.Pointer, ds int, s unsafe.Pointer, ss, w, h int) {
	const lo7 = 0x7f7f7f7f7f7f7f7f
	for y := 0; y < h; y++ {
		dp, sp := unsafe.Add(d, y*ds), unsafe.Add(s, y*ss)
		switch w {
		case 4:
			a := binary.LittleEndian.Uint32((*(*[4]byte)(dp))[:])
			b := binary.LittleEndian.Uint32((*(*[4]byte)(sp))[:])
			binary.LittleEndian.PutUint32((*(*[4]byte)(dp))[:], (a|b)-((a^b)>>1)&(lo7&0xffffffff))
		case 8:
			a := binary.LittleEndian.Uint64((*(*[8]byte)(dp))[:])
			b := binary.LittleEndian.Uint64((*(*[8]byte)(sp))[:])
			binary.LittleEndian.PutUint64((*(*[8]byte)(dp))[:], (a|b)-((a^b)>>1)&lo7)
		default:
			for k := 0; k < 16; k += 8 {
				a := binary.LittleEndian.Uint64((*(*[8]byte)(unsafe.Add(dp, k)))[:])
				b := binary.LittleEndian.Uint64((*(*[8]byte)(unsafe.Add(sp, k)))[:])
				binary.LittleEndian.PutUint64((*(*[8]byte)(unsafe.Add(dp, k)))[:], (a|b)-((a^b)>>1)&lo7)
			}
		}
	}
}

// vp9AvgRef is the scalar reference of the full-sample average.
func vp9AvgRef(dst []byte, ds int, src []byte, off, ss, w, h int) {
	for y := 0; y < h; y++ {
		d, s := dst[y*ds:y*ds+w], src[off+y*ss:off+y*ss+w]
		for x := range d {
			d[x] = byte((int(d[x]) + int(s[x]) + 1) >> 1)
		}
	}
}
