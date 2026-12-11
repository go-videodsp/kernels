package looprestoration

import (
	"fmt"
	"unsafe"

	"github.com/go-videodsp/kernels/internal/bounds"
)

const (
	// WienerMaxWidth and WienerMaxHeight bound the block Wiener filters.
	WienerMaxWidth  = 384
	WienerMaxHeight = 64
	// WienerBorder is the number of columns and rows the filter reads on each
	// side of the block (the filter has 7 taps).
	WienerBorder = 3

	// wienerMaxTapSum bounds the sum of the absolute values of a filter's taps. The
	// filters of 7.17.5 reach 308 (c = -5, -23, -17: taps 2*(5+23+17) plus the
	// centre 218); the bound keeps every int32 sum of the kernels far from overflow
	// (2048 * 32767 < 2^26) and is the only restriction on a filter, which need
	// not be symmetric for the kernels.
	wienerMaxTapSum = 2048
)

// WienerParams are the variables of the Wiener filter process: VFilter and
// HFilter are the 7-tap filters of 7.17.5 (symmetric, centre
// 128-2*(c0+c1+c2)); BitDepth is 8, 10 or 12.
type WienerParams struct {
	VFilter, HFilter [7]int16
	BitDepth         int
}

// Wiener filters a w x h block (1<=w<=384, 1<=h<=64, any w and h) into
// dst[y*dstStride+x]. src is the window of w+6 columns and h+6 rows (stride
// srcStride samples) whose element [3*srcStride+3] is the first sample of the
// block: the caller has applied the edge and stripe rules of 7.17.6. tmp is
// scratch of at least (h+6)*w int16.
//
// The intermediate array fits int16 for every bit depth: 7.17.4 clips each
// element to [-offset, limit-offset] with offset = 1<<(BitDepth+6-InterRound0)
// and limit = (1<<(BitDepth+8-InterRound0))-1 (InterRound0 is 3, or 5 at 12
// bits): that is [-2048, 6143] at 8 bits and [-8192, 24575] at 10 and 12 bits.
// TestIntermediateFitsInt16 checks the bounds and extreme samples.
//
// Wiener panics, before touching dst, when a size, the bit depth or a filter is
// out of range (the sum of the absolute taps of a filter exceeds 2048; the
// filters of 7.17.5 sum to at most 308), a stride or a length is too short for
// the window, or two of dst, src and tmp share memory (their address ranges
// are compared).
//
// Wiener does NOT check that every sample of src is at most (1<<BitDepth)-1:
// a scan of the (h+6)*(w+6) samples would roughly double the kernel's time at
// 64x64 (BenchmarkSampleCheck, Apple M4 Max, best of 5), so the caller
// guarantees it. The output is bit-identical to the clause only for in-range
// samples (at most (1<<BitDepth)-1); the tests happen to agree up to 32767, but
// that is not promised, and above it the kernels read the sample as negative.
// A sample outside the range never causes an access outside src, tmp and dst.
func Wiener(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) {
	if w < 1 || w > WienerMaxWidth || h < 1 || h > WienerMaxHeight {
		panic(fmt.Sprintf("looprestoration: Wiener block %dx%d outside 1..%d x 1..%d", w, h, WienerMaxWidth, WienerMaxHeight))
	}
	if p.BitDepth != 8 && p.BitDepth != 10 && p.BitDepth != 12 {
		panic(fmt.Sprintf("looprestoration: bit depth %d is not 8, 10 or 12", p.BitDepth))
	}
	if wienerTapSum(&p.VFilter) > wienerMaxTapSum || wienerTapSum(&p.HFilter) > wienerMaxTapSum {
		panic(fmt.Sprintf("looprestoration: filter taps %v, %v sum to more than %d in absolute value", p.VFilter, p.HFilter, wienerMaxTapSum))
	}
	if len(tmp) < (h+2*WienerBorder)*w {
		panic(fmt.Sprintf("looprestoration: tmp of %d samples is shorter than %d", len(tmp), (h+2*WienerBorder)*w))
	}
	if dstStride < w {
		panic(fmt.Sprintf("looprestoration: dst stride %d is smaller than the block width %d", dstStride, w))
	}
	if srcStride < w+2*WienerBorder {
		panic(fmt.Sprintf("looprestoration: src stride %d is smaller than the window width %d", srcStride, w+2*WienerBorder))
	}
	if _, _, ok := bounds.Window(len(dst), 0, dstStride, 0, h-1, 0, w-1); !ok {
		panic(fmt.Sprintf("looprestoration: block does not fit: stride %d size %dx%d length %d", dstStride, w, h, len(dst)))
	}
	if _, _, ok := bounds.Window(len(src), 0, srcStride, 0, h+2*WienerBorder-1, 0, w+2*WienerBorder-1); !ok {
		panic(fmt.Sprintf("looprestoration: window does not fit: stride %d size %dx%d length %d", srcStride, w+2*WienerBorder, h+2*WienerBorder, len(src)))
	}
	dstN := (h-1)*dstStride + w
	srcN := (h+2*WienerBorder-1)*srcStride + w + 2*WienerBorder
	if wienerOverlap(unsafe.Pointer(&dst[0]), dstN*2, unsafe.Pointer(&src[0]), srcN*2) ||
		wienerOverlap(unsafe.Pointer(&dst[0]), dstN*2, unsafe.Pointer(&tmp[0]), (h+2*WienerBorder)*w*2) ||
		wienerOverlap(unsafe.Pointer(&src[0]), srcN*2, unsafe.Pointer(&tmp[0]), (h+2*WienerBorder)*w*2) {
		panic("looprestoration: dst, src and tmp share memory")
	}
	wienerDispatch(dst, dstStride, src, srcStride, w, h, p, tmp)
}

func wienerTapSum(f *[7]int16) (s int) {
	for _, c := range f {
		s += max(int(c), -int(c))
	}
	return s
}

// wienerOverlap reports whether the byte ranges [a, a+an) and [b, b+bn) intersect.
func wienerOverlap(a unsafe.Pointer, an int, b unsafe.Pointer, bn int) bool {
	a0, b0 := uintptr(a), uintptr(b)
	return a0 < b0+uintptr(bn) && b0 < a0+uintptr(an)
}

// wienerRounds are InterRound0 and InterRound1 (7.11.3.2, isCompound = 0).
func wienerRounds(bitDepth int) (round0, round1 uint) {
	if bitDepth == 12 {
		return 5, 9
	}
	return 3, 11
}

// wienerClamp is [-offset, limit-offset] of the horizontal pass.
func wienerClamp(bitDepth int) (lo, hi int32) {
	round0, _ := wienerRounds(bitDepth)
	offset := int32(1) << (uint(bitDepth) + 7 - round0 - 1)
	limit := int32(1)<<(uint(bitDepth)+1+7-round0) - 1
	return -offset, limit - offset
}

// wienerRef is the portable form: both passes of 7.17.4, the second reading
// the intermediate array tmp.
func wienerRef(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) {
	round0, round1 := wienerRounds(p.BitDepth)
	lo, hi := wienerClamp(p.BitDepth)
	maxV := int32(1)<<uint(p.BitDepth) - 1
	rnd0, rnd1 := int32(1)<<(round0-1), int32(1)<<(round1-1)
	hf, vf := &p.HFilter, &p.VFilter
	for r := 0; r < h+2*WienerBorder; r++ {
		s := src[r*srcStride : r*srcStride+w+2*WienerBorder]
		t := tmp[r*w : r*w+w]
		for c := range t {
			v := int32(hf[0])*int32(s[c]) + int32(hf[1])*int32(s[c+1]) + int32(hf[2])*int32(s[c+2]) +
				int32(hf[3])*int32(s[c+3]) + int32(hf[4])*int32(s[c+4]) + int32(hf[5])*int32(s[c+5]) +
				int32(hf[6])*int32(s[c+6])
			t[c] = int16(min(max((v+rnd0)>>round0, lo), hi))
		}
	}
	for r := 0; r < h; r++ {
		out := dst[r*dstStride : r*dstStride+w]
		for c := range out {
			v := int32(vf[0])*int32(tmp[r*w+c]) + int32(vf[1])*int32(tmp[(r+1)*w+c]) +
				int32(vf[2])*int32(tmp[(r+2)*w+c]) + int32(vf[3])*int32(tmp[(r+3)*w+c]) +
				int32(vf[4])*int32(tmp[(r+4)*w+c]) + int32(vf[5])*int32(tmp[(r+5)*w+c]) +
				int32(vf[6])*int32(tmp[(r+6)*w+c])
			out[c] = uint16(min(max((v+rnd1)>>round1, 0), maxV))
		}
	}
}

// wienerArgs is what the assembly reads (offsets are in wiener_amd64.s and
// wiener_arm64.s, checked by TestArgsLayout). Every field is 8 bytes; the
// kernels read the low 32 or 16 bits of the ones that are not pointers.
type wienerArgs struct {
	dst       *uint16
	dstStride int // bytes
	src       *uint16
	srcStride int // bytes
	tmp       *int16
	w, h      int
	hPair     [4]int64 // taps (2k, 2k+1) as int16 pairs packed in 32 bits, tap 7 = 0
	vPair     [4]int64
	shift0    int64 // InterRound0
	shift1    int64 // InterRound1
	rnd0      int64 // 1 << (InterRound0-1)
	rnd1      int64
	lo, hi    int64 // clamp of the intermediate array
	maxV      int64 // (1<<BitDepth)-1
	hTap      [7]int64
	vTap      [7]int64
}

func wienerPairs(f *[7]int16) (out [4]int64) {
	for k := 0; k < 4; k++ {
		lo := int64(uint16(f[2*k]))
		var hi int64
		if 2*k+1 < 7 {
			hi = int64(uint16(f[2*k+1]))
		}
		out[k] = lo | hi<<16
	}
	return out
}

// makeWienerArgs returns the arguments by value: filling a caller's struct
// through a pointer would make dst, src and tmp escape to the heap.
func makeWienerArgs(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *WienerParams, tmp []int16) (a wienerArgs) {
	round0, round1 := wienerRounds(p.BitDepth)
	a.dst, a.dstStride, a.src, a.srcStride, a.tmp, a.w, a.h = &dst[0], dstStride*2, &src[0], srcStride*2, &tmp[0], w, h
	a.hPair, a.vPair = wienerPairs(&p.HFilter), wienerPairs(&p.VFilter)
	a.shift0, a.shift1 = int64(round0), int64(round1)
	a.rnd0, a.rnd1 = int64(1)<<(round0-1), int64(1)<<(round1-1)
	lo, hi := wienerClamp(p.BitDepth)
	a.lo, a.hi = int64(lo), int64(hi)
	a.maxV = int64(1)<<uint(p.BitDepth) - 1
	for i := range a.hTap {
		a.hTap[i], a.vTap[i] = int64(p.HFilter[i]), int64(p.VFilter[i])
	}
	return a
}
