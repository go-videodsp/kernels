// Package cdef holds the AV1 constrained directional enhancement filter
// (AV1 Bitstream & Decoding Process Specification, clause 7.15.3) for one
// 4x4 or 8x8 block: NEON on arm64, AVX2 on amd64 and the portable Go
// reference elsewhere and with the purego tag. All three give identical
// output, which the tests compare with a literal transcription of the clause.
// Direction is the direction search of clause 7.15.2 for one 8x8 block.
package cdef

import (
	"fmt"
	"math/bits"
	"unsafe"

	"github.com/go-videodsp/kernels/internal/bounds"
)

const (
	// Margin is the largest offset of a tap from the filtered sample.
	Margin = 2
	// TileStride is the row length, in samples, of the tile Filter reads.
	TileStride = 16
	// NA marks, in the tile, a sample that is not available (cdef_get_at of
	// 7.15.3 outside the decoded area). A real sample is below 1<<12.
	NA = 0x7FFF
)

// Params are the variables of the filter process: the strengths are
// priStr and secStr as the clause scales them (pri_strength << (BitDepth - 8)
// and sec_strength << (BitDepth - 8)), Damping is the damping of the plane as
// the clause derives it and Dir the direction of the block.
type Params struct {
	PriStrength, SecStrength int
	Damping, Dir             int
	BitDepth                 int
}

var (
	directions = [8][2][2]int{
		{{-1, 1}, {-2, 2}}, {{0, 1}, {-1, 2}}, {{0, 1}, {0, 2}}, {{0, 1}, {1, 2}},
		{{1, 1}, {2, 2}}, {{1, 0}, {2, 1}}, {{1, 0}, {2, 0}}, {{1, 0}, {2, -1}},
	}
	priTaps = [2][2]int{{4, 2}, {3, 3}}
	secTaps = [2][2]int{{2, 1}, {2, 1}}
)

// Filter filters the w x h block (4 or 8 square sides: w and h each 4 or 8)
// whose samples are tile[Margin*TileStride+Margin + y*TileStride + x] and
// writes the result to dst[dstOff + y*dstStride + x]. The tile holds the
// block and the Margin samples around it, h+2*Margin rows of TileStride
// samples, where an unavailable sample is NA. Every other sample is below
// 1<<BitDepth.
//
// Filter panics, before touching dst, when a size or a parameter is out of
// range, the tile is shorter than (h+2*Margin)*TileStride, the destination
// block does not fit, or tile and the destination block share memory (their
// address ranges are compared).
//
// Filter does NOT check that every tile sample is below 1<<BitDepth or NA: a
// scan of the (h+2*Margin)*TileStride samples would add about 60 % to the AVX2
// kernel (BenchmarkSampleCheck on a Ryzen 9 7950X, one core: 48 ns against
// 78 ns for 4x4, 76 ns against 120 ns for 8x8), so the caller guarantees it. A sample
// outside the range gives an unspecified result, never an access outside tile
// and dst.
func Filter(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) {
	if (w != 4 && w != 8) || (h != 4 && h != 8) {
		panic(fmt.Sprintf("cdef: unsupported block size %dx%d", w, h))
	}
	if p.Dir < 0 || p.Dir > 7 {
		panic(fmt.Sprintf("cdef: direction %d outside 0..7", p.Dir))
	}
	if p.BitDepth != 8 && p.BitDepth != 10 && p.BitDepth != 12 {
		panic(fmt.Sprintf("cdef: bit depth %d is not 8, 10 or 12", p.BitDepth))
	}
	top := 1 << uint(p.BitDepth-8)
	if p.PriStrength < 0 || p.PriStrength > 15*top || p.SecStrength < 0 || p.SecStrength > 4*top {
		panic(fmt.Sprintf("cdef: strengths %d, %d outside 0..%d, 0..%d", p.PriStrength, p.SecStrength, 15*top, 4*top))
	}
	if p.Damping < 1 || p.Damping > 15 {
		panic(fmt.Sprintf("cdef: damping %d outside 1..15", p.Damping))
	}
	if len(tile) < (h+2*Margin)*TileStride {
		panic(fmt.Sprintf("cdef: tile of %d samples is shorter than %d", len(tile), (h+2*Margin)*TileStride))
	}
	if dstStride < w {
		panic(fmt.Sprintf("cdef: stride %d is smaller than the block width %d", dstStride, w))
	}
	if _, _, ok := bounds.Window(len(dst), dstOff, dstStride, 0, h-1, 0, w-1); !ok {
		panic(fmt.Sprintf("cdef: block does not fit: offset %d stride %d size %dx%d length %d", dstOff, dstStride, w, h, len(dst)))
	}
	if overlaps(dst[dstOff:], (h-1)*dstStride+w, tile) {
		panic("cdef: tile and destination block share memory")
	}
	filterDispatch(dst, dstOff, dstStride, tile, w, h, p)
}

// overlaps reports whether the first n samples of a share memory with b (not
// empty: Filter has checked its length). It
// compares address ranges, so a tile that sits between two rows of a wide
// destination is refused too: Filter has no use for that layout.
func overlaps(a []uint16, n int, b []uint16) bool {
	a0 := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	b0 := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	return a0 < b0+uintptr(len(b))*2 && b0 < a0+uintptr(n)*2
}

// args is what the assembly reads (offsets are in cdef_arm64.s and
// cdef_amd64.s, checked by TestArgsLayout): byte offsets of the 12 taps
// (primary +/-, k = 0 and 1, then secondary two directions +/-, k = 0 and 1)
// from a sample of the tile, the strengths and shifts, and the weights of the
// taps in the same order of groups.
type args struct {
	dst       *uint16
	dstStride int // bytes
	tile      *uint16
	h, w      int
	off       [12]int
	priStr    int
	secStr    int
	priShift  int
	secShift  int
	wt        [4]int // priTaps[t][0], priTaps[t][1], secTaps[t][0], secTaps[t][1]

	// Broadcast forms for AVX2 (filled on amd64 only).
	vNA, vPri, vSec [8]int16
	vW              [4][8]int16
	cnt             [2][2]int64 // shift counts of the primary and secondary
}

// makeArgs returns the arguments by value: filling a caller's struct through a
// pointer would make dst and tile escape to the heap (a stored pointer is
// treated as leaking), and a block would cost an allocation in the caller.
func makeArgs(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) (a args) {
	a.dst, a.dstStride, a.tile, a.h, a.w = &dst[dstOff], dstStride*2, &tile[Margin*TileStride+Margin], h, w
	for k := 0; k < 2; k++ {
		po := directions[p.Dir][k][0]*TileStride + directions[p.Dir][k][1]
		a.off[2*k], a.off[2*k+1] = 2*po, -2*po
		for n, dirOff := range [2]int{-2, 2} {
			dd := (p.Dir + dirOff) & 7
			so := directions[dd][k][0]*TileStride + directions[dd][k][1]
			a.off[4+4*k+2*n], a.off[4+4*k+2*n+1] = 2*so, -2*so
		}
	}
	t := (p.PriStrength >> uint(p.BitDepth-8)) & 1
	a.priStr, a.secStr = p.PriStrength, p.SecStrength
	a.priShift, a.secShift = shiftFor(p.PriStrength, p.Damping), shiftFor(p.SecStrength, p.Damping)
	a.wt = [4]int{priTaps[t][0], priTaps[t][1], secTaps[t][0], secTaps[t][1]}
	return a
}

// shiftFor is the damping adjustment of the constrain function, which depends
// on the strength only.
func shiftFor(threshold, damping int) int {
	if threshold == 0 {
		return damping
	}
	return max(0, damping-(bits.Len(uint(threshold))-1))
}

// filterRef is the portable form. The 12 taps are visited in a fixed order;
// an unavailable sample contributes neither to the sum nor to the bounds.
func filterRef(dst []uint16, dstOff, dstStride int, tile []uint16, w, h int, p *Params) {
	args := makeArgs(dst, dstOff, dstStride, tile, w, h, p)
	a := &args
	for y := 0; y < h; y++ {
		out := dst[dstOff+y*dstStride : dstOff+y*dstStride+w]
		for x := range out {
			idx := (y+Margin)*TileStride + x + Margin
			c := int(tile[idx])
			sum, mx, mn := 0, c, c
			for i, o := range a.off {
				v := int(tile[idx+o/2])
				if v == NA {
					continue
				}
				thr, sh, wt := a.priStr, a.priShift, a.wt[i/2&1]
				if i >= 4 {
					thr, sh, wt = a.secStr, a.secShift, a.wt[2+(i-4)/4]
				}
				d := v - c
				ad := d
				if ad < 0 {
					ad = -ad
				}
				lim := max(0, thr-(ad>>uint(sh)))
				r := min(ad, lim)
				if d < 0 {
					r = -r
				}
				sum += wt * r
				mx, mn = max(mx, v), min(mn, v)
			}
			neg := 0
			if sum < 0 {
				neg = 1
			}
			out[x] = uint16(min(max(c+((8+sum-neg)>>4), mn), mx))
		}
	}
}
