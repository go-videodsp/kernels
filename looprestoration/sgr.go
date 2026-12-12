// Package looprestoration holds the AV1 loop restoration filters (AV1
// Bitstream & Decoding Process Specification, clause 7.17): the self guided
// filter (7.17.2 and 7.17.3, files sgr*) and the Wiener filter. Each has an
// AVX2 kernel on amd64, a NEON one on arm64 and portable Go elsewhere and
// with the purego tag; the three give identical output, which the tests
// compare with a literal transcription of the clause.
package looprestoration

import (
	"fmt"
	"unsafe"

	"github.com/go-videodsp/kernels/internal/bounds"
)

// Constants of the clause (SGRPROJ_*): 20-bit reciprocal of n2e, 12-bit
// reciprocal of n, 8-bit result of the a2 division, 4 extra bits of the
// restoration intermediate, 7-bit projection weights.
const (
	sgrMtableBits = 20
	sgrRecipBits  = 12
	sgrSgrBits    = 8
	sgrRstBits    = 4
	sgrPrjBits    = 7
)

// SelfGuidedParams holds the variables of the self guided filter process
// (7.17.2) for one restoration unit. For each pass k in {0, 1}, Radius[k] is 0
// when the pass is off and otherwise 1 or 2 (the Sgr_Params table gives 2 for
// pass 0 and 1 for pass 1) and Eps[k] is the table's eps for that pass. W0 and
// W1 are SgrXqd[0] and SgrXqd[1] (w2 = 128 - W0 - W1; W0 weights pass 0, W1 the
// source and w2 pass 1). Pass 0 computes its a and b arrays on odd rows only
// (7.17.3). The parity is that of the row inside the block: row 0 of the block
// counts as even, whatever its row in the plane.
type SelfGuidedParams struct {
	Radius   [2]int
	Eps      [2]int
	W0, W1   int
	BitDepth int
}

// Limits of the block SelfGuided accepts.
const (
	MaxWidth  = 384
	MaxHeight = 64
	// Border is the number of samples the source window holds on each side of
	// the block.
	Border = 3
)

// SelfGuidedScratch returns the number of int32 SelfGuided needs in its
// scratch argument for a w x h block: two rows of vertical sums (w+6 each),
// the rolling rows of a and b of both passes (2 + 3 rows of w+2, twice) and
// the two rows of box filter output (w each), 14*w+32 whatever h is.
func SelfGuidedScratch(w, h int) int { return 14*w + 32 }

// sgrBound is the largest uint32 value p*s + 2^19 may take: see pBound.
const sgrBound = 1<<32 - 1

// pBound returns an upper bound of p = Max(0, a*n - d*d) of 7.17.3 for a box
// of n samples, for 8, 10 and 12 bit samples: with every sample scaled to 8
// bits (c < 256, 4095/16 at 12 bit), n*sum(c^2) - sum(c)^2 is largest when k
// samples are at the maximum and n-k at 0: k*(n-k)*256^2 with k = n/2
// and the rounding of a (up) and d (down) adds at most n/2 + 2*d_max*1/2, which
// 2*n*256 + n covers. The product p*s and its rounding term must fit uint32,
// which is what the vector kernels compute with: the portable code does the
// same in uint32 so that all three agree. TestRangeBounds checks the bound
// against adversarial boxes.
func pBound(n int) uint64 { return uint64(n/2*((n+1)/2))*65536 + uint64(2*n*256+n) }

// SelfGuided filters a w x h block (1 <= w <= 384, 1 <= h <= 64) with the self
// guided filter process (7.17.2) into dst[y*dstStride+x]. src is the window of
// w+6 columns and h+6 rows, srcStride samples apart, whose element
// [3*srcStride+3] is the first sample of the block (the centre sample u of
// 7.17.2); the caller has applied the get source sample process (7.17.6) to
// build the window, and every sample is below 1 << BitDepth. scratch holds the
// a and b arrays: SelfGuidedScratch(w, h) int32 at least. SelfGuided does not
// allocate.
//
// SelfGuided panics, before touching dst, when a size or a parameter is out of
// range, a slice is too short, or src and the destination block share memory.
// The parameter ranges are: BitDepth 8, 10 or 12; Radius 0, 1 or 2; Eps >= 1
// and small enough that p*s of 7.17.3 stays below 2^32 (the tables's eps are
// 4 and above for radius 1 and 12 and above for radius 2); W0 in [-96, 31] and
// W1 in [-32, 95], the ranges of SgrXqd. SelfGuided does NOT check that every
// sample of src is below 1 << BitDepth (a scan would add to the kernel's
// cost); a larger sample gives an unspecified result, never an access outside
// src, dst and scratch.
func SelfGuided(dst []uint16, dstStride int, src []uint16, srcStride int, w, h int, p *SelfGuidedParams, scratch []int32) {
	if w < 1 || w > MaxWidth || h < 1 || h > MaxHeight {
		panic(fmt.Sprintf("looprestoration: unsupported block size %dx%d", w, h))
	}
	if p.BitDepth != 8 && p.BitDepth != 10 && p.BitDepth != 12 {
		panic(fmt.Sprintf("looprestoration: bit depth %d is not 8, 10 or 12", p.BitDepth))
	}
	if p.W0 < -96 || p.W0 > 31 || p.W1 < -32 || p.W1 > 95 {
		panic(fmt.Sprintf("looprestoration: weights %d, %d outside -96..31, -32..95", p.W0, p.W1))
	}
	var st sgrState
	for k := 0; k < 2; k++ {
		r := p.Radius[k]
		if r == 0 {
			continue
		}
		if r < 0 || r > 2 {
			panic(fmt.Sprintf("looprestoration: radius %d of pass %d is not 0, 1 or 2", r, k))
		}
		n := (2*r + 1) * (2*r + 1)
		if p.Eps[k] < 1 || p.Eps[k] > 1<<16 {
			panic(fmt.Sprintf("looprestoration: eps %d of pass %d outside 1..65536", p.Eps[k], k))
		}
		n2e := n * n * p.Eps[k]
		s := ((1 << sgrMtableBits) + n2e/2) / n2e
		if pBound(n)*uint64(s)+1<<(sgrMtableBits-1) > sgrBound {
			panic(fmt.Sprintf("looprestoration: eps %d of pass %d is too small for radius %d: p*s would overflow 32 bits", p.Eps[k], k, r))
		}
		bd := p.BitDepth - 8
		st.c[k] = abArgs{
			span: 2*r + 1, bd: bd, bd2: 2 * bd,
			rnd1: (1 << bd) >> 1, rnd2: (1 << (2 * bd)) >> 1,
			nn: n, s: s, oneOverN: ((1 << sgrRecipBits) + n/2) / n,
		}
		st.r[k] = r
	}
	if srcStride < w+2*Border || dstStride < w {
		panic(fmt.Sprintf("looprestoration: strides %d (src), %d (dst) are smaller than the rows %d, %d", srcStride, dstStride, w+2*Border, w))
	}
	if _, _, ok := bounds.Window(len(src), 0, srcStride, 0, h+2*Border-1, 0, w+2*Border-1); !ok {
		panic(fmt.Sprintf("looprestoration: source window %dx%d, stride %d does not fit %d samples", w+2*Border, h+2*Border, srcStride, len(src)))
	}
	if _, _, ok := bounds.Window(len(dst), 0, dstStride, 0, h-1, 0, w-1); !ok {
		panic(fmt.Sprintf("looprestoration: destination block %dx%d, stride %d does not fit %d samples", w, h, dstStride, len(dst)))
	}
	if len(scratch) < SelfGuidedScratch(w, h) {
		panic(fmt.Sprintf("looprestoration: scratch of %d int32 is shorter than %d", len(scratch), SelfGuidedScratch(w, h)))
	}
	if overlaps(dst, (h-1)*dstStride+w, src, (h+2*Border-1)*srcStride+w+2*Border) {
		panic("looprestoration: source and destination block share memory")
	}
	w1, w2 := p.W1, 1<<sgrPrjBits-p.W0-p.W1
	st.mix = mixArgs{wa: p.W0, wb: w2, max: 1<<p.BitDepth - 1}
	// A pass that is off puts its weight on the source (7.17.2).
	st.mix.wu = w1
	if st.r[0] == 0 {
		st.mix.wu += p.W0
		st.mix.wa = 0
	}
	if st.r[1] == 0 {
		st.mix.wu += w2
		st.mix.wb = 0
	}
	st.mix.rnd = 1 << (sgrPrjBits + sgrRstBits - 1)
	st.src, st.stride, st.w = src, srcStride, w
	aw := w + 2
	off := 0
	st.vs, off = scratch[off:off+w+6], off+w+6
	st.vq, off = scratch[off:off+w+6], off+w+6
	for k, slots := range [2]int{2, 3} {
		st.a[k], off = scratch[off:off+slots*aw], off+slots*aw
		st.b[k], off = scratch[off:off+slots*aw], off+slots*aw
	}
	st.f[0], off = scratch[off:off+w], off+w
	st.f[1] = scratch[off : off+w]
	st.run(dst, dstStride, h)
}

// overlaps reports whether the first na samples of a share memory with the
// first nb of b: it compares address ranges.
func overlaps(a []uint16, na int, b []uint16, nb int) bool {
	a0 := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	b0 := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	return a0 < b0+uintptr(nb)*2 && b0 < a0+uintptr(na)*2
}

// sgrState is the state of one call: the filter works one output row at a
// time, keeping only the rows of a and b the row needs (a ring of 3 for pass 1,
// of 2 for pass 0 whose arrays exist on odd rows only) so that the working set
// stays in the level 1 cache.
type sgrState struct {
	src       []uint16
	stride, w int
	r         [2]int
	c         [2]abArgs
	mix       mixArgs
	vs, vq    []int32
	a, b      [2][]int32
	f         [2][]int32
}

// slot returns the offset in a ring of the row of a and b numbered row (-1..h).
func (s *sgrState) slot(k, row int) int {
	if k == 0 {
		return ((row + 1) >> 1 & 1) * (s.w + 2)
	}
	return (row + 1) % 3 * (s.w + 2)
}

// computeAB computes row row of the arrays a and b of pass k (7.17.3): the
// box sums of the (2r+1)^2 box centred on column j (-1..w) become a and b.
func (s *sgrState) computeAB(k, row int) {
	r := s.r[k]
	base := (Border+row-r)*s.stride + Border - 1 - r
	rowVert(s.vs, s.vq, s.src[base:], s.stride, s.w+2+2*r, 2*r+1)
	o := s.slot(k, row)
	rowAB(s.a[k][o:o+s.w+2], s.b[k][o:o+s.w+2], s.vs, s.vq, s.w+2, &s.c[k])
}

// fRow computes the output row i of the box filter of pass k (F of 7.17.3).
func (s *sgrState) fRow(k, i int) {
	srow := s.src[(Border+i)*s.stride+Border:]
	n := s.w + 2
	var rows [3][]int32
	var rb [3][]int32
	var wt [6]int32
	sh := 9
	set := func(j, row int) {
		o := s.slot(k, row)
		rows[j], rb[j] = s.a[k][o:o+n], s.b[k][o:o+n]
	}
	if k == 0 {
		if i&1 == 0 {
			set(0, i-1)
			set(1, i-1)
			set(2, i+1)
			wt = [6]int32{5, 6, 0, 0, 5, 6}
		} else {
			set(0, i)
			set(1, i)
			set(2, i)
			wt = [6]int32{0, 0, 5, 6, 0, 0}
			sh = 8
		}
	} else {
		set(0, i-1)
		set(1, i)
		set(2, i+1)
		wt = [6]int32{3, 4, 4, 4, 3, 4}
	}
	rowF(s.f[k][:s.w], srow[:s.w], &rows, &rb, &wt, sh)
}

func (s *sgrState) run(dst []uint16, dstStride, h int) {
	if s.r[0] != 0 {
		s.computeAB(0, -1)
	}
	if s.r[1] != 0 {
		s.computeAB(1, -1)
		s.computeAB(1, 0)
	}
	for i := 0; i < h; i++ {
		if s.r[0] != 0 {
			if i&1 == 0 {
				s.computeAB(0, i+1)
			}
			s.fRow(0, i)
		}
		if s.r[1] != 0 {
			s.computeAB(1, i+1)
			s.fRow(1, i)
		}
		fa, fb := s.f[0][:s.w], s.f[1][:s.w]
		if s.r[0] == 0 {
			fa = fb
		}
		if s.r[1] == 0 {
			fb = fa
		}
		rowMix(dst[i*dstStride:i*dstStride+s.w], s.src[(Border+i)*s.stride+Border:(Border+i)*s.stride+Border+s.w], fa, fb, &s.mix)
	}
}

// abArgs are the constants of the a and b computation of one pass and the
// arguments of the vector kernels (offsets in sgr_amd64.s and sgr_arm64.s,
// checked by TestArgsLayout).
type abArgs struct {
	a, b, vs, vq *int32 // outputs, vertical sums
	n            int
	span         int // 2r+1
	bd, bd2      int // BitDepth-8 and twice that
	rnd1, rnd2   int // Round2 terms of d and a
	nn, s        int // n = (2r+1)^2 and s of 7.17.3
	oneOverN     int
}

type vertArgs struct {
	vs, vq *int32
	src    *uint16
	stride int // bytes
	n      int
	span   int
}

type fArgs struct {
	f    *int32
	src  *uint16
	a, b [3]*int32
	n    int
	sh   int
	rnd  int
	w    [6]int32
}

type mixArgs struct {
	dst, src        *uint16
	fa, fb          *int32
	n               int
	wu, wa, wb, max int
	rnd             int
}

// Reciprocal table of the a2 division: ctab[z] = 256 - a2 for z = Min(z, 255),
// a2 being 256 for z >= 255, 1 for z = 0 and ((z<<8) + z/2)/(z+1) otherwise
// (7.17.3). The value is in 0..255.
var ctab [256]uint32

func init() {
	for z := range ctab {
		switch z {
		case 0:
			ctab[z] = 255
		case 255:
			ctab[z] = 0
		default:
			ctab[z] = uint32(256 - ((z<<sgrSgrBits)+z/2)/(z+1))
		}
	}
}

// goRowVert: vs[c], vq[c] = sum and sum of squares of src[k*stride+c], k < span.
func goRowVert(vs, vq []int32, src []uint16, stride, n, span int) {
	for c := 0; c < n; c++ {
		var s, q uint32
		for k := 0; k < span; k++ {
			v := uint32(src[k*stride+c])
			s += v
			q += v * v
		}
		vs[c], vq[c] = int32(s), int32(q)
	}
}

// goRowAB computes a2 and b of 7.17.3 for n positions from the vertical sums.
// Every product is taken modulo 2^32: pBound shows that p*s + 2^19 and
// (256-a2)*sum*oneOverN + 2^11 stay below it, so unsigned 32-bit arithmetic is
// exact (the vector kernels use it too).
func goRowAB(a, b, vs, vq []int32, n int, c *abArgs) {
	for j := 0; j < n; j++ {
		var sb, sq uint32
		for d := 0; d < c.span; d++ {
			sb += uint32(vs[j+d])
			sq += uint32(vq[j+d])
		}
		av := int32((sq + uint32(c.rnd2)) >> uint(c.bd2))
		dv := int32((sb + uint32(c.rnd1)) >> uint(c.bd))
		p := av*int32(c.nn) - dv*dv
		if p < 0 {
			p = 0
		}
		z := (uint32(p)*uint32(c.s) + 1<<(sgrMtableBits-1)) >> sgrMtableBits
		if z > 255 {
			z = 255
		}
		cz := ctab[z]
		a[j] = int32(256 - cz)
		b[j] = int32((cz*sb*uint32(c.oneOverN) + 1<<(sgrRecipBits-1)) >> sgrRecipBits)
	}
}

// goRowF: f[j] = Round2(A*src[j] + B, sh) with A and B the weighted sums of 3
// rows of a and b over columns j..j+2 (wt: side and centre weight per row).
func goRowF(f []int32, src []uint16, a, b *[3][]int32, wt *[6]int32, sh int) {
	for j := range f {
		var sa, sb int32
		for k := 0; k < 3; k++ {
			sa += wt[2*k]*(a[k][j]+a[k][j+2]) + wt[2*k+1]*a[k][j+1]
			sb += wt[2*k]*(b[k][j]+b[k][j+2]) + wt[2*k+1]*b[k][j+1]
		}
		f[j] = (sa*int32(src[j]) + sb + 1<<(sh-1)) >> uint(sh)
	}
}

// goRowMix: dst = Clip1(Round2(wu*u + wa*fa + wb*fb, 11)), u = src << 4.
func goRowMix(dst, src []uint16, fa, fb []int32, m *mixArgs) {
	for j := range dst {
		v := int32(m.wu)*int32(src[j])<<sgrRstBits + int32(m.wa)*fa[j] + int32(m.wb)*fb[j]
		v = (v + int32(m.rnd)) >> (sgrPrjBits + sgrRstBits)
		dst[j] = uint16(min(max(v, 0), int32(m.max)))
	}
}
