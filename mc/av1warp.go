package mc

//go:generate go run ../internal/genav1warp ..

// AV1WarpFilters is the warp filter table of the AV1 specification (193 rows
// of 8 taps, "Warped_Filters"), prepared once for AV1WarpBlock.
type AV1WarpFilters struct {
	taps   [193][8]int16
	maxSum int64 // largest sum of absolute taps of a row
	ok     bool  // the table is small enough for the kernels' integer ranges
}

// NewAV1WarpFilters copies the table and measures it. A table whose rows sum
// to more than 16384 in absolute value (the AV1 table sums to a few hundred)
// is accepted but always takes the scalar path.
func NewAV1WarpFilters(t *[193][8]int16) *AV1WarpFilters {
	f := &AV1WarpFilters{taps: *t}
	for _, row := range t {
		var s int64
		for _, v := range row {
			if v < 0 {
				s -= int64(v)
			} else {
				s += int64(v)
			}
		}
		f.maxSum = max(f.maxSum, s)
	}
	f.ok = f.maxSum <= 16384
	return f
}

const av1WarpLimit = 1 << 24 // bound on the shear parameters

// av1WarpHook is set by tests only; it is told, once per kernel call, whether
// the kernel wrote straight into dst (a whole 8 by 8 block) or through a temp.
var av1WarpHook func(direct bool)

// AV1WarpBlock computes the nr rows of nc columns (each 1..8) of one 8x8
// section of the block warp process of the AV1 specification (7.11.3.5), into
// dst (row stride ds, in int32 units).
//
// src holds the 15x15 reference footprint of the section: src[0] is the sample
// at (ix4-7, iy4-7) in the notation of the specification, rows are ss apart
// (ss >= 15); the caller clamps or pads the reference so the footprint is
// real. sx4, sy4 are the low 16 bits of the section's warped position and
// alpha, beta, gamma, delta the shear parameters; round0 and round1 are the
// two rounding shifts. Samples are below 1<<bitDepth.
//
// The result equals the specification's, whatever the CPU: AVX2 on amd64, NEON
// on arm64 and portable code elsewhere, or for a table or bit depth whose
// first pass could leave sixteen bits. It panics, before writing, on arguments
// that would index outside dst, src or the table.
func AV1WarpBlock(dst []int32, ds, nc, nr int, src []uint16, ss int, f *AV1WarpFilters,
	sx4, sy4, alpha, beta, gamma, delta int, round0, round1 uint, bitDepth int) {
	if nc < 1 || nc > 8 || nr < 1 || nr > 8 {
		panic("mc: AV1WarpBlock: block outside 1..8")
	}
	if ds < nc || ds > 1<<30 || ss < 15 || ss > 1<<30 {
		panic("mc: AV1WarpBlock: stride")
	}
	// int64: on a 32-bit int the sums would wrap with strides up to 1<<30.
	if int64(len(dst)) < int64(nr-1)*int64(ds)+int64(nc) {
		panic("mc: AV1WarpBlock: dst too short")
	}
	if int64(len(src)) < 14*int64(ss)+15 {
		panic("mc: AV1WarpBlock: src too short")
	}
	if bitDepth < 1 || bitDepth > 12 || round0 > 30 || round1 > 30 {
		panic("mc: AV1WarpBlock: bit depth or rounding")
	}
	for _, v := range [...]int{sx4, sy4, alpha, beta, gamma, delta} {
		if v < -av1WarpLimit || v > av1WarpLimit {
			panic("mc: AV1WarpBlock: shear parameter")
		}
	}
	if !av1WarpOffsOK(sx4, alpha, beta, -7, 7) || !av1WarpOffsOK(sy4, gamma, delta, -4, 3) {
		panic("mc: AV1WarpBlock: filter index outside the table")
	}
	rnd0, rnd1 := int(1)<<round0>>1, int(1)<<round1>>1
	// The first pass must fit sixteen bits for the kernels.
	if f.fits16(bitDepth, round0) && av1WarpSIMD() {
		var scr [288]int16
		if nc == 8 && nr == 8 {
			if av1WarpHook != nil {
				av1WarpHook(true)
			}
			av1WarpKernel(&dst[0], ds, &src[0], ss, &f.taps[0][0], sx4, sy4, alpha, beta, gamma, delta,
				rnd0, int(round0), rnd1, int(round1), &scr[0])
			return
		}
		if av1WarpHook != nil {
			av1WarpHook(false)
		}
		var out [64]int32
		av1WarpKernel(&out[0], 8, &src[0], ss, &f.taps[0][0], sx4, sy4, alpha, beta, gamma, delta,
			rnd0, int(round0), rnd1, int(round1), &scr[0])
		for i := 0; i < nr; i++ {
			copy(dst[i*ds:i*ds+nc], out[i*8:i*8+nc])
		}
		return
	}
	av1WarpRef(dst, ds, nc, nr, src, ss, f, sx4, sy4, alpha, beta, gamma, delta, round0, round1)
}

// fits16 reports whether the first pass cannot leave sixteen bits (and the
// second cannot leave thirty-two), which the kernels rely on.
func (f *AV1WarpFilters) fits16(bitDepth int, round0 uint) bool {
	rnd0 := int64(1) << round0 >> 1
	return f.ok && ((int64(1)<<bitDepth-1)*f.maxSum+rnd0)>>round0 <= 32767
}

// av1WarpOffsOK proves that every filter row index of one pass is in the
// table: the index is linear in the two loop variables, so the extremes are
// at the corners of i2 in -4..3 and i1 in lo..hi (-7..7 for the first pass,
// -4..3 for the second: the shear bound of the specification, 4|gamma| +
// 4|delta| < 1<<16, only holds on that range).
func av1WarpOffsOK(s4, a, b int, lo, hi int64) bool {
	for _, i2 := range [...]int64{-4, 3} {
		for _, i1 := range [...]int64{lo, hi} {
			s := int64(s4) + int64(a)*i2 + int64(b)*i1
			if o := (s+512)>>10 + 64; o < 0 || o > 192 {
				return false
			}
		}
	}
	return true
}

// av1WarpRef is 7.11.3.5 written out: the scalar path and the reference of
// the kernels.
func av1WarpRef(dst []int32, ds, nc, nr int, src []uint16, ss int, f *AV1WarpFilters,
	sx4, sy4, alpha, beta, gamma, delta int, round0, round1 uint) {
	var inter [15][8]int32
	for i1 := -7; i1 <= 7; i1++ {
		for i2 := -4; i2 <= 3; i2++ {
			sx := sx4 + alpha*i2 + beta*i1
			offs := (sx+512)>>10 + 64
			var s int32
			for i3 := 0; i3 < 8; i3++ {
				s += int32(f.taps[offs][i3]) * int32(src[(i1+7)*ss+i2+4+i3])
			}
			inter[i1+7][i2+4] = (s + int32(int(1)<<round0>>1)) >> round0
		}
	}
	for i1 := -4; i1 <= 3; i1++ {
		for i2 := -4; i2 <= 3; i2++ {
			if i1+4 >= nr || i2+4 >= nc {
				continue
			}
			sy := sy4 + gamma*i2 + delta*i1
			offs := (sy+512)>>10 + 64
			var s int32
			for i3 := 0; i3 < 8; i3++ {
				s += int32(f.taps[offs][i3]) * inter[i1+i3+4][i2+4]
			}
			dst[(i1+4)*ds+i2+4] = (s + int32(int(1)<<round1>>1)) >> round1
		}
	}
}
