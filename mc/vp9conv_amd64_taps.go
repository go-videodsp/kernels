//go:build amd64 && !purego

package mc

// The packed taps of the VP9 interpolation kernels, built once. libvpx
// (vpx_dsp/x86/convolve_avx2.h, shuffle_filter_avx2) packs the pairs in
// registers; here the pairs and the exactness verdict of vp9ConvPairs are
// computed at start-up for the whole fixed filter set (regular, sharp, smooth,
// bilinear, sixteen positions each) and looked up by the taps' value, so a pass
// neither repacks nor re-proves them. The kernels read the pairs from the table
// entry, which is never written after init.

// vp9ConvEntry is a table slot: the taps it answers for, their packed pairs,
// and whether the slot is used. Only exact kernels are stored.
type vp9ConvEntry struct {
	taps  [8]int16
	pairs [4]uint16
	used  bool
}

const vp9ConvSlots = 256 // a power of two, four times the 64 kernels

var vp9ConvTable [vp9ConvSlots]vp9ConvEntry

// vp9TapsRegular, vp9TapsSharp and vp9TapsSmooth are the kernels of libvpx
// vp9_filter.c; a test compares them with the independent copy in the tests.
var vp9TapsRegular = [16][8]int16{
	{0, 0, 0, 128, 0, 0, 0, 0}, {0, 1, -5, 126, 8, -3, 1, 0}, {-1, 3, -10, 122, 18, -6, 2, 0}, {-1, 4, -13, 118, 27, -9, 3, -1},
	{-1, 4, -16, 112, 37, -11, 4, -1}, {-1, 5, -18, 105, 48, -14, 4, -1}, {-1, 5, -19, 97, 58, -16, 5, -1}, {-1, 6, -19, 88, 68, -18, 5, -1},
	{-1, 6, -19, 78, 78, -19, 6, -1}, {-1, 5, -18, 68, 88, -19, 6, -1}, {-1, 5, -16, 58, 97, -19, 5, -1}, {-1, 4, -14, 48, 105, -18, 5, -1},
	{-1, 4, -11, 37, 112, -16, 4, -1}, {-1, 3, -9, 27, 118, -13, 4, -1}, {0, 2, -6, 18, 122, -10, 3, -1}, {0, 1, -3, 8, 126, -5, 1, 0},
}

var vp9TapsSharp = [16][8]int16{
	{0, 0, 0, 128, 0, 0, 0, 0}, {-1, 3, -7, 127, 8, -3, 1, 0}, {-2, 5, -13, 125, 17, -6, 3, -1}, {-3, 7, -17, 121, 27, -10, 5, -2},
	{-4, 9, -20, 115, 37, -13, 6, -2}, {-4, 10, -23, 108, 48, -16, 8, -3}, {-4, 10, -24, 100, 59, -19, 9, -3}, {-4, 11, -24, 90, 70, -21, 10, -4},
	{-4, 11, -23, 80, 80, -23, 11, -4}, {-4, 10, -21, 70, 90, -24, 11, -4}, {-3, 9, -19, 59, 100, -24, 10, -4}, {-3, 8, -16, 48, 108, -23, 10, -4},
	{-2, 6, -13, 37, 115, -20, 9, -4}, {-2, 5, -10, 27, 121, -17, 7, -3}, {-1, 3, -6, 17, 125, -13, 5, -2}, {0, 1, -3, 8, 127, -7, 3, -1},
}

var vp9TapsSmooth = [16][8]int16{
	{0, 0, 0, 128, 0, 0, 0, 0}, {-3, -1, 32, 64, 38, 1, -3, 0}, {-2, -2, 29, 63, 41, 2, -3, 0}, {-2, -2, 26, 63, 43, 4, -4, 0},
	{-2, -3, 24, 62, 46, 5, -4, 0}, {-2, -3, 21, 60, 49, 7, -4, 0}, {-1, -4, 18, 59, 51, 9, -4, 0}, {-1, -4, 16, 57, 53, 12, -4, -1},
	{-1, -4, 14, 55, 55, 14, -4, -1}, {-1, -4, 12, 53, 57, 16, -4, -1}, {0, -4, 9, 51, 59, 18, -4, -1}, {0, -4, 7, 49, 60, 21, -3, -2},
	{0, -4, 5, 46, 62, 24, -3, -2}, {0, -4, 4, 43, 63, 26, -2, -2}, {0, -3, 2, 41, 63, 29, -2, -2}, {0, -3, 1, 38, 64, 32, -1, -3},
}

// vp9ConvSlot is the first slot of a probe sequence for the taps.
func vp9ConvSlot(t *[8]int16) uint {
	h := uint32(uint16(t[1]))*0x9E3779B1 ^ uint32(uint16(t[2]))*0x85EBCA6B ^
		uint32(uint16(t[3]))*0xC2B2AE35 ^ uint32(uint16(t[4]))*0x27D4EB2F ^
		uint32(uint16(t[5]))*0x165667B1 ^ uint32(uint16(t[0]))*0x7FEB352D ^
		uint32(uint16(t[6]))*0x846CA68B ^ uint32(uint16(t[7]))*0xB5297A4D
	return uint(h>>24) & (vp9ConvSlots - 1)
}

// vp9ConvLookup returns the entry of the taps, or nil when they are not in the
// table (or are not provably exact).
func vp9ConvLookup(taps *[8]int16) *vp9ConvEntry {
	for s := vp9ConvSlot(taps); ; s = (s + 1) & (vp9ConvSlots - 1) {
		e := &vp9ConvTable[s]
		if !e.used {
			return nil
		}
		if e.taps == *taps {
			return e
		}
	}
}

func vp9ConvInsert(t [8]int16) {
	pairs, ok := vp9ConvPairs(&t)
	if !ok {
		return
	}
	for s := vp9ConvSlot(&t); ; s = (s + 1) & (vp9ConvSlots - 1) {
		e := &vp9ConvTable[s]
		if !e.used {
			*e = vp9ConvEntry{taps: t, pairs: pairs, used: true}
			return
		}
		if e.taps == t {
			return // the full-sample row is in all three filters
		}
	}
}

func init() {
	for _, f := range [...]*[16][8]int16{&vp9TapsRegular, &vp9TapsSharp, &vp9TapsSmooth} {
		for _, t := range f {
			vp9ConvInsert(t)
		}
	}
	for i := int16(0); i < 16; i++ { // bilinear
		vp9ConvInsert([8]int16{0, 0, 0, 128 - 8*i, 8 * i, 0, 0, 0})
	}
}
