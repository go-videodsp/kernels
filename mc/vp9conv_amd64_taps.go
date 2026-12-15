//go:build amd64 && !purego

package mc

// The packed taps of the VP9 interpolation kernels, built once. libvpx
// (vpx_dsp/x86/convolve_avx2.h, shuffle_filter_avx2) packs the pairs in
// registers; here the pairs and the exactness verdict of vp9ConvPairs are
// computed at start-up for the whole fixed filter set (regular, sharp, smooth,
// bilinear, sixteen positions each). VP9Convolve8Into indexes vp9ConvPacked by
// (filter, position); the older entries look the taps up by value in
// vp9ConvTable. The kernels read the pairs from the entry, which is never
// written after init.

// vp9ConvEntry is a table slot: the taps it answers for, their packed pairs,
// and whether the slot is used. Only exact kernels are stored.
type vp9ConvEntry struct {
	taps  [8]int16
	pairs [4]uint16
	used  bool
}

const vp9ConvSlots = 256 // a power of two, four times the 64 kernels

var vp9ConvTable [vp9ConvSlots]vp9ConvEntry

// vp9ConvPackedEntry is the packed form of one (filter, position) kernel; ok is
// false when the assembly cannot prove it exact.
type vp9ConvPackedEntry struct {
	pairs [4]uint16
	ok    bool
}

var vp9ConvPacked [vp9FilterCount][16]vp9ConvPackedEntry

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
	for f := range vp9FilterTaps {
		for p := range vp9FilterTaps[f] {
			t := vp9FilterTaps[f][p]
			vp9ConvInsert(t)
			pairs, ok := vp9ConvPairs(&t)
			vp9ConvPacked[f][p] = vp9ConvPackedEntry{pairs: pairs, ok: ok}
		}
	}
}
