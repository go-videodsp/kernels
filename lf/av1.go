package lf

import "github.com/go-videodsp/kernels/internal/bounds"

// AV1Edge applies the AV1 deblocking sample filter (AV1 specification 7.14.6)
// to lines samples lines of one edge of a 16-bit plane.
//
// off is the index of q0, the first sample after the edge, on the first line.
// A vertical edge (vertical true) separates columns: the line l is the row
// off + l*stride, p0 is the sample left of q0. A horizontal edge separates
// rows: the line l is the column off + l, p0 is the sample one stride above
// q0.
//
// size is the filter size of the specification (4, 8 or 16; chroma planes
// have no 16), chroma selects the six-tap variant of size 8. lines is 4, the
// edge of one 4x4 unit, or 8, two adjacent units that share their strength.
// limit, blimit and thresh are the filter strengths of 7.14.4 before they are
// scaled to the bit depth, at most 255; bitDepth is 8, 10 or 12.
//
// The samples read are p(r-1)..q(r-1) with r = 2 for size 4, 3 for chroma size
// 8, 4 for size 8 and 7 for size 16; the samples written are p(w-1)..q(w-1)
// with w = 2, 2, 3 and 6. The result equals applying the specification's
// sample filtering process to each line in turn. AV1Edge panics, with a
// message that starts with "lf: ", when an argument is outside the ranges
// above or the samples it reads are not inside pix.
func AV1Edge(pix []uint16, off, stride int, vertical bool, size int, chroma bool, lines int, limit, blimit, thresh, bitDepth int) {
	kind, r := av1KindOf(size, chroma)
	if lines != 4 && lines != 8 {
		av1Refuse("lines is not 4 or 8")
	}
	if bitDepth != 8 && bitDepth != 10 && bitDepth != 12 {
		av1Refuse("bit depth is not 8, 10 or 12")
	}
	if uint(limit) > 255 || uint(blimit) > 255 || uint(thresh) > 255 {
		av1Refuse("a strength is outside 0..255")
	}
	// Along the edge the lines are lines samples; across it, r on each side.
	var rowsBefore, rowsAfter, colsBefore, colsAfter int
	if vertical {
		rowsAfter, colsBefore, colsAfter = lines-1, r, r-1
		if stride < 2*r {
			av1Refuse("stride is smaller than the filter window")
		}
	} else {
		rowsBefore, rowsAfter, colsAfter = r, r-1, lines-1
		if stride < lines {
			av1Refuse("stride is smaller than the number of lines")
		}
	}
	if _, _, ok := bounds.Window(len(pix), off, stride, rowsBefore, rowsAfter, colsBefore, colsAfter); !ok {
		av1Refuse("the samples are not inside the slice")
	}

	bd := uint(bitDepth - 8)
	p := av1Params{
		kind:   kind,
		limit:  limit << bd,
		blimit: blimit << bd,
		thresh: thresh << bd,
		one:    1 << bd,
		off:    1 << uint(bitDepth-1),
	}
	// Sample k of line l.
	tapStep, lineStep := stride, 1
	if vertical {
		tapStep, lineStep = 1, stride
	}
	lo, hi := 7-r, 7+r-1 // rows read
	var in, out av1Rows
	for k := lo; k <= hi; k++ {
		base := off + (k-7)*tapStep
		for l := 0; l < lines; l++ {
			in[k][l] = pix[base+l*lineStep]
		}
	}
	av1Run(&in, &out, &p)
	wlo, whi := av1Written(kind)
	for k := wlo; k <= whi; k++ {
		base := off + (k-7)*tapStep
		for l := 0; l < lines; l++ {
			pix[base+l*lineStep] = out[k][l]
		}
	}
}

// av1KindOf is the kernel kind of a filter size and the number of samples
// read on each side of the edge.
func av1KindOf(size int, chroma bool) (kind, reach int) {
	switch {
	case size == 4:
		return av1K4, 2
	case size == 8 && chroma:
		return av1K6, 3
	case size == 8:
		return av1K8, 4
	case size == 16 && !chroma:
		return av1K16, 7
	}
	av1Refuse("the filter size is not 4, 8 or 16, or a chroma plane asks for 16")
	return 0, 0
}

// av1Written is the first and the last row of av1Rows a kind writes.
func av1Written(kind int) (first, last int) {
	switch kind {
	case av1K8:
		return 4, 9
	case av1K16:
		return 1, 12
	}
	return 5, 8
}

//go:noinline
func av1Refuse(why string) { panic("lf: AV1Edge: " + why) }
