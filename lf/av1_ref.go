package lf

// The AV1 deblocking sample filter (AV1 specification 7.14.6), written from
// the specification text. The vector kernels filter eight lines at once from a
// transposed copy of the samples: av1Rows holds, for each of the fourteen
// samples p6..p0, q0..q6 across the edge, one lane per line.

// Kinds of filter, by the samples they read and write.
const (
	av1K4  = iota // luma or chroma, filter size 4: reads p1..q1, writes p1..q1
	av1K6         // chroma, filter size 8: reads p2..q2, writes p1..q1
	av1K8         // luma, filter size 8: reads p3..q3, writes p2..q2
	av1K16        // luma, filter size 16: reads p6..q6, writes p5..q5
)

// av1Rows is the samples across an edge: row k is p(6-k) for k < 7 and
// q(k-7) for k >= 7, one lane per line.
type av1Rows [14][8]uint16

// av1Params is one edge's thresholds, already scaled to the bit depth. The
// vector kernels read it by offset: keep the field order.
type av1Params struct {
	kind   int
	limit  int // limit << (bitDepth-8)
	blimit int // blimit << (bitDepth-8)
	thresh int // thresh << (bitDepth-8)
	one    int // 1 << (bitDepth-8), the flatness threshold
	off    int // 1 << (bitDepth-1), the signed offset of the narrow filter
}

// av1AbsDiff is |a - b|.
func av1AbsDiff(a, b int) int {
	if a < b {
		return b - a
	}
	return a - b
}

// av1Clip3 clamps v to [lo, hi].
func av1Clip3(lo, hi, v int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// av1RefRows filters the eight lanes of in into out. Only the rows the kind
// writes are set: p1..q1 for av1K4 and av1K6, p2..q2 for av1K8, p5..q5 for
// av1K16.
func av1RefRows(in, out *av1Rows, p *av1Params) {
	for l := 0; l < 8; l++ {
		var s [14]int
		for k := range s {
			s[k] = int(in[k][l])
		}
		o := s
		av1RefLane(&s, &o, p)
		for k := range o {
			out[k][l] = uint16(o[k])
		}
	}
}

// av1RefLane is the sample filtering process (7.14.6.1) on one line. s[k] is
// the row k of av1Rows; o starts equal to s and receives the filtered samples.
func av1RefLane(s, o *[14]int, p *av1Params) {
	pp := func(k int) int { return s[6-k] }
	q := func(k int) int { return s[7+k] }
	filterSize, filterLen := 4, 4
	switch p.kind {
	case av1K6:
		filterSize, filterLen = 8, 6
	case av1K8:
		filterSize, filterLen = 8, 8
	case av1K16:
		filterSize, filterLen = 16, 16
	}
	q0, q1, p0, p1 := q(0), q(1), pp(0), pp(1)
	hev := av1AbsDiff(p1, p0) > p.thresh || av1AbsDiff(q1, q0) > p.thresh
	mask := av1AbsDiff(p1, p0) > p.limit || av1AbsDiff(q1, q0) > p.limit ||
		av1AbsDiff(p0, q0)*2+av1AbsDiff(p1, q1)/2 > p.blimit
	var q2, q3, p2, p3 int
	if filterLen >= 6 {
		q2, p2 = q(2), pp(2)
		mask = mask || av1AbsDiff(p2, p1) > p.limit || av1AbsDiff(q2, q1) > p.limit
	}
	if filterLen >= 8 {
		q3, p3 = q(3), pp(3)
		mask = mask || av1AbsDiff(p3, p2) > p.limit || av1AbsDiff(q3, q2) > p.limit
	}
	if mask {
		return
	}
	flat := false
	if filterSize >= 8 {
		m := av1AbsDiff(p1, p0) > p.one || av1AbsDiff(q1, q0) > p.one ||
			av1AbsDiff(p2, p0) > p.one || av1AbsDiff(q2, q0) > p.one
		if filterLen >= 8 {
			m = m || av1AbsDiff(p3, p0) > p.one || av1AbsDiff(q3, q0) > p.one
		}
		flat = !m
	}
	flat2 := false
	if filterSize >= 16 {
		flat2 = !(av1AbsDiff(pp(6), p0) > p.one || av1AbsDiff(q(6), q0) > p.one ||
			av1AbsDiff(pp(5), p0) > p.one || av1AbsDiff(q(5), q0) > p.one ||
			av1AbsDiff(pp(4), p0) > p.one || av1AbsDiff(q(4), q0) > p.one)
	}
	switch {
	case filterSize == 4 || !flat:
		av1RefNarrow(o, p, hev, p1, p0, q0, q1)
	case filterSize == 8 || !flat2:
		av1RefWide(s, o, p.kind, 3)
	default:
		av1RefWide(s, o, p.kind, 4)
	}
}

// av1RefNarrow is the narrow filter process (7.14.6.3).
func av1RefNarrow(o *[14]int, p *av1Params, hev bool, p1, p0, q0, q1 int) {
	lo, hi := -p.off, p.off-1
	c := func(v int) int { return av1Clip3(lo, hi, v) }
	ps1, ps0, qs0, qs1 := p1-p.off, p0-p.off, q0-p.off, q1-p.off
	filter := 0
	if hev {
		filter = c(ps1 - qs1)
	}
	filter = c(filter + 3*(qs0-ps0))
	filter1 := c(filter+4) >> 3
	filter2 := c(filter+3) >> 3
	o[7] = c(qs0-filter1) + p.off
	o[6] = c(ps0+filter2) + p.off
	if !hev {
		filter = (filter1 + 1) >> 1
		o[8] = c(qs1-filter) + p.off
		o[5] = c(ps1+filter) + p.off
	}
}

// av1RefWide is the wide filter process (7.14.6.4).
func av1RefWide(s, o *[14]int, kind int, log2Size uint) {
	n, n2 := 6, 1
	if log2Size == 3 {
		if kind == av1K6 {
			n = 2
		} else {
			n, n2 = 3, 0
		}
	}
	for i := -n; i < n; i++ {
		t := 0
		for j := -n; j <= n; j++ {
			k := av1Clip3(-(n + 1), n, i+j)
			tap := 1
			if j <= n2 && j >= -n2 {
				tap = 2
			}
			t += s[7+k] * tap
		}
		o[7+i] = (t + 1<<(log2Size-1)) >> log2Size
	}
}
