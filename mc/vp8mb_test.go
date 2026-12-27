package mc

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// mbCall is one call of VP8SixTapMB.
type mbCall struct {
	dst, src         VP8Planes
	dstY, dstUV      int
	srcY, srcUV      int
	yx, yy, uvx, uvy int
}

func (c *mbCall) run() {
	VP8SixTapMB(&c.dst, c.dstY, c.dstUV, &c.src, c.srcY, c.srcUV, c.yx, c.yy, c.uvx, c.uvy)
}

// mbBlock is a source plane cut to exactly the window a size x size block
// reads, the origin in it, and the block libvpx predicts from it.
func mbBlock(r *rand.Rand, ss, xo, yo, size, kind int) (src []byte, o int, want []byte) {
	full, fo := mcPlane(r, ss, size, size, kind)
	want = famSix.libvpx(full, fo, ss, xo, yo, size, size)
	rb, cb, rows, cols := famSix.footprint(xo, yo, size, size)
	first := fo - rb*ss - cb
	n := (rows-1)*ss + cols
	return full[first : first+n : first+n], rb*ss + cb, want
}

// newMBCall builds a call whose every slice is exactly as long as it must be,
// and the planes it must leave in dst.
func newMBCall(r *rand.Rand, yx, yy, uvx, uvy int) (c *mbCall, want VP8Planes) {
	c = &mbCall{yx: yx, yy: yy, uvx: uvx, uvy: uvy, dstY: r.Intn(20), dstUV: r.Intn(20)}
	c.src.YStride, c.src.UVStride = 21+r.Intn(20), 13+r.Intn(20)
	c.dst.YStride, c.dst.UVStride = 16+r.Intn(9), 8+r.Intn(9)
	kind := r.Intn(4)
	var by, bu, bv []byte
	c.src.Y, c.srcY, by = mbBlock(r, c.src.YStride, yx, yy, 16, kind)
	c.src.U, c.srcUV, bu = mbBlock(r, c.src.UVStride, uvx, uvy, 8, kind)
	c.src.V, _, bv = mbBlock(r, c.src.UVStride, uvx, uvy, 8, kind)
	plane := func(off, ds, size int, block []byte) (dst, want []byte) {
		dst = convPlane(r, off+(size-1)*ds+size, 0)
		want = bytes.Clone(dst)
		for y := 0; y < size; y++ {
			copy(want[off+y*ds:], block[y*size:(y+1)*size])
		}
		return dst, want
	}
	c.dst.Y, want.Y = plane(c.dstY, c.dst.YStride, 16, by)
	c.dst.U, want.U = plane(c.dstUV, c.dst.UVStride, 8, bu)
	c.dst.V, want.V = plane(c.dstUV, c.dst.UVStride, 8, bv)
	return c, want
}

// checkMB runs every pair of positions, on luma and on chroma, against the C of
// libvpx, from planes that hold the exact windows, and checks that the samples
// around the blocks are not written.
func checkMB(t *testing.T) {
	t.Helper()
	r := rand.New(rand.NewSource(11))
	for a := 0; a < 64; a++ {
		for b := 0; b < 64; b++ {
			c, want := newMBCall(r, a&7, a>>3, b&7, b>>3)
			c.run()
			if !bytes.Equal(c.dst.Y, want.Y) || !bytes.Equal(c.dst.U, want.U) || !bytes.Equal(c.dst.V, want.V) {
				t.Fatalf("positions %d,%d and %d,%d: Y ok %v, U ok %v, V ok %v", c.yx, c.yy, c.uvx, c.uvy,
					bytes.Equal(c.dst.Y, want.Y), bytes.Equal(c.dst.U, want.U), bytes.Equal(c.dst.V, want.V))
			}
		}
	}
}

func TestVP8SixTapMBMatchesLibvpx(t *testing.T) { checkMB(t) }

// A refused call panics before it writes a sample.
func TestVP8SixTapMBPanics(t *testing.T) {
	cut := func(p *[]byte) { *p = (*p)[:len(*p)-1] }
	for _, tc := range []struct {
		name  string
		spoil func(c *mbCall)
	}{
		{"destination Y one short", func(c *mbCall) { cut(&c.dst.Y) }},
		{"destination U one short", func(c *mbCall) { cut(&c.dst.U) }},
		{"destination V one short", func(c *mbCall) { cut(&c.dst.V) }},
		{"source Y one short", func(c *mbCall) { cut(&c.src.Y) }},
		{"source U one short", func(c *mbCall) { cut(&c.src.U) }},
		{"source V one short", func(c *mbCall) { cut(&c.src.V) }},
		{"source Y origin one early", func(c *mbCall) { c.srcY-- }},
		{"source Y origin one late", func(c *mbCall) { c.srcY++ }},
		{"source UV origin one early", func(c *mbCall) { c.srcUV-- }},
		{"source UV origin one late", func(c *mbCall) { c.srcUV++ }},
		{"destination Y origin one late", func(c *mbCall) { c.dstY++ }},
		{"destination UV origin one late", func(c *mbCall) { c.dstUV++ }},
		{"destination Y origin negative", func(c *mbCall) { c.dstY = -1 }},
		{"destination UV origin negative", func(c *mbCall) { c.dstUV = -1 }},
		{"least origins", func(c *mbCall) { c.srcY, c.srcUV = math.MinInt, math.MinInt }},
		{"greatest origins", func(c *mbCall) { c.srcY, c.srcUV = math.MaxInt, math.MaxInt }},
		{"destination Y stride 15", func(c *mbCall) { c.dst.YStride = 15 }},
		{"destination UV stride 7", func(c *mbCall) { c.dst.UVStride = 7 }},
		{"destination Y stride least", func(c *mbCall) { c.dst.YStride = math.MinInt }},
		{"destination UV stride least", func(c *mbCall) { c.dst.UVStride = math.MinInt }},
		{"destination Y stride greatest", func(c *mbCall) { c.dst.YStride = math.MaxInt }},
		{"destination UV stride greatest", func(c *mbCall) { c.dst.UVStride = math.MaxInt }},
		{"source Y stride negative", func(c *mbCall) { c.src.YStride = -1 }},
		{"source UV stride negative", func(c *mbCall) { c.src.UVStride = -1 }},
		{"source Y stride greatest", func(c *mbCall) { c.src.YStride = math.MaxInt }},
		{"source UV stride greatest", func(c *mbCall) { c.src.UVStride = math.MaxInt }},
		{"yx 8", func(c *mbCall) { c.yx = 8 }},
		{"yy 8", func(c *mbCall) { c.yy = 8 }},
		{"uvx 8", func(c *mbCall) { c.uvx = 8 }},
		{"uvy 8", func(c *mbCall) { c.uvy = 8 }},
		{"yx -1", func(c *mbCall) { c.yx = -1 }},
		{"uvy -1", func(c *mbCall) { c.uvy = -1 }},
	} {
		for _, pos := range [][4]int{{0, 0, 0, 0}, {3, 0, 0, 5}, {0, 2, 7, 0}, {4, 6, 1, 1}} {
			t.Run(fmt.Sprintf("%s/%v", tc.name, pos), func(t *testing.T) {
				c, _ := newMBCall(rand.New(rand.NewSource(12)), pos[0], pos[1], pos[2], pos[3])
				tc.spoil(c)
				y, u, v := bytes.Clone(c.dst.Y), bytes.Clone(c.dst.U), bytes.Clone(c.dst.V)
				mustPanic(t, tc.name, c.run)
				if !bytes.Equal(c.dst.Y, y) || !bytes.Equal(c.dst.U, u) || !bytes.Equal(c.dst.V, v) {
					t.Error("a refused call wrote to the destination")
				}
			})
		}
	}
}

// The strides are bounded at 1<<20, inclusive: at the bound the call is judged
// on its windows alone, one above it is refused whatever the planes hold.
func TestVP8SixTapMBStrideBound(t *testing.T) {
	const m = vp8MBMaxStride
	big := make([]byte, 15*m+16)
	for i := range big[:8] {
		big[i], big[7*m+i], big[15*m+i] = 1, 2, 3
	}
	small := make([]byte, 16*16)
	wide := VP8Planes{Y: big, U: big, V: big, YStride: m, UVStride: m}
	tight := VP8Planes{Y: small, U: make([]byte, 64), V: make([]byte, 64), YStride: 16, UVStride: 8}
	VP8SixTapMB(&tight, 0, 0, &wide, 0, 0, 0, 0, 0, 0)
	if tight.Y[0] != 1 || tight.Y[7*16] != 2 || tight.Y[15*16] != 3 || tight.U[7*8] != 2 || tight.V[7*8+7] != 2 {
		t.Error("source stride at the bound: wrong samples")
	}
	VP8SixTapMB(&VP8Planes{Y: big, U: make([]byte, 7*m+8), V: make([]byte, 7*m+8), YStride: m, UVStride: m}, 0, 0, &tight, 0, 0, 0, 0, 0, 0)

	// Long enough for the stride above the bound, so only the bound refuses.
	huge := make([]byte, 15*(m+1)+16)
	for name, spoil := range map[string]func(p *VP8Planes){
		"Y":  func(p *VP8Planes) { p.Y, p.YStride = huge, m+1 },
		"UV": func(p *VP8Planes) { p.U, p.V, p.UVStride = huge, huge, m+1 },
	} {
		p := tight
		spoil(&p)
		mustPanic(t, "source "+name, func() { VP8SixTapMB(&tight, 0, 0, &p, 0, 0, 0, 0, 0, 0) })
		mustPanic(t, "destination "+name, func() { VP8SixTapMB(&p, 0, 0, &tight, 0, 0, 0, 0, 0, 0) })
	}
}

// A source stride of 0 repeats one row, as for VP8SixTap.
func TestVP8SixTapMBZeroSourceStride(t *testing.T) {
	row := convPlane(rand.New(rand.NewSource(13)), 21, 0)
	src := VP8Planes{Y: row, U: row[:13], V: row[:13]}
	dst := VP8Planes{Y: make([]byte, 256), U: make([]byte, 64), V: make([]byte, 64), YStride: 16, UVStride: 8}
	VP8SixTapMB(&dst, 0, 0, &src, 2, 2, 3, 4, 5, 6)
	y, uv := make([]byte, 256), make([]byte, 64)
	VP8SixTap(y, 16, row, 2, 0, 3, 4, 16, 16)
	VP8SixTap(uv, 8, row[:13], 2, 0, 5, 6, 8, 8)
	if !bytes.Equal(dst.Y, y) || !bytes.Equal(dst.U, uv) || !bytes.Equal(dst.V, uv) {
		t.Error("differs from VP8SixTap")
	}
}

func BenchmarkVP8SixTapMB(b *testing.B) {
	for _, pos := range [][4]int{{0, 0, 0, 0}, {4, 0, 2, 0}, {0, 4, 0, 2}, {2, 6, 1, 3}} {
		c, _ := newMBCall(rand.New(rand.NewSource(14)), pos[0], pos[1], pos[2], pos[3])
		b.Run(fmt.Sprintf("%v/one", pos), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				c.run()
			}
		})
		b.Run(fmt.Sprintf("%v/three", pos), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				VP8SixTap(c.dst.Y[c.dstY:], c.dst.YStride, c.src.Y, c.srcY, c.src.YStride, c.yx, c.yy, 16, 16)
				VP8SixTap(c.dst.U[c.dstUV:], c.dst.UVStride, c.src.U, c.srcUV, c.src.UVStride, c.uvx, c.uvy, 8, 8)
				VP8SixTap(c.dst.V[c.dstUV:], c.dst.UVStride, c.src.V, c.srcUV, c.src.UVStride, c.uvx, c.uvy, 8, 8)
			}
		})
	}
}
