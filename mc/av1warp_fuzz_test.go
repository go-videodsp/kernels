package mc

import "testing"

// FuzzAV1Warp: any samples, table, shear parameters, block size, rounding and
// bit depth. A call the checks refuse panics and writes nothing; any other
// call equals the scalar reference of the specification's loops.
func FuzzAV1Warp(f *testing.F) {
	f.Add([]byte{1, 2, 3, 250, 99, 0, 255, 17}, []byte{0, 2, 250, 126, 8, 254, 0, 0}, int32(100), int32(-200), int32(30), int32(-20), int32(25), int32(10), uint8(8), uint8(8), uint8(0), uint8(3), uint8(11), uint8(0))
	f.Add([]byte{255, 3, 255, 3}, []byte{252, 12, 232, 40, 100, 226, 10, 252}, int32(0), int32(0), int32(0), int32(0), int32(0), int32(0), uint8(3), uint8(5), uint8(1), uint8(5), uint8(7), uint8(3))
	f.Add([]byte{9, 8, 7, 6}, []byte{128, 127, 127, 128}, int32(65535), int32(-65536), int32(3000), int32(-3000), int32(3000), int32(-3000), uint8(8), uint8(8), uint8(2), uint8(30), uint8(30), uint8(1))
	f.Add([]byte{5}, []byte{1}, int32(1<<20), int32(0), int32(0), int32(0), int32(0), int32(0), uint8(8), uint8(1), uint8(1), uint8(3), uint8(11), uint8(0))

	f.Fuzz(func(t *testing.T, samples, tapB []byte, sx4, sy4, alpha, beta, gamma, delta int32, ncIn, nrIn, bdIn, r0In, r1In, extra uint8) {
		var tab [193][8]int16
		for i := range tab {
			for j := range tab[i] {
				if len(tapB) > 0 {
					tab[i][j] = int16(int8(tapB[(i*8+j)%len(tapB)]))
				}
			}
		}
		flt := NewAV1WarpFilters(&tab)
		nc, nr := 1+int(ncIn)%8, 1+int(nrIn)%8
		bd := [...]int{8, 10, 12}[int(bdIn)%3]
		r0, r1 := uint(r0In)%31, uint(r1In)%31
		ss := 15 + int(extra)%9
		src := make([]uint16, 14*ss+15)
		for i := range src {
			if len(samples) > 0 {
				v := uint16(samples[i%len(samples)]) | uint16(samples[(i*7+1)%len(samples)])<<8
				src[i] = v & (1<<bd - 1)
			}
		}
		ds := nc + int(extra)%3
		dst := make([]int32, (nr-1)*ds+nc)
		for i := range dst {
			dst[i] = -3
		}
		var panicked bool
		func() {
			defer func() { panicked = recover() != nil }()
			AV1WarpBlock(dst, ds, nc, nr, src, ss, flt, int(sx4), int(sy4), int(alpha), int(beta), int(gamma), int(delta), r0, r1, bd)
		}()
		if panicked {
			for i, v := range dst {
				if v != -3 {
					t.Fatalf("a refused call wrote dst[%d]", i)
				}
			}
			return
		}
		want := make([]int32, len(dst))
		av1WarpRef(want, ds, nc, nr, src, ss, flt, int(sx4), int(sy4), int(alpha), int(beta), int(gamma), int(delta), r0, r1)
		for i := range want {
			if i%ds >= nc {
				continue
			}
			if dst[i] != want[i] {
				t.Fatalf("%dx%d bd=%d r0=%d r1=%d: out[%d]=%d, reference %d", nc, nr, bd, r0, r1, i, dst[i], want[i])
			}
		}
	})
}
