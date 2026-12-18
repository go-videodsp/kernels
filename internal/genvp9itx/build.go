package main

import "fmt"

// A spec names one kernel: an n x n block whose coefficients outside the top
// left k x k are zero, and the transform type tx of libvpx (0 DCT/DCT, 1 ADST
// on the columns, 2 ADST on the rows, 3 both).
type spec struct{ n, k, tx int }

func (s spec) name() string { return fmt.Sprintf("vp9itx%dK%dT%d", s.n, s.k, s.tx) }

// lanes is the number of 16-bit lanes of the kernel's vectors: 8 (xmm) for an
// 8-point transform, 16 (ymm) for the others.
func (s spec) lanes() int {
	if s.n == 8 {
		return 8
	}
	return 16
}

// shift is the final ROUND_POWER_OF_TWO of the 2-D transform of the size.
func (s spec) shift() int {
	switch s.n {
	case 4:
		return 4
	case 8:
		return 5
	}
	return 6
}

func oneD(n int, adst bool) string {
	k := "idct"
	if adst {
		k = "iadst"
	}
	return fmt.Sprintf("%s%d_c", k, n)
}

// build returns the dag of the whole kernel. Pass A runs the row transform
// with one row per lane (the coefficient rows are loaded and transposed), pass
// B the column transform with one column per lane; the register allocator
// spills whatever the sixteen registers cannot hold, so the intermediate block
// needs no explicit storage.
func build(p *Pool, s spec) *Dag {
	d := newDag(p)
	L := s.lanes()
	n, k := s.n, s.k
	rowsADST := s.tx == 2 || s.tx == 3
	colsADST := s.tx == 1 || s.tx == 3

	halves := (n + L - 1) / L
	cbs := (k + L - 1) / L
	Y := make([][]*Node, halves)
	for h := 0; h < halves; h++ {
		Y[h] = make([]*Node, n)
		if h*L >= k {
			continue
		}
		V := make([]*Node, n)
		for cb := 0; cb < cbs; cb++ {
			w := k - cb*L
			if w > L {
				w = L
			}
			R := make([]*Node, L)
			for t := 0; t < L; t++ {
				r := h*L + t
				if r >= k {
					continue
				}
				R[t] = d.mk("load", nil, nil, (r*n+cb*L)*2, w*2)
			}
			T := d.transpose(L, R)
			for c := 0; c < L; c++ {
				if cb*L+c < k {
					V[cb*L+c] = T[c]
				}
			}
		}
		copy(Y[h], trace(d, oneD(n, rowsADST), n, V))
	}

	rc := d.konst(pair(1<<(15-s.shift()), 1<<(15-s.shift())))
	for cb := 0; cb < halves; cb++ {
		Z := make([]*Node, n)
		for h := 0; h < halves; h++ {
			blk := make([]*Node, L)
			for t := 0; t < L; t++ {
				blk[t] = Y[h][cb*L+t]
			}
			T := d.transpose(L, blk)
			for u := 0; u < L; u++ {
				if r := h*L + u; r < k {
					Z[r] = T[u]
				}
			}
		}
		O := trace(d, oneD(n, colsADST), n, Z)
		for i := 0; i < n; i += 2 {
			var sum [2]*Node
			for j := 0; j < 2; j++ {
				x := d.mk("pmulhrsw", d.z(O[i+j]), nil, rc, 0)
				dd := d.mk("loadd", nil, nil, i+j, cb*L)
				sum[j] = d.mk("paddw", x, dd, 0, 0)
			}
			pk := d.mk("packub", sum[0], sum[1], 0, 0)
			if L == 16 {
				pk = d.mk("permq", pk, nil, 0xd8, 0)
			}
			d.mk("stlo", pk, nil, i, cb*L)
			d.mk("sthi", pk, nil, i+1, cb*L)
		}
	}
	return d
}
