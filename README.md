# kernels

[![ci](https://github.com/go-videodsp/kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/go-videodsp/kernels/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/go-videodsp/kernels.svg)](https://pkg.go.dev/github.com/go-videodsp/kernels)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

Video codec kernels shared by the go-avkit decoders. Every kernel computes the
integer result of the standard's equations (ITU-T H.264 (V16) (06/2026) for
now), has a portable Go implementation written from those equations, and, where
the hardware has one, an assembly implementation. H.264 is the first consumer
(go-avkit/h264); HEVC and AV1 reuse the same packages. The design, with the
profile that sets the priorities, is in
[docs/design/design.md](docs/design/design.md).

## What exists (v0.1.0)

| Kernel | Entry points | Clause |
|---|---|---|
| Luma quarter-sample interpolation, 16 positions, put and average | `mc.PutLuma`, `mc.AvgLuma` | 8.4.2.2.1, 8.4.2.3.1 |
| Explicit weighted prediction | `mc.WeightUni`, `mc.WeightBi` | 8.4.2.3.2 |
| Chroma sample interpolation, 2, 4 and 8 wide, one plane or Cb and Cr in one call | `mc.PutChroma`, `mc.PutChromaPair`, and `mc.AvgChroma`, `mc.AvgChromaPair` (averaged into the destination, the second prediction of a bi-predicted block); `mc.TryPutChroma`, `mc.TryAvgChroma`, `mc.TryPutChromaPair`, `mc.TryAvgChromaPair` return a refusal as an error instead of panicking | 8.4.2.2.2, 8.4.2.3.1 |
| Luma deblocking, 16 lines per call | `lf.DeblockLumaV/H` (bS 1..3), `lf.DeblockLumaIntraV/H` (bS 4) | 8.7.2.2 to 8.7.2.4 |
| Chroma deblocking, 4:2:0, 8 lines per call | `lf.DeblockChromaV/H`, `lf.DeblockChromaIntraV/H` | 8.7.2.2 to 8.7.2.4 |
| Chroma deblocking, Cb and Cr in one call, each plane with its own indexes | `lf.DeblockChromaPairV/H`, `lf.DeblockChromaPairIntraV/H` | 8.7.2.2 to 8.7.2.4 |
| Deblocking of a whole frame macroblock (luma and both chroma planes, all edges, in the order of 8.7), one region proof instead of one per edge | `lf.DeblockMB`, `lf.MBEdges` | 8.7 |
| VP9 loop filters (libvpx `vpx_dsp/loopfilter.c`), 4, 8 and 16 wide, horizontal and vertical edges, sixteen lines per call (the `_dual` entry points); AVX2, about 5 to 9 times the scalar reference ([Zen 4](docs/bench/vp9-lf-zen4-avx2.txt)) | `lf.VP9LpfH4Dual`, `lf.VP9LpfV4Dual`, `lf.VP9LpfH8Dual`, `lf.VP9LpfV8Dual`, `lf.VP9LpfH16Dual`, `lf.VP9LpfV16Dual`; the single-edge forms, eight lines per call (libvpx's `vpx_lpf_{horizontal,vertical}_{4,8,16}`, AVX2 since v0.35.0): `lf.VP9LpfH4`, `lf.VP9LpfV4`, `lf.VP9LpfH8`, `lf.VP9LpfV8`, `lf.VP9LpfH16`, `lf.VP9LpfV16`; `lf.VP9Thr` (one level of libvpx's `loop_filter_info_n`: `Mblim`, `Lim`, `HevThr`; the row entries index a `[64]VP9Thr` table); `lf.VP9LpfVertRow2` (since v0.38.0), `lf.VP9LpfHorizRow`: the loops of libvpx's `filter_selectively_vert_row2` / `filter_selectively_horiz` in one call (one bounds proof for a whole row of 8x8 blocks, the edges in the order and with the arguments of the C loops; on amd64 with AVX2 the walk over the blocks is in assembly too, since v0.39.2; they decline, touching nothing, when no vector kernel runs or the row does not fit, and the caller keeps its per-edge loop) | libvpx v1.17.0 `loopfilter.c`, `vp9_loopfilter.c` |
| VP8 loop filters (libvpx `vp8/common/loopfilter_filters.c`): the normal inner-edge, macroblock-edge and simple filters, horizontal and vertical, sixteen luma lines per call, and U and V together (eight lines each) for the chroma forms; `lf.VP8FilterRow` runs the normal filter on a whole row of 4:2:0 macroblocks, in libvpx's order, with the bounds proved once per plane and the three inner luma edges of a macroblock filtered in one kernel call; AVX2 (the reference when `blimit` is 255, outside VP8's range), 2 to 4 times the scalar reference in emulation ([indicative, Rosetta](docs/bench/vp8-lf-rosetta-indicative.txt); the Zen 4 table is pending) | `lf.VP8LoopFilterH`, `lf.VP8LoopFilterV`, `lf.VP8MBLoopFilterH`, `lf.VP8MBLoopFilterV`, `lf.VP8SimpleFilterH`, `lf.VP8SimpleFilterV`, `lf.VP8LoopFilterUVH`, `lf.VP8LoopFilterUVV`, `lf.VP8MBLoopFilterUVH`, `lf.VP8MBLoopFilterUVV`, `lf.VP8FilterRow` (`lf.VP8MBFilter`, `lf.VP8Edges`) | libvpx `loopfilter_filters.c` |
| VP9 8-tap convolution (libvpx `vpx_dsp/vpx_convolve.c`, step 16): horizontal, vertical and 2-D, each with its averaging form; AVX2 `VPMADDUBSW` with a per-filter exactness proof (the scalar reference otherwise); 4, 8, 16 and 32-multiple widths, about 2.5 times (4x4) to 88 times (64x64) the scalar reference ([Zen 4](docs/bench/vp9-conv-zen4-avx2.txt)) | `mc.VP9Convolve8H`, `mc.VP9Convolve8V`, `mc.VP9Convolve8AvgH`, `mc.VP9Convolve8AvgV`, `mc.VP9Convolve8`, `mc.VP9Convolve8Avg`; `mc.VP9Convolve8Into`: the whole copy / H / V / 2-D dispatch of one block in one call (the full-sample copy and average are width-specialised, the average through `hevc.TryAverageBytesInPlace`), taps by (filter, position) from a static table, one bounds proof, caller-owned scratch (`mc.VP9ConvScratch` bytes, not zeroed); the 4- and 8-wide H kernels filter two rows per register and the 4- and 8-wide 2-D case is one fused call, so 4x4 and 8x8 blocks cost 1.4 to 1.7 times less than before ([small-block table vs libvpx](docs/bench/vp9-conv-small-zen4-avx2.txt)); `mc.VP9Convolve8Trusted`: the same dispatch on the addresses of `dst[0]` and `src[off]` for a caller that has proved the footprint once (no bounds proof, no panics; the preconditions are in its doc comment and are undefined behaviour when broken); `mc.VP9Convolve8Direct`: `VP9Convolve8Trusted` with the kernels called from a single Go frame, same preconditions; amd64 only (no NEON kernel exists for this) | libvpx v1.17.0 `vpx_convolve.c` |
| AV1 sub-sample motion compensation (block inter prediction, unscaled interior block): two 8-tap passes on 16-bit samples, 8 to 12 bits, any `InterRound0` / `InterRound1` (so the non-compound and the compound precisions); AVX2 `VPMADDWD` and NEON `SMLAL`, widths 4, 8 and the multiples of 16 (AVX2) or 8 (NEON), bit-exact with the specification's loops; a per-call proof that the first pass stays in 16 bits (the scalar reference otherwise); 10 to 58 times the scalar loops on [Zen 4](docs/bench/av1-inter-zen4-avx2.txt) | `mc.AV1Inter` (dst `[]int32`, caller scratch of `mc.AV1InterScratchLen(w, h)` `int16`; panics before writing when the footprint does not fit), `mc.AV1InterScratchLen` | AV1 specification 7.11.3.4 |
| AV1 warped motion compensation (one 8x8 block, 7.11.3.5): the horizontal and vertical shear filters on 16-bit samples from a 15x15 footprint, 8 to 12 bits, any `InterRound0` / `InterRound1`, caller-supplied warp filter table (`mc.NewAV1WarpFilters`); AVX2 and NEON, bit-exact with the specification's loops; a per-call proof that the first pass stays in 16 bits (the scalar reference otherwise); about 13 times the scalar loops on [Zen 4](docs/bench/av1-warp-zen4-avx2.txt) | `mc.AV1WarpBlock`, `mc.NewAV1WarpFilters` | AV1 specification 7.11.3.5 |
| VP8 sub-pixel motion compensation (libvpx `vp8/common/filter.c`): six-tap and bilinear, 2-D fused; AVX2 `VPMADDUBSW` pairs of taps with a per-filter exactness proof, a stack intermediate, a pass skipped at position 0 (exact reads); widths 4, 8, 16 with a height up to 16 (the scalar reference otherwise); about 3 to 45 times the scalar reference ([Zen 4](docs/bench/vp8-mc-zen4-avx2.txt)) | `mc.VP8SixTap`, `mc.VP8Bilinear`, `mc.VP8SixTapMB` (the Y, U and V blocks of a macroblock with one motion vector, bounds proved once) | libvpx v1.17.0 `filter.c` |
| 8x8 coefficient scaling, inverse transform and add to the prediction, one call per block | `itx.Dequant8x8IDCTAdd` | 8.5.9, 8.5.13, 8.5.14 |
| 4x4 coefficient scaling, inverse transform and add for the blocks of a 16x16 or 8x8 region in one call, and the luma DC transform | `itx.Dequant4x4IDCTAddBlocks`, `itx.LumaDCDequant` | 8.5.9, 8.5.10, 8.5.12, 8.5.14 |
| Threshold tables | `lf.Alpha`, `lf.Beta`, `lf.TC0` | Tables 8-16, 8-17 |
| HEVC luma interpolation, the two passes of the eight-tap filter on 16-bit samples (bit depth 8 to 12): horizontal to int16, vertical over the int16 intermediates to int32. NEON and AVX2, 4 to 18 and up to 30 times the portable reference ([M4 Max](docs/bench/hevc-passes-m4max.txt), [Zen 4](docs/bench/hevc-passes-zen4-avx2.txt)); every entry has a `Try` form returning the refusal | `hevc.HPass8`, `hevc.VPass8`, `hevc.TryHPass8`, `hevc.TryVPass8` | H.265 8.5.3.3.3.2 |
| HEVC chroma interpolation, the two passes of the four-tap filter, any even width from 2 to 64 ([M4 Max](docs/bench/hevc-chroma-passes-m4max.txt), [Zen 4](docs/bench/hevc-chroma-passes-zen4-avx2.txt)) | `hevc.HPass4`, `hevc.VPass4`, `hevc.TryHPass4`, `hevc.TryVPass4` | H.265 8.5.3.3.3.3 |
| HEVC sample adaptive offset, band and edge (the four classes) over a block whose samples all have their neighbours; any width and height up to 64, bit depth 8 to 12 ([M4 Max](docs/bench/hevc-sao-m4max.txt), [Zen 4](docs/bench/hevc-sao-zen4-avx2.txt)) | `hevc.SAOBand`, `hevc.SAOEdge`, `hevc.TrySAOBand`, `hevc.TrySAOEdge` | H.265 8.7.3 |
| HEVC weighted sample prediction, one list or two, explicit weights and offsets (the default process is the special case); from the 32-bit intermediates of the interpolation to the clipped samples; any even width up to 64, bit depth 8 to 12 ([M4 Max](docs/bench/hevc-weight-m4max.txt), [Zen 4](docs/bench/hevc-weight-zen4-avx2.txt)) | `hevc.WeightUni`, `hevc.WeightBi`, `hevc.TryWeightUni`, `hevc.TryWeightBi` | H.265 8.5.3.3.4 |
| HEVC default weighted prediction of two blocks at full-sample positions, `(a + b + 1) >> 1` on 16-bit samples (`URHADD`, `VPAVGW`); any even width up to 64 ([M4 Max](docs/bench/hevc-average-m4max.txt), [Zen 4](docs/bench/hevc-average-zen4-avx2.txt)) | `hevc.Average`, `hevc.TryAverage` | H.265 8.5.3.3.4.2 |
| HEVC inverse transform of a whole block: the DCT of 4, 8, 16 and 32 and the 4-point DST, columns then rows with the clip of 8-314 and the final shift, in 32 bits (coefficients within 16 bits), skipping the columns and rows past the last non-zero coefficient ([M4 Max](docs/bench/hevc-idct-m4max.txt), [Zen 4](docs/bench/hevc-idct-zen4-avx2.txt)) | `hevc.IDCT`, `hevc.IDST4`, `hevc.TryIDCT`, `hevc.TryIDST4` | H.265 8.6.4.2 |
| HEVC vertical-only interpolation over picture samples: the eight-tap luma and four-tap chroma filter a row apart, `>> (bitDepth - 8)` into int32, for a block with no horizontal fraction ([M4 Max](docs/bench/hevc-vpassu-m4max.txt), [Zen 4](docs/bench/hevc-vpassu-zen4-avx2.txt)) | `hevc.VPassU8`, `hevc.VPassU4`, `hevc.TryVPassU8`, `hevc.TryVPassU4` | H.265 8.5.3.3.3.2, 8.5.3.3.3.3 |
| AV1 constrained directional enhancement filter for one 4x4 or 8x8 block of 16-bit samples (bit depth 8, 10, 12), the tile read with a two-sample margin and unavailable samples marked `cdef.NA`. NEON and AVX2, 7.5 and 18 times the portable reference for 4x4 and 8x8 (Zen 4, single core, 0 allocations; table in the pull request) | `cdef.Filter` | AV1 7.15.3 |
| AV1 deblocking of one edge segment (4 or 8 lines, filter size 4, 8 or 16 luma, 4 or 8 chroma; bit depth 8, 10, 12; horizontal or vertical edge). NEON and AVX2, 1.5, 5.7 and 9.5 times the portable reference for sizes 4, 8 and 16 (8 lines, Zen 4, single core, 0 allocations; table in the pull request) | `lf.AV1Edge` | AV1 7.14.6 |
| AV1 CDEF direction search for one 8x8 block of 16-bit samples (bit depth 8, 10, 12): the best of the 8 directions and the variance. NEON and AVX2, about 9 times the portable reference on Zen 4 (27 ns against 244 ns, single core, 0 allocations) | `cdef.Direction` | AV1 7.15.2 |
| AV1 Wiener loop-restoration filter for a block of up to 384x64 16-bit samples (bit depth 8, 10, 12), read from a window with a 3-sample margin on every side, bit-identical to the clause for samples up to (1<<bd)-1. NEON and AVX2 for widths of 8 and 16 and more, the portable form below; 0 allocations, preconditions refused by a panic before dst is written. Measured so far: NEON only (about 8x the portable form on an Apple M4 Max, under load); no AVX2 and no reference-decoder figures yet, pending the fractal host | `looprestoration.Wiener` | AV1 7.17.4 |
| AV1 self guided restoration filter for one block of 16-bit samples (bit depth 8, 10, 12; sets of 7.17.2 given as radii, eps and weights), the block read with a three-sample margin. NEON and AVX2 kernels with portable Go twins; no benchmark and no AVX2 run yet (pending the fractal host) | `looprestoration.SelfGuided` | AV1 7.17.2, 7.17.3 |
| HEVC horizontal-only interpolation straight into int32 (the eight-tap luma and four-tap chroma filter `>> (bitDepth - 8)`, no int16 intermediate to widen), and `Widen`, the full-sample block shifted left into int32 (the intermediate of a block at a full-sample position) ([M4 Max](docs/bench/hevc-hpassw-m4max.txt), [Zen 4](docs/bench/hevc-hpassw-zen4-avx2.txt)) | `hevc.HPassW8`, `hevc.HPassW4`, `hevc.Widen` and their `Try` forms | H.265 8.5.3.3.3.2, 8.5.3.3.3.3 |
| The same six filters (`HPass8`/`HPass4` into int16, `VPassU8`/`VPassU4` and `HPassW8`/`HPassW4` into int32) and `Widen` over the bytes of an 8-bit picture: the source is `[]uint8` and the kernel widens in registers, so an 8-bit block no longer widens its window to uint16 first; bit depth 8, no panicking forms ([M4 Max](docs/bench/hevc-bytes-m4max.txt), [Zen 4](docs/bench/hevc-bytes-zen4-avx2.txt)) | `hevc.TryHPass8Bytes`, `hevc.TryHPass4Bytes`, `hevc.TryVPassU8Bytes`, `hevc.TryVPassU4Bytes`, `hevc.TryHPassW8Bytes`, `hevc.TryHPassW4Bytes`, `hevc.TryWidenBytes` | H.265 8.5.3.3.3.2, 8.5.3.3.3.3 |
| `Average`, `WeightUni`, `WeightBi`, `SAOBand` and `SAOEdge` writing the bytes of an 8-bit picture (and reading them, for the two SAO filters and `Average`): the result is clipped and narrowed to bytes in registers before the store, so an 8-bit block no longer goes through 16-bit samples that are narrowed afterwards; bit depth 8, no panicking forms ([M4 Max](docs/bench/hevc-bytesdst-m4max.txt), [Zen 4](docs/bench/hevc-bytesdst-zen4-avx2.txt)) | `hevc.TryAverageBytes`, `hevc.TryWeightUniBytes`, `hevc.TryWeightBiBytes`, `hevc.TrySAOBandBytes`, `hevc.TrySAOEdgeBytes` | H.265 8.5.3.3.4.2, 8.5.3.3.4.3, 8.7.3 |
| AV1 inverse transform of a whole block (7.13.3): the DCT, ADST and identity kernels at 4, 8 and 16 points in any row/column combination (so every size from 4x4 to 16x16, rectangles included), with the intermediate clamps, rectangular scaling and rounding shifts of the specification, bit depth 8 and 10, bit-identical to the specification (an int32 interval analysis shows no intermediate overflows). Eight lanes per step on AVX2, four on NEON; one entry with a refusal result, no panics, no allocations; 4.8 to 12 times the portable transcription on Zen 4 ([Zen 4](docs/bench/av1-itx-zen4-avx2.txt)) | `itx.AV1Inverse2D` | AV1 7.13.2, 7.13.3 |
| VP9 inverse transform and add to the destination (libvpx `vpx_dsp/inv_txfm.c`): DCT 8, 16, 32 points (with the eob tiers k = 4, 8, 16, 32 that read only the top-left k x k coefficients) and ADST 8x8 / 16x16 in all three row/column combinations; 16-bit lanes (16 per step on AVX2), generated by `internal/genvp9itx` from the libvpx C text; wraps to 16 bits at every step like `WRAPLOW`; one entry with a refusal result, no panics, no allocations; amd64 AVX2 only (no NEON kernel yet; 4x4 not covered); within about 0.6 to 2 times libvpx's own SIMD per call, 1.4 to 7.5 times faster than int32-lane Go ([Zen 4](docs/bench/vp9-itx-zen4-avx2.txt)) | `itx.VP9InverseAdd` | libvpx v1.17.0 `inv_txfm.c`, `x86/inv_txfm_sse2.c` |
| H.264 CABAC residual block, whole: the significance map, the last flags, the greater-than-one and `coeff_abs_level_minus1` bins (UEG0, prefix 14) and the signs, in one call that takes the arithmetic-decoder state, the 1024 context bytes and a `Scan` (the context index of every position, validated once by `cabac.NewScan`) and returns the coefficients and the count. The stream is never read past its end (zeros, as the Go decoder); levels clamp at 32767 and set `State.Overflow`. NEON and amd64 (scalar, branchless bypass), the portable `decodeRef` as the specification | `cabac.Decode`, `cabac.NewScan` | H.264 7.3.5.3.3, 9.3.2.3, 9.3.3.1.3, 9.3.3.2 |

Implementations: portable Go on every target (and with the `purego` build tag),
arm64 NEON, generated by `internal/genmc` (and `internal/genitx` for `itx`), and amd64 AVX2, generated by
`internal/genluma86`, `internal/genweight86`, `internal/genlf86`, `internal/genitx` and `internal/genchroma` (which writes both targets for `PutChroma`), selected at
start-up by `cpu.HasAVX2` (CPUID and XGETBV; the portable code runs without
AVX2 or with the `purego` tag). Samples are 8 bits; 16-bit forms are not there
yet.

## amd64 AVX2 (v0.3.0), AMD Ryzen 9 7950X (Zen 4), one core

Each figure is in a committed file under [docs/bench](docs/bench) with the
host's 1-minute load (`uptime` lines at its top). The rule is a load of 1 or
less; where a file shows more, the table says so.

| Family | AVX2 vs portable Go (ns) | AVX2 vs FFmpeg 6.1.1 | Raw files (load) |
|---|---|---|---|
| Luma quarter-sample, 16x16 put, G / b / j / e | 17 / 32 / 58 / 54 vs 796 / 1105 / 1896 / 1892 | 1.3 to 2.3 times faster per macroblock (frame sweep vs FFmpeg decoder time), 16 positions | [mc-luma-zen4-avx2.txt](docs/bench/mc-luma-zen4-avx2.txt) (0.76), [mc-luma-frame-zen4-avx2.txt](docs/bench/mc-luma-frame-zen4-avx2.txt) (0.67 to 0.72) |
| Weighted prediction, 16x16 uni / bi | 11.4 / 21.4 vs 205 / 275 | uni: **about 13 % slower** at this tag (11.8 vs 10.4 ns per macroblock); the call-overhead fix in go-videodsp/kernels#15 measures 9.5 ns | [mc-weight-zen4-avx2.txt](docs/bench/mc-weight-zen4-avx2.txt) (0.22), [mc-weight-frame-zen4-avx2.txt](docs/bench/mc-weight-frame-zen4-avx2.txt) (0.72) |
| Luma deblocking, edge, V / H normal | 18 / 13 vs 88 / 87 | see below | [lf-zen4-avx2.txt](docs/bench/lf-zen4-avx2.txt) (**3.50** and **1.73**: above the rule, indicative) |
| Chroma deblocking, edge, V / H normal | 12 / 12 vs 24 / 24 | see below | same file |
| Luma + chroma, all edges of a macroblock | 206 ns per macroblock | 1.4 times faster, indicative | [lf-frame-zen4-avx2.txt](docs/bench/lf-frame-zen4-avx2.txt) (0.72), [ffmpeg-stages-zen4.txt](docs/bench/ffmpeg-stages-zen4.txt) |

How to read the FFmpeg column (method in the FFmpeg paragraph below):

- FFmpeg's figures are decoder time per macroblock on synthetic streams (or an
  `-skip_loop_filter all` difference), so they include its per-macroblock
  overhead and edge emulation: they are an upper bound on its kernel time.
- The deblocking comparison is not like for like: ours is a flat-plane frame
  sweep of the kernels (every line runs the whole formula, bS given); FFmpeg's
  294 ns per macroblock is on real intra content and includes its bS derivation
  and early exits.
- FFmpeg 6.1.1's H.264 qpel has SSE2/SSSE3 kernels only, no AVX2.
- The ffmpeg-stages run was at load 0.11 to 0.71 with the tool's default limit;
  the command is recorded in the file.

```go
// Predict a 16x16 block at quarter position (3, 1), then average a second
// prediction into the same block (bi-prediction, clause 8.4.2.3.1).
mc.PutLuma(dst, dstOff, dstStride, ref0, off0, refStride, 16, 16, 3, 1)
mc.AvgLuma(dst, dstOff, dstStride, ref1, off1, refStride, 16, 16, 1, 2)

// Explicit bi-weighting of two predictions into the first (8-276).
mc.WeightBi(dst, dstOff, dstStride, other, otherOff, otherStride, 16, 16, w0, w1, o0, o1, logWD)

// Deblock one vertical luma edge, then the matching chroma edge of each plane.
lf.DeblockLumaV(luma, off, stride, indexA, indexB, [4]uint8{bS0, bS1, bS2, bS3})
lf.DeblockChromaV(cb, cOff, cStride, indexACb, indexBCb, bSChroma)
lf.DeblockChromaV(cr, cOff, cStride, indexACr, indexBCr, bSChroma)
```

`indexA` and `indexB` are those of Equations 8-454 and 8-455:
`Clip3(0, 51, qPav + filterOffsetA)` and the same with `filterOffsetB`. For
chroma, `qPav` is built from the chroma QPs of the two macroblocks, QPc of
Table 8-15 (clause 8.5.8) at `qPI = Clip3(-QpBdOffsetC, 51, QPY + qPOffset)`
(Equation 8-311), where `qPOffset` is `chroma_qp_index_offset` for Cb
(8-309) and `second_chroma_qp_index_offset` for Cr (8-310): Cb and Cr can
therefore have different indexes, which is why each plane is a call of its own.

## What is guaranteed

- **The standard's integer equations.** Each kernel's result equals the
  equations of the clause above, sample for sample. The tests compare every
  position, size and parameter grid with a per-sample transcription of the
  equations written separately from the code (the portable code is the
  reference oracle, the equations are the definition).
- **Bounds are proved once per call, in Go, before any assembly runs.** The
  footprint (for luma interpolation: the block plus 2 samples before and 3
  after in each interpolated direction; for deblocking: the samples across the
  edge) and the destination block must lie inside their slices, strides must be
  usable, sizes and parameters must be in range; otherwise the call panics and
  has touched nothing. Guard-page tests (an inaccessible page right after, or
  before, a footprint-sized plane) run the assembly for every position and size
  and fail on any access outside the footprint. Arithmetic is in int64, so no
  32-bit target overflows.
- **Overlap is refused.** `PutLuma`, `AvgLuma` and `WeightBi` panic when the
  destination block and the source share memory (decided from the addresses;
  two disjoint views of one array are fine). Destination rows must not overlap
  each other (`stride >= width`).
- **Edge emulation is the caller's** until `pix` provides it: clause 8.4.2.2.1
  clamps reference coordinates (Equations 8-239, 8-240); a block whose footprint
  leaves the picture is built first.
- **Zero allocations, no goroutines**, `CGO_ENABLED=0`.

The supported luma block sizes are the seven the standard uses: 16x16, 16x8,
8x16, 8x8, 8x4, 4x8, 4x4.

## Speed

Measured on an Apple M4 Max, one core, Go benchmarks, NEON against our
portable Go. Every table below was taken at a 1-min load far above the rule's
8 (the load is given with each), so read the ratios as orders of magnitude and
re-measure on a quiet machine; raw output is in [docs/bench](docs/bench).

**Comparing with FFmpeg, per stage.** No FFmpeg `checkasm` binary is available,
so the comparison is made on decoder time.
[docs/bench/ffmpeg-stages](docs/bench/ffmpeg-stages) writes synthetic Baseline
H.264 streams (an IDR picture of I_PCM macroblocks, then P pictures of
`P_L0_16x16` macroblocks with one motion vector, no residual, no deblocking)
and times `ffmpeg -benchmark -threads 1` on them: the difference between two
picture counts, per macroblock, minus the integer-vector case, is FFmpeg's cost
of that interpolation (the chroma interpolation a fractional vector also
triggers is measured separately and removed); explicit weights are one more
case. The loop filter is `-skip_loop_filter all` on an all-intra clip. The
frame-sweep benchmarks (`BenchmarkLumaFrame`, `BenchmarkWeightFrame`,
`BenchmarkDeblockFrame`) run our kernels over every macroblock of a 1920x1088
picture, ns per macroblock, to put next to those figures: unlike the
L1-resident kernel benchmarks they include the cache and call overhead of a
decoder. FFmpeg's figures include its own per-macroblock overhead and edge
emulation on the picture border, which a kernel benchmark does not: they are an
upper bound on its kernel time. FFmpeg 6.1.1's H.264 qpel has SSE2/SSSE3
kernels only, no AVX2. The loop-filter comparison is not like for like: our
benchmark is a flat-plane sweep of the kernels (every line runs the whole
formula, bS given), while FFmpeg's figure is on real content and includes its
bS derivation and early exits. FFmpeg 6.1.1 on a Ryzen 9 7950X, run at load
below 1 with the tool's default limit: exact command and raw output in
[docs/bench/ffmpeg-stages-zen4.txt](docs/bench/ffmpeg-stages-zen4.txt).

`mc.PutLuma`, ns per block (NEON / portable), from
`docs/bench/mc-luma-m4max-indicative.txt` (one run, 30000 iterations; the
1-min load was 67 by `uptime` just before it; a 4x4 copy at 20.7 ns is
evidently noise):

| Block | G (copy) | b (half, H) | j (centre) | e (diagonal) |
|---|---|---|---|---|
| 16x16 | 27 / 865 | 50 / 1099 | 83 / 1619 | 61 / 1976 |
| 8x8 | 8.5 / 224 | 13.8 / 287 | 35 / 489 | 17.8 / 460 |
| 4x4 | 20.7 / 59 | 9.5 / 90 | 18.3 / 117 | 11.6 / 175 |

**amd64 AVX2 `mc.PutLuma` / `AvgLuma`.** One kernel per width class (16, 8, 4),
position and put/avg, generated by `internal/genluma86`. The six-tap sum is
`(a+f) + 5*(4(c+d) - (b+e))` on sixteen-bit lanes, `Clip1Y((x+16)>>5)` is
`PMULHRSW` by 1024 plus the saturating pack, quarter positions average two
clipped terms with `PAVGB` before the single store. The centre sample is two
passes (horizontal intermediates and word pairs on the stack, then three
`PMADDWD`). No kernel reads or writes past its footprint. AMD Ryzen 9 7950X
(Zen 4), one core, ns per block (AVX2 / portable Go), L1-resident, including
the roughly 10 ns of bounds proof and dispatch of the public call (host load
0.7 to 2.7, another session; raw output in
[mc-luma-zen4-avx2.txt](docs/bench/mc-luma-zen4-avx2.txt)):

| Block | G (copy) | b (half, H) | j (centre) | e (diagonal) |
|---|---|---|---|---|
| 16x16 | 17 / 796 | 32 / 1105 | 58 / 1896 | 54 / 1892 |
| 8x8 | 16 / 158 | 20 / 217 | 38 / 409 | 29 / 363 |
| 4x4 | 14 / 51 | 17 / 64 | 27 / 129 | 21 / 101 |

Against FFmpeg 6.1.1 on the same host, 16x16, ns per macroblock over the
integer vector: frame sweep of `PutLuma`
([mc-luma-frame-zen4-avx2.txt](docs/bench/mc-luma-frame-zen4-avx2.txt)) /
FFmpeg's decoder time on a synthetic single-vector stream with the chroma
interpolation removed (method and raw figures in the bench PR's
`docs/bench/ffmpeg-stages`):

| a | b | c | d | e | f | g | h |
|---|---|---|---|---|---|---|---|
| 15 / 29 | 13 / 31 | 15 / 29 | 14 / 26 | 28 / 51 | 39 / 85 | 28 / 54 | 12 / 19 |

| i | j | k | n | p | q | r |
|---|---|---|---|---|---|---|
| 50 / 66 | 35 / 52 | 50 / 66 | 14 / 26 | 28 / 51 | 38 / 85 | 28 / 52 |

We are 1.3 to 2.3 times faster than FFmpeg's decoder-integrated figure, which
is an upper bound on its kernel time (it includes its per-macroblock overhead
and edge emulation); the weakest ratios are the positions that add a vertical
tap to the centre pass (i, k), the next place to look. Not done: AVX-512 (Zen 4
runs 512-bit operations as two 256-bit halves, and a row is sixteen samples;
not measured).

`mc.WeightUni` / `mc.WeightBi`, ns per block, load 26:

| Block | uni | bi |
|---|---|---|
| 16x16 | 24 / 158 | 32 / 258 |
| 8x8 | 11.6 / 48 | 14.6 / 56 |
| 4x4 | 10.4 / 12.5 | 11.1 / 15.2 |

**amd64 AVX2 weighted prediction.** Uni is exact in sixteen-bit lanes
(`p*w + rnd` stays within -32640..32704 and the offset keeps the shifted value
in int16); bi interleaves `(p0, p1)`, multiplies by `(w0, w1)` with `PMADDWD`
and folds the offset into the rounding constant. Two rows per iteration at
widths 16 and 8, four at width 4. AMD Ryzen 9 7950X (Zen 4), one core, ns per
block (AVX2 / portable Go), L1-resident, host load 0.7 to 2.7 (raw output in
[mc-weight-zen4-avx2.txt](docs/bench/mc-weight-zen4-avx2.txt)):

| Block | uni | bi |
|---|---|---|
| 16x16 | 11.4 / 205 | 21.4 / 275 |
| 8x8 | 9.4 / 54 | 15.7 / 76 |
| 4x4 | 7.6 / 16.6 | 13.0 / 23.2 |

Frame sweep (16x16 over a 1920x1088 picture, ns per macroblock,
[mc-weight-frame-zen4-avx2.txt](docs/bench/mc-weight-frame-zen4-avx2.txt)):
uni **11.8**, bi 25.4. FFmpeg 6.1.1 spends 10.4 ns per macroblock on explicit
luma weighting (synthetic stream, method in the bench PR's
`docs/bench/ffmpeg-stages`; its figure includes its own per-macroblock
overhead): **we are about 13 % slower than FFmpeg on uni 16x16**, an open
defect. The kernel alone is 7.5 ns; the other 4 ns is the public call (bounds
proof, argument checks, dispatch). An AVX-512 form (`VPMOVUSWB` saves the pack
and the lane fix-up) was not attempted.

Luma deblocking, ns per 16-line edge, flat plane (every line runs the whole
formula), load 30:

| Edge | normal (bS 1..3) | strong (bS 4) |
|---|---|---|
| vertical | 36 / 289 | 36 / 98 |
| horizontal | 25 / 126 | 15 / 76 |

Chroma deblocking, ns per 8-line edge, flat plane, load 39:

| Edge | normal | strong |
|---|---|---|
| vertical | 17 / 24 | portable (a NEON kernel tied: 13.4 / 13.2) |
| horizontal | 11 / 21 | 7.6 / 12 |

Cb and Cr in one call (`lf.DeblockChromaPair*`, each plane with its own
`indexA`, `indexB` and so its own thresholds and tC0, as
`second_chroma_qp_index_offset` can differ from `chroma_qp_index_offset`; the
two planes must not share memory). The eight lines of each plane sit side by
side in one 16-lane register, and a vertical edge packs row r of both planes
into one 8-byte row, so one 8x8 transpose yields all eight columns. Only the
strong vertical edge has such a kernel; the other three edge kinds run as two
one-plane calls inside the same API (see below). For the strong vertical edge,
ns for both planes, three runs of one call against two one-plane calls (which
run the Go code, the one-plane NEON kernel having tied it), from
`docs/bench/lf-chroma-pair-m4max-indicative.txt`; load 55 to 57 by `uptime`
around the run (`docs/bench/lf-chroma-pair-load.txt`), indicative:

| Edge | one call | two calls |
|---|---|---|
| strong vertical | 21.2, 22.7, 23.1 | 36.2, 37.2, 41.9 |

Three other two-plane kernels (normal vertical, normal horizontal, strong
horizontal) were written, measured against two one-plane calls and not kept:
a tie, a gain inside the run-to-run noise, and a loss. Those runs are not
committed, so no number for them is claimed.

**amd64 AVX2 deblocking (luma and chroma).** One edge per call, one line per
sixteen-bit lane, every condition a lane mask; a vertical edge is transposed in
and out of a stack scratch. AMD Ryzen 9 7950X (Zen 4), one core, ns per edge
(AVX2 / portable Go), flat plane, host load 0.7 to 3.5 (raw output in
[lf-zen4-avx2.txt](docs/bench/lf-zen4-avx2.txt)):

| Edge | luma normal | luma strong | chroma normal | chroma strong |
|---|---|---|---|---|
| vertical | 18 / 88 | 21 / 88 | 12 / 24 | 8.4 / 18 |
| horizontal | 13 / 87 | 9.3 / 84 | 12 / 24 | 6.7 / 18 |

Frame sweep (every edge of every macroblock of a 1920x1088 picture, all-intra
pattern, ns per macroblock,
[lf-frame-zen4-avx2.txt](docs/bench/lf-frame-zen4-avx2.txt)): luma 128, chroma
81, together **206**; FFmpeg 6.1.1 spends **294** ns per macroblock on luma,
chroma and bS derivation in the same all-intra case (`-skip_loop_filter all`
difference; method in the bench PR's `docs/bench/ffmpeg-stages`), about 1.4
times more. Not done: AVX-512 (the vectors are sixteen lines wide, one YMM of
words; a ZMM would need two edges per call), and the Cb+Cr same-call form of
the open NEON chroma PR. The kernels are generated by `internal/genlf86`
(plain Plan 9 text, like `internal/genmc`: every instruction used exists in
`cmd/asm`, so no go-asmgen gap entry was needed).

Small blocks gain little (4x4 weighting, chroma edges): the call, the bounds
proof and the constant setup cost about as much as the arithmetic. Batching
several blocks or edges per call is the way to recover it.

## Layout

| Package | Holds |
|---|---|
| [`pix`](pix) | copy, rounding average, residual add, edge emulation (empty) |
| [`mc`](mc) | luma and chroma interpolation, weighted prediction |
| [`itx`](itx) | the 8x8 dequantise, inverse transform and add and 4x4 (AVX2, NEON, portable), the luma DC transform; chroma DC next |
| [`cabac`](cabac) | H.264 CABAC residual block decoding (generated by `internal/gencabac`) |
| [`lf`](lf) | deblocking |
| [`ipred`](ipred) | intra prediction (empty) |
| [`cpu`](cpu) | which implementation runs on this processor (empty) |

The NEON source is generated: `go generate ./...` runs `internal/genmc`, and a
test fails when a checked-in `.s` differs from its output. `cmd/asm` lacks
`SQRSHRUN` and `SSHL` (register form); both are emitted as `WORD`s, and both
are in [go-asmgen](https://github.com/go-asmgen/asmgen)'s gap registry with
reference encodings.

## Licence

BSD-3-Clause, see [LICENSE](LICENSE).
