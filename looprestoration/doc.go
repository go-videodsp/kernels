// Package looprestoration holds the AV1 loop restoration filters (AV1
// Bitstream & Decoding Process Specification, clause 7.17) for one block:
// the Wiener filter (7.17.4, Wiener) and, in files of their own, the
// self-guided filter. Each has an AVX2 kernel on amd64, a NEON kernel on arm64
// and the portable Go form elsewhere and with the purego tag; all give the
// same output for in-range samples (at most (1<<bitDepth)-1), which the tests
// compare with a literal transcription of the clause.
//
// The caller applies the edge and stripe rules of 7.17.6: a filter receives
// the window of samples it reads, already assembled.
package looprestoration
