//go:build arm64 && !purego

package looprestoration

// requireSIMD is the amd64 test flag of the same name; NEON is always present
// on arm64, so here it is never set.
var requireSIMD = new(bool)
