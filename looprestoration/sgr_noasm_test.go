//go:build (!arm64 && !amd64) || purego

package looprestoration

// Only the portable code exists in this build.
func setPortable(bool) {}
