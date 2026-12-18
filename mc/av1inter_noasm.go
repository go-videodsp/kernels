//go:build !(amd64 || arm64) || purego

package mc

func av1FastWidth(w int) bool { return false }

// av1Fast has no assembly here: it never handles a block.
func av1Fast(dst []int32, w, h int, src []uint16, ss int, fh, fv *[8]int16, round0, round1 uint, scratch []int16) bool {
	return false
}
