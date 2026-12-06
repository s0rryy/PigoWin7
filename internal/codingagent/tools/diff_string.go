package tools

// Byte-exact port of upstream generateDiffString (edit-diff.ts): a
// display-oriented, line-numbered diff with elided context, plus the
// first changed line number in the new file. Reads the lines of a
// jsdiff.LineDiff, which GenerateUnifiedPatch also reads.

import (
	"strconv"
	"strings"

	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsdiff"
)

// DiffStringResult is upstream's `{ diff: string; firstChangedLine: number | undefined }`.
// FirstChangedLine is nil when there was no change (upstream `undefined`).
type DiffStringResult struct {
	Diff             string
	FirstChangedLine *int
}

// GenerateDiffString returns the line-numbered display diff and the first
// changed line number in the new file, byte-identical to upstream
// generateDiffString. contextLines is upstream's optional third parameter
// (default 4).
func GenerateDiffString(oldContent, newContent string, contextLines ...int) DiffStringResult {
	diff, first := generateDiffString(oldContent, newContent, optionalContextLines(contextLines))
	result := DiffStringResult{Diff: diff}
	if first != 0 {
		result.FirstChangedLine = &first
	}
	return result
}

// optionalContextLines is upstream's `contextLines = 4` default parameter.
func optionalContextLines(contextLines []int) int {
	if len(contextLines) > 0 {
		return contextLines[0]
	}
	return 4
}

func generateDiffString(oldContent, newContent string, contextLines int) (string, int) {
	return diffStringOf(jsdiff.DiffLineRuns(oldContent, newContent), oldContent, newContent, contextLines)
}

// diffStringOf is generateDiffString over the line diff d of oldContent and newContent. Upstream splits every part's value into lines;
// this reads only the lines it shows, so unchanged regions cost their line count.
func diffStringOf(d *jsdiff.LineDiff, oldContent, newContent string, contextLines int) (string, int) {
	var output strings.Builder
	firstChangedLine := writeDisplayDiff(&output, d, 1, 1, displayLineNumWidth(oldContent, newContent), contextLines, false)
	return output.String(), firstChangedLine
}

// displayLineNumWidth is the width of the line numbers of a display diff of oldContent and newContent: that of the larger line count
// (text.split("\n").length of each side).
func displayLineNumWidth(oldContent, newContent string) int {
	return len(strconv.Itoa(compat.Max(strings.Count(newContent, "\n"), strings.Count(oldContent, "\n")) + 1))
}

// writeDisplayDiff appends the display diff of the line diff d to output, one line after the lines already there, numbering from the
// given 1-based old and new lines (upstream formatDisplayDiff), and returns the first changed line, 0 for none. With dropLeadingEllipsis
// a skip marker that would be the first line it appends is left out.
func writeDisplayDiff(output *strings.Builder, d *jsdiff.LineDiff, oldStartLine, newStartLine, lineNumWidth, contextLines int, dropLeadingEllipsis bool) int {
	parts := d.Runs
	ellipsis := displaySkipMarker(lineNumWidth)
	startLen := output.Len()
	numBuf := make([]byte, 0, 20)
	// writeLine appends one output line: marker, padded number, a space and the line without its "\n".
	writeLine := func(marker byte, n int, line string) {
		if output.Len() > 0 {
			output.WriteByte('\n')
		}
		output.WriteByte(marker)
		numBuf = strconv.AppendInt(numBuf[:0], int64(n), 10)
		{
			port120N1 := lineNumWidth - len(numBuf)
			for port120I2 := port120N1; port120I2 > 0; port120I2-- {
				output.WriteByte(' ')
			}
		}

		output.Write(numBuf)
		output.WriteByte(' ')
		output.WriteString(strings.TrimSuffix(line, "\n"))
	}
	writeEllipsis := func() {
		if dropLeadingEllipsis && output.Len() == startLen {
			return
		}
		if output.Len() > 0 {
			output.WriteByte('\n')
		}
		output.WriteString(ellipsis)
	}
	oldLineNum, newLineNum := oldStartLine, newStartLine
	lastWasChange := false
	firstChangedLine := 0

	for i, part := range parts {
		part := part
		if part.Added || part.Removed {
			if firstChangedLine == 0 {
				firstChangedLine = newLineNum
			}
			{
				port120N3 := part.Count
				for port120I4 := port120N3; port120I4 > 0; port120I4-- {
					k := port120N3 - port120I4
					if part.Added {
						writeLine('+', newLineNum, d.Line(part, k))
						newLineNum++
					} else {
						writeLine('-', oldLineNum, d.Line(part, k))
						oldLineNum++
					}
				}
			}

			lastWasChange = true
			continue
		}

		// Context part: show a few lines adjacent to changes, elide the rest.
		nextPartIsChange := i < len(parts)-1 && (parts[i+1].Added || parts[i+1].Removed)
		hasLeadingChange := lastWasChange
		hasTrailingChange := nextPartIsChange

		emit := func(from, to int) {
			for k := from; k < to; k++ {
				writeLine(' ', oldLineNum, d.Line(part, k))
				oldLineNum++
				newLineNum++
			}
		}
		skip := func(skipped int) {
			writeEllipsis()
			oldLineNum += skipped
			newLineNum += skipped
		}

		count := part.Count
		switch {
		case hasLeadingChange && hasTrailingChange:
			if count <= contextLines*2 {
				emit(0, count)
			} else {
				emit(0, contextLines)
				skip(count - 2*contextLines)
				emit(count-contextLines, count)
			}
		case hasLeadingChange:
			shown := compat.Min(count, contextLines)
			emit(0, shown)
			if count > shown {
				skip(count - shown)
			}
		case hasTrailingChange:
			skipped := compat.Max(count-contextLines, 0)
			if skipped > 0 {
				skip(skipped)
			}
			emit(skipped, count)
		default:
			oldLineNum += count
			newLineNum += count
		}
		lastWasChange = false
	}

	return firstChangedLine
}

func leftPad(s string, width int) string {
	if len(s) >= width {
		return s
	}
	return strings.Repeat(" ", width-len(s)) + s
}
