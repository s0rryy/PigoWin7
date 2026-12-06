package jsstring

import "testing"

func TestLengthCountsUTF16Units(t *testing.T) {
	cases := []struct {
		text string
		want int
	}{
		{"", 0},
		{"hello", 5},
		{"é", 1},
		{"😀", 2},
		{"a😀b", 4},
		{"\xed\xa0\x80", 1}, // a lone surrogate in WTF-8 is one UTF-16 unit
		{"\xed\xa0\xbd\xed\xb8\x80", 2},
	}
	for _, tc := range cases {
		if got := Length(tc.text); got != tc.want {
			t.Errorf("Length(%q) = %d, want %d", tc.text, got, tc.want)
		}
		if got := LengthBytes([]byte(tc.text)); got != tc.want {
			t.Errorf("LengthBytes(%q) = %d, want %d", tc.text, got, tc.want)
		}
	}
}

func TestASCIIPrefixStopsAtTheFirstMultibyteByte(t *testing.T) {
	if got := ASCIIPrefix("abcdefghij"); got != 10 {
		t.Fatalf("ASCIIPrefix(ascii) = %d", got)
	}
	if got := ASCIIPrefix("abc\xc3\xa9def"); got != 3 {
		t.Fatalf("ASCIIPrefix(mixed) = %d", got)
	}
}
