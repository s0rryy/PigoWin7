package ai

import (
	"bytes"
	"container/list"
	"context"
	"crypto/rand"
	"encoding"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	sdkjson "github.com/MichaelKinsy/PiG/extensions/sdk/json"
	"github.com/MichaelKinsy/PiG/internal/allocsize"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsonopts"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsonwire"
	"github.com/MichaelKinsy/PiG/internal/jsparity"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/requestvalidity"
	"github.com/MichaelKinsy/PiG/internal/stdlib/jsontext"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"hash/maphash"
	"io"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf16"
	"unicode/utf8"
	"unsafe"
)

// UnmarshalJSON decodes the upstream AssistantMessage wire shape, including
// its closed content-block union.
func (message *AssistantMessage) UnmarshalJSON(data []byte) error {
	type plain AssistantMessage
	var wire struct {
		plain
		Content []json.RawMessage `json:"content"`
	}
	if err := jsstring.UnmarshalKeepingSurrogates(data, &wire); err != nil {
		return err
	}
	decoded := AssistantMessage(wire.plain)
	decoded.ErrorBeforeTimestamp = ErrorKeyBeforeTimestamp(data)
	if wire.Content != nil {
		decoded.Content = make([]AssistantContentBlock, 0, len(wire.Content))
		for index, raw := range wire.Content {
			block, err := UnmarshalContentBlock(raw)
			if err != nil {
				return fmt.Errorf("assistant content[%d]: %w", index, err)
			}
			assistantBlock, ok := block.(AssistantContentBlock)
			if !ok {
				return fmt.Errorf("assistant content[%d]: %s is not an assistant content block", index, block.contentType())
			}
			decoded.Content = append(decoded.Content, assistantBlock)
		}
	}
	*message = decoded
	return nil
}

// ErrorKeyBeforeTimestamp reports whether the top-level "errorMessage" member of an assistant message object precedes its
// "timestamp" member: JavaScript keeps the order a message was built in, and a stored message decodes to the order it holds.
func ErrorKeyBeforeTimestamp(data []byte) bool {
	if !bytes.Contains(data, []byte(`"errorMessage"`)) {
		return false
	}
	decoder := jsontext.NewDecoder(bytes.NewReader(data), jsonopts.Parse)
	if token, err := decoder.ReadToken(); err != nil || token.Kind() != '{' {
		return false
	}
	for decoder.PeekKind() != '}' {
		key, err := decoder.ReadToken()
		if err != nil {
			return false
		}
		switch key.String() {
		case "errorMessage":
			return true
		case "timestamp":
			return false
		}
		if decoder.SkipValue() != nil {
			return false
		}
	}
	return false
}

// This build embeds no catalog records. A record is JSON supplied by a models
// store or an extension; there is no built-in row reference to resolve.

// isCatalogRecordRef reports whether s is a built-in row's own reference. No
// built-in row exists in this build.
func isCatalogRecordRef(s string) bool { return false }

// ResolveCatalogRecord returns the JSON a record stands for. With no embedded
// records, the record is already JSON.
func ResolveCatalogRecord(record string) string { return record }

// The MarshalJSONTo methods below are MarshalJSON written straight into the encoder of the encoding/json that is marshaling the value, from the
// appender of the JSON.stringify text each type already has (see jsonwire.WriteStringify). encoding/json prefers MarshalJSONTo to MarshalJSON,
// which would encode into a slice of its own that the encoder then validates and copies. The sdk encoder, which does not know MarshalJSONTo,
// still calls MarshalJSON, so both write the same bytes (content_json_to_test.go).

// MarshalJSONTo writes the content block the way MarshalJSON does.
func (content TextContent) MarshalJSONTo(encoder *jsontext.Encoder) error {
	return jsonwire.WriteStringify(encoder, content.AppendStringify)
}

// MarshalJSONTo writes the content block the way MarshalJSON does.
func (content ImageContent) MarshalJSONTo(encoder *jsontext.Encoder) error {
	return jsonwire.WriteStringify(encoder, content.AppendStringify)
}

// MarshalJSONTo writes the content block the way MarshalJSON does.
func (content ThinkingContent) MarshalJSONTo(encoder *jsontext.Encoder) error {
	return jsonwire.WriteStringify(encoder, content.AppendStringify)
}

// MarshalJSONTo writes the content block the way MarshalJSON does.
func (content ToolCall) MarshalJSONTo(encoder *jsontext.Encoder) error {
	return jsonwire.WriteStringify(encoder, content.AppendStringify)
}

// MarshalJSONTo writes the usage the way MarshalJSON does.
func (usage Usage) MarshalJSONTo(encoder *jsontext.Encoder) error {
	return jsonwire.WriteStringify(encoder, usage.AppendStringify)
}

// MarshalJSONTo writes the blocks the way MarshalJSON does.
func (cb ContentBlocks) MarshalJSONTo(encoder *jsontext.Encoder) error {
	return jsonwire.WriteStringify(encoder, func(dst []byte) ([]byte, error) { return sdkjson.AppendStringify(dst, []ContentBlock(cb)) })
}

// plainWalk is the containers on the path from the root to the value being visited. A container met again below itself
// makes the tree cyclic, which the marshaling path reports.
type plainWalk struct {
	// inline holds the first levels of a path, so a shallow tree allocates no path and the walk itself stays on the caller's stack. overflow holds the levels below.
	inline   [8]uintptr
	depth    int
	overflow []uintptr
	// validatedStrings skips the string check for a tree whose strings an earlier clone already checked.
	validatedStrings bool
	// knownValid is a string an earlier clone of the same growing value found to be valid UTF-8: a string that begins with it is checked from where it ends. longest is the longest string of at least rememberedStringLength bytes that this walk found valid UTF-8, which the caller hands to its next clone as knownValid.
	knownValid string
	longest    string
}

// rememberedStringLength is the length from which a string a walk found valid is worth remembering: shorter ones cost less to check again than to compare.
const rememberedStringLength = 256

// validString is isWTF8(text) for a walk that carries knownValid: only what follows a known valid prefix is read. A valid UTF-8 text that is longer than the longest one the walk has remembered is remembered.
func (walk *plainWalk) validString(text string) bool {
	var strict bool
	if known := walk.knownValid; known != "" && len(text) >= len(known) && strings.HasPrefix(text, known) {
		// known is valid UTF-8 and ends between two runes, so the text is valid UTF-8 exactly when what follows it is.
		strict = utf8.ValidString(text[len(known):])
	} else {
		strict = utf8.ValidString(text)
	}
	if strict {
		if len(text) >= rememberedStringLength && len(text) > len(walk.longest) {
			walk.longest = text
		}
		return true
	}
	return isWTF8(text)
}

// enterSlice records a non-empty slice by its first element's address, which names its backing array without boxing the slice; it reports false when the slice is already on the path.
func (walk *plainWalk) enterSlice(container []any) bool {
	return walk.push(reflect.ValueOf(&container[0]).Pointer())
}

// enterMap records a non-empty map; it reports false when the map is already on the path.
func (walk *plainWalk) enterMap(container map[string]any) bool {
	return walk.push(reflect.ValueOf(container).Pointer())
}

func (walk *plainWalk) push(pointer uintptr) bool {
	if slices.Contains(walk.inline[:compat.Min(walk.depth, len(walk.inline))], pointer) || slices.Contains(walk.overflow, pointer) {
		return false
	}
	if walk.depth < len(walk.inline) {
		walk.inline[walk.depth] = pointer
	} else {
		walk.overflow = append(walk.overflow, pointer)
	}
	walk.depth++
	return true
}

func (walk *plainWalk) leave() {
	walk.depth--
	if walk.depth >= len(walk.inline) {
		walk.overflow = walk.overflow[:len(walk.overflow)-1]
	}
}

// clonePlainJSON deep-copies a tree built only of nil, bool, string, finite numbers, raw JSON, []any, map[string]any and
// JsonObject, the shape decoded JSON and tool arguments have. It returns exactly what cloneJSONValue returns for such a
// tree: normalizeJSONValue's marshal-and-decode round trip changes nothing in it except that strings with invalid
// UTF-8 would be rewritten, preserveJSONValueTypes restores every native number, and it keeps raw JSON as its compact
// copy. ok is false for any other value; the caller then takes the marshaling path.
func clonePlainJSON(value any, walk *plainWalk) (copied any, ok bool) {
	switch typed := value.(type) {
	case nil:
		return nil, true
	case bool:
		return value, true
	case string:
		return value, walk.validatedStrings || walk.validString(typed)
	case float64:
		return value, !math.IsNaN(typed) && !math.IsInf(typed, 0)
	case float32:
		return value, !math.IsNaN(float64(typed)) && !math.IsInf(float64(typed), 0)
	case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, uintptr:
		return value, true
	case json.RawMessage:
		return cloneRawJSON(typed)
	case map[string]any:
		if typed == nil {
			return typed, true
		}
		return clonePlainObject(typed, walk)
	case JsonObject:
		if typed == nil {
			return map[string]any(nil), true
		}
		return clonePlainObject(typed, walk)
	case []any:
		if typed == nil {
			return typed, true
		}
		if len(typed) > 0 {
			if !walk.enterSlice(typed) {
				return nil, false
			}
			defer walk.leave()
		}
		out := make([]any, len(typed))
		for index, item := range typed {
			if out[index], ok = clonePlainJSON(item, walk); !ok {
				return nil, false
			}
		}
		return out, true
	default:
		return nil, false
	}
}

// isPlainRawJSON reports whether raw JSON marshals without error: the encoder writes a non-empty raw value after checking it, and the decoder reads back whatever that check accepts. Empty raw JSON, which the encoder writes as null or rejects, is left to the marshaling path.
func isPlainRawJSON(raw json.RawMessage) bool {
	return len(raw) > 0 && sdkjson.Valid(raw)
}

// cloneRawJSON is cloneJSONValue for raw JSON: after the round trip proves it valid, preserveJSONValueTypes keeps the compact copy of the original bytes rather than the decoded tree, so its members keep their order. Tool result details read back from a session are raw JSON, and every turn's context copies them; without this, each copy encoded, compacted and decoded all of them.
func cloneRawJSON(raw json.RawMessage) (any, bool) {
	if len(raw) == 0 {
		return nil, false
	}
	// Compact scans with the checker isPlainRawJSON uses and fails where it does, so the copy is also the check.
	var compact bytes.Buffer
	if sdkjson.Compact(&compact, raw) != nil {
		return nil, false
	}
	return json.RawMessage(compact.Bytes()), true
}

func clonePlainObject(object map[string]any, walk *plainWalk) (any, bool) {
	if len(object) > 0 {
		if !walk.enterMap(object) {
			return nil, false
		}
		defer walk.leave()
	}
	out := make(map[string]any, len(object))
	for key, item := range object {
		if !utf8.ValidString(key) {
			return nil, false
		}
		copied, ok := clonePlainJSON(item, walk)
		if !ok {
			return nil, false
		}
		out[key] = copied
	}
	return out, true
}

// isPlainJSON reports whether value is a plain tree that marshals without error; false means the marshaling path must
// decide.
func isPlainJSON(value any, walk *plainWalk) bool {
	switch typed := value.(type) {
	case nil, bool, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, uintptr:
		return true
	case string:
		return isWTF8(typed)
	case json.RawMessage:
		return isPlainRawJSON(typed)
	case float64:
		return !math.IsNaN(typed) && !math.IsInf(typed, 0)
	case float32:
		return !math.IsNaN(float64(typed)) && !math.IsInf(float64(typed), 0)
	case map[string]any:
		return isPlainObject(typed, walk)
	case JsonObject:
		return isPlainObject(typed, walk)
	case []any:
		if len(typed) > 0 {
			if !walk.enterSlice(typed) {
				return false
			}
			defer walk.leave()
		}
		for _, item := range typed {
			if !isPlainJSON(item, walk) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func isPlainObject(object map[string]any, walk *plainWalk) bool {
	if len(object) > 0 {
		if !walk.enterMap(object) {
			return false
		}
		defer walk.leave()
	}
	for key, item := range object {
		if !utf8.ValidString(key) || !isPlainJSON(item, walk) {
			return false
		}
	}
	return true
}

// alwaysMarshalsTypes caches typeAlwaysMarshals per type.
var alwaysMarshalsTypes sync.Map // reflect.Type -> bool

// typeAlwaysMarshals reports whether every value of t marshals through sdkjson without error into valid JSON, so
// validating one needs no encoding: a typed tool result's details (a struct of strings, bools, integers and pointers to
// such structs) is valid by construction. sdkjson writes ill-formed UTF-8 as U+FFFD, so any string qualifies. A float
// (NaN and ±Inf fail), an interface, a map, a type with its own marshaling or IsZero method, and a type that contains
// itself (a pointer cycle fails) do not.
func typeAlwaysMarshals(t reflect.Type) bool {
	if cached, ok := alwaysMarshalsTypes.Load(t); ok {
		return cached.(bool)
	}
	result := typeAlwaysMarshalsWalk(t, nil)
	alwaysMarshalsTypes.Store(t, result)
	return result
}

var (
	sdkMarshalerType  = reflect.TypeOf((*sdkjson.Marshaler)(nil)).Elem()
	textMarshalerType = reflect.TypeOf((*encoding.TextMarshaler)(nil)).Elem()
	isZeroerType      = reflect.TypeOf((*interface{ IsZero() bool })(nil)).Elem()
)

func typeAlwaysMarshalsWalk(t reflect.Type, path []reflect.Type) bool {
	if slices.Contains(path, t) {
		return false
	}
	for _, method := range []reflect.Type{sdkMarshalerType, textMarshalerType, isZeroerType} {
		if t.Implements(method) || reflect.PointerTo(t).Implements(method) {
			return false
		}
	}
	switch t.Kind() {
	case reflect.Bool, reflect.String,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return true
	case reflect.Pointer, reflect.Slice, reflect.Array:
		return typeAlwaysMarshalsWalk(t.Elem(), append(path, t))
	case reflect.Struct:
		path = append(path, t)
		for _, field := range compat.TypeFields(t) {
			if !field.Anonymous && !field.IsExported() || field.Tag.Get("json") == "-" {
				continue
			}
			if !typeAlwaysMarshalsWalk(field.Type, path) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

// equalPlainJSON reports whether a and b are plain JSON trees (the shape clonePlainJSON accepts) that json.Marshal writes
// as the same bytes. It answers false for anything else, including a tree it cannot vouch for, and the caller then
// decides by marshaling. Strings and map keys compare as bytes, since equal inputs marshal alike, and floats compare by
// bit pattern so +0 and -0, which marshal differently, stay apart. A nil map or slice differs from an empty one, as
// "null" differs from "{}". A cycle in a, which marshaling reports, is left to the
// marshaling path.
func equalPlainJSON(a, b any, walk *plainWalk) bool {
	switch left := a.(type) {
	case nil:
		return b == nil
	case bool:
		right, ok := b.(bool)
		return ok && left == right
	case string:
		right, ok := b.(string)
		return ok && left == right
	case float64:
		right, ok := b.(float64)
		return ok && !math.IsNaN(left) && !math.IsInf(left, 0) && math.Float64bits(left) == math.Float64bits(right)
	case float32:
		right, ok := b.(float32)
		return ok && !math.IsNaN(float64(left)) && !math.IsInf(float64(left), 0) && math.Float32bits(left) == math.Float32bits(right)
	case int:
		right, ok := b.(int)
		return ok && left == right
	case int8:
		right, ok := b.(int8)
		return ok && left == right
	case int16:
		right, ok := b.(int16)
		return ok && left == right
	case int32:
		right, ok := b.(int32)
		return ok && left == right
	case int64:
		right, ok := b.(int64)
		return ok && left == right
	case uint:
		right, ok := b.(uint)
		return ok && left == right
	case uint8:
		right, ok := b.(uint8)
		return ok && left == right
	case uint16:
		right, ok := b.(uint16)
		return ok && left == right
	case uint32:
		right, ok := b.(uint32)
		return ok && left == right
	case uint64:
		right, ok := b.(uint64)
		return ok && left == right
	case uintptr:
		right, ok := b.(uintptr)
		return ok && left == right
	case map[string]any:
		switch right := b.(type) {
		case map[string]any:
			return equalPlainObjects(left, right, walk)
		case JsonObject:
			return equalPlainObjects(left, right, walk)
		}
		return false
	case JsonObject:
		switch right := b.(type) {
		case map[string]any:
			return equalPlainObjects(left, right, walk)
		case JsonObject:
			return equalPlainObjects(left, right, walk)
		}
		return false
	case []any:
		right, ok := b.([]any)
		if !ok || (left == nil) != (right == nil) || len(left) != len(right) {
			return false
		}
		if len(left) > 0 {
			if !walk.enterSlice(left) {
				return false
			}
			defer walk.leave()
		}
		for index := range left {
			if !equalPlainJSON(left[index], right[index], walk) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func equalPlainObjects(left, right map[string]any, walk *plainWalk) bool {
	if (left == nil) != (right == nil) || len(left) != len(right) {
		return false
	}
	if len(left) > 0 {
		if !walk.enterMap(left) {
			return false
		}
		defer walk.leave()
	}
	for key, value := range left {
		other, ok := right[key]
		if !ok || !equalPlainJSON(value, other, walk) {
			return false
		}
	}
	return true
}

// isWTF8 reports whether text is UTF-8 in which the only other sequences are the three-byte forms of a lone UTF-16 surrogate, the way a Go string holds a JavaScript string that has one. Such text is JSON the wire writes as the escape and reads back unchanged, so a clone keeps it; any other invalid byte is replaced when the value is marshaled.
func isWTF8(text string) bool {
	if utf8.ValidString(text) {
		return true
	}
	for i := 0; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		switch {
		case r != utf8.RuneError || size != 1:
			i += size
		case i+2 < len(text) && text[i] == 0xED && text[i+1] >= 0xA0 && text[i+1] <= 0xBF && text[i+2] >= 0x80 && text[i+2] <= 0xBF:
			i += 3
		default:
			return false
		}
	}
	return true
}

// hasNonFiniteNumber reports whether a tree of decoded JSON holds a NaN or an infinity, which Pi keeps in memory and JSON.stringify writes as
// null but encoding/json refuses. It walks nil, booleans, strings, numbers, []any, map[string]any and JsonObject, stops at any other value, and does not
// follow a container into itself.
func hasNonFiniteNumber(value any) bool { return hasNonFiniteNumberWalk(value, &plainWalk{}) }

func hasNonFiniteNumberWalk(value any, walk *plainWalk) bool {
	switch typed := value.(type) {
	case float64, float32:
		return nonFiniteNumber(typed)
	case JsonObject:
		return hasNonFiniteNumberWalk(map[string]any(typed), walk)
	case map[string]any:
		if len(typed) == 0 || !walk.enterMap(typed) {
			return false
		}
		found := false
		for _, item := range typed {
			if found = hasNonFiniteNumberWalk(item, walk); found {
				break
			}
		}
		walk.leave()
		return found
	case []any:
		if len(typed) == 0 || !walk.enterSlice(typed) {
			return false
		}
		found := false
		for _, item := range typed {
			if found = hasNonFiniteNumberWalk(item, walk); found {
				break
			}
		}
		walk.leave()
		return found
	}
	return false
}

// ParseJSONWithRepair parses json into T and, when strict parsing fails, parses the repairJSON rewrite instead. It returns the strict error when the repair changes nothing (upstream utils/json-parse.ts parseJsonWithRepair).
func ParseJSONWithRepair[T any](data string) (T, error) {
	var value T
	err := sdkjson.Unmarshal([]byte(data), &value)
	if err == nil {
		return value, nil
	}
	repaired := repairJSON(data)
	if repaired == data {
		return value, err
	}
	var repairedValue T
	if err := sdkjson.Unmarshal([]byte(repaired), &repairedValue); err != nil {
		return repairedValue, err
	}
	return repairedValue, nil
}

// ParseToolCallArguments is json-parse.ts parseToolCallArguments: the complete arguments text of a finished tool call
// becomes Pick<ToolCall, "arguments" | "argumentsError">, returned as a ToolCall holding only those two members. Text that
// is not a JSON object leaves Arguments empty and ArgumentsError describing the problem, never the parsed prefix.
func ParseToolCallArguments(text string) ToolCall {
	var call ToolCall
	call.SetFinalArguments(text)
	return call
}

// parseToolCallArguments mirrors Pi's parseToolCallArguments: the complete arguments text of a finished call parses strictly (with the string repair). Text that is not a JSON object yields empty arguments and a message with V8's JSON.parse error and the text received.
func parseToolCallArguments(text string) (JsonObject, schemaObjectOrder, string) {
	if jsstring.Trim(text) == "" {
		return JsonObject{}, nil, ""
	}
	// The common case, a finished call whose text is a valid JSON object, is read once: JSON.parse succeeds on the text
	// itself, so neither the repair nor a second parse can change the result.
	if object, order, ok := parseValidJSONObject(text); ok {
		return object, order, ""
	}
	candidate := text
	var parseErr error
	if _, ok := jsonParseValue(candidate); !ok {
		parseErr = jsonparse.Validate([]byte(candidate))
		if repaired := repairJSON(text); repaired != text {
			candidate = repaired
			if _, ok := jsonParseValue(candidate); !ok {
				parseErr = jsonparse.Validate([]byte(candidate))
			} else {
				parseErr = nil
			}
		}
		if parseErr == nil {
			if _, ok := jsonParseValue(candidate); !ok {
				parseErr = errors.New("Unexpected token in JSON")
			}
		}
	}
	if parseErr == nil {
		if object, order, nonObject := parseStreamingJsonValue(candidate); object != nil && nonObject == nil {
			return object, order, ""
		}
		parseErr = errors.New("Tool arguments must be a JSON object")
	}
	return JsonObject{}, nil, parseErr.Error() + "\n\nReceived arguments:\n" + text
}

// repairJSON mirrors Pi's repairJson for provider payloads that contain raw
// control characters or backslashes before non-JSON escape characters. A \u
// not followed by four hex digits is an invalid escape (Pi 4b994d5e, #10868).
//
// Ports packages/ai/src/utils/json-parse.ts
func repairJSON(data string) string {
	var repaired strings.Builder
	repaired.Grow(len(data))
	inString := false

	for index := 0; index < len(data); index++ {
		char := data[index]
		if !inString {
			repaired.WriteByte(char)
			if char == '"' {
				inString = true
			}
			continue
		}

		switch char {
		case '"':
			repaired.WriteByte(char)
			inString = false
		case '\\':
			if index+1 >= len(data) {
				repaired.WriteString(`\\`)
				continue
			}
			next := data[index+1]
			if next == 'u' && index+5 < len(data) && allHex(data[index+2:index+6]) {
				repaired.WriteString(data[index : index+6])
				index += 5
				continue
			}
			if strings.ContainsRune(`"\\/bfnrt`, rune(next)) {
				repaired.WriteByte(char)
				repaired.WriteByte(next)
				index++
				continue
			}
			repaired.WriteString(`\\`)
		default:
			switch char {
			case '\b':
				repaired.WriteString(`\b`)
			case '\f':
				repaired.WriteString(`\f`)
			case '\n':
				repaired.WriteString(`\n`)
			case '\r':
				repaired.WriteString(`\r`)
			case '\t':
				repaired.WriteString(`\t`)
			default:
				if char < 0x20 {
					_, _ = fmt.Fprintf(&repaired, `\u%04x`, char)
				} else {
					repaired.WriteByte(char)
				}
			}
		}
	}
	return repaired.String()
}

func allHex(value string) bool {
	for index, port120N2 := 0, len(value); index < port120N2; index++ {
		char := value[index]
		if (char < '0' || char > '9') && (char < 'a' || char > 'f') && (char < 'A' || char > 'F') {
			return false
		}
	}
	return true
}

// JsonHttpError is an HTTP failure in the shape RetryProviderRequest and NormalizeProviderError understand.
type JsonHttpError = ClassifierHTTPError

// jsonRequestOptions is the shared subset of ClassifierOptions / ImagesOptions used by postJsonRequest.
type jsonRequestOptions struct {
	APIKey          string
	Headers         ProviderHeaders
	Identity        *ClientIdentity
	TimeoutMs       int
	MaxRetries      *int
	MaxRetryDelayMs *int
	Fetch           *http.Client
	OnPayload       func(payload any) (any, bool, error)
	OnResponse      func(response ProviderResponse) error
}

// postJsonRequest posts one JSON provider request with bearer auth, onPayload/onResponse hooks,
// a fresh timeout per attempt, and provider retries. Returns the raw response body bytes.
func postJsonRequest(
	ctx context.Context,
	label string,
	endpoint *url.URL,
	provider string,
	baseURL string,
	modelHeaders map[string]string,
	body any,
	options jsonRequestOptions,
	noRetryStatuses ...int,
) ([]byte, error) {
	if options.APIKey == "" {
		return nil, fmt.Errorf("No API key for provider: %s", provider)
	}
	payload := body
	if options.OnPayload != nil {
		transformed, replace, err := options.OnPayload(payload)
		if err != nil {
			return nil, err
		}
		if replace {
			payload = transformed
		}
	}
	encoded, err := marshalRequestBody(payload)
	if err != nil {
		return nil, err
	}

	maxRetries := defaultClassifierMaxRetries
	if options.MaxRetries != nil {
		maxRetries = *options.MaxRetries
	}
	client := classifierHTTPClient(options.Fetch)
	headers := providerHeadersToRecord(
		identityProviderHeaders(ClientIdentityTarget{Provider: provider, BaseURL: baseURL}, options.Identity),
		ProviderHeadersFromStrings(map[string]string{
			"authorization": "Bearer " + options.APIKey,
			"content-type":  "application/json",
		}),
		ProviderHeadersFromStrings(modelHeaders),
		options.Headers,
	)

	data, retryErr := RetryProviderRequest(ctx, func() ([]byte, error) {
		attemptCtx := ctx
		var cancel context.CancelFunc
		if options.TimeoutMs > 0 {
			attemptCtx, cancel = context.WithTimeout(ctx, timeoutDuration(options.TimeoutMs))
			defer cancel()
		}
		req, err := newSDKFetchRequest(attemptCtx, http.MethodPost, endpoint.String(), bytes.NewReader(encoded), options.Fetch != nil)
		if err != nil {
			return nil, err
		}
		for name, value := range headers {
			req.Header.Set(name, value)
		}
		resp, err := client.Do(req)
		if err != nil {
			if options.TimeoutMs > 0 && attemptCtx.Err() != nil && ctx.Err() == nil {
				return nil, classifierTimeoutError(options.TimeoutMs)
			}
			return nil, err
		}
		defer func() { _ = resp.Body.Close() }()
		// Reported before the body is read, so a body that fails to arrive still reports its status.
		if options.OnResponse != nil {
			if cbErr := options.OnResponse(ProviderResponse{Status: resp.StatusCode, Headers: headersToRecord(resp.Header)}); cbErr != nil {
				return nil, &retryCallbackError{err: cbErr}
			}
		}
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			if options.TimeoutMs > 0 && attemptCtx.Err() != nil && ctx.Err() == nil {
				return nil, classifierTimeoutError(options.TimeoutMs)
			}
			return nil, err
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, classifierHTTPError(label, resp.StatusCode, resp.Header.Clone(), string(data))
		}
		return data, nil
	}, ProviderRetryOptions{
		MaxRetries:      &maxRetries,
		MaxRetryDelayMs: options.MaxRetryDelayMs,
		NoRetryStatuses: noRetryStatuses,
	})
	if retryErr != nil {
		if cbErr, ok := compat.AsType[*retryCallbackError](retryErr); ok {
			return nil, cbErr.err
		}
		return nil, retryErr
	}
	return data, nil
}

// ParsePiUsage parses a canonical pi Usage object returned by pi-decision / pi-image backends.
// Trusts a provider-reported cost.total when present; otherwise computes cost from the model catalog.
func ParsePiUsage(raw json.RawMessage, model AnyModel) *Usage {
	obj, ok := jsonObjectOf(raw)
	if !ok {
		return nil
	}
	_, hasInput := finiteNumberOf(obj["input"])
	_, hasOutput := finiteNumberOf(obj["output"])
	hasTokens := hasInput || hasOutput

	costObj, hasCostObj := jsonObjectOf(obj["cost"])
	var providerCostTotal float64
	hasProviderCost := false
	if hasCostObj {
		if total, ok := finiteNumberOf(costObj["total"]); ok {
			providerCostTotal = total
			hasProviderCost = true
		}
	}
	if !hasTokens && !hasProviderCost {
		return nil
	}

	inputRaw, inputPresent := obj["input"]
	outputRaw, outputPresent := obj["output"]
	cacheReadRaw, cacheReadPresent := obj["cacheRead"]
	cacheWriteRaw, cacheWritePresent := obj["cacheWrite"]
	input := classifierTokenCount(inputRaw, inputPresent)
	output := classifierTokenCount(outputRaw, outputPresent)
	cacheRead := classifierTokenCount(cacheReadRaw, cacheReadPresent)
	cacheWrite := classifierTokenCount(cacheWriteRaw, cacheWritePresent)
	totalTokens := input + output + cacheRead + cacheWrite
	if t, ok := finiteNumberOf(obj["totalTokens"]); ok && t >= 0 {
		totalTokens = classifierTokenCount(obj["totalTokens"], true)
	}
	usage := &Usage{
		Input:       input,
		Output:      output,
		CacheRead:   cacheRead,
		CacheWrite:  cacheWrite,
		TotalTokens: totalTokens,
	}
	if r, ok := finiteNumberOf(obj["reasoning"]); ok && r >= 0 {
		v := classifierTokenCount(obj["reasoning"], true)
		usage.Reasoning = &v
	}
	if img, ok := finiteNumberOf(obj["imageOutput"]); ok && img >= 0 {
		v := classifierTokenCount(obj["imageOutput"], true)
		usage.ImageOutput = &v
	}
	if hasProviderCost {
		if providerCostTotal < 0 {
			providerCostTotal = 0
		}
		usage.Cost = UsageCost{
			Input:      piDecisionFiniteNonNegative(costObj["input"]),
			Output:     piDecisionFiniteNonNegative(costObj["output"]),
			CacheRead:  piDecisionFiniteNonNegative(costObj["cacheRead"]),
			CacheWrite: piDecisionFiniteNonNegative(costObj["cacheWrite"]),
			Total:      providerCostTotal,
		}
		var fromProvider bool
		if json.Unmarshal(costObj["totalFromProvider"], &fromProvider) == nil && len(bytes.TrimSpace(costObj["totalFromProvider"])) > 0 {
			trimmed := string(bytes.TrimSpace(costObj["totalFromProvider"]))
			if trimmed == "true" || trimmed == "false" {
				usage.Cost.TotalFromProvider = &fromProvider
			}
		}
	} else {
		CalculateCost(model, usage)
	}
	return usage
}

type orderedJSONEntry struct {
	key   string
	value json.RawMessage
}

// orderedJSONObject decodes one JSON object into its entries in source order. A repeated key keeps the position of its
// first occurrence and the value of its last, as JSON.parse does.
func orderedJSONObject(data []byte) ([]orderedJSONEntry, error) {
	decoder := jsontext.NewDecoder(bytes.NewReader(data), jsonopts.Parse)
	token, err := decoder.ReadToken()
	if err != nil {
		return nil, err
	}
	if token.Kind() != '{' {
		return nil, errors.New("not a JSON object")
	}
	var entries []orderedJSONEntry
	index := map[string]int{}
	for decoder.PeekKind() != '}' {
		name, err := jsonopts.ReadName(decoder) // the JavaScript key: "\ud800" and "\ud801" stay two keys, as in JSON.parse
		if err != nil {
			return nil, err
		}
		value, err := decoder.ReadValue()
		if err != nil {
			return nil, err
		}
		raw := json.RawMessage(bytes.Clone(value))
		if position, seen := index[name]; seen {
			entries[position].value = raw
			continue
		}
		index[name] = len(entries)
		entries = append(entries, orderedJSONEntry{key: jsonopts.ValidName(name), value: raw})
	}
	if _, err := decoder.ReadToken(); err != nil {
		return nil, err
	}
	if _, err := decoder.ReadToken(); !errors.Is(err, io.EOF) {
		return nil, errors.New("trailing data after JSON object")
	}
	return entries, nil
}

// jsonObjectOf decodes raw as a JSON object. A non-object (including an array or null) reports false.
func jsonObjectOf(raw json.RawMessage) (map[string]json.RawMessage, bool) {
	if trimmed := bytes.TrimSpace(raw); len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, false
	}
	var object map[string]json.RawMessage
	if json.Unmarshal(raw, &object) != nil {
		return nil, false
	}
	return object, true
}

// jsonStringOf reads a JSON string. Any other value, including null and an absent member, reports false, like a
// JavaScript typeof check. json.Unmarshal alone would accept null as the empty string.
func jsonStringOf(raw json.RawMessage) (string, bool) {
	if trimmed := bytes.TrimSpace(raw); len(trimmed) == 0 || trimmed[0] != '"' {
		return "", false
	}
	var value string
	if json.Unmarshal(raw, &value) != nil {
		return "", false
	}
	return value, true
}

// jsonArrayOf decodes raw as a JSON array, like Array.isArray on the parsed value. Null and an absent member report
// false; json.Unmarshal alone would accept null as an empty slice.
func jsonArrayOf(raw json.RawMessage) ([]json.RawMessage, bool) {
	if trimmed := bytes.TrimSpace(raw); len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, false
	}
	var values []json.RawMessage
	if json.Unmarshal(raw, &values) != nil {
		return nil, false
	}
	return values, true
}

// finiteNumberOf reads a JSON number that is a finite JavaScript number.
func finiteNumberOf(raw json.RawMessage) (float64, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] == '"' || trimmed[0] == '{' || trimmed[0] == '[' || trimmed[0] == 't' || trimmed[0] == 'f' || trimmed[0] == 'n' {
		return 0, false
	}
	var value float64
	if json.Unmarshal(trimmed, &value) != nil {
		return 0, false
	}
	return value, true
}

// jsonMember is one member of a JSON object: the decoded key and the raw JSON text of its value.
type jsonMember struct {
	key   string
	value json.RawMessage
}

// readJSONObjectMembers returns the members of a JSON object in the order the text has them; as with JavaScript's JSON.parse, a repeated key keeps its first
// position with its last value. A Go map has no order, so a request body that has to leave exactly as Pi writes it is edited member by member.
func readJSONObjectMembers(data []byte) ([]jsonMember, error) {
	decoder := jsontext.NewDecoder(bytes.NewReader(data), jsonopts.Parse)
	token, err := decoder.ReadToken()
	if err != nil {
		return nil, err
	}
	if token.Kind() != '{' {
		return nil, errors.New("not a JSON object")
	}
	var members []jsonMember
	index := map[string]int{}
	for decoder.PeekKind() != '}' {
		name, err := jsonopts.ReadName(decoder) // the JavaScript key: "\ud800" and "\ud801" stay two keys, as in JSON.parse
		if err != nil {
			return nil, err
		}
		value, err := decoder.ReadValue()
		if err != nil {
			return nil, err
		}
		raw := json.RawMessage(bytes.Clone(value))
		if at, seen := index[name]; seen {
			members[at].value = raw
			continue
		}
		index[name] = len(members)
		members = append(members, jsonMember{key: jsonopts.ValidName(name), value: raw})
	}
	if _, err := decoder.ReadToken(); err != nil {
		return nil, err
	}
	if _, err := decoder.ReadToken(); !errors.Is(err, io.EOF) {
		return nil, errors.New("trailing data after the JSON object")
	}
	return members, nil
}

// jsonSpreadMembers returns the members `{ ...value }` copies from the JSON value data: an object's members (readJSONObjectMembers), an array's elements and a
// string's UTF-16 code units under their index keys, and none for null, a boolean or a number.
func jsonSpreadMembers(data []byte) ([]jsonMember, error) {
	trimmed := bytes.TrimLeft(data, " \t\r\n")
	if len(trimmed) == 0 {
		return nil, errors.New("empty JSON value")
	}
	switch trimmed[0] {
	case '{':
		return readJSONObjectMembers(data)
	case '[':
		var items []json.RawMessage
		if err := json.Unmarshal(data, &items); err != nil {
			return nil, err
		}
		members := make([]jsonMember, len(items))
		for i, item := range items {
			members[i] = jsonMember{key: strconv.Itoa(i), value: item}
		}
		return members, nil
	case '"':
		var text string
		if err := json.Unmarshal(data, &text); err != nil {
			return nil, err
		}
		units := utf16.Encode([]rune(text))
		members := make([]jsonMember, len(units))
		for i, unit := range units {
			// JSON.stringify writes a lone surrogate as an escape.
			value := fmt.Appendf(nil, `"\u%04x"`, unit)
			if !utf16.IsSurrogate(rune(unit)) {
				encoded, err := marshalRequestBody(string(rune(unit)))
				if err != nil {
					return nil, err
				}
				value = encoded
			}
			members[i] = jsonMember{key: strconv.Itoa(i), value: value}
		}
		return members, nil
	}
	if !json.Valid(data) {
		return nil, errors.New("invalid JSON value")
	}
	return nil, nil
}

// payloadReplacement is the value a provider sends for what an onPayload hook returned. Pi's hook returns a JavaScript value and the provider sends JSON.stringify
// of it, so JSON text (an extension's replacement) is rewritten as JSON.stringify writes what JSON.parse reads from it: string escapes, shortest numbers, a
// repeated key in its first place with its last value, array-index keys first. Text that is not JSON is left for the encoder to reject.
func payloadReplacement(next any) any {
	if raw, ok := next.(json.RawMessage); ok {
		if canonical, err := jsonstringify.Canonicalize(raw); err == nil {
			return json.RawMessage(canonical)
		}
	}
	return next
}

// writeJSONObjectMembers writes members as one compact JSON object the way JSON.stringify writes an object built from them: array-index keys first in ascending
// order, then the other keys in the order of members, which it sorts in place. Nested values are written as JSON.stringify writes what JSON.parse read from
// their text: members in the order the text has them (a repeated key keeps its first place with its last value, array-index keys first) and Pi's string escapes.
func writeJSONObjectMembers(members []jsonMember) ([]byte, error) {
	jsstring.SortOwnKeys(members, func(member jsonMember) string { return member.key })
	out := []byte{'{'}
	for i, member := range members {
		if i > 0 {
			out = append(out, ',')
		}
		key, err := marshalRequestBody(member.key)
		if err != nil {
			return nil, err
		}
		out = append(out, key...)
		out = append(out, ':')
		if out, err = jsonstringify.AppendCanonical(out, member.value); err != nil {
			return nil, err
		}
	}
	return append(out, '}'), nil
}

// rawRequestBody is the body of a replacement a payload hook returned as JSON text. Pi's hook returns a parsed value and the SDK JSON.stringify's it, so
// the text is written as JSON.parse then JSON.stringify gives it: escapes decoded, numbers in JavaScript's spelling, a repeated key at its first position with
// its last value.
func rawRequestBody(body any) ([]byte, bool, error) {
	raw, ok := body.(json.RawMessage)
	if !ok {
		return nil, false, nil
	}
	canonical, err := jsonstringify.Canonicalize(raw)
	return canonical, true, err
}

// A request re-sends the whole conversation, so encoding every earlier tool result's text again on every turn made a long session's per-turn CPU grow with its history. The completions request encodes each large message string once and splices the cached encoding into the body. The bytes are identical to what marshalRequestBody (JSON.stringify) of the same request produces.
const (
	// requestSpliceMinBytes is the smallest string worth a cache entry.
	// pig additive (D112): Pi serializes the whole request on every send; caching an encoding is a Go CPU choice and the body is unchanged.
	requestSpliceMinBytes = 4 << 10
	// requestSpliceCacheBytes bounds the bytes the cache retains: each entry's source string and its encoding.
	// pig additive (D112): see requestSpliceMinBytes.
	requestSpliceCacheBytes = 64 << 20
	// requestSpliceMaxCopies bounds the equal copies of one string whose address an entry remembers beyond its source. A conversation that reads one file again and again holds one equal copy per read; each is found by identity, so a request that sends them all hashes and compares none. Past the bound the oldest copies are forgotten, so a request that carries more equal copies than the bound finds them by content.
	// pig additive (D112): see requestSpliceMinBytes.
	requestSpliceMaxCopies = 256
	// requestSpliceKeepRequests is how many request builds an entry outlives unused. A build re-sends the conversation, so an entry the last
	// builds did not use belongs to history that a compaction, /new, /resume or branch switch left behind. Two keep a second session or a
	// subagent that alternates with the first warm.
	// pig additive (D112): see requestSpliceMinBytes.
	requestSpliceKeepRequests = 2
	// requestSpliceUnsentBytes bounds the bytes of entries that a tool result's encoding made (QuotedPlainText, a session entry) and no request build has used yet. The request that follows a read uses them at once, so the bound is only a process that reads and never sends: it keeps this much and not requestSpliceCacheBytes.
	// pig additive (D112): see requestSpliceMinBytes.
	requestSpliceUnsentBytes = 4 << 20
)

type quotedStringKey struct {
	size int
	hash uint64
}

type quotedString struct {
	key    quotedStringKey
	source string
	// copies are strings equal to source that earlier requests carried at other addresses, oldest first. The entry keeps them alive, like source, so their addresses stay theirs.
	copies []string
	// copyBytes is the length of every string in copies.
	copyBytes int
	quoted    []byte
	// plain is set when quoted is also what encoding/json writes for source with HTML escaping off: the two forms differ only for U+2028 and
	// U+2029, which JSON.stringify writes as they are, and for text that is not UTF-8, which the cache never holds. A tool's structured content
	// is written in the encoding/json form, so it can be this very slice when plain is set.
	plain bool
	// gen is the request build that last used the entry.
	gen uint64
	// pending is the entry's place in the cache's unsent list, nil once a request build used it; pendingBytes is what it counts there.
	pending      *list.Element
	pendingBytes int
}

// quotedStringCache remembers the JSON encoding of large strings. The entry keeps its source string and a hit requires equal content, so a hash collision costs an encoding and never serves another string's bytes. Eviction is least recently used and constant time, so a working set larger than the limit costs an encoding per string, as the uncached path does, and never a scan of the cache. An entry that requestSpliceKeepRequests request builds in a row did not use is evicted too, so history a session no longer sends does not stay until the limit pushes it out.
type quotedStringCache struct {
	seed    maphash.Seed
	limit   int
	mu      sync.Mutex
	entries map[quotedStringKey]*list.Element
	// bySource indexes the same entries by the address and length of their source string and of its copies. A Go string never changes and the entry keeps each of them alive, so a string at that address with that length is that string: a request that re-sends the message strings of the previous one finds their encodings without hashing or comparing them.
	bySource map[stringIdentity]*list.Element
	// byData indexes the same entries by the first byte of their encoding, so a request that carries an encoding as raw JSON can be recognized.
	byData map[*byte]*list.Element
	// messages holds the encodings of the request's small finalized messages (encodedMessageCache), which a request that has them does not encode again; nil keeps none, and a message is encoded as it is without the cache.
	messages *encodedMessageCache
	recency  list.List // front is the most recently used *quotedString
	held     int
	// pending lists, newest first, the recency elements of the unsent entries: those a caller that is not a request build made and no request build has used. heldUnsent is their bytes; trimUnsent holds it to requestSpliceUnsentBytes.
	pending    list.List
	heldUnsent int
	misses     int
	// tokens is the number of large strings the last request build spliced, which sizes the next build's list of them.
	tokens atomic.Int64
	// gen counts request builds (beginRequest). A use stamps the entry with it, and recency moves the entry to the front, so the stamps
	// never increase from the front of recency to its back.
	gen uint64
}

// stringIdentity is a string's data address and length.
type stringIdentity struct {
	data *byte
	size int
}

func identityOf(s string) stringIdentity { return stringIdentity{unsafe.StringData(s), len(s)} } //nolint:gosec // G103: the address and length identify a string in a cache key; the pointer is never dereferenced

func newQuotedStringCache(limit int) *quotedStringCache {
	return &quotedStringCache{seed: maphash.MakeSeed(), limit: limit, entries: map[quotedStringKey]*list.Element{}, bySource: map[stringIdentity]*list.Element{}, byData: map[*byte]*list.Element{}, messages: newEncodedMessageCache(requestMessageCacheBytes)}
}

// requestStrings is the process-wide cache: each request builds a new provider, so a per-provider cache would never be reused.
var requestStrings = newQuotedStringCache(requestSpliceCacheBytes)

func (entry *quotedString) size() int { return len(entry.source) + entry.copyBytes + len(entry.quoted) }

// quote returns the JSON.stringify encoding of s, as marshalRequestBody writes it.
func (c *quotedStringCache) quote(s string) []byte {
	if entry := c.sourcedEntry(s, false); entry != nil {
		return entry.quoted
	}
	key := quotedStringKey{len(s), maphash.String(c.seed, s)}
	if entry := c.lookupEntry(key, s, false); entry != nil {
		return entry.quoted
	}
	return c.encode(key, s, utf8.ValidString(s), false).quoted
}

// quoteValid is quote for a string that may not be UTF-8: it reports false, and caches nothing, for one that is not. A string the cache holds was checked when it was encoded, so a hit checks nothing.
func (c *quotedStringCache) quoteValid(s string) ([]byte, bool) {
	if entry := c.quoteValidEntry(s, false); entry != nil {
		return entry.quoted, true
	}
	return nil, false
}

// quoteValidEarly is quoteValid for a caller that is not a request build (the session entry of a tool result): see quoteValidEntry.
func (c *quotedStringCache) quoteValidEarly(s string) ([]byte, bool) {
	if entry := c.quoteValidEntry(s, true); entry != nil {
		return entry.quoted, true
	}
	return nil, false
}

// quoteValidEntry is quoteValid's entry, nil for a string that is not UTF-8. An entry's quoted and plain never change, so the caller reads them without the lock. early marks a caller that is not a request build: an entry it makes is unsent until a request build uses it, and the unsent entries are held to requestSpliceUnsentBytes, oldest forgotten first, so a process that reads files and sends no request keeps a few MiB and not the cache's whole limit. A hit by a request build makes the entry sent.
func (c *quotedStringCache) quoteValidEntry(s string, early bool) *quotedString {
	if entry := c.sourcedEntry(s, early); entry != nil {
		return entry
	}
	key := quotedStringKey{len(s), maphash.String(c.seed, s)}
	if entry := c.lookupEntry(key, s, early); entry != nil {
		return entry
	}
	if !utf8.ValidString(s) {
		return nil
	}
	return c.encode(key, s, true, early)
}

// quotePlain is the encoding of s that JSON.stringify and encoding/json (HTML escaping off) both write, for a string of at least requestSpliceMinBytes
// that is UTF-8 and holds neither U+2028 nor U+2029; it reports false, and caches nothing it does not need, for any other. The slice is the
// cache's own and is not to be written to.
func (c *quotedStringCache) quotePlain(s string) ([]byte, bool) {
	if len(s) < requestSpliceMinBytes {
		return nil, false
	}
	if entry := c.quoteValidEntry(s, true); entry != nil && entry.plain {
		return entry.quoted[:len(entry.quoted):len(entry.quoted)], true
	}
	return nil, false
}

// sourced returns the encoding of the entry whose source is s itself, found by its identity, or nil.
func (c *quotedStringCache) sourced(s string) []byte {
	if entry := c.sourcedEntry(s, false); entry != nil {
		return entry.quoted
	}
	return nil
}

// sourcedEntry is the entry whose source is s itself, found by its identity, or nil.
func (c *quotedStringCache) sourcedEntry(s string, early bool) *quotedString {
	c.mu.Lock()
	defer c.mu.Unlock()
	element, ok := c.bySource[identityOf(s)]
	if !ok {
		return nil
	}
	entry := element.Value.(*quotedString)
	c.recency.MoveToFront(element)
	entry.gen = c.gen
	if !early {
		c.markSent(entry)
	}
	return entry
}

// known returns the encoding of s when the cache holds this very string.
func (c *quotedStringCache) known(s string) ([]byte, bool) {
	quoted := c.sourced(s)
	return quoted, quoted != nil
}

// lookupEntry returns the entry with key whose source equals s, or nil. A hit by an equal copy at another address makes the entry remember that address too, so the next request that re-sends the copy finds it by identity, and so does each other copy the conversation holds.
func (c *quotedStringCache) lookupEntry(key quotedStringKey, s string, early bool) *quotedString {
	c.mu.Lock()
	defer c.mu.Unlock()
	element, ok := c.entries[key]
	if !ok {
		return nil
	}
	entry := element.Value.(*quotedString)
	if entry.source != s {
		return nil
	}
	c.recency.MoveToFront(element)
	entry.gen = c.gen
	if early {
		return entry
	}
	c.markSent(entry)
	if _, indexed := c.bySource[identityOf(s)]; !indexed {
		c.addCopy(element, entry, s)
	}
	return entry
}

// addCopy makes the address of s, which equals entry's source, an address the entry finds by identity. The entry remembers requestSpliceMaxCopies of them: the oldest is forgotten for the next. c.mu must be held.
func (c *quotedStringCache) addCopy(element *list.Element, entry *quotedString, s string) {
	if len(entry.copies) >= requestSpliceMaxCopies {
		oldest := entry.copies[0]
		if c.bySource[identityOf(oldest)] == element {
			delete(c.bySource, identityOf(oldest))
		}
		entry.copyBytes -= len(oldest)
		c.held -= len(oldest)
		last := len(entry.copies) - 1
		copy(entry.copies, entry.copies[1:])
		entry.copies[last] = ""
		entry.copies = entry.copies[:last]
	}
	entry.copies = append(entry.copies, s)
	entry.copyBytes += len(s)
	c.held += len(s)
	c.bySource[identityOf(s)] = element
	for c.held > c.limit && c.recency.Len() > 1 {
		c.forget(c.recency.Back())
	}
}

// encode encodes s, which no entry holds, and keeps the encoding; valid reports that s is UTF-8, early that the caller is not a request build (quoteValidEntry).
func (c *quotedStringCache) encode(key quotedStringKey, s string, valid, early bool) *quotedString {
	var quoted []byte
	plain := false
	if valid {
		quoted = quoteValidText(s)
		plain = !hasLineSeparator(quoted)
	} else {
		var err error
		if quoted, err = marshalRequestBody(s); err != nil {
			panic("ai: encoding a string failed: " + err.Error())
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.misses++
	if previous, ok := c.entries[key]; ok {
		c.forget(previous)
	}
	entry := &quotedString{key: key, source: s, quoted: quoted, plain: plain, gen: c.gen}
	element := c.recency.PushFront(entry)
	c.entries[key] = element
	c.bySource[identityOf(s)] = element
	c.byData[&quoted[0]] = element
	c.held += entry.size()
	if early {
		entry.pending, entry.pendingBytes = c.pending.PushFront(element), entry.size()
		c.heldUnsent += entry.pendingBytes
		c.trimUnsent()
	}
	for c.held > c.limit && c.recency.Len() > 1 {
		c.forget(c.recency.Back())
	}
	return entry
}

// beginRequest starts a request build: it forgets the entries that the last requestSpliceKeepRequests builds did not use. They are at the
// back of recency, so it removes only them.
func (c *quotedStringCache) beginRequest() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.gen++
	for back := c.recency.Back(); back != nil && back.Value.(*quotedString).gen+requestSpliceKeepRequests < c.gen; back = c.recency.Back() {
		c.forget(back)
	}
}

// ReleaseRequestCaches forgets every encoding the request caches hold: large strings and finalized messages, and the splice the last request kept for the next. The next request encodes what it sends again, as it would have the first time; a build that runs meanwhile finds nothing to splice and encodes its values itself, so its body is the same.
// pig additive (D112): an interactive session that went idle calls it from its idle collection (D172), so the encodings of the conversation it sent do not stay live while it waits.
func ReleaseRequestCaches() {
	requestStrings.release()
	releaseKeptSplice()
}

func (c *quotedStringCache) release() {
	c.mu.Lock()
	c.entries = map[quotedStringKey]*list.Element{}
	c.bySource = map[stringIdentity]*list.Element{}
	c.byData = map[*byte]*list.Element{}
	c.recency.Init()
	c.pending.Init()
	c.held, c.heldUnsent = 0, 0
	c.mu.Unlock()
	if c.messages != nil {
		c.messages.release()
	}
}

func (c *quotedStringCache) forget(element *list.Element) {
	entry := c.recency.Remove(element).(*quotedString)
	delete(c.entries, entry.key)
	c.unindexSource(entry, element)
	delete(c.byData, &entry.quoted[0])
	c.held -= entry.size()
	c.markSent(entry)
}

// markSent takes entry out of the unsent entries: a request build used it, or it is forgotten. c.mu must be held.
func (c *quotedStringCache) markSent(entry *quotedString) {
	if entry.pending == nil {
		return
	}
	c.pending.Remove(entry.pending)
	c.heldUnsent -= entry.pendingBytes
	entry.pending, entry.pendingBytes = nil, 0
}

// trimUnsent forgets the oldest unsent entries while they hold more than requestSpliceUnsentBytes, keeping the newest. c.mu must be held.
func (c *quotedStringCache) trimUnsent() {
	for c.heldUnsent > requestSpliceUnsentBytes && c.pending.Len() > 1 {
		c.forget(c.pending.Back().Value.(*list.Element))
	}
}

// unindexSource removes the identity index of entry's source and copies, unless an index names another entry.
func (c *quotedStringCache) unindexSource(entry *quotedString, element *list.Element) {
	if identity := identityOf(entry.source); c.bySource[identity] == element {
		delete(c.bySource, identity)
	}
	for _, s := range entry.copies {
		if identity := identityOf(s); c.bySource[identity] == element {
			delete(c.bySource, identity)
		}
	}
}

// holds reports whether raw is, byte for byte and by identity, an encoding this cache handed out and still keeps.
func (c *quotedStringCache) holds(raw []byte) bool {
	if len(raw) == 0 {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	element, ok := c.byData[&raw[0]]
	return ok && len(element.Value.(*quotedString).quoted) == len(raw)
}

// requestBody is a request body held as the segments it is made of, so that sending it does not first copy a long conversation into one buffer. The segments are never modified.
type requestBody struct {
	segments [][]byte
	size     int
}

func (b *requestBody) add(segment []byte) {
	b.segments = append(b.segments, segment)
	b.size += len(segment)
}

// Bytes returns the whole body in one buffer.
func (b *requestBody) Bytes() []byte {
	if len(b.segments) == 1 {
		return b.segments[0]
	}
	return bytes.Join(b.segments, nil)
}

// reader returns a reader of the body from its start. A body of one segment is a *bytes.Reader, which net/http sends in the same write as the request headers; only a body of several segments needs its own reader.
func (b *requestBody) reader() io.Reader {
	if len(b.segments) == 1 {
		return bytes.NewReader(b.segments[0])
	}
	return &requestBodyReader{segments: b.segments}
}

// prepare gives a request built from reader the length of the body and a way to resend it after a redirect, which net/http derives itself only for a *bytes.Reader.
func (b *requestBody) prepare(request *http.Request) {
	if len(b.segments) == 1 {
		return
	}
	request.ContentLength = int64(b.size)
	request.GetBody = func() (io.ReadCloser, error) { return &requestBodyReader{segments: b.segments}, nil }
}

// requestBodyReader reads a requestBody. WriteTo lets io.Copy hand each segment to the connection without an intermediate copy.
type requestBodyReader struct {
	segments [][]byte
	index    int
	offset   int
}

// Close does nothing. It makes the reader an io.ReadCloser, so http.NewRequest uses it as the body and the transport hands it to idleTimeoutConn.ReadFrom unwrapped.
func (r *requestBodyReader) Close() error { return nil }

func (r *requestBodyReader) Read(p []byte) (int, error) {
	n := 0
	for r.index < len(r.segments) && n < len(p) {
		copied := copy(p[n:], r.segments[r.index][r.offset:])
		n += copied
		r.offset += copied
		if r.offset == len(r.segments[r.index]) {
			r.index++
			r.offset = 0
		}
	}
	if n == 0 && len(p) > 0 {
		return 0, io.EOF
	}
	return n, nil
}

func (r *requestBodyReader) WriteTo(w io.Writer) (int64, error) {
	var total int64
	for r.index < len(r.segments) {
		n, err := w.Write(r.segments[r.index][r.offset:])
		total += int64(n)
		r.offset += n
		if err != nil {
			return total, err
		}
		r.index++
		r.offset = 0
	}
	return total, nil
}

// spliceToken is the JSON string that stands for the index-th large string; the closing quote keeps index 1 from matching index 10.
func spliceToken(nonce string, index int) string {
	return `"` + nonce + "-" + strconv.Itoa(index) + `"`
}

func newSpliceNonce() string {
	var raw [16]byte
	if _, err := rand.Read(raw[:]); err != nil {
		panic("ai: random source failed: " + err.Error())
	}
	return "pig-splice-" + hex.EncodeToString(raw[:])
}

// quoteScratch holds the buffers quoteValidText encodes into before it copies the encoding out at its exact length: a cached encoding lives as
// long as the conversation holds its text, so it holds no spare room.
var quoteScratch sync.Pool

// maxPooledQuoteScratch bounds the buffer kept between encodings (golang/go#23199); a longer text encodes into a buffer that is dropped.
// pig additive (D112): see requestSpliceMinBytes.
const maxPooledQuoteScratch = 256 << 10

// quoteValidText is marshalRequestBody(s) for a string that is UTF-8: JSON.stringify's text, with every character but the quote, the backslash
// and the C0 controls as it is. The result is a new slice of exactly its length.
func quoteValidText(s string) []byte {
	buffer, _ := quoteScratch.Get().(*[]byte)
	if buffer == nil {
		buffer = new([]byte)
	}
	encoded := jsparity.AppendString((*buffer)[:0], s)
	quoted := bytes.Clone(encoded)
	if cap(encoded) <= maxPooledQuoteScratch {
		*buffer = encoded[:0]
		quoteScratch.Put(buffer)
	}
	return quoted
}

// hasLineSeparator reports whether the JSON text holds U+2028 or U+2029, which JSON.stringify writes as they are and encoding/json escapes.
func hasLineSeparator(quoted []byte) bool {
	for rest := quoted; ; {
		at := bytes.IndexByte(rest, 0xe2)
		if at < 0 || at+2 >= len(rest) {
			return false
		}
		if rest[at+1] == 0x80 && (rest[at+2] == 0xa8 || rest[at+2] == 0xa9) {
			return true
		}
		rest = rest[at+1:]
	}
}

// QuotedPlainText returns the JSON encoding, quotes included, of a text that the session's entries, the request and a tool's structured content
// all write: the bytes JSON.stringify writes and encoding/json writes with HTML escaping off, which differ only for U+2028 and U+2029 and for
// text that is not UTF-8. It is the encoding the request cache keeps, made at the first ask and found again by the text's identity, so a tool
// that hands its result to the agent asks for it once and the session entry and the request that follow find it made. It reports false for a
// text shorter than requestSpliceMinBytes and for one of the two kinds that differ. The slice is the cache's own: it must not be written to, and it
// has no spare room to append into.
// pig additive (D112): see requestSpliceMinBytes.
func QuotedPlainText(text string) ([]byte, bool) { return requestStrings.quotePlain(text) }

// replacementCharacter is U+FFFD as encoding/json writes it for an ill-formed byte. A request body that holds it is encoded again by the
// JSON.stringify encoder, which writes a lone UTF-16 surrogate as its escape (jsstring.MarshalKeepingSurrogates states the rule).
var replacementCharacter = []byte("\uFFFD")

// A request re-sends the whole conversation, and a message that is already in it does not change: a session of N turns encoded N(N+1)/2 messages. The encoder takes each small finalized message's encoding from this cache and writes a token where the message goes; the body is spliced from the cached bytes (stringSplice.join) and is the bytes marshalRequestBody gives the request.
//
// A message is looked up by what is encoded, not by where it came from: its key is a canonical record of every value of the converted message that its encoding reads (messageKey), so a message the conversion changed for any reason (the model, the API's compat flags, a cache_control position, thinking or redaction rules, a transform, a payload hook) has another key, and a cached encoding is served only to a message with the same key bytes. An entry keeps its key and a hit compares it byte for byte, so a hash collision costs an encoding and never serves another message's bytes.
// pig additive (D112): Pi serializes the whole request on every send; caching an encoding is a Go CPU choice and the body is unchanged.
const (
	// requestMessageMaxKeyBytes bounds the message that is cached: one that holds a large string is left to the string cache, which keys the string and not the message, so a tool result of megabytes is held once.
	requestMessageMaxKeyBytes = requestSpliceMinBytes
	// requestMessageCacheBytes bounds the bytes the message cache retains: each entry's key and its encoding.
	requestMessageCacheBytes = 32 << 20
	// requestMessageKeepRequests is how many request builds an entry outlives unused. Messages the last builds did not send belong to a history that a compaction, /new, /resume or branch switch left behind; the bound is larger than the string cache's because a message is cheap to keep and many subagents may alternate.
	requestMessageKeepRequests = 8
)

type encodedMessage struct {
	hash    uint64
	key     []byte
	encoded []byte
	// gen is the request build that last used the entry.
	gen uint64
}

func (entry *encodedMessage) size() int { return len(entry.key) + len(entry.encoded) }

// encodedMessageCache remembers the JSON encoding of finalized request messages by their key.
type encodedMessageCache struct {
	seed    maphash.Seed
	limit   int
	mu      sync.Mutex
	entries map[uint64]*list.Element
	recency list.List // front is the most recently used *encodedMessage
	held    int
	gen     uint64
	// misses counts the messages that were encoded, hits those found.
	misses, hits int
}

func newEncodedMessageCache(limit int) *encodedMessageCache {
	return &encodedMessageCache{seed: maphash.MakeSeed(), limit: limit, entries: map[uint64]*list.Element{}}
}

// beginRequest starts a request build: it forgets the entries that the last requestMessageKeepRequests builds did not use. They are at the back of recency, so it removes only them.
func (c *encodedMessageCache) beginRequest() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.gen++
	for back := c.recency.Back(); back != nil && back.Value.(*encodedMessage).gen+requestMessageKeepRequests < c.gen; back = c.recency.Back() {
		c.forget(back)
	}
}

// lookup returns the encoding of the message with this key, or nil.
func (c *encodedMessageCache) lookup(hash uint64, key []byte) []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	element, ok := c.entries[hash]
	if !ok {
		return nil
	}
	entry := element.Value.(*encodedMessage)
	if !bytes.Equal(entry.key, key) {
		return nil
	}
	c.recency.MoveToFront(element)
	entry.gen = c.gen
	c.hits++
	return entry.encoded
}

// store keeps the encoding of the message with this key. It keeps its own copy of key, which the caller reuses.
func (c *encodedMessageCache) store(hash uint64, key, encoded []byte) {
	entry := &encodedMessage{hash: hash, key: bytes.Clone(key), encoded: encoded}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.misses++
	if previous, ok := c.entries[hash]; ok {
		c.forget(previous)
	}
	entry.gen = c.gen
	c.entries[hash] = c.recency.PushFront(entry)
	c.held += entry.size()
	for c.held > c.limit && c.recency.Len() > 1 {
		c.forget(c.recency.Back())
	}
}

func (c *encodedMessageCache) forget(element *list.Element) {
	entry := c.recency.Remove(element).(*encodedMessage)
	delete(c.entries, entry.hash)
	c.held -= entry.size()
}

// release forgets every entry.
func (c *encodedMessageCache) release() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = map[uint64]*list.Element{}
	c.recency.Init()
	c.held = 0
}

// messageKey is the canonical record of a converted message: every value its encoding reads, each with a tag and, for text, its length, so two messages that differ in any value, or in where a value ends, have different records. A value the record does not know how to write (a type the converter does not produce, such as a payload hook's own) makes the message uncacheable, never keyed by less than it holds. Strings are copied, not referred to: a map or slice the caller owns may change after the record is made.
type messageKey struct {
	buf []byte
	// over is set when the record outgrew requestMessageMaxKeyBytes, and nothing more is written.
	over bool
	// keys is the stack of map member names being sorted, so a map of members is written in one order whatever its iteration order.
	keys []string
}

// reset empties the record for the next message.
func (k *messageKey) reset() {
	k.buf = k.buf[:0]
	k.over = false
	k.keys = k.keys[:0]
}

// ok reports whether the record is whole: it did not outgrow its bound.
func (k *messageKey) ok() bool { return !k.over }

const (
	keyNil byte = iota + 1
	keyString
	keyBool
	keyFloat
	keyInt
	keyRaw
	keyObject
	keyArray
	keyAbsent
	keyPresent
	keyBlocks
	keyParts
)

// tag, uvarint, text and raw are not inlined: the record writers call them at some hundred sites, and inlined each call site carried its own bounds check and append growth, which made the writers about 45 KB of the stripped binary (the size gate, test/perfgate) for a record whose cost is dwarfed by an encode.
//
//go:noinline
func (k *messageKey) tag(tag byte) {
	if !k.over {
		k.buf = append(k.buf, tag)
	}
}

//go:noinline
func (k *messageKey) uvarint(n uint64) {
	if !k.over {
		k.buf = binary.AppendUvarint(k.buf, n)
	}
}

// text writes s, which is any string of the message.
//
//go:noinline
func (k *messageKey) text(s string) {
	if k.over {
		return
	}
	if len(k.buf)+len(s) > requestMessageMaxKeyBytes {
		k.over = true
		return
	}
	k.buf = binary.AppendUvarint(k.buf, uint64(len(s)))
	k.buf = append(k.buf, s...)
}

//go:noinline
func (k *messageKey) raw(raw []byte) {
	if k.over {
		return
	}
	if len(k.buf)+len(raw) > requestMessageMaxKeyBytes {
		k.over = true
		return
	}
	k.buf = binary.AppendUvarint(k.buf, uint64(len(raw)))
	k.buf = append(k.buf, raw...)
}

func (k *messageKey) boolean(b bool) {
	if b {
		k.tag(1)
	} else {
		k.tag(0)
	}
}

// present writes whether a pointer or a slice is nil, which the encoding tells apart.
func (k *messageKey) present(is bool) {
	if is {
		k.tag(keyPresent)
	} else {
		k.tag(keyAbsent)
	}
}

func (k *messageKey) optionalBool(b *bool) {
	k.present(b != nil)
	if b != nil {
		k.boolean(*b)
	}
}

func (k *messageKey) optionalText(s *string) {
	k.present(s != nil)
	if s != nil {
		k.text(*s)
	}
}

// length writes the length of a slice, and whether it is nil.
func (k *messageKey) length(n int, isNil bool) {
	k.present(!isNil)
	k.uvarint(uint64(n))
}

// order writes the recorded member order of a schema, whose objects the encoding writes in it.
func (k *messageKey) order(order schemaObjectOrder) {
	k.present(order != nil)
	if order == nil {
		return
	}
	paths := slices.Sorted(func(yield func(string) bool) {
		for path := range order {
			if !yield(path) {
				return
			}
		}
	})
	k.uvarint(uint64(len(paths)))
	for _, path := range paths {
		k.text(path)
		k.length(len(order[path]), order[path] == nil)
		for _, member := range order[path] {
			k.text(member)
		}
	}
}

// object writes the members of a decoded JSON object in the order of their names.
func (k *messageKey) object(members map[string]any) bool {
	k.present(members != nil)
	if members == nil {
		return true
	}
	k.uvarint(uint64(len(members)))
	at := len(k.keys)
	for name := range members {
		k.keys = append(k.keys, name)
	}
	names := k.keys[at:]
	slices.Sort(names)
	for _, name := range names {
		if k.over {
			break
		}
		k.text(name)
		// A nested object sorts its own names above this one's, which stay in place below it.
		if !k.json(members[name]) {
			k.keys = k.keys[:at]
			return false
		}
	}
	k.keys = k.keys[:at]
	return true
}

// json writes a value of the decoded JSON kinds. It reports false for any other, which the message's encoding may read in ways the record does not.
func (k *messageKey) json(value any) bool {
	switch value := value.(type) {
	case nil:
		k.tag(keyNil)
	case string:
		k.tag(keyString)
		k.text(value)
	case bool:
		k.tag(keyBool)
		k.boolean(value)
	case float64:
		k.tag(keyFloat)
		k.uvarint(math.Float64bits(value))
	case int:
		k.tag(keyInt)
		k.uvarint(uint64(value))
	case json.RawMessage:
		k.tag(keyRaw)
		k.present(value != nil)
		k.raw(value)
	case map[string]any:
		k.tag(keyObject)
		return k.object(value)
	case []any:
		k.tag(keyArray)
		k.length(len(value), value == nil)
		for _, element := range value {
			if k.over {
				break
			}
			if !k.json(element) {
				return false
			}
		}
	default:
		return false
	}
	return true
}

// stringSplice lets any provider payload keep the encoding of its large strings across requests. rewrite copies the payload with each large string replaced by a token string; the provider marshals that small payload as it marshals the real one, and join puts each string's cached encoding where its token landed. The body is the bytes marshalRequestBody gives the real payload. pig additive (D112): see requestSpliceMinBytes.
type stringSplice struct {
	cache  *quotedStringCache
	nonce  string
	quoted [][]byte
	// tokenText is where the encoder's token is written.
	tokenText []byte
	// key and scratch are the message record and the encode buffer that tokenMessage reuses for each message.
	key     messageKey
	scratch bytes.Buffer
	// walking holds the pointers, maps and slices the walk is inside, so a payload that refers to itself is left as it is below the repeat. It lives in walkingBuf until a payload nests deeper, so an ordinary payload allocates nothing for it.
	walking    []walkedValue
	walkingBuf [walkingInline]walkedValue
	// encoding is what encode keeps with the splice from one request to the next (spliceEncoding).
	encoding spliceEncoding
}

// walkingInline is the nesting depth that needs no allocation; a deeper payload grows the slice.
const walkingInline = 16

// walkedValue identifies a pointer, map or slice by its address and type (and a slice by its length, which tells a slice from the longer one it starts).
type walkedValue struct {
	typ  reflect.Type
	data uintptr
	len  int
}

var (
	stringType     = reflect.TypeOf((*string)(nil)).Elem()
	rawMessageType = reflect.TypeOf((*json.RawMessage)(nil)).

		// requestStringReadTag marks a field whose strings the provider reads when it marshals, which a token would change: the anthropic-beta header is built from the request's betas.
		Elem()
)

const requestStringReadTag = "requestsplice"

// requestStringCarrier marks a type with its own MarshalJSON that writes each string field as the JSON string of that field, unread and unchanged, so a token stands in for the string. A marshaler without the mark is left alone: its strings are encoded by it each time.
type requestStringCarrier interface{ carriesRequestStrings() }

// requestStringEncoder marks a payload type that writes every plain string in it as one JSON string, with no struct tag option (",string" or "format") that writes it in another form. The encoder can then write the token of a large string itself (stringSplice.encode) and the payload is not copied with the tokens in it. A payload without the mark is copied.
type requestStringEncoder interface{ encodesRequestStrings() }

var (
	marshalerTypes = []reflect.Type{reflect.TypeOf((*json.Marshaler)(nil)).Elem(), reflect.TypeOf((*encoding.TextMarshaler)(nil)).Elem()}
	carrierType    = reflect.TypeOf((*requestStringCarrier)(nil)).Elem()
	walkPlans      sync.Map // reflect.Type -> *walkPlan
)

// walkPlan is what the walk needs to know about a type: whether it can be left unvisited, and which fields of a struct it visits.
type walkPlan struct {
	// skip is set for a type that writes itself with a marshaler that does not carry its strings through, and for a type that holds no string the walk replaces, no raw message and no interface, however its values are filled.
	skip   bool
	opaque bool
	fields []int
}

// planOf is the walk plan of t, computed once per type.
func planOf(t reflect.Type) *walkPlan {
	if known, ok := walkPlans.Load(t); ok {
		return known.(*walkPlan)
	}
	plan := &walkPlan{opaque: opaque(t)}
	// A raw message is a marshaler, and the walk replaces it whole when the cache wrote it, so it is never skipped.
	plan.skip = plan.opaque && t != rawMessageType
	if t.Kind() == reflect.Struct && !plan.opaque {
		{
			port120N1 := t.NumField()
			for port120I2 := port120N1; port120I2 > 0; port120I2-- {
				i := port120N1 - port120I2
				field := t.Field(i)
				if field.IsExported() && field.Tag.Get(requestStringReadTag) == "" && !inert(field.Type) {
					plan.fields = append(plan.fields, i)
				}
			}
		}

	}
	plan.skip = plan.skip || (t != rawMessageType && inert(t))
	walkPlans.Store(t, plan)
	return plan
}

// inert reports whether no value of t can hold what the walk replaces: a string of the plain string type, a raw message or an interface value, reached through the fields the walk visits.
func inert(t reflect.Type) bool {
	seen := map[reflect.Type]bool{}
	var reaches func(reflect.Type) bool
	reaches = func(t reflect.Type) bool {
		if seen[t] {
			return false
		}
		seen[t] = true
		if t == rawMessageType || t == stringType || t.Kind() == reflect.Interface {
			return true
		}
		if opaque(t) {
			return false
		}
		switch t.Kind() {
		case reflect.Pointer, reflect.Slice, reflect.Array:
			if t.Kind() != reflect.Pointer && t.Elem().Kind() == reflect.Uint8 {
				return false
			}
			return reaches(t.Elem())
		case reflect.Map:
			return reaches(t.Elem())
		case reflect.Struct:
			for _, field := range compat.TypeFields(t) {
				if field.IsExported() && field.Tag.Get(requestStringReadTag) == "" && reaches(field.Type) {
					return true
				}
			}
		}
		return false
	}
	return !reaches(t)
}

// opaque reports whether t writes itself with a marshaler that does not carry its strings through.
func opaque(t reflect.Type) bool {
	pointer := reflect.PointerTo(t)
	result := false
	for _, marshaler := range marshalerTypes {
		if t.Implements(marshaler) || pointer.Implements(marshaler) {
			result = !t.Implements(carrierType) && !pointer.Implements(carrierType)
		}
	}
	return result
}

// marshalSpliced is marshal(payload) with the encoding of each large string in the payload taken from cache; a nil cache takes none. marshal must write the payload as marshalRequestBody does and must carry a string through without reading it. A payload whose skeleton does not hold every token as a whole JSON string is marshalled as it is, so a marshaler that rewrites a string costs the cache and never changes the body.
// The splice that does the work is the one the last successful request left (acquireSplice); a request that fails, or panics, drops it instead of keeping it.
func marshalSpliced(payload any, cache *quotedStringCache, marshal func(any) ([]byte, error)) (*requestBody, error) {
	if cache != nil {
		cache.beginRequest()
		if cache.messages != nil {
			cache.messages.beginRequest()
		}
	}
	splice := acquireSplice(cache)
	body, err := splice.marshal(payload, marshal)
	if err == nil {
		releaseSplice(splice)
	}
	return body, err
}

// marshal is marshalSpliced on the splice acquireSplice returned.
func (splice *stringSplice) marshal(payload any, marshal func(any) ([]byte, error)) (*requestBody, error) {
	cache := splice.cache
	if cache != nil {
		// The list of encodings is the splice's own from the last request, emptied by releaseSplice, and holds as many as the last request's.
		if tokens := cache.tokens.Load(); int64(cap(splice.quoted)) < tokens {
			splice.quoted = make([][]byte, 0, tokens)
		}
		defer func() { cache.tokens.Store(int64(len(splice.quoted))) }()
	}
	// The encoder that can write a token where it meets a large string does so without copying the payload; any other marshaler is given a copy of the payload that holds the tokens.
	skeleton, tokened, err := splice.encode(payload, marshal)
	if err != nil {
		return nil, err
	}
	if !tokened {
		var changed bool
		var rewritten any
		if rewritten, changed = splice.tokens(payload); changed {
			if skeleton, err = marshal(rewritten); err != nil {
				return nil, err
			}
		}
		tokened = changed
	}
	if tokened {
		if len(splice.quoted) == 0 {
			// The skeleton is the whole body.
			return &requestBody{segments: [][]byte{skeleton}, size: len(skeleton)}, nil
		}
		if body, ok := splice.join(skeleton); ok {
			return body, nil
		}
	}
	whole, err := marshal(payload)
	if err != nil {
		return nil, err
	}
	return &requestBody{segments: [][]byte{whole}, size: len(whole)}, nil
}

// tokens is payload with each large string replaced by its token, and whether any was.
func (s *stringSplice) tokens(payload any) (any, bool) {
	if s.cache == nil {
		return payload, false
	}
	rewritten, changed := s.rewrite(reflect.ValueOf(payload))
	if !changed {
		return payload, false
	}
	return rewritten.Interface(), true
}

// rewrite returns v with each large string replaced by its token and whether any was. Only a value that holds one is copied, along the path to it; the payload itself is never written to.
func (s *stringSplice) rewrite(v reflect.Value) (reflect.Value, bool) {
	// A payload that refers to itself through a pointer, map or slice is left as it is at the repeat, so the marshaler reports the cycle as it does for any payload instead of the walk exhausting the stack.
	switch v.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice:
		if !v.IsNil() {
			key := walkedValue{typ: v.Type(), data: v.Pointer()}
			if v.Kind() == reflect.Slice {
				key.len = v.Len()
			}
			if slices.Contains(s.walking, key) {
				return v, false
			}
			if s.walking == nil {
				s.walking = s.walkingBuf[:0]
			}
			s.walking = append(s.walking, key)
			defer func() { s.walking = s.walking[:len(s.walking)-1] }()
		}
	}
	if v.Type() == rawMessageType {
		// A converter wrote this raw JSON string from the cache, so its token stands for it.
		raw := v.Bytes()
		if !s.cache.holds(raw) {
			return v, false
		}
		token := spliceToken(s.nonce, len(s.quoted))
		s.quoted = append(s.quoted, raw)
		return reflect.ValueOf(json.RawMessage(token)), true
	}
	var plan *walkPlan
	if v.Kind() != reflect.String {
		if plan = planOf(v.Type()); plan.skip && v.Kind() != reflect.Interface {
			return v, false
		}
	}
	switch v.Kind() {
	case reflect.String:
		if v.Type() != stringType || v.Len() < requestSpliceMinBytes {
			return v, false
		}
		quoted, ok := s.cache.quoteValid(v.String())
		if !ok {
			return v, false
		}
		token := spliceToken(s.nonce, len(s.quoted))
		s.quoted = append(s.quoted, quoted)
		return reflect.ValueOf(token[1 : len(token)-1]), true
	case reflect.Interface:
		if v.IsNil() {
			return v, false
		}
		inner, changed := s.rewrite(v.Elem())
		if !changed {
			return v, false
		}
		wrapped := reflect.New(v.Type()).Elem()
		wrapped.Set(inner)
		return wrapped, true
	case reflect.Pointer:
		if v.IsNil() {
			return v, false
		}
		inner, changed := s.rewrite(v.Elem())
		if !changed {
			return v, false
		}
		copied := reflect.New(v.Type().Elem())
		copied.Elem().Set(inner)
		return copied, true
	case reflect.Struct:
		var copied reflect.Value
		for _, i := range plan.fields {
			field, changed := s.rewrite(v.Field(i))
			if !changed {
				continue
			}
			if !copied.IsValid() {
				copied = reflect.New(v.Type()).Elem()
				copied.Set(v)
			}
			copied.Field(i).Set(field)
		}
		if !copied.IsValid() {
			return v, false
		}
		return copied, true
	case reflect.Slice, reflect.Array:
		if v.Kind() == reflect.Slice && v.IsNil() || v.Type().Elem().Kind() == reflect.Uint8 || v.Type().Elem().Kind() != reflect.Interface && planOf(v.Type().Elem()).skip {
			return v, false
		}
		var copied reflect.Value
		{
			port120N3 := v.Len()
			for port120I4 := port120N3; port120I4 > 0; port120I4-- {
				i := port120N3 - port120I4
				element, changed := s.rewrite(v.Index(i))
				if !changed {
					continue
				}
				if !copied.IsValid() {
					if v.Kind() == reflect.Slice {
						copied = reflect.MakeSlice(v.Type(), v.Len(), v.Len())
					} else {
						copied = reflect.New(v.Type()).Elem()
					}
					reflect.Copy(copied, v)
				}
				copied.Index(i).Set(element)
			}
		}

		if !copied.IsValid() {
			return v, false
		}
		return copied, true
	case reflect.Map:
		if v.IsNil() {
			return v, false
		}
		var copied reflect.Value
		for iterator := v.MapRange(); iterator.Next(); {
			element, changed := s.rewrite(iterator.Value())
			if !changed {
				continue
			}
			if !copied.IsValid() {
				copied = reflect.MakeMapWithSize(v.Type(), v.Len())
				for all := v.MapRange(); all.Next(); {
					copied.SetMapIndex(all.Key(), all.Value())
				}
			}
			copied.SetMapIndex(iterator.Key(), element)
		}
		if !copied.IsValid() {
			return v, false
		}
		return copied, true
	}
	return v, false
}

// join builds the body from the marshalled skeleton, or reports false when a token is not a whole JSON string of the skeleton.
func (s *stringSplice) join(skeleton []byte) (*requestBody, bool) {
	body := &requestBody{segments: make([][]byte, 0, allocsize.Add(allocsize.Mul(2, len(s.quoted)), 1))}
	rest := skeleton
	nonce := []byte(s.nonce)
	for {
		at := bytes.Index(rest, nonce)
		if at < 0 {
			break
		}
		start := at - 1
		digits := at + len(s.nonce) + 1
		if start < 0 || rest[start] != '"' || digits > len(rest) || rest[digits-1] != '-' {
			return nil, false
		}
		end := digits
		for end < len(rest) && rest[end] >= '0' && rest[end] <= '9' {
			end++
		}
		index, err := strconv.Atoi(string(rest[digits:end]))
		if err != nil || index >= len(s.quoted) || end >= len(rest) || rest[end] != '"' {
			return nil, false
		}
		body.add(rest[:start])
		body.add(s.quoted[index])
		rest = rest[end+1:]
	}
	body.add(rest)
	if body.size <= requestSpliceMinBytes && len(body.segments) > 1 {
		// A body of one segment goes out in the same write as the request headers (requestBody.reader); a short body of cached messages must too. Sent apart, a server that answers without reading the body closes on unread request bytes, and the client reads a connection reset where Pi's fetch reads the server's own end of the stream.
		whole := body.Bytes()
		body = &requestBody{segments: [][]byte{whole}, size: len(whole)}
	}
	return body, true
}

// checkRequestBody validates the JSON body a provider is about to send against the API's message contract. It does nothing outside a test binary or a requestvalidity-tagged build.
func checkRequestBody(ctx context.Context, api API, body []byte) {
	if !requestvalidity.Enabled() {
		return
	}
	requestvalidity.Enforce(ctx, string(api), requestvalidity.CheckBody(string(api), body))
}

// checkAnthropicPayload is checkRequestBody for an Anthropic request payload that is not yet encoded; it encodes it only when the check runs.
func checkAnthropicPayload(ctx context.Context, api API, payload any) {
	if !requestvalidity.Enabled() {
		return
	}
	if body, _, err := anthropicWireBody(payload); err == nil {
		checkRequestBody(ctx, api, body)
	}
}

// checkRequestSegments is checkRequestBody for a body held in segments; it joins them only when the check runs.
func checkRequestSegments(ctx context.Context, api API, body *requestBody) {
	if !requestvalidity.Enabled() {
		return
	}
	checkRequestBody(ctx, api, body.Bytes())
}

// checkTranscriptFlow validates the transcript a provider receives, after transformMessages, against Pi's tool-flow contract. Faux providers and pi-messages never serialize a provider body, so this is the check they get. Real providers get it too, before their converter runs.
func checkTranscriptFlow(ctx context.Context, transcript TranscriptContext) {
	if !requestvalidity.Enabled() || transcript.err != nil {
		return
	}
	model := &Model{Input: []string{"text", "image"}}
	messages := TransformMessages(slices.Clone(transcript.messages), model, nil)
	turns := make([]requestvalidity.Turn, 0, len(messages))
	for _, message := range messages {
		switch message := message.(type) {
		case SystemMessage:
			turns = append(turns, requestvalidity.Turn{Role: "system"})
		case UserMessage:
			turns = append(turns, requestvalidity.Turn{Role: "user"})
		case AssistantMessage:
			turn := requestvalidity.Turn{Role: "assistant"}
			for _, block := range message.Content {
				if call, ok := block.(ToolCall); ok {
					turn.Calls = append(turn.Calls, call.ID)
				}
			}
			turns = append(turns, turn)
		case ToolResultMessage:
			turns = append(turns, requestvalidity.Turn{Role: "tool", Results: []string{message.ToolCallID}})
		}
	}
	requestvalidity.Enforce(ctx, "transcript", requestvalidity.Transcript.Check(turns))
}
