package ai

import (
	"bytes"
	"container/list"
	"encoding/json"
	"errors"
	"fmt"
	sdkjson "github.com/MichaelKinsy/PiG/extensions/sdk/json"
	"github.com/MichaelKinsy/PiG/internal/chord/chordjson"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonopts"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/orderedjson"
	"github.com/MichaelKinsy/PiG/internal/sortx"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	port120iter "github.com/MichaelKinsy/PiG/internal/stdlib/iter"
	"github.com/MichaelKinsy/PiG/internal/stdlib/jsontext"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/schema"
	"github.com/MichaelKinsy/PiG/schema/formats"
	"math"
	"math/big"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"time"
)

// This file ports packages/ai/src/api/constrained-sampling.ts: the provider-side
// constrained tool sampling helpers (JSON-schema strict mode and Lark/regex
// grammar tools). The functions are consumed by the OpenAI completions and
// responses request builders and stream parsers.

// grammarConstrainedSampling is a resolved grammar request for one tool.
// Mirrors upstream GrammarConstrainedSampling.
type grammarConstrainedSampling struct {
	Format        string // "lark" | "regex"
	Definition    string
	InputProperty string
}

// grammarToolInputJSONBuffer accumulates a grammar tool's streamed string input
// and reconstructs it as monotonic JSON-argument deltas. Mirrors upstream
// GrammarToolInputJsonBuffer. It is used through a pointer: the input is a
// growing buffer, so a delta costs time linear in itself, never in the input
// so far.
type grammarToolInputJSONBuffer struct {
	input   strings.Builder
	Started bool
	Closed  bool
}

// Input is the input streamed so far.
func (buffer *grammarToolInputJSONBuffer) Input() string { return buffer.input.String() }

// jsonStringJS encodes s the way JavaScript's JSON.stringify does: without Go's
// default HTML escaping of <, >, & and with U+2028 and U+2029 written raw: so
// reconstructed grammar deltas are byte-faithful to upstream.
func jsonStringJS(s string) string {
	// Encoding a string never fails.
	encoded, _ := jsstring.MarshalJSON(s)
	return string(encoded)
}

// getGrammarToolInput extracts the string input argument for a grammar tool
// call. Mirrors upstream getGrammarToolInput.
func getGrammarToolInput(toolName string, arguments map[string]any, inputProperty string) (string, error) {
	input, ok := arguments[inputProperty].(string)
	if !ok {
		return "", fmt.Errorf("Grammar tool call \"%s\" requires argument \"%s\" to be a string.", toolName, inputProperty)
	}
	return input, nil
}

// appendGrammarToolInputJSONDelta appends inputDelta to a streaming grammar tool input and returns the matching piece of its JSON
// arguments text (ok=false means "no delta", upstream's undefined, for an empty delta). It costs time linear in the delta, never
// in the input so far. Mirrors upstream appendGrammarToolInputJsonDelta.
func appendGrammarToolInputJSONDelta(buffer *grammarToolInputJSONBuffer, inputProperty, inputDelta string) (string, bool, error) {
	if buffer.Closed {
		return "", false, fmt.Errorf("grammar tool input for property \"%s\" changed after it was closed", inputProperty)
	}
	if inputDelta == "" {
		return "", false, nil
	}
	buffer.input.WriteString(inputDelta)
	// JSON.stringify(inputDelta).slice(1, -1): the escaped body without quotes.
	encoded := jsonStringJS(inputDelta)
	return grammarToolInputJSONStart(buffer, inputProperty) + encoded[1:len(encoded)-1], true, nil
}

// closeGrammarToolInputJSON closes a streaming grammar tool input and returns the rest of its JSON arguments text. finalInput is
// the complete input when the provider sends one (nil when it does not); it must continue the input streamed so far. Closing again
// with the same input returns no delta. Mirrors upstream closeGrammarToolInputJson.
func closeGrammarToolInputJSON(buffer *grammarToolInputJSONBuffer, inputProperty string, finalInput *string) (string, bool, error) {
	if buffer.Closed {
		if finalInput == nil || *finalInput == buffer.Input() {
			return "", false, nil
		}
		return "", false, fmt.Errorf("grammar tool input for property \"%s\" changed after it was closed", inputProperty)
	}
	rest := ""
	if finalInput != nil {
		current := buffer.Input()
		if !strings.HasPrefix(*finalInput, current) {
			return "", false, fmt.Errorf("grammar tool input for property \"%s\" changed non-monotonically", inputProperty)
		}
		rest = (*finalInput)[len(current):]
		buffer.input.WriteString(rest)
	}
	buffer.Closed = true
	encoded := jsonStringJS(rest)
	return grammarToolInputJSONStart(buffer, inputProperty) + encoded[1:len(encoded)-1] + `"}`, true, nil
}

// grammarToolInputJSONStart is the opening of the JSON arguments text, once.
func grammarToolInputJSONStart(buffer *grammarToolInputJSONBuffer, inputProperty string) string {
	if buffer.Started {
		return ""
	}
	buffer.Started = true
	return "{" + jsonStringJS(inputProperty) + `:"`
}

// inferGrammarInputProperty resolves the single required string property that
// carries a grammar tool's input. Mirrors upstream inferGrammarInputProperty.
func inferGrammarInputProperty(tool ToolSchema) (string, error) {
	if t, _ := tool.Parameters["type"].(string); t != "object" {
		return "", fmt.Errorf("grammar constrained sampling requires an object parameter schema")
	}
	required := toStringSlice(tool.Parameters["required"])
	if len(required) != 1 {
		return "", fmt.Errorf("grammar constrained sampling requires exactly one required string property")
	}
	inputProperty := required[0]

	properties, _ := tool.Parameters["properties"].(map[string]any)
	prop, ok := properties[inputProperty].(map[string]any)
	if !ok {
		return "", fmt.Errorf("grammar constrained sampling requires a properties entry for %s", inputProperty)
	}
	if pt, _ := prop["type"].(string); pt != "string" {
		return "", fmt.Errorf("grammar constrained sampling property %s must have type string", inputProperty)
	}
	return inputProperty, nil
}

// toStringSlice returns v as a []string when it is a JSON array of strings
// ([]any of strings or []string); otherwise nil. Upstream requires
// Array.isArray && every element a string; a non-array or mixed array yields an
// empty result that fails the length check.
func toStringSlice(v any) []string {
	switch arr := v.(type) {
	case []string:
		return arr
	case []any:
		out := make([]string, 0, len(arr))
		for _, e := range arr {
			s, ok := e.(string)
			if !ok {
				return nil
			}
			out = append(out, s)
		}
		return out
	default:
		return nil
	}
}

// UnsupportedStrictSchemaKeywordCheck reports whether a provider's strict mode rejects a schema keyword with this
// value. Mirrors upstream UnsupportedStrictSchemaKeywordCheck.
type UnsupportedStrictSchemaKeywordCheck func(key string, value any) bool

// unsupportedStrictJSONSchemaError identifies schemas that cannot be converted
// without changing their accepted language.
type unsupportedStrictJSONSchemaError struct {
	reason string
}

func (err unsupportedStrictJSONSchemaError) Error() string { return err.reason }

var unsupportedStrictSchemaKeys = []string{
	"$ref", "$defs", "definitions", "allOf", "oneOf", "patternProperties",
	"dependentSchemas", "dependencies", "unevaluatedProperties", "propertyNames",
	"contains", "prefixItems", "not", "if", "then", "else",
}

func strictSchemaError(reason string) error {
	return unsupportedStrictJSONSchemaError{reason: reason}
}

// schemaTypeIncludes is `types.includes(name)` over constrained-sampling.ts's type list: a string type is a one-element list, an array is searched as written (non-string elements do not hide a match), anything else is empty.
func schemaTypeIncludes(schemaType any, name string) bool {
	switch typed := schemaType.(type) {
	case string:
		return typed == name
	case []any:
		return slices.Contains(typed, any(name))
	case []string:
		return slices.Contains(typed, name)
	default:
		return false
	}
}

func isStructuredJSONSchema(schema any) bool {
	object, ok := schema.(map[string]any)
	if !ok {
		return false
	}
	// `schema.properties !== undefined`: an explicit null counts.
	return schemaTypeIncludes(object["type"], "object") || schemaTypeIncludes(object["type"], "array") || hasJSONSchemaKey(object, "properties") || hasJSONSchemaKey(object, "items")
}

func jsonSchemaAllowsNull(schema any) bool {
	object, ok := schema.(map[string]any)
	if !ok {
		return false
	}
	if schemaTypeIncludes(object["type"], "null") || object["const"] == nil && hasJSONSchemaKey(object, "const") {
		return true
	}
	if enum, ok := object["enum"].([]any); ok && slices.Contains(enum, any(nil)) {
		return true
	}
	if variants, ok := object["anyOf"].([]any); ok {
		return slices.ContainsFunc(variants, jsonSchemaAllowsNull)
	}
	return false
}

func hasJSONSchemaKey(schema map[string]any, key string) bool {
	_, ok := schema[key]
	return ok
}

func makeJSONSchemaNodeStrict(value any, order schemaObjectOrder, path string, isUnsupportedKeyword UnsupportedStrictSchemaKeywordCheck) error {
	schema, ok := value.(map[string]any)
	if !ok {
		return strictSchemaError("boolean schemas are unsupported")
	}
	for _, key := range unsupportedStrictSchemaKeys {
		if hasJSONSchemaKey(schema, key) {
			return strictSchemaError(key + " schemas are unsupported")
		}
	}
	if isUnsupportedKeyword != nil {
		for _, key := range orderedSchemaKeys(schema, order, path) {
			if isUnsupportedKeyword(key, schema[key]) {
				// constrained-sampling.ts:65-70: JSON.stringify(value) keeps the authored key order of an object-valued keyword.
				stringified, err := marshalSchemaWithOrder(schema[key], order, schemaPath(path, key))
				if err != nil {
					// JSON.stringify renders a non-finite number as null.
					stringified = []byte("null")
				}
				return strictSchemaError(fmt.Sprintf("%s: %s is unsupported", key, stringified))
			}
		}
	}

	// Pi 406e719a6bff (#12049, post-v1.5.2): OpenAI strict mode rejects a node without a type; a bare enum counts as typed, a bare const does not.
	// `schema.type === undefined`: an explicit null is a value, so only an absent key counts.
	if !hasJSONSchemaKey(schema, "type") && !hasJSONSchemaKey(schema, "anyOf") && !hasJSONSchemaKey(schema, "enum") {
		return strictSchemaError("schemas without a type are unsupported")
	}

	if variantsValue, exists := schema["anyOf"]; exists {
		variants, ok := variantsValue.([]any)
		if !ok || len(variants) == 0 {
			return strictSchemaError("anyOf must contain at least one schema")
		}
		for index, variant := range variants {
			if isStructuredJSONSchema(variant) {
				return strictSchemaError("object and array unions are unsupported")
			}
			if err := makeJSONSchemaNodeStrict(variant, order, schemaPath(schemaPath(path, "anyOf"), strconv.Itoa(index)), isUnsupportedKeyword); err != nil {
				return err
			}
		}
	}

	if items, exists := schema["items"]; exists {
		if _, tuple := items.([]any); tuple {
			return strictSchemaError("tuple schemas are unsupported")
		}
		if err := makeJSONSchemaNodeStrict(items, order, schemaPath(path, "items"), isUnsupportedKeyword); err != nil {
			return err
		}
	}

	isObject := schema["type"] == "object"
	if _, exists := schema["properties"]; exists && !isObject {
		return strictSchemaError("properties require type object")
	}
	if !isObject {
		return nil
	}
	if additional, exists := schema["additionalProperties"]; exists && additional != false {
		return strictSchemaError("schema-valued or true additionalProperties is unsupported")
	}
	properties := map[string]any{}
	if value, exists := schema["properties"]; exists {
		var ok bool
		properties, ok = value.(map[string]any)
		if !ok {
			return strictSchemaError("object properties must be a schema map")
		}
	}
	required := toStringSlice(schema["required"])
	if _, exists := schema["required"]; exists && required == nil {
		return strictSchemaError("object required must be a string array")
	}
	if required == nil {
		required = []string{}
	}
	for _, name := range required {
		if _, exists := properties[name]; !exists {
			return strictSchemaError("required contains an unknown property")
		}
	}

	propertyNames := orderedSchemaKeys(properties, order, schemaPath(path, "properties"))
	if propertyNames == nil {
		propertyNames = []string{}
	}
	for _, name := range propertyNames {
		property := properties[name]
		if err := makeJSONSchemaNodeStrict(property, order, schemaPath(schemaPath(path, "properties"), name), isUnsupportedKeyword); err != nil {
			return err
		}
		if !slices.Contains(required, name) && !jsonSchemaAllowsNull(property) {
			properties[name] = map[string]any{"anyOf": []any{property, map[string]any{"type": "null"}}}
			wrapSchemaOrder(order, schemaPath(schemaPath(path, "properties"), name))
		}
	}
	// makeJsonSchemaNodeStrict assigns required and then additionalProperties, so a member the schema lacked is created after the others.
	// An unrecorded object enumerates in the order encoding/json writes it, which is the order those members extend.
	if _, recorded := order[path]; !recorded {
		order[path] = orderedSchemaKeys(schema, order, path)
	}
	schema["required"] = propertyNames
	schema["additionalProperties"] = false
	if members, recorded := order[path]; recorded {
		for _, key := range [...]string{"required", "additionalProperties"} {
			if !slices.Contains(members, key) {
				members = append(slices.Clip(members), key)
			}
		}
		order[path] = members
	}
	return nil
}

// wrapSchemaOrder moves the recorded member order of the schema at path below path/anyOf/0, where `{ anyOf: [property, { type: "null" }] }`
// puts it (constrained-sampling.ts makeJsonSchemaNodeStrict).
func wrapSchemaOrder(order schemaObjectOrder, path string) {
	if order == nil {
		return
	}
	var moved []string
	for key := range order {
		if key == path || strings.HasPrefix(key, path+"/") {
			moved = append(moved, key)
		}
	}
	wrapped := path + "/anyOf/0"
	for _, key := range moved {
		members := order[key]
		delete(order, key)
		order[wrapped+key[len(path):]] = members
	}
	order[path] = []string{"anyOf"}
	order[path+"/anyOf/1"] = []string{"type"}
}

// MakeStrictJSONSchema converts a tool schema to the strict subset accepted by provider constrained sampling without mutating the authored schema. A nil isUnsupportedKeyword rejects no keyword. A Go map has no key order, so objects take their keys in sorted order here; a ToolSchema keeps its authored order through resolveJSONSchemaStrictSampling.
func MakeStrictJSONSchema(parameters map[string]any, isUnsupportedKeyword UnsupportedStrictSchemaKeywordCheck) (map[string]any, error) {
	parameters, _, err := makeStrictJSONSchemaWithOrder(parameters, nil, isUnsupportedKeyword)
	return parameters, err
}

// makeStrictJSONSchemaWithOrder returns the strict schema and the member order JSON.stringify writes for it. The authored order is not
// modified.
func makeStrictJSONSchemaWithOrder(parameters map[string]any, order schemaObjectOrder, isUnsupportedKeyword UnsupportedStrictSchemaKeywordCheck) (map[string]any, schemaObjectOrder, error) {
	body, err := jsstring.MarshalKeepingSurrogates(parameters)
	if err != nil {
		return nil, nil, err
	}
	var cloned map[string]any
	if err := jsstring.UnmarshalKeepingSurrogates(body, &cloned); err != nil {
		return nil, nil, err
	}
	if order = maps.Clone(order); order == nil {
		order = schemaObjectOrder{}
	}
	if err := makeJSONSchemaNodeStrict(cloned, order, "", isUnsupportedKeyword); err != nil {
		return nil, nil, err
	}
	if cloned["type"] != "object" {
		return nil, nil, strictSchemaError("root schema must have type object")
	}
	return cloned, order, nil
}

// prefersJSONSchemaStrictSampling reports whether tool asks for strict JSON-schema sampling only when possible (strict: "prefer").
// Mirrors upstream prefersJsonSchemaStrictSampling.
func prefersJSONSchemaStrictSampling(tool ToolSchema) bool {
	config := tool.ConstrainedSampling
	return config != nil && config.Type == ConstrainedSamplingJSONSchema && config.Strict == ConstrainedSamplingStrictPrefer
}

// jsonSchemaToolParameters is the schema getJSONSchemaToolParameters returns, with the member order of its objects.
type jsonSchemaToolParameters struct {
	Schema map[string]any
	order  schemaObjectOrder
}

// MarshalJSON writes the schema with its objects' member order.
func (parameters jsonSchemaToolParameters) MarshalJSON() ([]byte, error) {
	return marshalToolParameters(parameters.Schema, parameters.order)
}

// getJSONSchemaToolParameters returns the parameters a provider sends for tool: the strict schema when strict is true, else the tool's own.
func getJSONSchemaToolParameters(tool ToolSchema, strict *bool) (jsonSchemaToolParameters, error) {
	if strict != nil && *strict {
		schema, order, err := makeStrictJSONSchemaWithOrder(tool.Parameters, tool.parameterOrder, nil)
		return jsonSchemaToolParameters{schema, order}, err
	}
	return jsonSchemaToolParameters{tool.Parameters, tool.parameterOrder}, nil
}

// resolveJSONSchemaStrictSampling returns a non-nil *true when a json_schema
// constrained tool should request strict mode, nil when it should not, and an
// error when strict is required but unsupported. Mirrors upstream
// resolveJsonSchemaStrictSampling.
func resolveJSONSchemaStrictSampling(tool ToolSchema, supportsStrictMode bool, isUnsupportedKeyword UnsupportedStrictSchemaKeywordCheck) (*bool, error) {
	config := tool.ConstrainedSampling
	if config == nil || config.Type != ConstrainedSamplingJSONSchema {
		return nil, nil
	}
	if supportsStrictMode {
		if _, _, err := makeStrictJSONSchemaWithOrder(tool.Parameters, tool.parameterOrder, isUnsupportedKeyword); err != nil {
			var unsupported unsupportedStrictJSONSchemaError
			if !errors.As(err, &unsupported) {
				return nil, err
			}
			if config.Strict != ConstrainedSamplingStrictRequire {
				return nil, nil
			}
			return nil, fmt.Errorf("Tool \"%s\" requires JSON-schema constrained sampling, but %s.", tool.Name, unsupported.reason)
		}
		t := true
		return &t, nil
	}
	if config.Strict == ConstrainedSamplingStrictRequire {
		return nil, fmt.Errorf("Tool \"%s\" requires JSON-schema constrained sampling, but strict tools are unsupported.", tool.Name)
	}
	return nil, nil
}

// resolveGrammarConstrainedSampling resolves a grammar tool's request, or nil
// when the tool is not a grammar tool or grammar tools are unsupported. Mirrors
// upstream resolveGrammarConstrainedSampling.
func resolveGrammarConstrainedSampling(tool ToolSchema, supportsOpenAIGrammarTools bool) (*grammarConstrainedSampling, error) {
	config := tool.ConstrainedSampling
	if config == nil || config.Type != ConstrainedSamplingGrammar {
		return nil, nil
	}
	if !supportsOpenAIGrammarTools {
		return nil, nil
	}

	lark := config.Variants[GrammarFormatOpenAILark]
	regex := config.Variants[GrammarFormatOpenAIRegex]
	hasLark := trimJSWhitespace(lark) != ""
	hasRegex := trimJSWhitespace(regex) != ""
	if !hasLark && !hasRegex {
		return nil, fmt.Errorf("Tool \"%s\" cannot use grammar constrained sampling: no supported grammar variant was provided.", tool.Name)
	}

	inputProperty, err := inferGrammarInputProperty(tool)
	if err != nil {
		return nil, fmt.Errorf("Tool \"%s\" cannot use grammar constrained sampling: %s.", tool.Name, err.Error())
	}
	format, definition := "regex", regex
	if hasLark {
		format, definition = "lark", lark
	}
	return &grammarConstrainedSampling{Format: format, Definition: definition, InputProperty: inputProperty}, nil
}

// createGrammarToolInputProperties maps each grammar tool name to its input
// property. Mirrors upstream createGrammarToolInputProperties.
func createGrammarToolInputProperties(tools []ToolSchema, supportsOpenAIGrammarTools bool) (map[string]string, error) {
	properties := map[string]string{}
	for _, tool := range tools {
		grammar, err := resolveGrammarConstrainedSampling(tool, supportsOpenAIGrammarTools)
		if err != nil {
			return nil, err
		}
		if grammar != nil {
			properties[tool.Name] = grammar.InputProperty
		}
	}
	return properties, nil
}

// resolveSamplingParamsInOrder is ResolveSamplingParams plus the order in which the spread {...model.samplingParams, ...levelParams,
// ...requestParams} (simple-options.ts:44-46) enumerates the result: the model's keys, then the level's new keys, then the request's new
// keys. The keys of one source are enumerated in the order recorded for it (Model.SamplingParamsOrder, the level's entry of
// Model.SamplingParamsByThinkingLevelOrder, requestOrder) and its other keys after them, sorted: a Go map keeps no insertion order, so a
// source without a record is enumerated sorted.
func resolveSamplingParamsInOrder(model *Model, thinkingLevel ModelThinkingLevel, requestParams SamplingParams, requestOrder []string) ([]string, SamplingParams) {
	merged := ResolveSamplingParams(model, thinkingLevel, requestParams)
	if merged == nil {
		return nil, nil
	}
	var sources [3]struct {
		params SamplingParams
		order  []string
	}
	if model != nil {
		level := ClampThinkingLevel(model, thinkingLevel)
		sources[0].params, sources[0].order = model.SamplingParams, model.SamplingParamsOrder
		sources[1].params, sources[1].order = model.SamplingParamsByThinkingLevel[level], model.SamplingParamsByThinkingLevelOrder[level]
	}
	sources[2].params, sources[2].order = requestParams, requestOrder
	keys := make([]string, 0, len(merged))
	seen := make(map[string]bool, len(merged))
	for _, source := range sources {
		for _, key := range source.order {
			if _, ok := source.params[key]; ok && !seen[key] {
				seen[key] = true
				keys = append(keys, key)
			}
		}
		for _, key := range slices.Sorted(maps.Keys(source.params)) {
			if !seen[key] {
				seen[key] = true
				keys = append(keys, key)
			}
		}
	}
	return keys, merged
}

// assignSamplingParams is Object.assign(params, samplingParams) over the encoded request: a key the request already has keeps its position
// and takes the new value, and a new key follows the request's keys in the order keys gives. literal names the keys of buildParams' object
// literal in order. A literal key whose value was undefined is absent from the encoded request, but it holds its place in Pi's object, so a
// sampling parameter that sets it lands there.
func assignSamplingParams(request any, literal, keys []string, params SamplingParams) (*orderedjson.Object, error) {
	encoded, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("marshal sampling base: %w", err)
	}
	base, err := orderedjson.Parse(encoded)
	if err != nil {
		return nil, fmt.Errorf("decode sampling base: %w", err)
	}
	values := make(map[string]json.RawMessage, len(keys))
	for _, key := range keys {
		value, err := json.Marshal(params[key])
		if err != nil {
			return nil, fmt.Errorf("marshal sampling parameter %q: %w", key, err)
		}
		values[key] = value
	}
	assigned := orderedjson.New()
	for _, key := range literal {
		if value, ok := base.Get(key); ok {
			assigned.Set(key, value)
		} else if value, ok := values[key]; ok {
			assigned.Set(key, value)
		}
	}
	for _, key := range base.Keys() {
		if !assigned.Has(key) {
			value, _ := base.Get(key)
			assigned.Set(key, value)
		}
	}
	for _, key := range keys {
		assigned.Set(key, values[key])
	}
	return assigned, nil
}

// oaiRequestLiteralKeys are the keys of the object literal openai-completions.ts buildParams starts params with (:822-831).
var oaiRequestLiteralKeys = []string{"model", "messages", "stream", "prompt_cache_key", "prompt_cache_retention"}

// respRequestLiteralKeys are the keys of the object literal openai-responses.ts buildParams starts params with (:330-338).
var respRequestLiteralKeys = []string{"model", "input", "stream", "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options", "store"}

// strictToolLimitErrorMessages are the messages Claude rejects a request with, on the Anthropic API and on Bedrock, when its strict
// tools exceed its limits. Observed limits: 20 strict tools, and 16 optional or union-typed parameters across all strict tools.
// Mirrors upstream STRICT_TOOL_LIMIT_ERROR_MESSAGES.
var strictToolLimitErrorMessages = []string{
	"The compiled grammar is too large",
	"Too many strict tools (",
	"Schemas contains too many parameters with union types (",
}

// isStrictToolLimitErrorMessage reports whether a provider error message says the request's strict tools exceed the provider's limits.
// Mirrors upstream isStrictToolLimitErrorMessage.
func isStrictToolLimitErrorMessage(message string) bool {
	return slices.ContainsFunc(strictToolLimitErrorMessages, func(limitMessage string) bool { return strings.Contains(message, limitMessage) })
}

// maxSessionsOverStrictToolLimits is upstream MAX_SESSIONS_OVER_STRICT_TOOL_LIMITS.
// upstream: packages/ai/src/api/strict-tool-limits.ts:MAX_SESSIONS_OVER_STRICT_TOOL_LIMITS
const maxSessionsOverStrictToolLimits = 10_000

// strictToolLimitSessions is upstream sessionsOverStrictToolLimits: the sessions whose strict tools Claude rejected for exceeding its
// limits, oldest first like a JavaScript Set. Their later requests send "prefer" tools non-strict right away: the tool set rarely changes
// between turns, so trying strict again would only repeat the rejection, and switching back to strict later would rewrite the tool
// definitions and miss the prompt cache. Shared by the Anthropic and Bedrock providers, which run the same Claude limits.
var strictToolLimitSessions = struct {
	mu    sync.Mutex
	set   map[string]*list.Element
	order *list.List
}{set: map[string]*list.Element{}, order: list.New()}

// markStrictToolLimitsExceeded records that a session's strict tools exceeded Claude's limits; it does nothing without a session. It keeps
// at most maxSessionsOverStrictToolLimits sessions. Entries are normally freed by CleanupSessionResources when a session ends; the cap bounds
// memory for library users that never call it, and a dropped session just pays one more rejection.
func markStrictToolLimitsExceeded(sessionID string) {
	if sessionID == "" {
		return
	}
	sessions := &strictToolLimitSessions
	sessions.mu.Lock()
	defer sessions.mu.Unlock()
	if _, ok := sessions.set[sessionID]; !ok {
		sessions.set[sessionID] = sessions.order.PushBack(sessionID)
	}
	if len(sessions.set) > maxSessionsOverStrictToolLimits {
		oldest := sessions.order.Front()
		sessions.order.Remove(oldest)
		delete(sessions.set, oldest.Value.(string))
	}
}

// hasExceededStrictToolLimits reports whether an earlier request of this session had its strict tools rejected for exceeding Claude's limits.
func hasExceededStrictToolLimits(sessionID string) bool {
	if sessionID == "" {
		return false
	}
	sessions := &strictToolLimitSessions
	sessions.mu.Lock()
	defer sessions.mu.Unlock()
	_, ok := sessions.set[sessionID]
	return ok
}

func init() {
	RegisterSessionResourceCleanup(func(sessionID string) {
		sessions := &strictToolLimitSessions
		sessions.mu.Lock()
		defer sessions.mu.Unlock()
		if sessionID == "" {
			compat.Clear(sessions.set)
			sessions.order.Init()
			return
		}
		if element, ok := sessions.set[sessionID]; ok {
			sessions.order.Remove(element)
			delete(sessions.set, sessionID)
		}
	})
}

// Ports packages/ai/src/api/transform-messages.ts

// prepareProviderToolFlow applies transformMessages' tool-accounting pass before conversion. System updates wait behind pending results, failed assistant turns are omitted, and missing results close before a new assistant/user turn or the end of the transcript.
func prepareProviderToolFlow(transcript TranscriptContext) TranscriptContext {
	if transcript.err != nil {
		return transcript
	}
	result := make([]Message, 0, len(transcript.messages))
	var pending []ToolCall
	existing := map[string]bool{}
	var held []Message
	// pig divergence (D120): a tool call without a name, or still without an id after ID normalization, cannot be replayed to any provider, so it and the results that name its id are omitted (pi-mono #10299).
	var dropped map[string]bool
	closePending := func() {
		for _, call := range pending {
			if !existing[call.ID] {
				result = append(result, ToolResultMessage{ToolCallID: call.ID, ToolName: call.Name, Content: []ToolResultMessageContent{TextContent{Text: "No result provided"}}, IsError: true, Timestamp: time.Now().UnixMilli()})
			}
		}
		if len(pending) > 0 {
			pending = pending[:0]
			compat.Clear(existing)
		}
		result = append(result, held...)
		held = nil
	}
	// Messages are appended as the interface values they arrived as: converting the type-switch copy back to Message would box every message again. Only an assistant message that lost unreplayable tool calls (D120) is the edited copy.
	for _, original := range transcript.messages {
		switch message := original.(type) {
		case AssistantMessage:
			closePending()
			if message.StopReason == StopReasonError || message.StopReason == StopReasonAborted {
				continue
			}
			kept := original
			if content, omitted := omitUnreplayableToolCalls(message.Content); omitted != nil {
				message.Content = content
				kept = message
				if dropped == nil {
					dropped = map[string]bool{}
				}
				for _, id := range omitted {
					dropped[id] = true
				}
			}
			for _, block := range message.Content {
				if call, ok := block.(ToolCall); ok {
					pending = append(pending, call)
				}
			}
			if len(pending) > 0 {
				compat.Clear(existing)
			}
			result = append(result, kept)
		case ToolResultMessage:
			if dropped[message.ToolCallID] {
				continue
			}
			existing[message.ToolCallID] = true
			result = append(result, original)
		case SystemMessage:
			if len(pending) > 0 {
				held = append(held, original)
			} else {
				result = append(result, original)
			}
		case UserMessage:
			closePending()
			result = append(result, original)
		default:
			result = append(result, original)
		}
	}
	closePending()
	return TranscriptContext{messages: result}
}

// omitUnreplayableToolCalls returns content without its tool calls that have a blank name or an empty id, and the ids of the omitted calls (an empty id included, so the results that name it are omitted too). It returns a nil id list, and content itself, when nothing is omitted; it never edits content in place.
func omitUnreplayableToolCalls(content []AssistantContentBlock) ([]AssistantContentBlock, []string) {
	unreplayable := func(block AssistantContentBlock) bool {
		call, ok := block.(ToolCall)
		return ok && (call.ID == "" || trimJSWhitespace(call.Name) == "")
	}
	if !slices.ContainsFunc(content, unreplayable) {
		return content, nil
	}
	kept := make([]AssistantContentBlock, 0, len(content))
	omitted := []string{}
	for _, block := range content {
		if !unreplayable(block) {
			kept = append(kept, block)
		} else {
			omitted = append(omitted, block.(ToolCall).ID)
		}
	}
	return kept, omitted
}

// withRepairedToolFlow returns the transcript a real provider converts: tool results that Pi would send and the API would reject are repaired first. A faux provider and pi-messages receive the transcript as it is.
func (transcript TranscriptContext) withRepairedToolFlow() TranscriptContext {
	if transcript.err != nil {
		return transcript
	}
	repaired := RepairToolFlow(transcript.messages)
	if len(repaired) == len(transcript.messages) && (len(repaired) == 0 || &repaired[0] == &transcript.messages[0]) {
		return transcript
	}
	return TranscriptContext{messages: repaired, validated: transcript.validated}
}

// RepairToolFlow makes every tool result answer an open tool call, before transformMessages accounts for the calls.
//
// pig divergence (D48): upstream transformMessages sends a result whose calling turn was dropped, a repeated result, and a result that arrives after its flow closed (while it also adds a "No result provided" placeholder for the call), and the provider rejects the request. Here an out-of-order result moves into the slot of its call, and an orphan or repeat is dropped. A result is matched in order against open calls rather than by id alone, because a provider may number its calls per response and reuse an id every turn. A call of an errored or aborted turn is not open: transformMessages omits that turn. A result is not moved back past a turn that opens a call with its id again: it answers that turn, as in Pi's request, so a request Pi sends with an intact tool flow reaches the provider unchanged.
func RepairToolFlow(messages []Message) []Message {
	if !slices.ContainsFunc(messages, func(message Message) bool { _, ok := message.(ToolResultMessage); return ok }) {
		return messages
	}
	var later map[string][]int
	var moved map[int]bool
	var pending []string
	seen := map[string]bool{}
	position := 0
	consume := func(id string, inPlace bool) (int, bool) {
		if later == nil {
			later = map[string][]int{}
			for index := position; index < len(messages); index++ {
				if tr, ok := messages[index].(ToolResultMessage); ok && tr.ToolCallID != "" {
					later[tr.ToolCallID] = append(later[tr.ToolCallID], index)
				}
			}
		}
		queued := later[id]
		if len(queued) == 0 || !inPlace && reopened(messages[position:queued[0]], id) {
			return 0, false
		}
		later[id] = queued[1:]
		return queued[0], true
	}
	out := make([]Message, 0, len(messages))
	emit := func(message Message) { out = append(out, message) }
	flush := func() {
		for _, id := range pending {
			if seen[id] {
				continue
			}
			if index, ok := consume(id, false); ok {
				if moved == nil {
					moved = map[int]bool{}
				}
				moved[index] = true
				emit(messages[index])
			}
		}
		pending = pending[:0]
		compat.Clear(seen)
	}
	for index, message := range messages {
		position = index
		switch typed := message.(type) {
		case AssistantMessage:
			flush()
			if typed.StopReason != StopReasonError && typed.StopReason != StopReasonAborted {
				for _, block := range typed.Content {
					if call, ok := block.(ToolCall); ok && call.ID != "" {
						pending = append(pending, call.ID)
					}
				}
			}
			emit(message)
		case UserMessage:
			flush()
			emit(message)
		case ToolResultMessage:
			if moved[index] {
				continue
			}
			if later != nil {
				consume(typed.ToolCallID, true)
			}
			seen[typed.ToolCallID] = true
			emit(message)
		default:
			emit(message)
		}
	}
	position = len(messages)
	flush()
	out = dropUnansweredToolResults(out)
	if moved == nil && len(out) == len(messages) {
		return messages
	}
	return out
}

// reopened reports whether a turn in messages opens a call with id. A later result then answers that call where it stands, as it does in Pi's request, and is not moved back to an earlier unanswered call.
func reopened(messages []Message, id string) bool {
	for _, message := range messages {
		if typed, ok := message.(AssistantMessage); ok && typed.StopReason != StopReasonError && typed.StopReason != StopReasonAborted {
			for _, block := range typed.Content {
				if call, ok := block.(ToolCall); ok && call.ID == id {
					return true
				}
			}
		}
	}
	return false
}

// dropUnansweredToolResults removes every tool result that closes no open call of its turn. A late result has already moved to its call, so a result that a later turn finds is an orphan or a repeat.
func dropUnansweredToolResults(messages []Message) []Message {
	open := map[string]int{}
	var kept []Message
	for index, message := range messages {
		keep := true
		switch typed := message.(type) {
		case AssistantMessage:
			if typed.StopReason == StopReasonError || typed.StopReason == StopReasonAborted {
				break
			}
			compat.Clear(open)
			for _, block := range typed.Content {
				if call, ok := block.(ToolCall); ok && call.ID != "" {
					open[call.ID]++
				}
			}
		case ToolResultMessage:
			if open[typed.ToolCallID] == 0 {
				keep = false
			} else {
				open[typed.ToolCallID]--
			}
		}
		switch {
		case !keep && kept == nil:
			kept = slices.Clone(messages[:index])
		case keep && kept != nil:
			kept = append(kept, message)
		}
	}
	if kept == nil {
		return messages
	}
	return kept
}

// validateToolArgs validates arguments against a schema held as a map; see validateToolArgsSchema.
func validateToolArgs(toolName string, parameters map[string]any, args json.RawMessage) (json.RawMessage, error) {
	if parameters == nil {
		parameters = map[string]any{}
	}
	//portlint:allow mapkeyorder a map[string]any schema records no authored member order; ValidateToolArguments passes ToolSchema.ParametersJSON and tools with an authored schema reach ValidateToolArgumentsJSON (agent/tool_execution.go)
	encoded, err := json.Marshal(parameters)
	if err != nil {
		return nil, err
	}
	return validateToolArgsSchema(toolName, encoded, args)
}

// decodeJSON decodes a JSON text as JSON.parse does: objects keep JavaScript's own-key order, and the escape of a lone surrogate is that one UTF-16 unit (WTF-8 in the Go string), where encoding/json would hand the tool U+FFFD.
func decodeJSON(text []byte) (any, error) {
	return chordjson.DecodeUnquoting(text, jsstring.UnmarshalKeepingSurrogates[string])
}

// validateToolArgsSchema validates arguments against the JSON Schema rawSchema as Pi's validateToolArguments does: pi-schema's parse coerces them (a number sent as "42", one value for an array, null for an omitted
// optional property), then checks the result. It returns the coerced arguments as JSON.stringify writes them, in the member order of args; when nothing changed and args is already what JSON.stringify writes
// for them it returns args itself. A failure is Pi's message: pi-schema's errors, then the arguments received (validation.ts:54-69: parse at :59, the message at :64-68).
func validateToolArgsSchema(toolName string, rawSchema, args json.RawMessage) (json.RawMessage, error) {
	validator, err := toolArgumentValidators.entry(rawSchema).compiled()
	if err != nil {
		return nil, err
	}
	instance, err := decodeJSON(args)
	if err != nil {
		return nil, fmt.Errorf("Validation failed for tool \"%s\":\n  - invalid JSON: %w\n\nReceived arguments:\n%s", toolName, err, args)
	}
	// Parse copies what it changes and leaves instance alone, which is Pi's structuredClone of the arguments.
	result, err := validator.Parse(instance)
	if err != nil {
		return nil, err
	}
	if !result.OK {
		return nil, validationError(toolName, result.Errors, args)
	}
	if result.Value == schema.Undefined {
		// JSON.stringify(undefined) is undefined, which has no text: arguments a schema of `{"type":"undefined"}` converted from null.
		return nil, nil
	}
	if sameValue(result.Value, instance) && jsonstringify.IsCanonical(args) {
		return args, nil
	}
	//portlint:allow numbers a capacity hint for the output buffer, never observable: Pi's validateToolArguments (validation.ts) returns the structuredClone, with no size arithmetic
	headroom := len(args) / 8
	capacity := len(args)
	if capacity <= math.MaxInt-headroom { // on a 32-bit int the extra eighth is a hint to drop, not a size to wrap
		capacity += headroom
	}
	return appendStringify(make([]byte, 0, capacity), result.Value), nil
}

// validationError is the error validateToolArguments throws for a failed validation (validation.ts:64-68).
func validationError(toolName string, failures []schema.ValidationError, args json.RawMessage) error {
	var message strings.Builder
	message.WriteString(`Validation failed for tool "`)
	message.WriteString(toolName)
	message.WriteString("\":\n")
	for i, failure := range failures {
		if i > 0 {
			message.WriteByte('\n')
		}
		message.WriteString("  - ")
		message.WriteString(validationPath(failure.Path))
		message.WriteString(": ")
		message.WriteString(failure.Message)
	}
	message.WriteString("\n\nReceived arguments:\n")
	message.WriteString(prettyArguments(args))
	return errors.New(message.String())
}

// validationPath turns a pi-schema error path (a JSON Pointer) into the dotted path the model sees: `/edits/0/oldText` is `edits.0.oldText` (validation.ts:20-28: `~1` is decoded before `~0`).
func validationPath(pointer string) string {
	if pointer == "" {
		return "root"
	}
	segments := strings.Split(pointer[1:], "/")
	for i, segment := range segments {
		segments[i] = strings.ReplaceAll(strings.ReplaceAll(segment, "~1", "/"), "~0", "~")
	}
	return strings.Join(segments, ".")
}

// prettyArguments is JSON.stringify(arguments, null, 2) of the arguments the call carries.
func prettyArguments(raw json.RawMessage) string {
	canonical, err := jsonstringify.Canonicalize(raw)
	if err != nil {
		return string(raw)
	}
	var pretty bytes.Buffer
	if err := json.Indent(&pretty, canonical, "", "  "); err != nil {
		return string(raw)
	}
	return pretty.String()
}

// sameValue reports whether a and b are one JSON value, as JavaScript's `===` compares containers: by identity. Parse returns the value it was given when it changes nothing.
func sameValue(a, b any) bool {
	switch a := a.(type) {
	case *schema.Object:
		other, ok := b.(*schema.Object)
		return ok && a == other
	case []any:
		other, ok := b.([]any)
		return ok && len(a) == len(other) && (len(a) == 0 || &a[0] == &other[0])
	case nil:
		return b == nil
	case bool:
		other, ok := b.(bool)
		return ok && a == other
	case float64:
		other, ok := b.(float64)
		return ok && a == other
	case string:
		other, ok := b.(string)
		return ok && a == other
	}
	return false
}

// appendStringify appends JSON.stringify of a decoded or coerced JSON value: objects in own-key order, numbers and strings as JavaScript writes them (a lone surrogate as its \u escape). The two values coercion makes that JSON has no form for are written as Pi's probes write them (validation-probes.test.ts outcome()) and as JSON.stringify writes undefined: a bigint (Type.BigInt) as the string `<digits>n`, undefined as no member of an object and null in an array.
func appendStringify(dst []byte, value any) []byte {
	switch value := value.(type) {
	case *big.Int:
		// pig divergence (D521): a bigint is the string `<digits>n` (Pi's probes' notation), not a JavaScript bigint.
		return append(append(append(dst, '"'), value.String()...), 'n', '"')
	case nil:
		return append(dst, "null"...)
	case bool:
		if value {
			return append(dst, "true"...)
		}
		return append(dst, "false"...)
	case float64:
		return append(dst, jsnumber.JSON(value)...)
	case string:
		return sdkjson.AppendStringifyString(dst, value)
	case []any:
		dst = append(dst, '[')
		for i, item := range value {
			if i > 0 {
				dst = append(dst, ',')
			}
			if _, undefined := item.(schema.UndefinedType); undefined {
				dst = append(dst, "null"...)
				continue
			}
			dst = appendStringify(dst, item)
		}
		return append(dst, ']')
	case *schema.Object:
		dst = append(dst, '{')
		first := true
		{
			port120Next0, port120Stop1 := port120iter.Pull2(value.All())
			defer port120Stop1()
			for {
				key, member, port120OK2 := port120Next0()
				if !port120OK2 {
					break
				}
				if _, undefined := member.(schema.UndefinedType); undefined {
					continue
				}
				if !first {
					dst = append(dst, ',')
				}
				first = false
				dst = sdkjson.AppendStringifyString(dst, key)
				dst = append(dst, ':')
				dst = appendStringify(dst, member)
			}
		}

		return append(dst, '}')
	case map[string]any:
		keys := chordjson.MapOwnKeys(value)
		dst = append(dst, '{')
		first := true
		for _, key := range keys {
			if _, undefined := value[key].(schema.UndefinedType); undefined {
				continue
			}
			if !first {
				dst = append(dst, ',')
			}
			first = false
			dst = sdkjson.AppendStringifyString(dst, key)
			dst = append(dst, ':')
			dst = appendStringify(dst, value[key])
		}
		return append(dst, '}')
	}
	return append(dst, "null"...)
}

// toolFormats is pi-schema's `formats` entry point (packages/schema/src/formats/index.ts), shared by every compiled tool schema.
var toolFormats = compat.OnceValue(formats.Formats)

// toolArgumentValidators holds the compiled validator of each tool schema whose arguments were validated. A tool call validates against its tool's schema every time, so compiling it once per distinct schema
// leaves only the arguments to decode per call. Pi keeps one validator per schema object in a WeakMap (validation.ts:6).
var toolArgumentValidators validatorCache

const (
	// validatorCacheEntries bounds how many distinct tool schemas stay compiled; the oldest is dropped first. A session carries a few dozen tools, so 256 holds every tool of a session with room for extension churn; a dropped schema is compiled again on its next call.
	// pig additive (D112): Pi's validator cache is a WeakMap with no bound (validation.ts:6); the bound keeps a long-lived process from retaining a schema per tool definition it ever saw.
	validatorCacheEntries = 256
	// validatorCacheMaxBytes is the size of schema text above which a schema is validated without being kept: 1 MiB is far above any tool schema, and one oversized schema must not displace the small ones.
	// pig additive (D112): see validatorCacheEntries.
	validatorCacheMaxBytes = 1 << 20
)

// validatorCache is a bounded cache of compiled tool schemas by schema text.
type validatorCache struct {
	mu      sync.Mutex
	entries map[string]*validatorEntry
	order   []string
}

// validatorEntry is one schema's compiled validator, or the error compiling it failed with (Pi throws it on every call; the compile is deterministic, so it is kept).
type validatorEntry struct {
	raw       json.RawMessage
	once      sync.Once
	validator *schema.CoercingValidator
	err       error
}

// entry returns the cache entry for the schema text. A schema too large to cache gets an entry of its own that is not kept.
func (cache *validatorCache) entry(raw json.RawMessage) *validatorEntry {
	if len(raw) > validatorCacheMaxBytes {
		return &validatorEntry{raw: raw}
	}
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if found := cache.entries[string(raw)]; found != nil {
		return found
	}
	if cache.entries == nil {
		cache.entries = map[string]*validatorEntry{}
	}
	if len(cache.order) >= validatorCacheEntries {
		delete(cache.entries, cache.order[0])
		cache.order = cache.order[1:]
	}
	key := string(raw)
	created := &validatorEntry{raw: json.RawMessage(key)}
	cache.entries[key] = created
	cache.order = append(cache.order, key)
	return created
}

// compiled is the entry's validator, compiled on first use: pi-schema's compile with coercion, the formats, and a $ref that names nothing rejecting only the values at its place (validation.ts:14-17), so a dangling
// definition in an MCP server's schema does not make every call of the tool fail.
func (entry *validatorEntry) compiled() (*schema.CoercingValidator, error) {
	entry.once.Do(func() {
		document, err := decodeJSON(entry.raw)
		if err != nil {
			entry.err = fmt.Errorf("invalid tool parameters schema: %w", err)
			return
		}
		entry.validator, entry.err = schema.CompileCoercing(document, schema.CompileOptions{Formats: toolFormats(), UnresolvedRefs: schema.UnresolvedRefsReject})
	})
	return entry.validator, entry.err
}

// ValidateToolCall finds the tool the call names and validates the call's arguments against its schema. It returns an error when no tool has the name or validation fails.
func ValidateToolCall(tools []ToolSchema, call ToolCall) (map[string]any, error) {
	for _, tool := range tools {
		if tool.Name == call.Name {
			return ValidateToolArguments(tool, call)
		}
	}
	// validation.ts:40 interpolates the name unescaped (`Tool "${toolCall.name}" not found`); %q would escape it.
	return nil, fmt.Errorf("Tool \"%s\" not found", call.Name)
}

// ValidateToolArguments coerces and validates the call's arguments against the tool's JSON Schema with pi-schema, without changing the provider call (validation.ts:54-69).
// The arguments are read in the call's member order, as Pi's are, so the received arguments of a validation error list them in that order. The schema is
// read in its authored member order (ParametersJSON), as Pi validates tool.parameters itself, so its errors follow that order.
func ValidateToolArguments(tool ToolSchema, call ToolCall) (map[string]any, error) {
	if call.ArgumentsError != "" {
		return nil, fmt.Errorf("Invalid arguments for tool \"%s\": %s", call.Name, call.ArgumentsError)
	}
	arguments := []byte("null")
	switch {
	case call.Arguments != nil:
		var err error
		if arguments, err = call.ArgumentsJSON(); err != nil {
			return nil, err
		}
	case call.nonObjectArguments != nil:
		arguments = call.nonObjectArguments
	}
	schema := json.RawMessage("{}")
	if tool.Parameters != nil {
		var err error
		if schema, err = tool.ParametersJSON(); err != nil {
			return nil, err
		}
	}
	validated, err := validateToolArgsSchema(tool.Name, schema, arguments)
	if err != nil {
		return nil, err
	}
	if validated == nil {
		// Pi's validateToolArguments returns undefined for a schema of `{"type":"undefined"}` that converted the arguments: no arguments.
		return nil, nil
	}
	var result map[string]any
	if err := sdkjson.Unmarshal(validated, &result); err != nil {
		return nil, err
	}
	return result, nil
}

// ValidateToolArgumentsJSON validates arguments against a JSON schema (ToolSchema.ParametersJSON of a tool, or any JSON Schema text) and returns the coerced arguments as JSON.stringify writes them, in the member order of args, which is what an agent passes to hooks and execution. An empty schema accepts any object.
func ValidateToolArgumentsJSON(toolName string, schema, args json.RawMessage) (json.RawMessage, error) {
	return validateToolArgsSchema(toolName, schema, args)
}

// ValidateToolArgumentsSchema is ValidateToolArgumentsJSON for a schema held as a map; a nil schema accepts any object.
func ValidateToolArgumentsSchema(toolName string, schema map[string]any, args json.RawMessage) (json.RawMessage, error) {
	return validateToolArgs(toolName, schema, args)
}

// ValidationMemo remembers which JSON-valued references (a tool result's details, a tool call's arguments) a Frozen
// transcript already validated, so a transcript that grows by one message per turn validates each value once instead of
// once per turn. A value is known by its identity: a pointer, a map, or the first element and length of a slice. A Frozen
// context promises that nothing modifies a value it references, and a caller that reuses a memo extends that promise to
// every request the memo serves. The memo holds each value it has seen, so an identity never names two values.
//
// Each normalization keeps the entries its transcript still references and drops the rest, so the memo holds the live
// transcript's values and no replaced history. The zero value is an empty memo; a nil *ValidationMemo validates every value.
// pig additive (D104): pi-ai validates nothing.
type ValidationMemo struct {
	mu   sync.Mutex
	seen map[memoKey]memoEntry
	pass uint64
}

type memoKey struct {
	typ reflect.Type
	ptr uintptr
	len int
}

type memoEntry struct {
	value any
	pass  uint64
}

// NewValidationMemo returns an empty memo.
func NewValidationMemo() *ValidationMemo {
	return &ValidationMemo{seen: map[memoKey]memoEntry{}, pass: 1}
}

func memoKeyOf(value any) (memoKey, bool) {
	rv := reflect.ValueOf(value)
	switch rv.Kind() {
	case reflect.Pointer, reflect.Map:
		if rv.IsNil() {
			return memoKey{}, false
		}
		return memoKey{typ: rv.Type(), ptr: rv.Pointer()}, true
	case reflect.Slice:
		if rv.Len() == 0 {
			return memoKey{}, false
		}
		return memoKey{typ: rv.Type(), ptr: rv.Pointer(), len: rv.Len()}, true
	default:
		return memoKey{}, false
	}
}

// validate is validateJsonValue that skips a reference this memo has already validated.
func (m *ValidationMemo) validate(value any) error { return m.validateWith(value, validateJsonValue) }

// validateArguments is validateArgumentsValue that skips a reference this memo has already validated.
func (m *ValidationMemo) validateArguments(value any) error {
	return m.validateWith(value, validateArgumentsValue)
}

func (m *ValidationMemo) validateWith(value any, validate func(any) error) error {
	if m == nil {
		return validate(value)
	}
	key, ok := memoKeyOf(value)
	if !ok {
		return validate(value)
	}
	m.mu.Lock()
	if entry, hit := m.seen[key]; hit {
		entry.pass = m.pass
		m.seen[key] = entry
		m.mu.Unlock()
		return nil
	}
	m.mu.Unlock()
	if err := validate(value); err != nil {
		return err
	}
	m.mu.Lock()
	if m.seen == nil {
		m.seen = map[memoKey]memoEntry{}
	}
	m.seen[key] = memoEntry{value: value, pass: m.pass}
	m.mu.Unlock()
	return nil
}

// finish ends one normalization: it forgets the values that normalization did not reference.
func (m *ValidationMemo) finish() {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for key, entry := range m.seen {
		if entry.pass != m.pass {
			delete(m.seen, key)
		}
	}
	m.pass++
}

// schemaObjectOrder retains object-key enumeration across Go map normalization. JSON Schema's required array is emitted in properties enumeration order by Pi.
type schemaObjectOrder map[string][]string

func schemaPath(path, key string) string {
	return path + "/" + strings.ReplaceAll(strings.ReplaceAll(key, "~", "~0"), "/", "~1")
}

func readSchemaObjectOrder(data []byte) (schemaObjectOrder, error) {
	decoder := jsontext.NewDecoder(bytes.NewReader(data), jsonopts.Parse)
	order := make(schemaObjectOrder)
	// read decodes the value at segment below parent (the root has no segment). Only a container needs its path, so a scalar allocates none.
	var read func(parent, segment string, nested bool) error
	read = func(parent, segment string, nested bool) error {
		token, err := decoder.ReadToken()
		if err != nil {
			return err
		}
		delimiter := token.Kind()
		if delimiter != '{' && delimiter != '[' && delimiter != '}' && delimiter != ']' {
			return nil
		}
		path := parent
		if nested {
			path = schemaPath(parent, segment)
		}
		switch delimiter {
		case '{':
			var keys []string
			var seen map[string]bool // built only for an object with many keys; a few keys are searched in keys
			for decoder.PeekKind() != '}' {
				if decoder.PeekKind() != '"' {
					return fmt.Errorf("schema object key is not a string")
				}
				key, err := jsonopts.ReadName(decoder) // the JavaScript key, as the decoded object keeps it: "\ud800" and "\ud801" stay two keys
				if err != nil {
					return err
				}
				repeated := false
				if seen != nil {
					if repeated = seen[key]; !repeated {
						keys = append(keys, key)
						seen[key] = true
					}
				} else if repeated = slices.Contains(keys, key); !repeated {
					keys = append(keys, key)
					if len(keys) > 16 {
						seen = make(map[string]bool, len(keys))
						for _, existing := range keys {
							seen[existing] = true
						}
					}
				}
				if repeated {
					// JSON.parse keeps a repeated key's first position but its last value, whose own member order replaces the earlier value's.
					order.dropSubtree(schemaPath(path, key))
				}
				if err = read(path, key, true); err != nil {
					return err
				}
			}
			// JSON.parse keeps a duplicate key's first position but its last value, so a later object whose order needs no record clears an earlier one.
			if enumerated := unsortedKeyOrder(keys); enumerated != nil {
				order[path] = enumerated
			} else {
				delete(order, path)
			}
		case '[':
			for i := 0; decoder.PeekKind() != ']'; i++ {
				if err = read(path, strconv.Itoa(i), true); err != nil {
					return err
				}
			}
		default:
			return fmt.Errorf("unexpected schema delimiter %q", rune(delimiter))
		}
		_, err = decoder.ReadToken()
		return err
	}
	if err := read("", "", false); err != nil {
		return nil, err
	}
	if len(order) == 0 {
		return nil, nil
	}
	return order, nil
}

// writtenSchemaObjectOrder is readSchemaObjectOrder of marshalSchemaWithOrder(value, written, ""), read from the walk that writes the text
// rather than from the text: each object's keys in the order they are written, recorded when that is not byte-sorted. value holds only
// map[string]any, []any and scalars, nested at most a bounded depth (a DecodedFormBlock argument), so its keys are distinct.
func writtenSchemaObjectOrder(value JsonObject, written schemaObjectOrder) schemaObjectOrder {
	order := make(schemaObjectOrder)
	var walk func(value any, path string)
	walk = func(value any, path string) {
		switch value := value.(type) {
		case map[string]any:
			keys := orderedSchemaKeys(value, written, path)
			if enumerated := unsortedKeyOrder(keys); enumerated != nil {
				order[path] = enumerated
			}
			for _, key := range keys {
				if member := value[key]; isSchemaContainer(member) {
					walk(member, schemaPath(path, key))
				}
			}
		case []any:
			for i, item := range value {
				if isSchemaContainer(item) {
					walk(item, schemaPath(path, strconv.Itoa(i)))
				}
			}
		}
	}
	walk(map[string]any(value), "")
	if len(order) == 0 {
		return nil
	}
	return order
}

// unsortedKeyOrder returns the enumeration order of an object's distinct keys when it differs from the byte-sorted order encoding/json writes for an unrecorded object, and nil otherwise. Integer-like keys enumerate first and ascending, so an object with one is recorded unless that order is also byte-sorted.
func unsortedKeyOrder(keys []string) []string {
	keys = javascriptObjectKeyOrder(keys)
	if slices.IsSorted(keys) {
		return nil
	}
	return keys
}

// dropSubtree removes the order recorded at path and below it, and returns what it removed.
func (order schemaObjectOrder) dropSubtree(path string) schemaObjectOrder {
	var removed schemaObjectOrder
	for recorded, keys := range order {
		if recorded == path || strings.HasPrefix(recorded, path+"/") {
			if removed == nil {
				removed = schemaObjectOrder{}
			}
			removed[recorded] = keys
			delete(order, recorded)
		}
	}
	return removed
}

// mayBeArrayIndex reports whether key can be an array index: ASCII digits only. It keeps ParseUint, which allocates an error for every other key, off the common path.
func mayBeArrayIndex(key string) bool {
	if key == "" || len(key) > 10 {
		return false
	}
	for i := 0; i < len(key); i++ {
		if key[i] < '0' || key[i] > '9' {
			return false
		}
	}
	return true
}

func hasArrayIndexKey(keys []string) bool {
	return slices.ContainsFunc(keys, mayBeArrayIndex)
}

func javascriptObjectKeyOrder(keys []string) []string {
	if !hasArrayIndexKey(keys) {
		return keys
	}
	type indexKey struct {
		key   string
		index uint64
	}
	var indices []indexKey
	var names []string
	for _, key := range keys {
		if mayBeArrayIndex(key) {
			if index, err := strconv.ParseUint(key, 10, 32); err == nil && index < 1<<32-1 && strconv.FormatUint(index, 10) == key {
				indices = append(indices, indexKey{key, index})
				continue
			}
		}
		names = append(names, key)
	}
	sortx.Func(indices, func(a, b indexKey) int { return cmp.Compare(a.index, b.index) })
	result := make([]string, 0, len(keys))
	for _, key := range indices {
		result = append(result, key.key)
	}
	return append(result, names...)
}

func orderedSchemaKeys(value map[string]any, order schemaObjectOrder, path string) []string {
	keys := make([]string, 0, len(value))
	seen := make(map[string]bool, len(value))
	for _, key := range order[path] {
		if _, ok := value[key]; ok && !seen[key] {
			keys = append(keys, key)
			seen[key] = true
		}
	}
	var rest []string
	for key := range value {
		if !seen[key] {
			rest = append(rest, key)
		}
	}
	slices.Sort(rest)
	return javascriptObjectKeyOrder(append(keys, rest...))
}

func marshalSchemaWithOrder(value any, order schemaObjectOrder, path string) ([]byte, error) {
	return appendSchemaWithOrder(nil, value, order, path, nil)
}

// schemaContainer identifies a map or slice being walked: encoding/json's own cycle key, the address of the first element or
// bucket and the length.
type schemaContainer struct {
	address uintptr
	length  int
}

// schemaWalk is the state of a checked walk: the containers on the path from the root to the value being walked. A container
// met again on that path is a cycle, which encoding/json reports as an error, so the walk hands it back instead of looping.
type schemaWalk struct {
	path []schemaContainer
}

// enter records a container as being walked and reports false when it is already on the path. identity is the map or a
// pointer to the slice's first element, which are pointer-shaped and so are boxed without allocating. A container with no
// member cannot lead back to itself, so a caller skips an empty one.
func (walk *schemaWalk) enter(identity any, length int) bool {
	container := schemaContainer{address: reflect.ValueOf(identity).Pointer(), length: length}
	if slices.Contains(walk.path, container) {
		return false
	}
	walk.path = append(walk.path, container)
	return true
}

func (walk *schemaWalk) leave() {
	walk.path = walk.path[:len(walk.path)-1]
}

// errSchemaUnchecked stops a checked walk at a cycle, or at a value whose encoding/json validity the walk does not decide.
var errSchemaUnchecked = errors.New("schema needs encoding/json validation")

// appendSchemaWithOrder appends JSON.stringify(value) with object keys in their recorded order. A scalar's path is never
// looked up, so only a container member gets one. A non-nil walk makes it checked: it stops at a cycle and
// admits only values that encoding/json and JSON.stringify encode alike, reporting errSchemaUnchecked otherwise. A nil walk
// walks everything.
func appendSchemaWithOrder(out []byte, value any, order schemaObjectOrder, path string, walk *schemaWalk) ([]byte, error) {
	var err error
	switch value := value.(type) {
	case map[string]any:
		if value == nil {
			return append(out, "null"...), nil
		}
		walked := walk != nil && len(value) > 0
		if walked && !walk.enter(value, len(value)) {
			return nil, errSchemaUnchecked
		}
		out = append(out, '{')
		for i, key := range orderedSchemaKeys(value, order, path) {
			if i > 0 {
				out = append(out, ',')
			}
			out = jsstring.AppendString(out, key)
			out = append(out, ':')
			member, memberPath := value[key], ""
			if isSchemaContainer(member) {
				memberPath = schemaPath(path, key)
			}
			if out, err = appendSchemaWithOrder(out, member, order, memberPath, walk); err != nil {
				return nil, err
			}
		}
		if walked {
			walk.leave()
		}
		return append(out, '}'), nil
	case []any:
		if value == nil {
			return append(out, "null"...), nil
		}
		walked := walk != nil && len(value) > 0
		if walked && !walk.enter(&value[0], len(value)) {
			return nil, errSchemaUnchecked
		}
		out = append(out, '[')
		for i, item := range value {
			if i > 0 {
				out = append(out, ',')
			}
			itemPath := ""
			if isSchemaContainer(item) {
				itemPath = schemaPath(path, strconv.Itoa(i))
			}
			if out, err = appendSchemaWithOrder(out, item, order, itemPath, walk); err != nil {
				return nil, err
			}
		}
		if walked {
			walk.leave()
		}
		return append(out, ']'), nil
	case string:
		return jsstring.AppendString(out, value), nil
	case bool:
		return strconv.AppendBool(out, value), nil
	case nil:
		return append(out, "null"...), nil
	case float64:
		if walk != nil && (math.IsNaN(value) || math.IsInf(value, 0)) {
			// encoding/json rejects a non-finite number that JSON.stringify writes as null.
			return nil, errSchemaUnchecked
		}
	case int, int64:
	default:
		if walk != nil {
			// Only the types above are known to encode alike in encoding/json and JSON.stringify.
			return nil, errSchemaUnchecked
		}
	}
	encoded, err := jsstring.MarshalJSON(value)
	if err != nil {
		return nil, err
	}
	return append(out, encoded...), nil
}

// isSchemaContainer reports whether appendSchemaWithOrder walks value's members, which is when value's path matters.
func isSchemaContainer(value any) bool {
	switch value.(type) {
	case map[string]any, []any:
		return true
	}
	return false
}

// UnmarshalJSON keeps schema key order as well as its validated data values. JSON.parse keeps a lone UTF-16 surrogate in a name, a description
// and a schema's keys and text, and Pi sends a tool as it was parsed (anthropic-messages.ts:1925-1936 convertTools sanitizes nothing);
// encoding/json reads one as U+FFFD, so a declaration that holds the escape of a surrogate is read by the decoder that keeps the unit.
func (tool *ToolSchema) UnmarshalJSON(data []byte) error {
	type wire ToolSchema
	var decoded wire
	var envelope struct {
		*wire
		ConstrainedSampling json.RawMessage `json:"constrainedSampling"`
	}
	envelope.wire = &decoded
	if err := jsstring.UnmarshalKeepingSurrogates(data, &envelope); err != nil {
		return err
	}
	if value := envelope.ConstrainedSampling; len(value) > 0 {
		if bytes.Equal(bytes.TrimSpace(value), []byte("false")) {
			decoded.ConstrainedSamplingDisabled = true
		} else if err := json.Unmarshal(value, &decoded.ConstrainedSampling); err != nil {
			return err
		}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	if parameters, ok := fields["parameters"]; ok {
		order, err := readSchemaObjectOrder(parameters)
		if err != nil {
			return err
		}
		decoded.parameterOrder = order
	}
	*tool = ToolSchema(decoded)
	return nil
}

// MarshalJSON preserves imported parameter ordering when tool definitions cross a session or SDK boundary.
// A lone UTF-16 surrogate in the name or the description is written as its escape, as JSON.stringify writes the tool into a session line and
// an RPC line (session-manager.ts:1188, rpc/jsonl.ts:11); encoding/json alone writes U+FFFD for each of its bytes.
func (tool ToolSchema) MarshalJSON() ([]byte, error) {
	var sampling json.RawMessage
	switch {
	case tool.ConstrainedSampling != nil:
		encoded, err := jsstring.MarshalKeepingSurrogates(tool.ConstrainedSampling)
		if err != nil {
			return nil, err
		}
		sampling = encoded
	case tool.ConstrainedSamplingDisabled:
		sampling = json.RawMessage("false")
	}
	if tool.parameterOrder == nil {
		return jsstring.MarshalKeepingSurrogates(struct {
			Name                string          `json:"name"`
			Description         string          `json:"description"`
			Parameters          map[string]any  `json:"parameters"`
			PromptGuidelines    []string        `json:"promptGuidelines,omitempty"`
			ConstrainedSampling json.RawMessage `json:"constrainedSampling,omitempty"`
		}{tool.Name, tool.Description, tool.Parameters, tool.PromptGuidelines, sampling})
	}
	parameters, err := marshalToolParameters(tool.Parameters, tool.parameterOrder)
	if err != nil {
		return nil, err
	}
	return jsstring.MarshalKeepingSurrogates(struct {
		Name                string          `json:"name"`
		Description         string          `json:"description"`
		Parameters          json.RawMessage `json:"parameters"`
		PromptGuidelines    []string        `json:"promptGuidelines,omitempty"`
		ConstrainedSampling json.RawMessage `json:"constrainedSampling,omitempty"`
	}{tool.Name, tool.Description, parameters, tool.PromptGuidelines, sampling})
}

// ParametersJSON encodes Parameters as JSON.stringify writes the schema: a decoded schema keeps its authored member order, and an object the order does not record (a Go-authored map) has sorted members.
func (tool ToolSchema) ParametersJSON() ([]byte, error) {
	return marshalToolParameters(tool.Parameters, tool.parameterOrder)
}

// marshalToolParameters writes a tool's JSON Schema parameters with each object's members in the order JSON.stringify writes them: the
// authored order of a decoded schema, and sorted order for an object the order does not record (a Go-authored map).
func marshalToolParameters(parameters map[string]any, order schemaObjectOrder) ([]byte, error) {
	if order == nil {
		//portlint:allow mapkeyorder no recorded order: a Go-authored map has no insertion order for JSON.stringify to keep, so its members are sorted (doc above)
		return jsstring.MarshalKeepingSurrogates(parameters)
	}
	var pathStorage [16]schemaContainer
	encoded, err := appendSchemaWithOrder(nil, parameters, order, "", &schemaWalk{path: pathStorage[:0]})
	if err != nil {
		// A cycle or an unsupported value fails as encoding/json reports it; anything else is walked unchecked.
		//portlint:allow mapkeyorder only the encode error is used; the bytes are discarded
		if _, invalid := json.Marshal(parameters); invalid != nil {
			return nil, invalid
		}
		if !errors.Is(err, errSchemaUnchecked) {
			return nil, err
		}
		if encoded, err = marshalSchemaWithOrder(parameters, order, ""); err != nil {
			return nil, err
		}
	}
	return encoded, nil
}

// Pi hands the onPayload hook the object a provider's buildParams created, and JSON.stringify of that object writes its members in the order the code created
// them. A provider that hands the hook a map[string]any (Google, Vertex and pi-messages build theirs that way, so an in-process handler can read and edit
// it in place) has no order to give: a Go map writes its members sorted. The provider therefore holds the order of the map it hands out for the length of the
// hook call, and MarshalHookPayload, which writes the payload for an extension in another process, writes the members it names in that order.

// HookObjectOrder is the member order of one object of a hook payload: the members Pi's code creates, in that order, and for a member that is an object (or a list
// of objects, each element) the order of that object. A member it does not describe is written as any value is (a typed value in its own order, a map sorted).
type HookObjectOrder struct {
	Keys   []string
	Nested map[string]*HookObjectOrder
}

// hookPayloads holds the member order of each payload map a provider has handed to a hook that has not returned, by the map's address. Only a request with a
// hook registered reaches it, and the provider releases a payload with a deferred call, so an entry lives exactly as long as the hook call that holds the map
// (an error, a cancellation or a panic in the hook included): no entry outlives its map, so the collector cannot give its address to another map.
var hookPayloads struct {
	sync.Mutex
	held []heldHookPayload
}

type heldHookPayload struct {
	key   uintptr
	order *HookObjectOrder
}

// HookPayloadHold is one payload held by HoldHookPayload.
type HookPayloadHold struct{ key uintptr }

// HoldHookPayload records the member order of payload until the returned hold is released, which the provider does, deferred, when the hook has returned.
func HoldHookPayload(payload map[string]any, order *HookObjectOrder) HookPayloadHold {
	key := reflect.ValueOf(payload).Pointer()
	hookPayloads.Lock()
	hookPayloads.held = append(hookPayloads.held, heldHookPayload{key: key, order: order})
	hookPayloads.Unlock()
	return HookPayloadHold{key: key}
}

// Release forgets the payload: its entry is replaced by the last one and the slice keeps its capacity, so a request allocates nothing once the registry has grown to the requests in flight.
func (hold HookPayloadHold) Release() {
	hookPayloads.Lock()
	defer hookPayloads.Unlock()
	held := hookPayloads.held
	for i := len(held) - 1; i >= 0; i-- {
		if held[i].key == hold.key {
			held[i] = held[len(held)-1]
			held[len(held)-1] = heldHookPayload{}
			hookPayloads.held = held[:len(held)-1]
			return
		}
	}
}

// callPayloadHook runs a provider's onPayload hook with the member order of its map payload held for the length of the call.
func callPayloadHook(hook func(any, *Model) (any, error), payload map[string]any, order *HookObjectOrder, model *Model) (any, error) {
	defer HoldHookPayload(payload, order).Release()
	return hook(payload, model)
}

// MarshalHookPayload writes the payload an onPayload hook was handed as JSON.stringify writes the object Pi hands its hook: the members Pi's provider
// creates in the order it creates them, then any member a handler added in place, sorted (a Go map remembers no insertion order, so that is the one case where
// two or more members added in place by an in-process handler are not in the order they were added). ok is false for a payload no provider holds, which the
// caller writes as it writes any value.
func MarshalHookPayload(payload any) (encoded []byte, ok bool, err error) {
	object, isMap := payload.(map[string]any)
	if !isMap {
		return nil, false, nil
	}
	key := reflect.ValueOf(object).Pointer()
	var order *HookObjectOrder
	hookPayloads.Lock()
	for _, entry := range hookPayloads.held {
		if entry.key == key {
			order = entry.order
		}
	}
	hookPayloads.Unlock()
	if order == nil {
		return nil, false, nil
	}
	encoded, err = marshalOrderedHookObject(object, order)
	return encoded, err == nil, err
}

// marshalOrderedHookValue writes value under order: a map in the order's members, a list of maps with each element in it, anything else as any value.
func marshalOrderedHookValue(value any, order *HookObjectOrder) ([]byte, error) {
	if order == nil {
		return marshalRequestBody(value)
	}
	switch typed := value.(type) {
	case map[string]any:
		return marshalOrderedHookObject(typed, order)
	case []map[string]any:
		out := []byte{'['}
		for i, element := range typed {
			if i > 0 {
				out = append(out, ',')
			}
			encoded, err := marshalOrderedHookObject(element, order)
			if err != nil {
				return nil, err
			}
			out = append(out, encoded...)
		}
		return append(out, ']'), nil
	case []any:
		out := []byte{'['}
		for i, element := range typed {
			if i > 0 {
				out = append(out, ',')
			}
			encoded, err := marshalOrderedHookValue(element, order)
			if err != nil {
				return nil, err
			}
			out = append(out, encoded...)
		}
		return append(out, ']'), nil
	}
	return marshalRequestBody(value)
}

func marshalOrderedHookObject(object map[string]any, order *HookObjectOrder) ([]byte, error) {
	members := make([]jsonMember, 0, len(object))
	known := make(map[string]bool, len(order.Keys))
	for _, key := range order.Keys {
		known[key] = true
	}
	encode := func(key string, value any) (jsonMember, error) {
		encoded, err := marshalOrderedHookValue(value, order.Nested[key])
		return jsonMember{key: key, value: encoded}, err
	}
	for _, key := range order.Keys {
		if value, present := object[key]; present {
			member, err := encode(key, value)
			if err != nil {
				return nil, err
			}
			members = append(members, member)
		}
	}
	// A member the order does not name is one a caller or a handler added: Pi creates it after the named ones, in the order it was assigned, which a Go map
	// does not keep, so it follows in byte order. An array-index key (a handler's "9") enumerates first in an ECMAScript object, whoever created it.
	var extraKeys []string
	for key := range object {
		if !known[key] {
			extraKeys = append(extraKeys, key)
		}
	}
	slices.Sort(extraKeys)
	extra := make([]jsonMember, 0, len(extraKeys))
	for _, key := range extraKeys {
		member, err := encode(key, object[key])
		if err != nil {
			return nil, err
		}
		extra = append(extra, member)
	}
	members = append(members, extra...)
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
		out = append(out, member.value...)
	}
	return append(out, '}'), nil
}
