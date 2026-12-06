package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	sdkjson "github.com/MichaelKinsy/PiG/extensions/sdk/json"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsclock"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonwire"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/lazyregexp"
	"github.com/MichaelKinsy/PiG/internal/nodeurl"
	"github.com/MichaelKinsy/PiG/internal/orderedjson"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/internal/stdlib/weak"
	"github.com/MichaelKinsy/PiG/telemetry"
	"io"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// OperationSignal normalizes an optional public signal without imposing a deadline: a nil signal becomes a context that is never cancelled.
//
// upstream: packages/ai/src/utils/abort.ts:operationSignal
func OperationSignal(signal context.Context) context.Context {
	if signal == nil {
		//portlint:allow ctxmapping a nil signal is the case this function normalizes: abort.ts operationSignal substitutes a signal that never aborts
		return context.Background()
	}
	return signal
}

// RaceWithAbortSignal runs operation and stops waiting for it when signal is cancelled. The operation is never interrupted: it runs to completion on its own goroutine and its result is dropped, so an abandoned operation is observed through settlement as in the upstream promise race. The cancellation cause is returned when the signal wins, including a signal that is already cancelled when the race starts; otherwise the operation's value and error are returned. A nil signal waits for the operation alone.
//
// upstream: packages/ai/src/utils/abort.ts:raceWithAbortSignal
func RaceWithAbortSignal[T any](signal context.Context, operation func() (T, error)) (T, error) {
	var zero T
	if signal == nil {
		return operation()
	}
	type outcome struct {
		value T
		err   error
	}
	settled := make(chan outcome, 1)
	go func() {
		value, err := operation()
		settled <- outcome{value, err}
	}()
	if signal.Err() != nil {
		return zero, context.Cause(signal)
	}
	select {
	case result := <-settled:
		return result.value, result.err
	case <-signal.Done():
		return zero, context.Cause(signal)
	}
}

// nodeTimerMaxMs is Node's TIMEOUT_MAX, the largest delay setTimeout accepts.
const nodeTimerMaxMs = 1<<31 - 1

// nodeTimerFallbackMs is the delay Node's setTimeout substitutes for one it cannot honour (lib/internal/timers.js Timeout: "after = 1").
const nodeTimerFallbackMs = 1

// nodeTimerDuration is the delay Node's setTimeout actually waits for ms: fractions truncate, and a value that is NaN, below 1 or above 2^31-1 waits 1ms.
func nodeTimerDuration(ms float64) time.Duration {
	if math.IsNaN(ms) || ms < 1 || ms > nodeTimerMaxMs {
		return nodeTimerFallbackMs * time.Millisecond
	}
	return time.Duration(math.Trunc(ms)) * time.Millisecond
}

// Sleep waits ms milliseconds as Node's setTimeout would, or until ctx is cancelled. A context that is already cancelled fails at once, even for a zero delay, and a cancellation during the wait stops the timer. Both return the cancellation cause, as the upstream promise rejects with signal.reason.
//
// upstream: packages/ai/src/utils/sleep.ts:1
func Sleep(ctx context.Context, ms float64) error {
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	timer := time.NewTimer(nodeTimerDuration(ms))
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

// AbortReason is signal.reason for a cancelled ctx: the error an aborted operation rejects with, as signal.throwIfAborted() and raceWithAbortSignal do. A plain cancellation is Node's DOMException AbortError, "This operation was aborted", wrapping context.Canceled; a cancellation cause keeps its own error. It is nil while ctx is live.
func AbortReason(ctx context.Context) error {
	return fetchAbortError(ctx)
}

// CombinedAbortSignal is the result of [CombineAbortSignals]. Signal is nil when no signal was supplied. Cleanup releases the listeners the combination installed.
//
// upstream: packages/ai/src/utils/abort-signals.ts:1
type CombinedAbortSignal struct {
	Signal  context.Context
	Cleanup func()

	// abort is the combination's own cancel function; the supplied signals call it.
	abort context.CancelCauseFunc
}

// CombineAbortSignals returns one signal that aborts when any supplied signal aborts, with that signal's cause. Nil signals are ignored, no signal gives a nil Signal, and a single signal is returned as it is. A signal that is already cancelled cancels the combination before it is returned, and the signals after it are not observed. Cleanup stops observing the supplied signals. A Go context has no synchronous abort listener, so the combination follows a supplied signal one goroutine hop after that signal is cancelled; wait on Signal.Done rather than reading Err straight after the cancel.
//
// upstream: packages/ai/src/utils/abort-signals.ts:6
func CombineAbortSignals(signals ...context.Context) CombinedAbortSignal {
	var active []context.Context
	for _, signal := range signals {
		if signal != nil {
			active = append(active, signal)
		}
	}
	switch len(active) {
	case 0:
		return CombinedAbortSignal{Cleanup: func() {}}
	case 1:
		return CombinedAbortSignal{Signal: active[0], Cleanup: func() {}}
	}
	combined, abort := context.WithCancelCause(context.Background())
	var stops []func() bool
	for _, signal := range active {
		signal := signal
		if signal.Err() != nil {
			abort(context.Cause(signal))
			break
		}
		stops = append(stops, compat.AfterFunc(signal, func() { abort(context.Cause(signal)) }))
	}
	return CombinedAbortSignal{Signal: combined, abort: abort, Cleanup: func() {
		for _, stop := range stops {
			stop()
		}
	}}
}

// accumulatedString appends deltas to a growing string without copying the earlier bytes each time. The strings it returns share its buffer; the buffer only ever grows past the bytes already returned, so they stay immutable.
type accumulatedString struct{ buffer strings.Builder }

// append is current+delta as JavaScript's `+=` joins them. When current is not what the buffer holds, because the owner replaced it, the buffer
// restarts from current. A high surrogate that ends current and a low surrogate that starts delta are one character: a server that escapes
// everything outside ASCII can split a character over two deltas, and the joined text holds it in its four bytes, not as two halves.
func (accumulated *accumulatedString) append(current, delta string) string {
	if accumulated.buffer.String() != current {
		accumulated.buffer.Reset()
		accumulated.buffer.Grow(len(current) + len(delta))
		accumulated.buffer.WriteString(current)
	}
	if jsstring.JoinsSurrogates(current, delta) {
		joined := jsstring.Concat(current, delta)
		accumulated.buffer.Reset()
		accumulated.buffer.WriteString(joined)
		return accumulated.buffer.String()
	}
	accumulated.buffer.WriteString(delta)
	return accumulated.buffer.String()
}

// Ports packages/ai/src/cache-warming.ts (Pi c9552c7d, #11857): the prompt cache warming policy shared by every host: when a refresh is due, whether a request can be replayed, and whether a refresh pays for itself. Hosts own the scheduling; this file owns the numbers. internal/codingagent's CacheWarmer and p2's cache-warming plugin both schedule on it.

// CacheWarmingAction is whether a refresh is sent ("warm") or warming ends until the next real request ("stop").
type CacheWarmingAction string

// The actions of upstream's CacheWarmingAction union.
const (
	CacheWarmingActionWarm CacheWarmingAction = "warm"
	CacheWarmingActionStop CacheWarmingAction = "stop"
)

// CacheWarmingPhase is "streaming" while the agent run that sent the request is still active, "idle" after it settled.
type CacheWarmingPhase string

// The phases of upstream's CacheWarmingPhase union.
const (
	CacheWarmingPhaseStreaming CacheWarmingPhase = "streaming"
	CacheWarmingPhaseIdle      CacheWarmingPhase = "idle"
)

// CacheWarmingDecision holds the inputs and outcome of one warm-or-stop decision.
type CacheWarmingDecision struct {
	Phase CacheWarmingPhase `json:"phase"`
	// WarmCost is the price of this refresh: a cache read of the prompt plus one output token.
	WarmCost float64 `json:"warmCost"`
	// MissCost is the extra price of the next real request if the cache entry is lost.
	MissCost float64 `json:"missCost"`
	// ContinuationProbability is the estimated chance that a real request arrives before the entry expires.
	ContinuationProbability float64 `json:"continuationProbability"`
	// ExpectedSavings is ContinuationProbability*MissCost - WarmCost.
	ExpectedSavings float64 `json:"expectedSavings"`
	// EconomicsAvailable is false when the prompt size or the model's prices are unknown.
	EconomicsAvailable bool `json:"economicsAvailable"`
	// Action is "warm" when ExpectedSavings is at least CacheWarmingMinimumExpectedSavings.
	Action CacheWarmingAction `json:"action"`
}

const (
	// CacheWarmingMaxAgeMs (CACHE_WARMING_MAX_AGE_MS): streaming warming never continues past this long after the real request that started it.
	// upstream: packages/ai/src/cache-warming.ts:CACHE_WARMING_MAX_AGE_MS
	CacheWarmingMaxAgeMs int64 = 60 * 60_000
	// CacheWarmingMaxIdleAgeMs (CACHE_WARMING_MAX_IDLE_AGE_MS): idle warming uses a shorter horizon because continuation estimates become less reliable with age.
	// upstream: packages/ai/src/cache-warming.ts:CACHE_WARMING_MAX_IDLE_AGE_MS
	CacheWarmingMaxIdleAgeMs int64 = 30 * 60_000
	// CacheWarmingMinimumExpectedSavings (CACHE_WARMING_MINIMUM_EXPECTED_SAVINGS): a refresh is sent only when it is expected to save at least this many dollars.
	CacheWarmingMinimumExpectedSavings = 0.05
	// CacheWarmingIdleContinuationProbability (CACHE_WARMING_IDLE_CONTINUATION_PROBABILITY) is the chance that a real request arrives before the cache entry expires while the agent sits idle. Measured from Pi's own usage; per-session estimates were not better than this constant.
	CacheWarmingIdleContinuationProbability = 0.15
)

// GetCacheWarmingDelayMs refreshes at 90% of the TTL while preserving at least ten seconds of margin. The bool is false when the TTL is too short. The delay is a float64 like the JavaScript number: a lifetime from a models.json promptCache can exceed the int64 range.
func GetCacheWarmingDelayMs(ttlMs float64) (float64, bool) {
	// upstream: packages/ai/src/cache-warming.ts:getCacheWarmingDelayMs
	if ttlMs <= 10_000 {
		return 0, false
	}
	return compat.Max(1, math.Floor(math.Min(ttlMs*0.9, ttlMs-10_000))), true
}

// GetPromptCacheTtlMs returns the model's prompt-cache lifetime for the request's retention, from the model's promptCache tier. Explicit retention wins over the environment; none or a missing tier has no lifetime.
func GetPromptCacheTtlMs(model *Model, options StreamOptions) (float64, bool) {
	retention := string(options.CacheRetention)
	if retention == "" {
		retention = "short"
		if getProviderEnvValue("PI_CACHE_RETENTION", options.Env) == "long" {
			retention = "long"
		}
	}
	if retention == "none" {
		return 0, false
	}
	seconds, ok := model.PromptCache[retention]
	if !ok {
		return 0, false
	}
	return seconds * 1000, true
}

// IsCacheWarmingReplayable reports whether replaying the request with a one-token output cap leaves its cache entry untouched. Anthropic's budget-based thinking (Claude models without adaptive thinking) derives budget_tokens from max_tokens, and Anthropic keys the message cache on that budget, so only adaptive thinking replays safely: the replay would get a different budget, and the model could still think for thousands of tokens.
func IsCacheWarmingReplayable(model *Model, options StreamOptions) bool {
	reasoning := options.Thinking != ""
	if !reasoning || model.ProviderMeta.API != APIAnthropicMessages {
		return true
	}
	compat := model.ProviderMeta.Compat
	return compat != nil && compat.ForceAdaptiveThinking != nil && *compat.ForceAdaptiveThinking
}

// GetCacheWarmingRequestOptions is a refresh's request: the original's options capped at one output token and without retries, and without replacing the conversation's provider thread state (the refresh repeats the last request). The returned context is signal with the no-retry budget; it carries the request's abort and `maxRetries: 0`, which Go passes beside the options (WithProviderMaxRetries) where upstream sets them in the options object.
func GetCacheWarmingRequestOptions(signal context.Context, options StreamOptions) (context.Context, StreamOptions) {
	options.MaxTokens = 1
	options.DisableContinuation = true
	return WithProviderMaxRetries(signal, 0), options
}

// EvaluateCacheWarming decides whether refreshing the cache entry of a promptTokens-token request pays for itself in phase.
func EvaluateCacheWarming(model *Model, promptTokens int, phase CacheWarmingPhase) CacheWarmingDecision {
	cacheHitCost := cacheWarmingPrice(model, Usage{CacheRead: promptTokens})
	missUsage := Usage{Input: promptTokens}
	if model.Capabilities.CacheWriteCostPer1M > 0 {
		missUsage = Usage{CacheWrite: promptTokens}
	}
	cacheMissCost := cacheWarmingPrice(model, missUsage)
	warmCost := cacheWarmingPrice(model, Usage{CacheRead: promptTokens, Output: 1})
	missCost := math.Max(0, cacheMissCost-cacheHitCost)
	continuationProbability := 1.0
	if phase == CacheWarmingPhaseIdle {
		continuationProbability = CacheWarmingIdleContinuationProbability
	}
	expectedSavings := float64(continuationProbability*missCost) - warmCost
	action := CacheWarmingActionStop
	if expectedSavings >= CacheWarmingMinimumExpectedSavings {
		action = CacheWarmingActionWarm
	}
	return CacheWarmingDecision{
		Phase:                   phase,
		WarmCost:                warmCost,
		MissCost:                missCost,
		ContinuationProbability: continuationProbability,
		ExpectedSavings:         expectedSavings,
		EconomicsAvailable:      promptTokens > 0 && (cacheHitCost > 0 || cacheMissCost > 0),
		Action:                  action,
	}
}

func cacheWarmingPrice(model *Model, usage Usage) float64 {
	return CalculateCost(model, &usage).Total
}

// DiagnosticCoder is implemented by an error that carries a JavaScript-style `error.code`: a string or a number.
type DiagnosticCoder interface {
	DiagnosticCode() any
}

// FormatThrownValue renders a thrown value as text: an error reports its message, or its name when the message is empty, a string is itself, and anything else is formatted like String(value). A nil value is `undefined` (utils/diagnostics.ts formatThrownValue).
func FormatThrownValue(value any) string {
	switch value := value.(type) {
	case nil:
		return "undefined"
	case error:
		if message := value.Error(); message != "" {
			return message
		}
		return errorName(value)
	case string:
		return value
	}
	return fmt.Sprint(value)
}

// errorName is the Go counterpart of `error.name`: the error's Name method when it has one, otherwise "Error". A JavaScript Error subclass that does not assign `name` reports "Error", so the Go type name is never used.
func errorName(err error) string {
	if named, ok := err.(interface{ Name() string }); ok {
		return named.Name()
	}
	return "Error"
}

// ExtractDiagnosticError summarizes a thrown value for a diagnostic. A value that is not an error is reported as a `ThrownValue`. An error reports its name (an empty name is omitted, like upstream's `error.name || undefined`), its message (its name when the message is empty), and a string or numeric code from DiagnosticCoder. Go errors carry no stack, so Stack stays empty (utils/diagnostics.ts extractDiagnosticError).
// pig divergence (D103): JS Error.stack is not modelled; a Go stack would persist build-machine paths.
func ExtractDiagnosticError(value any) DiagnosticErrorInfo {
	err, ok := value.(error)
	if !ok {
		return DiagnosticErrorInfo{Name: "ThrownValue", Message: FormatThrownValue(value)}
	}
	info := DiagnosticErrorInfo{Name: errorName(err), Message: FormatThrownValue(err)}
	if coder, ok := err.(DiagnosticCoder); ok {
		code := coder.DiagnosticCode()
		if code != nil {
			switch reflect.TypeOf(code).Kind() {
			case reflect.String, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
				reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Float32, reflect.Float64:
				// upstream keeps a code only when `typeof code` is "string" or "number".
				info.Code = code
			}
		}
	}
	return info
}

// MarshalJSON writes the diagnostic as Pi's JSON.stringify does: details, when present even if empty, keep the member order they were built or read in.
func (diagnostic AssistantMessageDiagnostic) MarshalJSON() ([]byte, error) {
	var details json.RawMessage
	if diagnostic.Details != nil {
		var err error
		if details, err = orderedjson.MarshalInSourceOrder(map[string]any(diagnostic.Details), diagnostic.detailsOrder); err != nil {
			return nil, err
		}
	}
	// The encoder that called MarshalJSON applies its own HTML escaping to this text.
	return orderedjson.Marshal(struct {
		Type      string               `json:"type"`
		Timestamp int64                `json:"timestamp"`
		Error     *DiagnosticErrorInfo `json:"error,omitempty"`
		Details   json.RawMessage      `json:"details,omitempty"`
	}{diagnostic.Type, diagnostic.Timestamp, diagnostic.Error, details})
}

// UnmarshalJSON reads a diagnostic and keeps the member order of its details, so a diagnostic loaded from a session is written back as Pi writes the parsed object.
func (diagnostic *AssistantMessageDiagnostic) UnmarshalJSON(data []byte) error {
	type plain AssistantMessageDiagnostic
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	*diagnostic = AssistantMessageDiagnostic(decoded)
	if diagnostic.Details != nil {
		var raw struct {
			Details json.RawMessage `json:"details"`
		}
		if err := json.Unmarshal(data, &raw); err != nil {
			return err
		}
		diagnostic.detailsOrder = raw.Details
	}
	return nil
}

// diagnosticDetails builds a details object member by member and records the order Pi's object literal gives the members.
type diagnosticDetails struct {
	values JsonObject
	order  *orderedjson.Object
}

func newDiagnosticDetails() diagnosticDetails {
	return diagnosticDetails{values: JsonObject{}, order: orderedjson.New()}
}

// set adds key. order is JSON text with value's member order when value holds an object whose order the map would lose; nil uses value's own encoding.
func (details diagnosticDetails) set(key string, value any, order json.RawMessage) {
	details.values[key] = value
	if order == nil {
		order, _ = json.Marshal(value)
	}
	details.order.Set(key, order)
}

// attach sets diagnostic's details and their member order.
func (details diagnosticDetails) attach(diagnostic AssistantMessageDiagnostic) AssistantMessageDiagnostic {
	diagnostic.Details = details.values
	diagnostic.detailsOrder, _ = details.order.MarshalJSON()
	return diagnostic
}

// CreateAssistantMessageDiagnostic builds a timestamped diagnostic for a thrown value (utils/diagnostics.ts createAssistantMessageDiagnostic).
func CreateAssistantMessageDiagnostic(diagnosticType string, thrown any, details JsonObject) AssistantMessageDiagnostic {
	info := ExtractDiagnosticError(thrown)
	return AssistantMessageDiagnostic{Type: diagnosticType, Timestamp: time.Now().UnixMilli(), Error: &info, Details: details}
}

// AppendAssistantMessageDiagnostic replaces the message's diagnostics with a new slice that ends with diagnostic, so a slice shared with another message is never written through (utils/diagnostics.ts appendAssistantMessageDiagnostic).
func AppendAssistantMessageDiagnostic(message *AssistantMessage, diagnostic AssistantMessageDiagnostic) {
	diagnostics := make([]AssistantMessageDiagnostic, 0, len(message.Diagnostics)+1)
	diagnostics = append(diagnostics, message.Diagnostics...)
	diagnostics = append(diagnostics, diagnostic)
	message.Diagnostics = diagnostics
}

// Context-size estimation for provider transcripts. Mirrors upstream
// packages/ai/src/utils/estimate.ts, which sizes a request by the most recent
// applicable assistant usage plus a chars/3.5 estimate of the messages after it.
// Lengths are JavaScript string lengths (UTF-16 code units).

const (
	charsPerToken       = 3.5
	estimatedImageChars = 4800
)

// ContextUsageEstimate is an estimated context size. LastUsageIndex is the
// index of the message whose usage the estimate starts from, or -1 for
// upstream's null.
type ContextUsageEstimate struct {
	Tokens         int
	UsageTokens    int
	TrailingTokens int
	LastUsageIndex int
}

// CalculateContextTokens returns the context size a usage block reports: the
// provider total, else the sum of its components.
func CalculateContextTokens(usage Usage) int {
	if usage.TotalTokens != 0 {
		return usage.TotalTokens
	}
	return usage.Input + usage.Output + usage.CacheRead + usage.CacheWrite
}

func ceilDiv(chars int) int {
	return int(math.Ceil(float64(chars) / charsPerToken))
}

// JSONStringifyLength returns the JavaScript length (UTF-16 code units) of
// JSON.stringify(value), or of "[unserializable]" when value cannot be
// encoded (estimate.ts safeJsonStringify). It counts the text JSON.stringify
// writes: no HTML escaping, negative zero as 0, line separators literally.
func JSONStringifyLength(value any) int {
	if object, ok := value.(JsonObject); ok {
		// The arguments of a tool call: the counter reads the map type the object is defined as.
		value = map[string]any(object)
	}
	length, err := jsstring.StringifyLength(value)
	if err != nil {
		return len("[unserializable]")
	}
	return length
}

// EstimateTextTokens estimates text at 3.5 characters per token.
func EstimateTextTokens(text string) int {
	return ceilDiv(utf16Length(text))
}

// EstimateTextAndImageContentTokens estimates string or block content at 3.5 characters per token, counting each image as 4800 characters (estimate.ts estimateTextAndImageContentTokens).
func EstimateTextAndImageContentTokens(content UserContent) int {
	switch content := content.(type) {
	case UserText:
		return EstimateTextTokens(string(content))
	case UserContentBlocks:
		return ceilDiv(contentBlockChars(content))
	}
	return 0
}

func contentBlockChars[T ContentBlock](blocks []T) int {
	chars := 0
	for _, block := range blocks {
		if text, ok := any(block).(TextContent); ok {
			chars += utf16Length(text.Text)
		} else {
			chars += estimatedImageChars
		}
	}
	return chars
}

// GetSystemMessageText renders a system message as its content followed by its
// non-removed sections (upstream getSystemMessageText).
func GetSystemMessageText(message SystemMessage) string {
	var parts []string
	switch content := message.Content.(type) {
	case SystemText:
		parts = append(parts, string(content))
	case SystemTextBlocks:
		texts := make([]string, len(content))
		for i, block := range content {
			texts[i] = block.Text
		}
		parts = append(parts, strings.Join(texts, "\n"))
	}
	for _, section := range message.Sections {
		if section.Value != nil {
			parts = append(parts, *section.Value)
		}
	}
	nonEmpty := parts[:0]
	for _, part := range parts {
		if part != "" {
			nonEmpty = append(nonEmpty, part)
		}
	}
	return strings.Join(nonEmpty, "\n\n")
}

func estimateToolsTokens[T any](tools []T) int {
	if len(tools) == 0 {
		return 0
	}
	return ceilDiv(JSONStringifyLength(tools))
}

// EstimateMessageTokens estimates one transcript message: system text with
// its tool changes, text and image content, or assistant text, thinking, and
// tool calls.
func EstimateMessageTokens(message Message) int {
	switch message := message.(type) {
	case SystemMessage:
		return EstimateTextTokens(GetSystemMessageText(message)) + estimateToolsTokens(message.ToolsAdded) + estimateToolsTokens(message.ToolsRemoved)
	case UserMessage:
		return EstimateTextAndImageContentTokens(message.Content)
	case ToolResultMessage:
		return ceilDiv(contentBlockChars(message.Content))
	case AssistantMessage:
		chars := 0
		for _, block := range message.Content {
			switch block := block.(type) {
			case TextContent:
				chars += utf16Length(block.Text)
			case ThinkingContent:
				chars += utf16Length(block.Thinking)
			case ToolCall:
				chars += utf16Length(block.Name) + JSONStringifyLength(block.Arguments)
			}
		}
		return ceilDiv(chars)
	}
	return 0
}

func messageTimestamp(message Message) int64 {
	switch message := message.(type) {
	case SystemMessage:
		return message.Timestamp
	case UserMessage:
		return message.Timestamp
	case AssistantMessage:
		return message.Timestamp
	case ToolResultMessage:
		return message.Timestamp
	}
	return 0
}

// lastAssistantUsageIndex returns the index of the last assistant message
// whose usage still describes its prefix, or -1. A response is skipped when it
// was aborted or errored, reports no usage, or is older than a message before
// it, as when a compaction summary is inserted ahead of retained history.
func lastAssistantUsageIndex(messages []Message) int {
	index := -1
	latestPrefixTimestamp := int64(math.MinInt64)
	for i, message := range messages {
		if assistant, ok := message.(AssistantMessage); ok &&
			assistant.Timestamp >= latestPrefixTimestamp &&
			assistant.StopReason != StopReasonAborted && assistant.StopReason != StopReasonError &&
			CalculateContextTokens(assistant.Usage) > 0 {
			index = i
		}
		latestPrefixTimestamp = compat.Max(latestPrefixTimestamp, messageTimestamp(message))
	}
	return index
}

// ContextTokensSource is the input of EstimateContextTokens: a transcript or its messages (estimate.ts `TranscriptContext | readonly Message[]`).
type ContextTokensSource interface {
	[]Message | TranscriptContext
}

// EstimateContextTokens estimates a transcript's context size from the last
// applicable assistant usage plus the messages after it, or from every
// message when no usage applies.
func EstimateContextTokens[T ContextTokensSource](context T) ContextUsageEstimate {
	var messages []Message
	switch source := any(context).(type) {
	case TranscriptContext:
		messages = source.borrowed()
	case []Message:
		messages = source
	}
	if index := lastAssistantUsageIndex(messages); index >= 0 {
		usageTokens := CalculateContextTokens(messages[index].(AssistantMessage).Usage)
		trailing := 0
		for _, message := range messages[index+1:] {
			trailing += EstimateMessageTokens(message)
		}
		return ContextUsageEstimate{Tokens: usageTokens + trailing, UsageTokens: usageTokens, TrailingTokens: trailing, LastUsageIndex: index}
	}
	tokens := 0
	for _, message := range messages {
		tokens += EstimateMessageTokens(message)
	}
	return ContextUsageEstimate{Tokens: tokens, TrailingTokens: tokens, LastUsageIndex: -1}
}

// formFields is the Record<string, string> that Pi passes to `new URLSearchParams(fields)`: name/value pairs in insertion order,
// serialized by the WHATWG application/x-www-form-urlencoded serializer. url.Values.Encode sorts the keys and uses QueryEscape,
// which differs on '*' and '~'.
type formFields [][2]string

// Encode is URLSearchParams.toString().
func (fields formFields) Encode() string {
	var out strings.Builder
	for index, field := range fields {
		if index > 0 {
			out.WriteByte('&')
		}
		out.WriteString(nodeurl.FormURLEncode(field[0]))
		out.WriteByte('=')
		out.WriteString(nodeurl.FormURLEncode(field[1]))
	}
	return out.String()
}

// jsSpaceClass is the JavaScript \s class; Go's \s is ASCII-only and lacks \v and the Unicode spaces.
const jsSpaceClass = `[\t\n\v\f\r \x{a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}\x{feff}]`

// jsDotClass is the JavaScript "." without the s flag; Go's "." still matches \r, U+2028 and U+2029.
const jsDotClass = `[^\n\r\x{2028}\x{2029}]`

// overflowPatterns detect context overflow errors from different providers.
// Mirrors upstream OVERFLOW_PATTERNS (packages/ai/src/utils/overflow.ts).
var overflowPatterns = []*lazyregexp.Regexp{
	lazyregexp.NewJSIgnoreCase(`prompt (?:is )?too long`),                                                                                     // Anthropic and z.ai token overflow
	lazyregexp.NewJSIgnoreCase(`prompt exceeds max length`),                                                                                   // z.ai CN endpoint token overflow
	lazyregexp.NewJSIgnoreCase(`(?:^|[^a-z0-9_])request_too_large(?:[^a-z0-9_]|$)`),                                                           // Anthropic request byte-size error code, not a longer identifier
	lazyregexp.NewJSIgnoreCase(`input is too long for requested model`),                                                                       // Amazon Bedrock
	lazyregexp.NewJSIgnoreCase(`exceeds the context window`),                                                                                  // OpenAI (Completions & Responses API)
	lazyregexp.NewJSIgnoreCase(`exceeds (?:the )?(?:model'?s )?maximum context length(?: of [\d,]+ tokens?|` + jsSpaceClass + `*\([\d,]+\))`), // OpenAI-compatible proxies (LiteLLM)
	lazyregexp.NewJSIgnoreCase(`context window exceeded`),                                                                                     // LiteLLM pre-call check (ContextWindowExceededError)
	lazyregexp.NewJSIgnoreCase(`input token count` + jsDotClass + `*exceeds the maximum`),                                                     // Google (Gemini)
	lazyregexp.NewJSIgnoreCase(`maximum prompt length is \d+`),                                                                                // xAI (Grok)
	lazyregexp.NewJSIgnoreCase(`reduce the length of the messages`),                                                                           // Groq
	lazyregexp.NewJSIgnoreCase(`maximum context length is \d+ tokens`),                                                                        // OpenRouter (most backends)
	lazyregexp.NewJSIgnoreCase(`exceeds (?:the )?maximum allowed input length of [\d,]+ tokens?`),                                             // OpenRouter/Poolside
	lazyregexp.NewJSIgnoreCase(`input \(\d+ tokens\) is longer than the model'?s context length \(\d+ tokens\)`),                              // Together AI
	lazyregexp.NewJSIgnoreCase(`exceeds the limit of \d+`),                                                                                    // GitHub Copilot
	lazyregexp.NewJSIgnoreCase(`exceeds the available context size`),                                                                          // llama.cpp server
	lazyregexp.NewJSIgnoreCase(`greater than the context length`),                                                                             // LM Studio
	lazyregexp.NewJSIgnoreCase(`context window exceeds limit`),                                                                                // MiniMax
	lazyregexp.NewJSIgnoreCase(`exceeded model token limit`),                                                                                  // Kimi For Coding
	lazyregexp.NewJSIgnoreCase(`too large for model with \d+ maximum context length`),                                                         // Mistral
	lazyregexp.NewJSIgnoreCase(`prompt has [\d,]+ tokens?, but the configured context size is [\d,]+ tokens?`),                                // DS4 server
	lazyregexp.NewJSIgnoreCase(`model_context_window_exceeded`),                                                                               // z.ai non-standard finish_reason surfaced as error text
	lazyregexp.NewJSIgnoreCase(`prompt too long; exceeded (?:max )?context length`),                                                           // Ollama explicit overflow error
	lazyregexp.NewJSIgnoreCase(`range of input length should be`),                                                                             // DashScope / Qwen Token Plan
	lazyregexp.NewJSIgnoreCase(`context[_ ]length[_ ]exceeded`),                                                                               // Generic fallback
	lazyregexp.NewJSIgnoreCase(`too many tokens`),                                                                                             // Generic fallback
	lazyregexp.NewJSIgnoreCase(`token limit exceeded`),                                                                                        // Generic fallback
	// HTTP 413 means request-size overflow regardless of provider or body text. Match raw SDK errors and
	// formatProviderError's prefix, not a status mentioned in the body.
	lazyregexp.NewJSIgnoreCase(`^(?:[\w -]+ API error \(413\):|413(?:` + jsSpaceClass + `|:|$))`),
}

// cerebrasBodylessOverflowPattern is Cerebras's bodyless 400/413 overflow.
var cerebrasBodylessOverflowPattern = lazyregexp.NewJSIgnoreCase(`^4(?:00|13)` + jsSpaceClass + `*(?:status code)?` + jsSpaceClass + `*\(no body\)`)

// nonOverflowPatterns exclude rate limiting and server errors that also match
// an overflow pattern, such as Bedrock's "ThrottlingException: Too many
// tokens". Mirrors upstream NON_OVERFLOW_PATTERNS.
var nonOverflowPatterns = []*lazyregexp.Regexp{
	lazyregexp.NewJSIgnoreCase(`^(Throttling error|Service unavailable):`), // AWS Bedrock non-overflow errors
	lazyregexp.NewJSIgnoreCase(`rate limit`),                               // Generic rate limiting
	lazyregexp.NewJSIgnoreCase(`too many requests`),                        // Generic HTTP 429 style
}

func matchesAny(patterns []*lazyregexp.Regexp, text string) bool {
	for _, pattern := range patterns {
		if pattern.MatchString(text) {
			return true
		}
	}
	return false
}

// IsContextOverflow reports whether an assistant message represents a context
// overflow: an error whose message matches a provider overflow pattern, a
// successful response whose input exceeds contextWindow (z.ai silent
// overflow), or a length stop with no output that filled the context window
// (Xiaomi MiMo). contextWindow 0 disables the usage-based cases. Mirrors
// upstream isContextOverflow.
func IsContextOverflow(message AssistantMessage, contextWindow int) bool {
	if message.StopReason == StopReasonError && message.ErrorMessage != "" && !matchesAny(nonOverflowPatterns, message.ErrorMessage) {
		if matchesAny(overflowPatterns, message.ErrorMessage) {
			return true
		}
		if message.Provider == "cerebras" && cerebrasBodylessOverflowPattern.MatchString(message.ErrorMessage) {
			return true
		}
	}
	inputTokens := message.Usage.Input + message.Usage.CacheRead
	if contextWindow != 0 && message.StopReason == StopReasonStop && inputTokens > contextWindow {
		return true
	}
	return contextWindow != 0 && message.StopReason == StopReasonLength && message.Usage.Output == 0 &&
		float64(inputTokens) >= float64(contextWindow)*0.99
}

// IsRecoverableLength reports whether a length stop ended below the intended
// output limit. desiredMaxOutput must be the limit before any context-based
// clamping. Mirrors upstream isRecoverableLength.
func IsRecoverableLength(message AssistantMessage, desiredMaxOutput int) bool {
	return message.StopReason == StopReasonLength && desiredMaxOutput > 0 && message.Usage.Output < desiredMaxOutput
}

// GetOverflowPatterns returns a copy of the overflow patterns. Mirrors
// upstream getOverflowPatterns.
func GetOverflowPatterns() []*regexp.Regexp {
	patterns := make([]*regexp.Regexp, len(overflowPatterns))
	for i, pattern := range overflowPatterns {
		patterns[i] = pattern.Regexp()
	}
	return patterns
}

// AuthOperationOptions is Pi's AuthOperationOptions: optional cancellation of a public auth or credential operation. A nil Signal
// is an operation that only its own context cancels; a cancelled Signal cancels the operation with the Signal's cancellation cause
// (Pi rejects with `signal.reason`).
//
// upstream: packages/ai/src/auth/types.ts:AuthOperationOptions
type AuthOperationOptions struct {
	Signal context.Context
}

// ModelsStoreOperationOptions is Pi's ModelsStoreOperationOptions: optional cancellation of a models-store operation, with the same
// meaning as AuthOperationOptions.Signal.
//
// upstream: packages/ai/src/models-store.ts:ModelsStoreOperationOptions
type ModelsStoreOperationOptions struct {
	Signal context.Context
}

// operationContext derives from ctx a context that a cancelled signal also cancels, with the signal's cause. The returned release
// function must be called when the operation settles.
func operationContext(ctx, signal context.Context) (context.Context, func()) {
	signal = OperationSignal(signal)
	if signal.Done() == nil {
		return ctx, func() {}
	}
	merged, cancel := context.WithCancelCause(ctx)
	if signal.Err() != nil {
		cancel(context.Cause(signal))
		return merged, func() {}
	}
	stop := compat.AfterFunc(signal, func() { cancel(context.Cause(signal)) })
	return merged, func() {
		stop()
		cancel(context.Canceled)
	}
}

// CheckAuthWith is Models.checkAuth(providerId, options): CheckAuth cancelled also by options.Signal.
func (m *Models) CheckAuthWith(ctx context.Context, providerID string, options AuthOperationOptions) (*AuthCheck, error) {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return m.CheckAuth(ctx, providerID)
}

// GetAvailableWith is Models.getAvailable(providerId, options). An empty providerID is every provider, as Pi's omitted one
// (GetAvailable already reads an empty id so).
func (m *Models) GetAvailableWith(ctx context.Context, providerID string, options AuthOperationOptions) ([]*Model, error) {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return m.GetAvailable(ctx, providerID)
}

// GetAvailableOfTypeWith is Models.getAvailableOfType(type, providerId, options).
func (m *Models) GetAvailableOfTypeWith(ctx context.Context, modelType ModelType, providerID string, options AuthOperationOptions) ([]AnyModel, error) {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return m.GetAvailableOfType(ctx, modelType, providerID)
}

// GetAllAvailableWith is Models.getAllAvailable(providerId, options).
func (m *Models) GetAllAvailableWith(ctx context.Context, providerID string, options AuthOperationOptions) ([]AnyModel, error) {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return m.GetAllAvailable(ctx, providerID)
}

// LogoutWith is Models.logout(providerId, options).
func (m *Models) LogoutWith(ctx context.Context, providerID string, options AuthOperationOptions) error {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return m.Logout(ctx, providerID)
}

// ReadWith is InMemoryModelsStore.read(providerId, options).
func (s *InMemoryModelsStore) ReadWith(ctx context.Context, providerID string, options ModelsStoreOperationOptions) (*ModelsStoreEntry, error) {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return s.Read(ctx, providerID)
}

// WriteWith is InMemoryModelsStore.write(providerId, entry, options).
func (s *InMemoryModelsStore) WriteWith(ctx context.Context, providerID string, entry ModelsStoreEntry, options ModelsStoreOperationOptions) error {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return s.Write(ctx, providerID, entry)
}

// DeleteWith is InMemoryModelsStore.delete(providerId, options).
func (s *InMemoryModelsStore) DeleteWith(ctx context.Context, providerID string, options ModelsStoreOperationOptions) error {
	ctx, release := operationContext(ctx, options.Signal)
	defer release()
	return s.Delete(ctx, providerID)
}

// ThinkingBudgets maps thinking level names to token budgets. Upstream's ThinkingBudgets has an optional number per level, and a configured budget wins over the default whatever its value (simple-options.ts:82 spreads it over
// the defaults; google-generative-ai.ts:436 tests !== undefined), so a budget of zero or below is a real setting. A Go int cannot tell "0" from "unset", so Set records the levels configured explicitly; a level
// also counts as configured when its field is non-zero, which keeps a literal with only the level fields working. Use [NewThinkingBudgets] to build the value from optional settings.
type ThinkingBudgets struct {
	Minimal int
	Low     int
	Medium  int
	High    int
	// Set flags the levels whose budget was configured, including zero and negative budgets.
	Set ThinkingBudgetLevels
}

// ThinkingBudgetLevels is a set of thinking levels that have a configured budget.
type ThinkingBudgetLevels uint8

// The levels of ThinkingBudgets that can carry a configured budget.
const (
	ThinkingBudgetMinimalSet ThinkingBudgetLevels = 1 << iota
	ThinkingBudgetLowSet
	ThinkingBudgetMediumSet
	ThinkingBudgetHighSet
)

// NewThinkingBudgets builds the custom budgets from optional per-level settings: a nil level is unset, any other value (zero and negative included) is configured. It returns nil when no level is set.
func NewThinkingBudgets(minimal, low, medium, high *int) *ThinkingBudgets {
	budgets := thinkingBudgetsOf(minimal, low, medium, high)
	if budgets.Set == 0 {
		return nil
	}
	return &budgets
}

func thinkingBudgetsOf(minimal, low, medium, high *int) ThinkingBudgets {
	var budgets ThinkingBudgets
	for _, level := range []struct {
		value *int
		field *int
		flag  ThinkingBudgetLevels
	}{{minimal, &budgets.Minimal, ThinkingBudgetMinimalSet}, {low, &budgets.Low, ThinkingBudgetLowSet}, {medium, &budgets.Medium, ThinkingBudgetMediumSet}, {high, &budgets.High, ThinkingBudgetHighSet}} {
		if level.value != nil {
			*level.field = *level.value
			budgets.Set |= level.flag
		}
	}
	return budgets
}

// MarshalJSON writes the configured levels as upstream's ThinkingBudgets object ({"minimal":n,...}) in the declaration order minimal, low, medium, high; a configured zero is written, an unset level is omitted.
func (b ThinkingBudgets) MarshalJSON() ([]byte, error) {
	out := []byte{'{'}
	for _, level := range [...]ModelThinkingLevel{ThinkingMinimal, ThinkingLow, ThinkingMedium, ThinkingHigh} {
		if value, ok := b.configured(level); ok {
			if len(out) > 1 {
				out = append(out, ',')
			}
			out = append(append(append(out, '"'), level...), '"', ':')
			out = strconv.AppendInt(out, int64(value), 10)
		}
	}
	return append(out, '}'), nil
}

// UnmarshalJSON reads upstream's ThinkingBudgets object: a present number is a configured level, whatever its value; an absent or null level is unset.
func (b *ThinkingBudgets) UnmarshalJSON(data []byte) error {
	var values map[string]*int
	if err := json.Unmarshal(data, &values); err != nil {
		return err
	}
	*b = thinkingBudgetsOf(values["minimal"], values["low"], values["medium"], values["high"])
	return nil
}

// configured is customBudgets?.[level] !== undefined for one of the four token-budget levels, without clamping the level.
func (b *ThinkingBudgets) configured(level ModelThinkingLevel) (int, bool) {
	if b == nil {
		return 0, false
	}
	var value int
	var flag ThinkingBudgetLevels
	switch level {
	case ThinkingMinimal:
		value, flag = b.Minimal, ThinkingBudgetMinimalSet
	case ThinkingLow:
		value, flag = b.Low, ThinkingBudgetLowSet
	case ThinkingMedium:
		value, flag = b.Medium, ThinkingBudgetMediumSet
	case ThinkingHigh:
		value, flag = b.High, ThinkingBudgetHighSet
	default:
		return 0, false
	}
	return value, b.Set&flag != 0 || value != 0
}

// DefaultThinkingBudgets returns the default budget map.
// Mirrors upstream defaultBudgets (simple-options.ts:32-37).
func DefaultThinkingBudgets() ThinkingBudgets {
	return ThinkingBudgets{
		Minimal: 1024,
		Low:     2048,
		Medium:  8192,
		High:    16384,
	}
}

// MinAnswerTokens is the number of tokens always left for the answer when a thinking budget shares the response ceiling.
// Mirrors upstream MIN_ANSWER_TOKENS (simple-options.ts:68).
const MinAnswerTokens = 1024

// ClampThinkingBudgetToAnswerRoom caps a thinking budget so at least [MinAnswerTokens] remain under a shared response
// ceiling. Mirrors upstream clampThinkingBudgetToAnswerRoom (simple-options.ts:88).
func ClampThinkingBudgetToAnswerRoom(thinkingBudget, ceiling int) int {
	return compat.Min(thinkingBudget, compat.Max(0, ceiling-MinAnswerTokens))
}

// ThinkingBudgetForLevel is the token budget for a reasoning level: a configured budget replaces the default, whatever its value, and xhigh and max use the high budget. A level without a budget (for example "off") yields zero.
// Mirrors upstream thinkingBudgetForLevel (api/simple-options.ts:81).
func ThinkingBudgetForLevel(reasoningLevel string, custom *ThinkingBudgets) int {
	level := ClampReasoning(ModelThinkingLevel(reasoningLevel))
	if budget, ok := custom.configured(level); ok {
		return budget
	}
	defaults := DefaultThinkingBudgets()
	switch level {
	case ThinkingMinimal:
		return defaults.Minimal
	case ThinkingLow:
		return defaults.Low
	case ThinkingMedium:
		return defaults.Medium
	case ThinkingHigh:
		return defaults.High
	}
	return 0
}

// ClampReasoning maps the levels above high, xhigh and max, to high and returns every other level, including the empty "undefined" level, unchanged.
// Mirrors upstream clampReasoning (simple-options.ts:77).
func ClampReasoning(effort ModelThinkingLevel) ModelThinkingLevel {
	if effort == ThinkingXHigh || effort == ThinkingMax {
		return ThinkingHigh
	}
	return effort
}

// AdjustMaxTokensForThinking computes maxTokens and thinkingBudget given an
// optional caller max, model limit, thinking level, and optional custom budgets.
// A nil base max means "unset": use the model cap and fit the thinking budget
// inside it. Mirrors upstream adjustMaxTokensForThinking (simple-options.ts:24-47).
func AdjustMaxTokensForThinking(baseMaxTokens *int, modelMaxTokens int, reasoningLevel string, custom *ThinkingBudgets) (maxTokens, thinkingBudget int) {
	thinkingBudget = ThinkingBudgetForLevel(reasoningLevel, custom)

	if baseMaxTokens == nil {
		maxTokens = modelMaxTokens
	} else {
		maxTokens = compat.Min(*baseMaxTokens+thinkingBudget, modelMaxTokens)
	}
	if maxTokens <= thinkingBudget {
		thinkingBudget = ClampThinkingBudgetToAnswerRoom(thinkingBudget, maxTokens)
	}
	return maxTokens, thinkingBudget
}

// Upstream simple-options.ts request budget constants.
const (
	contextSafetyTokens = 4096
	// OpenRouter counts the input with its own tokenizer and rejects input + max_tokens above the window before routing.
	// It counted prose up to 12% above the provider's count (#10497), so 15% of the estimated input is kept unused.
	contextSafetyRatio = 0.15
	// The ratio margin is kept only while it leaves at least this much output. Otherwise only the fixed margin is kept and
	// output is capped at this size, so an OpenRouter overcount still fits for a while before compaction.
	minOutputWithRatioMargin = 32768
	minMaxTokens             = 1
)

// ClampMaxTokensToContext reduces a requested output budget to what fits in
// the model's context window after the estimated request context and a safety
// margin that leaves room for the input being counted higher than estimated,
// never below one token. Mirrors upstream clampMaxTokensToContext, which
// buildBaseOptions applies to every request.
func ClampMaxTokensToContext(model *Model, context TranscriptContext, maxTokens int) int {
	contextWindow := model.Capabilities.ContextWindow
	if contextWindow <= 0 {
		return compat.Max(minMaxTokens, maxTokens)
	}
	input := EstimateContextTokens(context.messages).Tokens
	margin := compat.Max(contextSafetyTokens, int(math.Ceil(float64(input)*contextSafetyRatio)))
	room := contextWindow - input - margin
	if room < minOutputWithRatioMargin {
		room = compat.Min(minOutputWithRatioMargin, contextWindow-input-contextSafetyTokens)
	}
	return compat.Min(maxTokens, compat.Max(minMaxTokens, room))
}

// ResolveSamplingParams merges the model's sampling defaults, the overrides for the effective thinking level, and the request's sampling keys, later keys winning. The level is first clamped to one the model supports. It returns nil when none of the three is set.
// Mirrors upstream resolveSamplingParams (simple-options.ts:37-47).
func ResolveSamplingParams(model *Model, thinkingLevel ModelThinkingLevel, requestParams SamplingParams) SamplingParams {
	var defaults SamplingParams
	var levelParams SamplingParams
	if model != nil {
		defaults = model.SamplingParams
		levelParams = model.SamplingParamsByThinkingLevel[ClampThinkingLevel(model, thinkingLevel)]
	}
	if defaults == nil && levelParams == nil && requestParams == nil {
		return nil
	}
	merged := make(SamplingParams, len(defaults)+len(levelParams)+len(requestParams))
	maps.Copy(merged, defaults)
	maps.Copy(merged, levelParams)
	maps.Copy(merged, requestParams)
	return merged
}

// BuildBaseOptions returns the request options every simple stream sends: the output budget is the requested one, or the model's maximum when none was requested, clamped to the context window; the sampling parameters are resolved for the simple reasoning level, "off" when it is unset; and apiKey, when not empty, replaces options.APIKey. Go has one StreamOptions type for the simple and the provider-specific options, so every other field passes through unchanged.
//
// upstream: packages/ai/src/api/simple-options.ts:buildBaseOptions
func BuildBaseOptions(model *Model, context TranscriptContext, options StreamOptions, apiKey string) StreamOptions {
	if options.MaxTokens == 0 {
		options.MaxTokens = model.Capabilities.MaxOutputTokens
	}
	options.MaxTokens = ClampMaxTokensToContext(model, context, options.MaxTokens)
	options.SamplingParams = ResolveSamplingParams(model, cmp.Or(ModelThinkingLevel(options.Thinking), ThinkingOff), options.SamplingParams)
	if apiKey != "" {
		options.APIKey = apiKey
	}
	return options
}

// DeferredOption is a deferred-generation boolean or an object with an optional window.
type DeferredOption struct {
	Object  bool
	Enabled bool
	Window  string
}

// MarshalJSON emits the upstream boolean or object form.
func (option DeferredOption) MarshalJSON() ([]byte, error) {
	if !option.Object {
		return json.Marshal(option.Enabled)
	}
	return json.Marshal(struct {
		Window string `json:"window,omitempty"`
	}{Window: option.Window})
}

// UnmarshalJSON decodes either deferred-generation option form.
func (option *DeferredOption) UnmarshalJSON(data []byte) error {
	var enabled bool
	if err := json.Unmarshal(data, &enabled); err == nil {
		*option = DeferredOption{Enabled: enabled}
		return nil
	}
	var object struct {
		Window string `json:"window"`
	}
	if err := json.Unmarshal(data, &object); err != nil {
		return fmt.Errorf("deferred option: %w", err)
	}
	*option = DeferredOption{Object: true, Window: object.Window}
	return nil
}

// FailureResponse carries non-serialized HTTP status, response headers, and stream-start state for a failed assistant message.
// A request keeps it only when its context came from [WithFailureResponse]; stock requests never build one.
type FailureResponse struct {
	// Status is the HTTP status of the failed response; 0 when no response arrived.
	Status int
	// Headers are the lower-cased response headers of the failed response, when it had any.
	Headers map[string]string
	// StreamStarted reports whether the stream had emitted an event before it failed.
	StreamStarted bool
}

type failureResponseKey struct{}

// failureResponseRecorder is the response a failed HTTP request got. The context of a request that wants its failure response carries one;
// the provider notes each non-success response in it and the stream builder reads it when the request fails.
type failureResponseRecorder struct {
	mu     sync.Mutex
	status int
	header http.Header
}

// WithFailureResponse returns a context that makes a failed request made with it keep the HTTP status, response headers and stream state of
// the failure on AssistantMessage.FailureResponse, for a RetryPolicy.Decide. It is the way StreamOptions-level per-request state
// already travels (see [WithProviderMaxRetries]): a request made with any other context records nothing, so the stock failed request
// builds no FailureResponse and no header map.
func WithFailureResponse(ctx context.Context) context.Context {
	return context.WithValue(ctx, failureResponseKey{}, &failureResponseRecorder{})
}

func failureResponseRecorderOf(ctx context.Context) *failureResponseRecorder {
	recorder, _ := ctx.Value(failureResponseKey{}).(*failureResponseRecorder)
	return recorder
}

// noteFailureResponse records a non-success response for the failure the provider is about to return. A request whose context did not come
// from WithFailureResponse records nothing.
func noteFailureResponse(ctx context.Context, response *http.Response) {
	recorder := failureResponseRecorderOf(ctx)
	if recorder == nil {
		return
	}
	recorder.mu.Lock()
	recorder.status, recorder.header = response.StatusCode, response.Header
	recorder.mu.Unlock()
}

// headersOf is the recorded lower-cased headers of the response that had status; a later failure that is not that response gets none.
func (recorder *failureResponseRecorder) headersOf(status int) map[string]string {
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	if status == 0 || recorder.status != status || len(recorder.header) == 0 {
		return nil
	}
	return headersToRecord(recorder.header)
}

// MarshalJSON emits the upstream Usage wire shape. A provider creates cacheWrite1h and reasoning on a usage object that already holds
// totalTokens and cost (anthropic-messages.ts:684, :846-851, bedrock-converse-stream.ts:715), so JSON.stringify writes them last; usage
// built as one literal (usage-totals.ts combineUsage) holds them before totalTokens.
func (usage Usage) MarshalJSON() ([]byte, error) {
	var encoded []byte
	var err error
	if usage.splitsAfterCost {
		encoded, err = json.Marshal(usage.wireSplitsAfterCost())
	} else {
		encoded, err = json.Marshal(usage.wire())
	}
	if err != nil {
		return nil, err
	}
	// JSON.stringify writes a negative zero as 0, as MarshalJSONTo does.
	if jsonwire.MayHaveJSForms(encoded) {
		return sdkjson.AppendJSNormalized(encoded[:0], encoded)
	}
	return encoded, nil
}

// AppendStringify appends the JSON.stringify text of MarshalJSON's output to dst (sdkjson.StringifyAppender). A non-finite cost is the error MarshalJSON reports.
func (usage Usage) AppendStringify(dst []byte) ([]byte, error) {
	cost := usage.Cost
	for _, f := range [...]float64{cost.Input, cost.Output, cost.CacheRead, cost.CacheWrite, cost.Total} {
		if math.IsNaN(f) || math.IsInf(f, 0) {
			_, err := usage.MarshalJSON()
			return dst, err
		}
	}
	if usage.splitsAfterCost {
		return sdkjson.AppendStringify(dst, usage.wireSplitsAfterCost())
	}
	return sdkjson.AppendStringify(dst, usage.wire())
}

// usageWire is Usage's members in the order a provider that builds the usage as one literal creates them.
type usageWire struct {
	Input        int       `json:"input"`
	Output       int       `json:"output"`
	CacheRead    int       `json:"cacheRead"`
	CacheWrite   int       `json:"cacheWrite"`
	CacheWrite1h *int      `json:"cacheWrite1h,omitempty"`
	Reasoning    *int      `json:"reasoning,omitempty"`
	ImageOutput  *int      `json:"imageOutput,omitempty"`
	TotalTokens  int       `json:"totalTokens"`
	Cost         UsageCost `json:"cost"`
}

// usageWireSplitsAfterCost is Usage's members when the provider created cacheWrite1h and reasoning after cost.
type usageWireSplitsAfterCost struct {
	Input        int       `json:"input"`
	Output       int       `json:"output"`
	CacheRead    int       `json:"cacheRead"`
	CacheWrite   int       `json:"cacheWrite"`
	TotalTokens  int       `json:"totalTokens"`
	Cost         UsageCost `json:"cost"`
	CacheWrite1h *int      `json:"cacheWrite1h,omitempty"`
	Reasoning    *int      `json:"reasoning,omitempty"`
	ImageOutput  *int      `json:"imageOutput,omitempty"`
}

func (usage Usage) wire() usageWire {
	return usageWire{usage.Input, usage.Output, usage.CacheRead, usage.CacheWrite, usage.CacheWrite1h, usage.Reasoning, usage.ImageOutput, usage.TotalTokens, usage.Cost}
}

func (usage Usage) wireSplitsAfterCost() usageWireSplitsAfterCost {
	return usageWireSplitsAfterCost{usage.Input, usage.Output, usage.CacheRead, usage.CacheWrite, usage.TotalTokens, usage.Cost, usage.CacheWrite1h, usage.Reasoning, usage.ImageOutput}
}

// UnmarshalJSON decodes the upstream Usage wire shape and keeps where the source wrote cacheWrite1h, reasoning, and imageOutput.
func (usage *Usage) UnmarshalJSON(data []byte) error {
	if decoded, ok := parseUsageFast(data); ok {
		*usage = decoded
		return nil
	}
	type wire struct {
		Input        usageInt  `json:"input"`
		Output       usageInt  `json:"output"`
		CacheRead    usageInt  `json:"cacheRead"`
		CacheWrite   usageInt  `json:"cacheWrite"`
		CacheWrite1h *usageInt `json:"cacheWrite1h"`
		Reasoning    *usageInt `json:"reasoning"`
		ImageOutput  *usageInt `json:"imageOutput"`
		TotalTokens  usageInt  `json:"totalTokens"`
		Cost         UsageCost `json:"cost"`
	}
	var value wire
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	*usage = Usage{Input: int(value.Input), Output: int(value.Output), CacheRead: int(value.CacheRead), CacheWrite: int(value.CacheWrite), CacheWrite1h: value.CacheWrite1h.ptr(),
		Reasoning: value.Reasoning.ptr(), ImageOutput: value.ImageOutput.ptr(), TotalTokens: int(value.TotalTokens), Cost: value.Cost}
	if value.CacheWrite1h != nil || value.Reasoning != nil || value.ImageOutput != nil {
		// Usage holds numbers only, so a member name occurs in the source only as a key.
		cost := bytes.Index(data, []byte(`"cost"`))
		usage.splitsAfterCost = cost >= 0 && (bytes.LastIndex(data, []byte(`"cacheWrite1h"`)) > cost || bytes.LastIndex(data, []byte(`"reasoning"`)) > cost || bytes.LastIndex(data, []byte(`"imageOutput"`)) > cost)
	}
	return nil
}

// parseUsageFast decodes standard canonical or whitespace-formatted Usage JSON objects
// without reflection or encoding/json/v2 struct-field cache allocations. Any non-standard
// form (escapes, unknown keys, null values, invalid JSON, scientific/fractional ints)
// returns (_, false) so UnmarshalJSON falls back to encoding/json.
func parseUsageFast(data []byte) (Usage, bool) {
	i := skipUsageSpace(data, 0)
	if i >= len(data) || data[i] != '{' {
		return Usage{}, false
	}
	i = skipUsageSpace(data, i+1)
	var u Usage
	var seenCost, splitsAfterCost bool
	if i < len(data) && data[i] == '}' {
		if skipUsageSpace(data, i+1) == len(data) {
			return u, true
		}
		return Usage{}, false
	}
	for {
		key, next, ok := scanUsageKey(data, i)
		if !ok {
			return Usage{}, false
		}
		i = skipUsageSpace(data, next)
		if i >= len(data) || data[i] != ':' {
			return Usage{}, false
		}
		i = skipUsageSpace(data, i+1)
		switch string(key) {
		case "input":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.Input, i = v, n
		case "output":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.Output, i = v, n
		case "cacheRead":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.CacheRead, i = v, n
		case "cacheWrite":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.CacheWrite, i = v, n
		case "cacheWrite1h":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.CacheWrite1h, i = compat.Ptr(v), n
			if seenCost {
				splitsAfterCost = true
			}
		case "reasoning":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.Reasoning, i = compat.Ptr(v), n
			if seenCost {
				splitsAfterCost = true
			}
		case "imageOutput":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.ImageOutput, i = compat.Ptr(v), n
			if seenCost {
				splitsAfterCost = true
			}
		case "totalTokens":
			v, n, ok := scanUsageInt(data, i)
			if !ok {
				return Usage{}, false
			}
			u.TotalTokens, i = v, n
		case "cost":
			c, n, ok := scanUsageCost(data, i)
			if !ok {
				return Usage{}, false
			}
			u.Cost, i = c, n
			seenCost = true
		default:
			return Usage{}, false
		}
		i = skipUsageSpace(data, i)
		if i >= len(data) {
			return Usage{}, false
		}
		if data[i] == ',' {
			i = skipUsageSpace(data, i+1)
			continue
		}
		if data[i] == '}' {
			if skipUsageSpace(data, i+1) != len(data) {
				return Usage{}, false
			}
			u.splitsAfterCost = splitsAfterCost
			return u, true
		}
		return Usage{}, false
	}
}

func scanUsageCost(data []byte, i int) (UsageCost, int, bool) {
	if i >= len(data) || data[i] != '{' {
		return UsageCost{}, 0, false
	}
	i = skipUsageSpace(data, i+1)
	var c UsageCost
	if i < len(data) && data[i] == '}' {
		return c, i + 1, true
	}
	for {
		key, next, ok := scanUsageKey(data, i)
		if !ok {
			return UsageCost{}, 0, false
		}
		i = skipUsageSpace(data, next)
		if i >= len(data) || data[i] != ':' {
			return UsageCost{}, 0, false
		}
		i = skipUsageSpace(data, i+1)
		switch string(key) {
		case "input":
			v, n, ok := scanUsageFloat(data, i)
			if !ok {
				return UsageCost{}, 0, false
			}
			c.Input, i = v, n
		case "output":
			v, n, ok := scanUsageFloat(data, i)
			if !ok {
				return UsageCost{}, 0, false
			}
			c.Output, i = v, n
		case "cacheRead":
			v, n, ok := scanUsageFloat(data, i)
			if !ok {
				return UsageCost{}, 0, false
			}
			c.CacheRead, i = v, n
		case "cacheWrite":
			v, n, ok := scanUsageFloat(data, i)
			if !ok {
				return UsageCost{}, 0, false
			}
			c.CacheWrite, i = v, n
		case "total":
			v, n, ok := scanUsageFloat(data, i)
			if !ok {
				return UsageCost{}, 0, false
			}
			c.Total, i = v, n
		case "totalFromProvider":
			switch {
			case bytes.HasPrefix(data[i:], []byte("true")):
				c.TotalFromProvider = compat.Ptr(true)
				i += 4
			case bytes.HasPrefix(data[i:], []byte("false")):
				c.TotalFromProvider = compat.Ptr(false)
				i += 5
			default:
				return UsageCost{}, 0, false
			}
		default:
			return UsageCost{}, 0, false
		}
		i = skipUsageSpace(data, i)
		if i >= len(data) {
			return UsageCost{}, 0, false
		}
		if data[i] == ',' {
			i = skipUsageSpace(data, i+1)
			continue
		}
		if data[i] == '}' {
			return c, i + 1, true
		}
		return UsageCost{}, 0, false
	}
}

func skipUsageSpace(data []byte, i int) int {
	for i < len(data) {
		switch data[i] {
		case ' ', '\t', '\n', '\r':
			i++
		default:
			return i
		}
	}
	return i
}

func scanUsageKey(data []byte, i int) ([]byte, int, bool) {
	if i >= len(data) || data[i] != '"' {
		return nil, 0, false
	}
	start := i + 1
	for j := start; j < len(data); j++ {
		c := data[j]
		if c == '"' {
			return data[start:j], j + 1, true
		}
		if c == '\\' || c < 0x20 {
			return nil, 0, false
		}
	}
	return nil, 0, false
}

func scanUsageInt(data []byte, i int) (int, int, bool) {
	if i >= len(data) {
		return 0, 0, false
	}
	neg := false
	if data[i] == '-' {
		neg = true
		i++
		if i >= len(data) {
			return 0, 0, false
		}
	}
	if data[i] < '0' || data[i] > '9' {
		return 0, 0, false
	}
	start := i
	var val uint64
	if data[i] == '0' {
		i++
		if i < len(data) && data[i] >= '0' && data[i] <= '9' {
			return 0, 0, false // leading zero invalid in JSON
		}
	} else {
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			if i-start >= 18 {
				return 0, 0, false // let fallback handle clamping
			}
			val = val*10 + uint64(data[i]-'0')
			i++
		}
	}
	if i < len(data) && (data[i] == '.' || data[i] == 'e' || data[i] == 'E') {
		return 0, 0, false // let fallback handle fractional/scientific notation
	}
	if neg {
		return -int(val), i, true
	}
	return int(val), i, true
}

func scanUsageFloat(data []byte, i int) (float64, int, bool) {
	start := i
	if i >= len(data) {
		return 0, 0, false
	}
	if data[i] == '-' {
		i++
	}
	if i >= len(data) || data[i] < '0' || data[i] > '9' {
		return 0, 0, false
	}
	if data[i] == '0' {
		i++
	} else {
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}
	if i < len(data) && data[i] == '.' {
		i++
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, 0, false
		}
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}
	if i < len(data) && (data[i] == 'e' || data[i] == 'E') {
		i++
		if i < len(data) && (data[i] == '+' || data[i] == '-') {
			i++
		}
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return 0, 0, false
		}
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}
	// Check single zero fast path without ParseFloat
	if i == start+1 && data[start] == '0' {
		return 0, i, true
	}
	f, err := strconv.ParseFloat(string(data[start:i]), 64)
	if err != nil {
		return 0, 0, false
	}
	return f, i, true
}

// usageInt reads an integer member the way JSON.parse reads a number: any spelling of a whole number (1e2, 5.0) is that integer, a fraction
// truncates toward zero and a value outside int clamps, so a session message whose count was written that way is kept as Pi keeps it. Anything
// that is not a JSON number is an error.
type usageInt int

func (n *usageInt) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		return nil
	}
	if len(data) == 0 || data[0] == '"' || data[0] == 't' || data[0] == 'f' || data[0] == '[' || data[0] == '{' {
		return fmt.Errorf("cannot unmarshal %s into an integer", data)
	}
	f, err := strconv.ParseFloat(string(data), 64)
	if err != nil && !errors.Is(err, strconv.ErrRange) {
		return fmt.Errorf("cannot unmarshal %s into an integer: %w", data, err)
	}
	switch {
	case math.IsNaN(f):
		return fmt.Errorf("cannot unmarshal %s into an integer", data)
	case f >= math.MaxInt:
		*n = math.MaxInt
	case f <= math.MinInt:
		*n = math.MinInt
	default:
		*n = usageInt(f)
	}
	return nil
}

func (n *usageInt) ptr() *int {
	if n == nil {
		return nil
	}
	value := int(*n)
	return &value
}

var (
	aiProvider = startAttribute("Provider identifier.", telemetry.TelemetryAttributeTypeString, true)
	aiModel    = startAttribute("Requested model identifier.", telemetry.TelemetryAttributeTypeString, true)
	aiStop     = func() telemetry.TelemetryAttributeDefinition {
		value := endAttribute("Normalized stop reason.", telemetry.TelemetryAttributeTypeString)
		value.Values = []string{"pending", "stop", "length", "toolUse", "error", "aborted", "deferred"}
		return value
	}()
)

func startAttribute(description string, valueType telemetry.TelemetryAttributeType, required bool) telemetry.TelemetryStartAttributeDefinition {
	return telemetry.TelemetryStartAttributeDefinition{
		TelemetryAttributeDefinition: telemetry.TelemetryAttributeDefinition{
			TelemetryAttributeMetadata: telemetry.TelemetryAttributeMetadata{Description: description},
			Type:                       valueType,
		},
		Required: required,
	}
}

func endAttribute(description string, valueType telemetry.TelemetryAttributeType) telemetry.TelemetryAttributeDefinition {
	return telemetry.TelemetryAttributeDefinition{
		TelemetryAttributeMetadata: telemetry.TelemetryAttributeMetadata{Description: description},
		Type:                       valueType,
	}
}

func aiAttribute(valueType telemetry.TelemetryAttributeType, description string, required bool) telemetry.TelemetryStartAttributeDefinition {
	return startAttribute(description, valueType, required)
}

func aiEndAttribute(description string) telemetry.TelemetryAttributeDefinition {
	return endAttribute(description, telemetry.TelemetryAttributeTypeNumber)
}

func aiRequestSpan(description string) telemetry.TelemetrySpanDefinition {
	blockType := aiAttribute(telemetry.TelemetryAttributeTypeString, "Block kind.", true)
	blockType.Values = []string{"text", "thinking", "tool_call"}
	responseID := telemetry.TelemetryAttributeDefinition{
		TelemetryAttributeMetadata: telemetry.TelemetryAttributeMetadata{
			Description: "Provider response identifier.",
			Cardinality: telemetry.TelemetryAttributeCardinalityHigh,
		},
		Type: telemetry.TelemetryAttributeTypeString,
	}
	return telemetry.TelemetrySpanDefinition{
		Description: description,
		Parents:     telemetry.TelemetryParentDefinition{Kind: telemetry.TelemetryParentKindAny},
		StartAttributes: map[string]telemetry.TelemetryStartAttributeDefinition{
			"provider":  aiProvider,
			"api":       aiAttribute(telemetry.TelemetryAttributeTypeString, "API identifier.", true),
			"model":     aiModel,
			"reasoning": aiAttribute(telemetry.TelemetryAttributeTypeString, "Scalar requested reasoning level.", false),
		},
		EndAttributes: map[string]telemetry.TelemetryAttributeDefinition{
			"stop":              aiStop,
			"usage.input":       aiEndAttribute("Uncached input tokens."),
			"usage.output":      aiEndAttribute("Output tokens."),
			"usage.cache_read":  aiEndAttribute("Cache-read tokens."),
			"usage.cache_write": aiEndAttribute("Cache-write tokens."),
			"cost.total":        aiEndAttribute("Total request cost in USD."),
			"response.id":       responseID,
		},
		Events: map[string]telemetry.TelemetryEventDefinition{
			"pi.ai.first_chunk": {Description: "First normalized stream event delivered.", Attributes: map[string]telemetry.TelemetryEventAttributeDefinition{}},
			"pi.ai.block": {
				Description: "A completed content block; content is never recorded.",
				Attributes: map[string]telemetry.TelemetryEventAttributeDefinition{
					"type":  blockType,
					"index": aiAttribute(telemetry.TelemetryAttributeTypeNumber, "Content block index.", true),
					"chars": aiAttribute(telemetry.TelemetryAttributeTypeNumber, "UTF-16 character count.", true),
					"tool":  aiAttribute(telemetry.TelemetryAttributeTypeString, "Tool name, for tool-call blocks only.", false),
				},
			},
		},
		Status: telemetry.TelemetrySpanStatusDefinition{
			Default:   telemetry.SpanStatusCodeOK,
			ErrorWhen: "Stop reason is error: provider_error with at most 500 error-message characters. Aborted stays ok.",
		},
	}
}

func aiMetricStop() telemetry.TelemetryMetricAttributeDefinition {
	stop := aiAttribute(telemetry.TelemetryAttributeTypeString, aiStop.Description, true)
	stop.Values = aiStop.Values
	return stop
}

// AITelemetrySchema is Pi's AI_TELEMETRY_SCHEMA: Pi-owned request metadata, bounded error status, events, and
// low-cardinality metrics. The schema is built on first use, not at package init, so a process that never reads it pays nothing;
// every call returns the same schema.
var AITelemetrySchema = compat.OnceValue(func() *telemetry.TelemetrySchemaDefinition {
	return telemetry.DefineTelemetrySchema(&telemetry.TelemetrySchemaDefinition{
		Version: 1,
		Spans: map[string]telemetry.TelemetrySpanDefinition{
			"pi.ai.request": aiRequestSpan("One logical model request, including authentication and provider setup."),
			"pi.ai.poll":    aiRequestSpan("One deferred-response poll, not the deferred request's lifetime."),
		},
		Metrics: map[string]telemetry.TelemetryMetricDefinition{
			"pi.ai.request.duration": {
				Kind:        telemetry.TelemetryMetricKindHistogram,
				Description: "Logical request or poll duration.",
				Unit:        "ms",
				Attributes:  map[string]telemetry.TelemetryMetricAttributeDefinition{"provider": aiProvider, "model": aiModel, "stop": aiMetricStop()},
			},
			"pi.ai.first_chunk.duration": {
				Kind:        telemetry.TelemetryMetricKindHistogram,
				Description: "Time to the first normalized stream event.",
				Unit:        "ms",
				Attributes:  map[string]telemetry.TelemetryMetricAttributeDefinition{"provider": aiProvider, "model": aiModel},
			},
			"pi.ai.tokens": {
				Kind:        telemetry.TelemetryMetricKindCounter,
				Description: "Reported model token usage; pending and deferred polls are excluded.",
				Unit:        "token",
				Attributes: map[string]telemetry.TelemetryMetricAttributeDefinition{
					"provider": aiProvider,
					"model":    aiModel,
					"kind": func() telemetry.TelemetryMetricAttributeDefinition {
						kind := aiAttribute(telemetry.TelemetryAttributeTypeString, "Token usage category.", true)
						kind.Values = []string{"input", "output", "cache_read", "cache_write"}
						return kind
					}(),
				},
			},
			"pi.ai.cost": {
				Kind:        telemetry.TelemetryMetricKindCounter,
				Description: "Reported model cost; pending and deferred polls are excluded.",
				Unit:        "USD",
				Attributes:  map[string]telemetry.TelemetryMetricAttributeDefinition{"provider": aiProvider, "model": aiModel},
			},
		},
	})
})

type aiInstrumentSet struct {
	requestDuration, firstChunkDuration telemetry.TelemetryHistogram
	tokens, cost                        telemetry.TelemetryCounter
}

func createAIInstruments(adapter telemetry.TelemetryMetrics) *aiInstrumentSet {
	metrics := telemetry.CreateTypedMetrics(adapter, AITelemetrySchema())
	return &aiInstrumentSet{
		requestDuration:    metrics.Histogram("pi.ai.request.duration"),
		firstChunkDuration: metrics.Histogram("pi.ai.first_chunk.duration"),
		tokens:             metrics.Counter("pi.ai.tokens"),
		cost:               metrics.Counter("pi.ai.cost"),
	}
}

// aiInstruments caches Pi's instrumentCache WeakMap<TelemetryMetrics, instruments>: instruments are created once per
// metrics object.
//
// A pointer adapter is keyed by a weak pointer to its allocation, and runtime.AddCleanup drops the entry once the
// adapter is collected. Go has no ephemeron: the entry's instruments reference the adapter strongly when the adapter's
// own instruments do (the in-memory recorder's do), and then the adapter stays reachable through its entry, where Pi's
// WeakMap value does not pin its key. An adapter whose instruments do not reference it is released with its entry.
// A non-pointer adapter has no allocation to weaken, so it is keyed by value for the process lifetime; one whose
// dynamic type is not comparable cannot key a map and creates its instruments per request.
var aiInstruments = struct {
	sync.Mutex
	weak  map[weak.Pointer[byte]]*aiInstrumentSet
	value map[telemetry.TelemetryMetrics]*aiInstrumentSet
}{}

func aiInstrumentsFor(adapter telemetry.TelemetryMetrics) *aiInstrumentSet {
	reflected := reflect.ValueOf(adapter)
	if reflected.Kind() == reflect.Pointer && !reflected.IsNil() && reflected.Type().Elem().Size() != 0 {
		address := (*byte)(reflected.UnsafePointer())
		key := weak.Make(address)
		aiInstruments.Lock()
		defer aiInstruments.Unlock()
		if cached, ok := aiInstruments.weak[key]; ok {
			return cached
		}
		instruments := createAIInstruments(adapter)
		if aiInstruments.weak == nil {
			aiInstruments.weak = map[weak.Pointer[byte]]*aiInstrumentSet{}
		}
		aiInstruments.weak[key] = instruments
		compat.
			AddCleanup(address, func(key weak.Pointer[byte]) {
				aiInstruments.Lock()
				delete(aiInstruments.weak, key)
				aiInstruments.Unlock()
			}, key)
		return instruments
	}
	if !reflected.IsValid() || !reflected.Type().Comparable() {
		return createAIInstruments(adapter)
	}
	aiInstruments.Lock()
	defer aiInstruments.Unlock()
	if cached, ok := aiInstruments.value[adapter]; ok {
		return cached
	}
	instruments := createAIInstruments(adapter)
	if aiInstruments.value == nil {
		aiInstruments.value = map[telemetry.TelemetryMetrics]*aiInstrumentSet{}
	}
	aiInstruments.value[adapter] = instruments
	return instruments
}

// modelRequestObservation is the state observeModelRequest closes over.
type modelRequestObservation struct {
	started    float64
	attributes telemetry.SpanAttributes
	poll       bool
	instr      *aiInstrumentSet
	span       telemetry.TelemetrySpan
	finished   chan struct{}
	first      bool
	toolChars  map[int]int
}

// observeModelRequest is Pi's observeModelRequest. launch runs the background span callback, as Pi's unawaited start(...) call; a nil observer is returned
// for the no-op span, which has nothing to record (Pi's observer does the same work against no-op capabilities).
// options nil is Pi's omitted options.
func observeModelRequest(requestedModel *Model, options *StreamOptions, poll bool, launch func(func())) *LazyStreamObserver {
	var parent telemetry.TelemetrySpan
	if options != nil {
		parent = options.Telemetry
	}
	if parent == nil || parent == telemetry.NoopTelemetryContext {
		return nil
	}
	o := &modelRequestObservation{
		started:    jsclock.PerformanceNow(),
		attributes: telemetry.SpanAttributes{telemetry.Attr("provider", modelProviderID(requestedModel)), telemetry.Attr("model", requestedModel.ID)},
		poll:       poll,
		span:       telemetry.NoopTelemetryContext,
		finished:   make(chan struct{}),
		first:      true,
	}
	adapter := parent.Metrics()
	if adapter == nil {
		adapter = telemetry.NoopTelemetryMetrics
	}
	o.instr = aiInstrumentsFor(adapter)
	startAttributes := o.attributes.Merge(telemetry.SpanAttributes{telemetry.Attr("api", string(requestedModel.ProviderMeta.API))})
	if options.Thinking != "" {
		startAttributes = startAttributes.Set("reasoning", string(options.Thinking))
	}
	name := "pi.ai.request"
	if poll {
		name = "pi.ai.poll"
	}
	start := telemetry.CreateTypedSpanStarter(parent, AITelemetrySchema())
	ready := make(chan struct{})
	var readyOnce sync.Once
	markReady := func() { readyOnce.Do(func() { close(ready) }) }
	launch(func() {
		defer markReady()
		_ = start(name, startAttributes, func(span telemetry.TelemetrySpan, _ telemetry.TypedSpanStarter) error {
			o.span = span
			markReady()
			<-o.finished
			return nil
		})
	})
	<-ready
	return &LazyStreamObserver{OnEvent: o.onEvent, OnResult: o.onResult}
}

func (o *modelRequestObservation) onEvent(event AssistantMessageEvent) {
	if o.first {
		o.first = false
		o.span.AddEvent("pi.ai.first_chunk", nil)
		o.instr.firstChunkDuration.Record(jsclock.PerformanceNow()-o.started, o.attributes, o.span)
	}
	switch event := event.(type) {
	case ToolCallDeltaEvent:
		if o.toolChars == nil {
			o.toolChars = map[int]int{}
		}
		o.toolChars[event.ContentIndex] += jsstring.Length(event.Delta)
	case TextEndEvent:
		o.span.AddEvent("pi.ai.block", telemetry.SpanAttributes{telemetry.Attr("type", "text"), telemetry.Attr("index", event.ContentIndex), telemetry.Attr("chars", jsstring.Length(event.Content))})
	case ThinkingEndEvent:
		o.span.AddEvent("pi.ai.block", telemetry.SpanAttributes{telemetry.Attr("type", "thinking"), telemetry.Attr("index", event.ContentIndex), telemetry.Attr("chars", jsstring.Length(event.Content))})
	case ToolCallEndEvent:
		chars := o.toolChars[event.ContentIndex]
		delete(o.toolChars, event.ContentIndex)
		o.span.AddEvent("pi.ai.block", telemetry.SpanAttributes{telemetry.Attr("type", "tool_call"), telemetry.Attr("index", event.ContentIndex), telemetry.Attr("chars", chars), telemetry.Attr("tool", event.ToolCall.Name)})
	}
}

// metricAttributes is `{ ...attributes, [name]: value }`: the provider and model, then the extra attribute.
func (o *modelRequestObservation) metricAttributes(name string, value string) telemetry.SpanAttributes {
	return append(o.attributes[:2:2], telemetry.Attr(name, value))
}

func (o *modelRequestObservation) onResult(message *AssistantMessage) {
	if message != nil {
		attributes := telemetry.SpanAttributes{
			telemetry.Attr("stop", string(message.StopReason)),
			telemetry.Attr("usage.input", message.Usage.Input),
			telemetry.Attr("usage.output", message.Usage.Output),
			telemetry.Attr("usage.cache_read", message.Usage.CacheRead),
			telemetry.Attr("usage.cache_write", message.Usage.CacheWrite),
			telemetry.Attr("cost.total", message.Usage.Cost.Total),
		}
		if message.ResponseID != "" {
			attributes = append(attributes, telemetry.Attr("response.id", message.ResponseID))
		}
		o.span.SetAttributes(attributes)
		if message.StopReason == StopReasonError {
			o.span.SetStatus(telemetry.SpanStatus{Status: telemetry.SpanStatusCodeError, Error: &telemetry.SpanStatusError{Name: "provider_error", Message: strings.Clone(jsstring.Slice(message.ErrorMessage, 0, 500))}})
		}
		o.instr.requestDuration.Record(jsclock.PerformanceNow()-o.started, o.metricAttributes("stop", string(message.StopReason)), o.span)
		if !o.poll || (message.StopReason != StopReasonPending && message.StopReason != StopReasonDeferred) {
			o.instr.tokens.Add(float64(message.Usage.Input), o.metricAttributes("kind", "input"))
			o.instr.tokens.Add(float64(message.Usage.Output), o.metricAttributes("kind", "output"))
			o.instr.tokens.Add(float64(message.Usage.CacheRead), o.metricAttributes("kind", "cache_read"))
			o.instr.tokens.Add(float64(message.Usage.CacheWrite), o.metricAttributes("kind", "cache_write"))
			o.instr.cost.Add(message.Usage.Cost.Total, o.attributes)
		}
	}
	//portlint:allow doubleclose newLazyObservation reports the terminal result once, so onResult and this close run once
	close(o.finished)
}

// SessionResourceCleanup releases provider resources scoped to a logical
// session, such as cached transport connections.
type SessionResourceCleanup func(sessionID string)

type sessionResourceCleanupEntry struct {
	id      int
	cleanup SessionResourceCleanup
}

var (
	sessionResourceCleanups []sessionResourceCleanupEntry
	nextCleanupID           int
)

// RegisterSessionResourceCleanup registers a session-scoped cleanup hook and
// returns an unregister function. Mirrors upstream registerSessionResourceCleanup.
func RegisterSessionResourceCleanup(cleanup SessionResourceCleanup) func() {
	nextCleanupID++
	id := nextCleanupID
	sessionResourceCleanups = append(sessionResourceCleanups, sessionResourceCleanupEntry{id: id, cleanup: cleanup})
	return func() {
		for i, existing := range sessionResourceCleanups {
			if existing.id == id {
				sessionResourceCleanups = append(sessionResourceCleanups[:i], sessionResourceCleanups[i+1:]...)
				return
			}
		}
	}
}

// sessionResourcesCleanupError is cleanupSessionResources' AggregateError (session-resources.ts:19): the message is fixed and the
// hooks' failures are its members, in registration order.
type sessionResourcesCleanupError struct{ errors []error }

func (e *sessionResourcesCleanupError) Error() string   { return "Failed to cleanup session resources" }
func (e *sessionResourcesCleanupError) Unwrap() []error { return e.errors }

// CleanupSessionResources calls every registered cleanup hook with the session id, in registration order, and keeps going when one
// panics (a JavaScript throw). It returns nil when every hook returned, and otherwise an error whose message is "Failed to cleanup
// session resources" and that wraps each hook's failure (session-resources.ts cleanupSessionResources throws an AggregateError). An
// empty session id is `undefined`.
func CleanupSessionResources(sessionID string) error {
	var errs []error
	for _, entry := range sessionResourceCleanups {
		entry := entry
		if entry.cleanup == nil {
			continue
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					if err, ok := r.(error); ok {
						errs = append(errs, fmt.Errorf("session resource cleanup panicked: %w", err))
					} else {
						errs = append(errs, fmt.Errorf("session resource cleanup panicked: %v", r))
					}
				}
			}()
			entry.cleanup(sessionID)
		}()
	}
	if len(errs) > 0 {
		return &sessionResourcesCleanupError{errors: errs}
	}
	return nil
}

// fetchCredentialsError is the TypeError WHATWG fetch throws for a URL with a username or password.
type fetchCredentialsError struct{ href string }

func (e *fetchCredentialsError) Error() string {
	return "Request cannot be constructed from a URL that includes credentials: " + e.href
}

// errSDKConnection is the Stainless SDKs' APIConnectionError message, which they report for any fetch rejection, including the TypeError fetch throws for a URL with a username or password.
var errSDKConnection = errors.New("Connection error.")

// newSDKFetchRequest is newFetchRequest for the Stainless SDKs (openai, @anthropic-ai/sdk), whose client reports a fetch rejection as its connection error.
func newSDKFetchRequest(ctx context.Context, method, href string, body io.Reader, customFetch bool) (*http.Request, error) {
	request, err := newFetchRequest(ctx, method, href, body, customFetch)
	if err != nil {
		return nil, errSDKConnection
	}
	return request, nil
}

// sdkQueryParam is a single default query entry passed to the Stainless SDK's buildURL (`defaultQuery`).
type sdkQueryParam struct {
	name, value string
}

// sdkBuildURL is `client.buildURL(path)` of `@anthropic-ai/sdk` (0.129.0, client.mjs:386-400) for a client built with baseURL:
// `new URL(baseURL + path)` with one slash dropped where both meet, then, when the URL carries a query, the pairs of
// `Object.fromEntries(url.searchParams)` written back through qs. The error is the constructor's TypeError message.
func sdkBuildURL(baseURL, path string) (string, error) {
	if strings.HasSuffix(baseURL, "/") && strings.HasPrefix(path, "/") {
		path = path[1:]
	}
	parsed, err := nodeurl.ParseURL(baseURL + path)
	if err != nil {
		return "", err
	}
	pairs := nodeurl.SearchPairs(parsed.Query)
	if len(pairs) == 0 {
		return parsed.Href(), nil
	}
	members := make([]sdkQueryParam, 0, len(pairs))
	for _, pair := range pairs {
		members = setSDKQueryParam(members, pair[0], pair[1])
	}
	return parsed.WithSearch(stringifySDKQuery(members)), nil
}

// openaiBuildURL is `client.buildURL(path)` of openai 7.59.0 (client.mjs:502-554) without defaultQuery.
func openaiBuildURL(baseURL, path string) (string, error) {
	return openaiBuildURLWithDefaultQuery(baseURL, path)
}

// openaiBuildURLWithDefaultQuery is `client.buildURL(path)` of openai 7.59.0 (client.mjs:502-554, azure.mjs:41):
// when baseURL contains '?', parse baseURL first, capture its search params, clear search and hash before appending path
// (dropping one slash where base.pathname and path meet), then merge `{ ...baseQuery, ...pathQuery, ...defaultQuery }`
// through qs and restore repeated baseQuery keys (not overridden by pathQuery or defaultQuery) via URLSearchParams.
func openaiBuildURLWithDefaultQuery(baseURL, path string, defaultQuery ...sdkQueryParam) (string, error) {
	var (
		parsed     nodeurl.URL
		baseParams [][2]string
		hasBase    bool
		err        error
	)
	if strings.Contains(baseURL, "?") {
		base, err := nodeurl.ParseURL(baseURL)
		if err != nil {
			return "", err
		}
		baseParams = nodeurl.SearchPairs(base.Query)
		hasBase = true
		cleanBase := base.WithoutQuery().WithoutHash()
		joinedPath := path
		if strings.HasSuffix(base.Pathname, "/") && strings.HasPrefix(joinedPath, "/") {
			joinedPath = joinedPath[1:]
		}
		parsed, err = nodeurl.ParseURL(cleanBase.Href() + joinedPath)
		if err != nil {
			return "", err
		}
	} else {
		joinedPath := path
		if strings.HasSuffix(baseURL, "/") && strings.HasPrefix(joinedPath, "/") {
			joinedPath = joinedPath[1:]
		}
		parsed, err = nodeurl.ParseURL(baseURL + joinedPath)
		if err != nil {
			return "", err
		}
	}

	pathPairs := nodeurl.SearchPairs(parsed.Query)
	if len(baseParams) == 0 && len(pathPairs) == 0 && len(defaultQuery) == 0 {
		return parsed.Href(), nil
	}

	// overridingQuery = { ...pathQuery, ...defaultQuery }
	// query = { ...baseQuery, ...overridingQuery }
	// Object.fromEntries keeps the last value of a repeated name at the first one's position; spreading overrides in place and appends new names at the end; JS object enumeration puts integer-like keys first.
	overridingKeys := make(map[string]struct{}, len(pathPairs)+len(defaultQuery))
	for _, pair := range pathPairs {
		overridingKeys[pair[0]] = struct{}{}
	}
	for _, param := range defaultQuery {
		overridingKeys[param.name] = struct{}{}
	}

	members := make([]sdkQueryParam, 0, len(baseParams)+len(pathPairs)+len(defaultQuery))
	for _, pair := range baseParams {
		members = setSDKQueryParam(members, pair[0], pair[1])
	}
	for _, pair := range pathPairs {
		members = setSDKQueryParam(members, pair[0], pair[1])
	}
	for _, param := range defaultQuery {
		members = setSDKQueryParam(members, param.name, param.value)
	}
	qsText := stringifySDKQuery(members)

	if hasBase && len(baseParams) > 1 {
		seen := make(map[string]struct{}, len(baseParams))
		repeated := make(map[string]struct{})
		for _, pair := range baseParams {
			key := pair[0]
			if _, wasSeen := seen[key]; wasSeen {
				if _, overridden := overridingKeys[key]; !overridden {
					repeated[key] = struct{}{}
				}
			}
			seen[key] = struct{}{}
		}
		if len(repeated) > 0 {
			// url.search = this.stringifyQuery(query); then iterate url.searchParams skipping repeated keys,
			// then append repeated keys from baseParams, serialized via URLSearchParams.toString() (FormURLEncode).
			withQS, err := nodeurl.ParseURL(parsed.WithSearch(qsText))
			if err != nil {
				return "", err
			}
			var merged strings.Builder
			writePair := func(k, v string) {
				if merged.Len() > 0 {
					merged.WriteByte('&')
				}
				merged.WriteString(nodeurl.FormURLEncode(k))
				merged.WriteByte('=')
				merged.WriteString(nodeurl.FormURLEncode(v))
			}
			for _, pair := range nodeurl.SearchPairs(withQS.Query) {
				if _, isRep := repeated[pair[0]]; !isRep {
					writePair(pair[0], pair[1])
				}
			}
			for _, pair := range baseParams {
				if _, isRep := repeated[pair[0]]; isRep {
					writePair(pair[0], pair[1])
				}
			}
			return withQS.WithSearch(merged.String()), nil
		}
	}

	return parsed.WithSearch(qsText), nil
}

func stringifySDKQuery(members []sdkQueryParam) string {
	jsstring.SortOwnKeys(members, func(m sdkQueryParam) string { return m.name })
	var query strings.Builder
	for i, m := range members {
		if i > 0 {
			query.WriteByte('&')
		}
		query.WriteString(qsEncode(m.name) + "=" + qsEncode(m.value))
	}
	return query.String()
}

func setSDKQueryParam(members []sdkQueryParam, name, value string) []sdkQueryParam {
	for i := range members {
		if members[i].name == name {
			members[i].value = value
			return members
		}
	}
	return append(members, sdkQueryParam{name: name, value: value})
}

// qsEncode is the openai SDK's qs encoder (openai/internal/qs/utils.mjs encode) for a string: UTF-8 percent-encoding of every byte but the RFC 3986 unreserved ones.
func qsEncode(value string) string {
	const hex = "0123456789ABCDEF"
	var out strings.Builder
	for i := 0; i < len(value); i++ {
		c := value[i]
		if c == '-' || c == '.' || c == '_' || c == '~' || '0' <= c && c <= '9' || 'A' <= c && c <= 'Z' || 'a' <= c && c <= 'z' {
			out.WriteByte(c)
			continue
		}
		out.WriteByte('%')
		out.WriteByte(hex[c>>4])
		out.WriteByte(hex[c&15])
	}
	return out.String()
}

// newFetchRequest is the Request global fetch builds for input (undici's Request constructor): the URL parser reads input, the serialized href is kept as written (the request target leaves out the fragment), and a URL with credentials is refused, unless a custom fetch (customFetch) receives the URL as is. Its errors are fetch's TypeError messages; newSDKFetchRequest reports any of them as errSDKConnection.
func newFetchRequest(ctx context.Context, method, input string, body io.Reader, customFetch bool) (*http.Request, error) {
	parsed, err := nodeurl.ParseURL(input)
	if err != nil {
		return nil, fmt.Errorf("Failed to parse URL from %s", input)
	}
	if !customFetch && (parsed.Username != "" || parsed.Password != "") {
		return nil, &fetchCredentialsError{input}
	}
	href := parsed.Href()
	requestURL, err := nodeurl.RequestURL(href)
	if err != nil {
		return nil, err
	}
	request, err := http.NewRequestWithContext(ctx, method, "", body)
	if err != nil {
		return nil, err
	}
	request.URL, request.Host = requestURL, requestURL.Host
	return request, nil
}

// googleSDKURL is the URL @google/genai requests for path (ApiClient.constructUrl and requestStream): the base without one trailing slash, the API version when set, and path joined with "/" into new URL(...), then `searchParams.set("alt", "sse")` unless the first alt is already "sse", which rewrites the whole query through the form serializer. The error is the constructor's TypeError message.
func googleSDKURL(baseURL, apiVersion, path string) (string, error) {
	elements := []string{strings.TrimSuffix(baseURL, "/")}
	if apiVersion != "" {
		elements = append(elements, apiVersion)
	}
	if path != "" {
		elements = append(elements, path)
	}
	parsed, err := nodeurl.ParseURL(strings.Join(elements, "/"))
	if err != nil {
		return "", err
	}
	for _, pair := range nodeurl.SearchPairs(parsed.Query) {
		if pair[0] == "alt" {
			if pair[1] == "sse" {
				return parsed.Href(), nil
			}
			break
		}
	}
	return parsed.WithSearchParam("alt", "sse"), nil
}

const piDecisionLabel = "Pi Decision"

// PiDecisionOptions configures a pi-decision classification request.
type PiDecisionOptions struct {
	ClassifierOptions
	// SessionID is an optional session identifier for gateway correlation/analytics.
	// Nil omits the options object; non-nil sends {"sessionId": *SessionID}.
	SessionID *string
}

// PiDecisionRequestOptions is the nested options object on the wire.
type PiDecisionRequestOptions struct {
	SessionID string `json:"sessionId"`
}

// PiDecisionRequest is the wire request body sent by pi-decision to POST <baseUrl>/decision.
type PiDecisionRequest struct {
	Model   string                    `json:"model"`
	Context ClassifierContext         `json:"context"`
	Options *PiDecisionRequestOptions `json:"options,omitempty"`
}

// PiDecisionResponse is the wire response body returned by a pi-decision backend on 200 OK.
type PiDecisionResponse struct {
	Answers    ClassifierAnswers `json:"answers"`
	Usage      *Usage            `json:"usage,omitempty"`
	ResponseID string            `json:"responseId,omitempty"`
}

func piDecisionFiniteNonNegative(raw json.RawMessage) float64 {
	v, ok := finiteNumberOf(raw)
	if !ok || v < 0 {
		return 0
	}
	return v
}

func piDecisionRequiredUnitInterval(raw json.RawMessage, field string) (float64, error) {
	num, err := RequiredNumber(piDecisionLabel, raw, field)
	if err != nil {
		return 0, err
	}
	if num < 0 || num > 1 {
		return 0, fmt.Errorf("%s returned out-of-range %s: %s", piDecisionLabel, field, jsnumber.String(num))
	}
	return num, nil
}

func parsePiDecisionProbabilities(raw json.RawMessage, id string, criteria []ClassifierChoiceCriterion) ([]ClassifierProbability, error) {
	entries, err := orderedJSONObject(raw)
	if err != nil {
		return nil, fmt.Errorf("%s returned invalid probabilities for %s", piDecisionLabel, id)
	}
	allowed := make(map[string]struct{}, len(criteria))
	for _, c := range criteria {
		allowed[c.Key] = struct{}{}
	}
	keys := make([]string, len(entries))
	for i, entry := range entries {
		keys[i] = entry.key
	}
	probs := make([]ClassifierProbability, 0, len(entries))
	for _, index := range jsObjectKeyOrder(keys) {
		entry := entries[index]
		if _, ok := allowed[entry.key]; !ok {
			return nil, fmt.Errorf("%s returned unknown choice \"%s\" in probabilities for %s", piDecisionLabel, entry.key, id)
		}
		p, err := piDecisionRequiredUnitInterval(entry.value, "probability for "+id+"."+entry.key)
		if err != nil {
			return nil, err
		}
		probs = append(probs, ClassifierProbability{Key: entry.key, Probability: p})
	}
	return probs, nil
}

func parsePiDecisionAnswer(id string, question ClassifierQuestion, raw json.RawMessage) (ClassifierAnswer, error) {
	obj, ok := jsonObjectOf(raw)
	if !ok {
		return nil, fmt.Errorf("%s returned an invalid answer for %s", piDecisionLabel, id)
	}
	answerType, _ := jsonStringOf(obj["type"])
	switch q := question.(type) {
	case ClassifierChoiceQuestion:
		choice, hasChoice := jsonStringOf(obj["choice"])
		if answerType != "choice" || !hasChoice {
			return nil, fmt.Errorf("%s did not return a choice answer for %s", piDecisionLabel, id)
		}
		validChoice := false
		for _, c := range q.Criteria {
			if c.Key == choice {
				validChoice = true
				break
			}
		}
		if !validChoice {
			return nil, fmt.Errorf("%s returned unknown choice \"%s\" for %s", piDecisionLabel, choice, id)
		}
		probs, err := parsePiDecisionProbabilities(obj["probabilities"], id, q.Criteria)
		if err != nil {
			return nil, err
		}
		conf, err := piDecisionRequiredUnitInterval(obj["confidence"], "confidence for "+id)
		if err != nil {
			return nil, err
		}
		return ClassifierChoiceAnswer{Choice: choice, Probabilities: probs, Confidence: conf}, nil
	case ClassifierScoreQuestion:
		if answerType != "score" {
			return nil, fmt.Errorf("%s did not return a score answer for %s", piDecisionLabel, id)
		}
		score, err := RequiredNumber(piDecisionLabel, obj["score"], "score for "+id)
		if err != nil {
			return nil, err
		}
		maxScore := float64(compat.Max(0, len(q.Criteria)-1))
		if score < 0 || score > maxScore {
			return nil, fmt.Errorf("%s returned out-of-range score for %s: %s", piDecisionLabel, id, jsnumber.String(score))
		}
		conf, err := piDecisionRequiredUnitInterval(obj["confidence"], "confidence for "+id)
		if err != nil {
			return nil, err
		}
		return ClassifierScoreAnswer{Score: score, Confidence: conf}, nil
	default:
		if answerType != "bool" {
			return nil, fmt.Errorf("%s did not return a bool answer for %s", piDecisionLabel, id)
		}
		prob, err := piDecisionRequiredUnitInterval(obj["probability"], "probability for "+id)
		if err != nil {
			return nil, err
		}
		return ClassifierBoolAnswer{Probability: prob}, nil
	}
}

func parsePiDecisionAnswers(raw json.RawMessage, request ClassifierContext) (ClassifierAnswers, error) {
	obj, ok := jsonObjectOf(raw)
	if !ok {
		return nil, errors.New(piDecisionLabel + " returned an unexpected response")
	}
	keys := make([]string, len(request.Questions))
	for i, entry := range request.Questions {
		keys[i] = entry.ID
	}
	answers := make(ClassifierAnswers, 0, len(request.Questions))
	for _, index := range jsObjectKeyOrder(keys) {
		entry := request.Questions[index]
		ansRaw, exists := obj[entry.ID]
		if !exists {
			return nil, fmt.Errorf("%s did not return an answer for %s", piDecisionLabel, entry.ID)
		}
		ans, err := parsePiDecisionAnswer(entry.ID, entry.Question, ansRaw)
		if err != nil {
			return nil, err
		}
		answers = append(answers, ClassifierAnswerEntry{ID: entry.ID, Answer: ans})
	}
	return orderAnswers(answers), nil
}

// ClassifyPiDecision classifies through pi's canonical POST <baseUrl>/decision protocol.
func ClassifyPiDecision(ctx context.Context, model ClassifierModel, request ClassifierContext, options PiDecisionOptions) ClassifierResult {
	//portlint:allow clock pi-decision.ts:154 `timestamp: Date.now()`
	output := ClassifierResult{
		API:        model.API,
		Provider:   model.Provider,
		Model:      model.ID,
		Answers:    ClassifierAnswers{},
		StopReason: ClassifierStopReasonStop,
		Timestamp:  time.Now().UnixMilli(), //portlint:allow clock matches Pi Date.now() classifier result timestamp (pi-decision.ts)
	}
	fail := func(err error) ClassifierResult {
		output.Answers = ClassifierAnswers{}
		output.StopReason = ClassifierStopReasonError
		if ctx.Err() != nil {
			output.StopReason = ClassifierStopReasonAborted
		}
		output.ErrorMessage = classifierErrorMessage(err, piDecisionLabel)
		return output
	}
	if model.API != ClassifierAPIPiDecision {
		return fail(fmt.Errorf("Unsupported classifier API: %s", model.API))
	}
	if len(request.Images) > 0 && !slices.Contains(model.Input, "image") {
		return fail(fmt.Errorf("%s model %s does not support image input", piDecisionLabel, model.ID))
	}
	reqCtx := ClassifierContext{
		State:     request.State,
		Questions: request.Questions,
	}
	if len(request.Images) > 0 {
		reqCtx.Images = request.Images
	}
	reqBody := PiDecisionRequest{
		Model:   model.ID,
		Context: reqCtx,
	}
	if options.SessionID != nil {
		reqBody.Options = &PiDecisionRequestOptions{SessionID: *options.SessionID}
	}
	target := serviceURL(model.BaseURL, "decision")
	envelope, err := PostClassifierRequest(ctx, piDecisionLabel, target, model, reqBody, options.ClassifierOptions, nil)
	if err != nil {
		return fail(err)
	}
	body, ok := jsonObjectOf(envelope)
	if !ok {
		return fail(errors.New(piDecisionLabel + " returned an unexpected response"))
	}
	parsed := PiDecisionResponse{
		Usage: ParsePiUsage(body["usage"], &model),
	}
	if id, ok := jsonStringOf(body["responseId"]); ok && id != "" {
		parsed.ResponseID = id
	}
	if parsed.ResponseID != "" {
		output.ResponseID = parsed.ResponseID
	}
	if parsed.Usage != nil {
		output.Usage = parsed.Usage
	}
	answers, err := parsePiDecisionAnswers(body["answers"], request)
	if err != nil {
		return fail(err)
	}
	parsed.Answers = answers
	output.Answers = parsed.Answers
	return output
}

// PiDecisionAPI returns the ProviderClassifier for the pi-decision API.
func PiDecisionAPI() *ProviderClassifier {
	return &ProviderClassifier{
		Classify: func(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ClassifierOptions) (ClassifierResult, error) {
			return ClassifyPiDecision(ctx, *model, request, PiDecisionOptions{ClassifierOptions: options}), nil
		},
	}
}

func parsePiDecisionUsage(raw json.RawMessage, model ClassifierModel) *Usage {
	return ParsePiUsage(raw, &model)
}

const piImageLabel = "Pi Image"

// PiImageOptions configures a pi-image generation request.
type PiImageOptions = ImagesOptions

// PiImageRequestOptions is the nested options object on the wire.
type PiImageRequestOptions struct {
	AspectRatio string         `json:"aspectRatio,omitempty"`
	Size        string         `json:"size,omitempty"`
	SessionID   *string        `json:"sessionId,omitempty"`
	Metadata    map[string]any `json:"metadata,omitzero"`
}

// PiImageRequest is the wire request body sent by pi-image to POST <baseUrl>/image.
type PiImageRequest struct {
	Model   string                 `json:"model"`
	Context piImageWireContext     `json:"context"`
	Options *PiImageRequestOptions `json:"options,omitempty"`
}

type piImageWireContext struct {
	Input []ImagesInputContent `json:"input"`
}

// PiImageResponse is the wire response body returned by a pi-image backend on 200 OK.
type PiImageResponse struct {
	Output     []ImagesOutputContent `json:"output"`
	Usage      *Usage                `json:"usage,omitempty"`
	ResponseID string                `json:"responseId,omitempty"`
}

// PiImageAPI returns the pi-image implementation for a provider (packages/ai/src/api/pi-image.lazy.ts piImageApi).
func PiImageAPI() *ProviderImages {
	return &ProviderImages{
		GenerateImages: func(ctx context.Context, model *ImageModel, request ImagesContext, options ImagesOptions) (AssistantImages, error) {
			return GenerateImagesPiImage(ctx, *model, request, options), nil
		},
	}
}

func parsePiImageOutput(raw json.RawMessage) ([]ImagesOutputContent, error) {
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil || items == nil {
		return nil, fmt.Errorf("%s returned an unexpected response", piImageLabel)
	}
	out := make([]ImagesOutputContent, 0, len(items))
	for i, itemRaw := range items {
		obj, ok := jsonObjectOf(itemRaw)
		if !ok {
			return nil, fmt.Errorf("%s returned an invalid output block at index %d", piImageLabel, i)
		}
		var blockType string
		if err := json.Unmarshal(obj["type"], &blockType); err != nil {
			return nil, fmt.Errorf("%s returned an unknown output block type at index %d", piImageLabel, i)
		}
		switch blockType {
		case "text":
			var text string
			if err := json.Unmarshal(obj["text"], &text); err != nil || len(obj["text"]) == 0 || obj["text"][0] != '"' {
				return nil, fmt.Errorf("%s returned an invalid text block at index %d", piImageLabel, i)
			}
			out = append(out, TextContent{Text: text})
		case "image":
			var data, mimeType string
			if err := json.Unmarshal(obj["data"], &data); err != nil || data == "" ||
				json.Unmarshal(obj["mimeType"], &mimeType) != nil || mimeType == "" {
				return nil, fmt.Errorf("%s returned an invalid image block at index %d", piImageLabel, i)
			}
			out = append(out, ImageContent{Data: data, MimeType: mimeType})
		default:
			return nil, fmt.Errorf("%s returned an unknown output block type at index %d", piImageLabel, i)
		}
	}
	return out, nil
}

// GenerateImagesPiImage generates images through pi's canonical POST <baseUrl>/image protocol.
func GenerateImagesPiImage(ctx context.Context, model ImageModel, imagesCtx ImagesContext, options PiImageOptions) AssistantImages {
	output := AssistantImages{
		API:        model.API,
		Provider:   model.Provider,
		Model:      model.ID,
		Output:     []ImagesOutputContent{},
		StopReason: ImagesStopReasonStop,
		Timestamp:  nowMillis(),
	}

	fail := func(err error) AssistantImages {
		output.Output = []ImagesOutputContent{}
		if ctx.Err() != nil {
			output.StopReason = ImagesStopReasonAborted
		} else {
			output.StopReason = ImagesStopReasonError
		}
		output.ErrorMessage = classifierErrorMessage(err, piImageLabel)
		return output
	}

	if model.API != APIImagesPiImage {
		return fail(fmt.Errorf("Unsupported image API: %s", model.API))
	}
	hasInputImages := false
	for _, item := range imagesCtx.Input {
		if _, ok := item.(ImageContent); ok {
			hasInputImages = true
			break
		}
	}
	if hasInputImages && !slices.Contains(model.Input, "image") {
		return fail(fmt.Errorf("%s model %s does not support image input", piImageLabel, model.ID))
	}

	base := strings.TrimRight(model.BaseURL, "/") + "/"
	baseParsed, err := url.Parse(base)
	if err != nil {
		return fail(err)
	}
	endpoint, err := baseParsed.Parse("image")
	if err != nil {
		return fail(err)
	}

	var wireOpts *PiImageRequestOptions
	if options.AspectRatio != "" || options.Size != "" || options.SessionID != nil || options.Metadata != nil {
		wireOpts = &PiImageRequestOptions{
			AspectRatio: options.AspectRatio,
			Size:        options.Size,
			SessionID:   options.SessionID,
			Metadata:    options.Metadata,
		}
	}
	inputSlice := imagesCtx.Input
	if inputSlice == nil {
		inputSlice = []ImagesInputContent{}
	}
	reqBody := PiImageRequest{
		Model:   model.ID,
		Context: piImageWireContext{Input: inputSlice},
		Options: wireOpts,
	}

	var onPayload func(any) (any, bool, error)
	if options.OnPayload != nil {
		onPayload = func(payload any) (any, bool, error) {
			return options.OnPayload(payload, model)
		}
	}
	var onResponse func(ProviderResponse) error
	if options.OnResponse != nil {
		onResponse = func(response ProviderResponse) error {
			return options.OnResponse(response, model)
		}
	}

	rawBody, err := postJsonRequest(ctx, piImageLabel, endpoint, model.Provider, model.BaseURL, model.Headers, reqBody, jsonRequestOptions{
		APIKey:          options.APIKey,
		Headers:         options.Headers,
		Identity:        options.Identity,
		TimeoutMs:       options.TimeoutMs,
		MaxRetries:      options.MaxRetries,
		MaxRetryDelayMs: options.MaxRetryDelayMs,
		Fetch:           options.Fetch,
		OnPayload:       onPayload,
		OnResponse:      onResponse,
	})
	if err != nil {
		return fail(err)
	}

	bodyObj, ok := jsonObjectOf(rawBody)
	if !ok {
		return fail(errors.New(piImageLabel + " returned an unexpected response"))
	}
	var responseID string
	if json.Unmarshal(bodyObj["responseId"], &responseID) == nil && responseID != "" {
		output.ResponseID = responseID
	}
	if usage := ParsePiUsage(bodyObj["usage"], &model); usage != nil {
		output.Usage = usage
	}
	parsedOutput, err := parsePiImageOutput(bodyObj["output"])
	if err != nil {
		return fail(err)
	}
	output.Output = parsedOutput
	return output
}

// normalizeCopilotVerificationURI is startDeviceFlow's check of verification_uri (github-copilot.ts:243-246): the shared trustedHttpUrl must accept it, and its normalized href is what the user is sent to.
func normalizeCopilotVerificationURI(raw string) (string, error) {
	href := trustedHTTPURL(raw)
	if href == "" {
		return "", errors.New("Untrusted verification_uri in device code response")
	}
	return href, nil
}

// githubCopilotV1 is providers/github-copilot.ts copilotV1. Copilot serves its classifier APIs under /v1
// (/v1/systemone, /v1/decisions), while its chat APIs have no version prefix. The login replaces the catalog
// base URL with the account's endpoint, so the prefix is added per request.
func githubCopilotV1(classifier *ProviderClassifier) *ProviderClassifier {
	return &ProviderClassifier{Classify: func(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ClassifierOptions) (ClassifierResult, error) {
		versioned := *model
		versioned.BaseURL = strings.TrimRight(model.BaseURL, "/") + "/v1"
		return classifier.Classify(ctx, &versioned, request, options)
	}}
}

func copilotAccountModelIDs(rawIDs json.RawMessage) ([]string, bool) {
	var raw []json.RawMessage
	if err := json.Unmarshal(rawIDs, &raw); err != nil || bytes.Equal(bytes.TrimSpace(rawIDs), []byte("null")) {
		return nil, false
	}
	available := make([]string, 0, len(raw))
	for _, element := range raw {
		var id string
		if err := json.Unmarshal(element, &id); err != nil || len(element) == 0 || element[0] != '"' {
			return nil, false
		}
		available = append(available, id)
	}
	return available, true
}

// filterGitHubCopilotModels keeps the models an OAuth account's availableModelIds lists. Any other credential, and an availableModelIds value that is not an array of strings, keeps every model; an explicit empty array keeps none.
func filterGitHubCopilotModels(models []*Model, credential *Credential) []*Model {
	if credential == nil || credential.Type != CredentialOAuth {
		return models
	}
	available, ok := copilotAccountModelIDs(credential.AvailableModelIDs)
	if !ok {
		return models
	}
	return slices.DeleteFunc(slices.Clone(models), func(model *Model) bool { return !slices.Contains(available, model.ID) })
}

// filterGitHubCopilotAllModels filters chat models by availableModelIds and classifier models by availableClassifierModelIds.
func filterGitHubCopilotAllModels(models []AnyModel, credential *Credential) []AnyModel {
	if credential == nil || credential.Type != CredentialOAuth {
		return models
	}
	chat, hasChat := copilotAccountModelIDs(credential.AvailableModelIDs)
	classifiers, hasClassifiers := copilotAccountModelIDs(credential.AvailableClassifierModelIDs)
	return slices.DeleteFunc(slices.Clone(models), func(model AnyModel) bool {
		if IsModelType(model, ModelTypeClassifier) {
			return hasClassifiers && !slices.Contains(classifiers, model.ModelID())
		}
		return hasChat && !slices.Contains(chat, model.ModelID())
	})
}
