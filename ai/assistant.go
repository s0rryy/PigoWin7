package ai

import (
	"bytes"
	"context"
	"errors"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/lazyregexp"
	"github.com/MichaelKinsy/PiG/internal/stdlib/weak"
	"math"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
	"unsafe"
)

// Ports packages/ai/src/utils/event-stream.ts (the partial-message reference EventStream.push queues).
// Ports packages/agent/src/agent-loop.ts (the shallow message views the Agent loop takes of a streaming partial, ShallowCopy).
// assistantMessageCell publishes producer-owned state without sharing mutable construction data with readers.
// Upstream queues the same partial reference (packages/ai/src/utils/event-stream.ts:44-91).
type assistantMessageCell struct {
	mu      sync.RWMutex
	current AssistantMessage
	nested  assistantMessageReferences
	full    *AssistantMessage
	// seq counts publications: every view of the cell reads the same state while it is unchanged.
	seq uint64
}

// These pointers identify nested objects; only their latest immutable values are retained. The cell mutex guards every dereference.
type assistantMessageReferences struct {
	content     *[]AssistantContentBlock
	usage       *Usage
	diagnostics *[]AssistantMessageDiagnostic
	deferred    **DeferredHandle
}

type assistantMessageObservation struct {
	cell    *assistantMessageCell
	shallow *assistantMessageReferences
	// seq is the cell publication the holder's exported fields were copied at: while the cell's seq still equals it, those fields are the current state and delivered keeps the holder.
	seq uint64
}

// assistantMessageReplacements distinguishes top-level assignment from mutation of an existing nested object.
// In particular, assigning output.usage replaces the object retained by earlier Agent shallow copies.
type assistantMessageReplacements struct {
	Content, Usage, Diagnostics, Deferred bool
}

func newAssistantMessageCell(message *AssistantMessage) *assistantMessageCell {
	cell := &assistantMessageCell{}
	cell.publish(message, assistantMessageReplacements{})
	return cell
}

// publish runs under producer ownership of message, before the producer suspends. It never changes delivered public fields.
func (cell *assistantMessageCell) publish(message *AssistantMessage, replacements assistantMessageReplacements) {
	cell.publishSharing(message, replacements, nil)
}

// publishSharing is publish for a producer that streams tool-call arguments: streamed holds, by content index, the immutable snapshot
// of the arguments a call's ToolCallArgumentsStream last returned (see sharesStreamedArguments), which the cell keeps as its copy.
func (cell *assistantMessageCell) publishSharing(message *AssistantMessage, replacements assistantMessageReplacements, streamed map[int]JsonObject) {
	// The previous snapshot's content is immutable once published, so the copy below may share what has not changed.
	cell.mu.RLock()
	previous, previousUsage := cell.current.Content, cell.current.Usage
	cell.mu.RUnlock()
	// The snapshot's optional usage counters are copied by value, and an unchanged one keeps the previous snapshot's copy, which nothing writes through.
	snapshot := *message
	snapshot.Usage.CacheWrite1h, snapshot.Usage.Reasoning, snapshot.Usage.ImageOutput = nil, nil, nil
	next := cloneAssistantMessageSharing(snapshot, previous, streamed)
	next.Usage.CacheWrite1h = sharedCounter(message.Usage.CacheWrite1h, previousUsage.CacheWrite1h)
	next.Usage.Reasoning = sharedCounter(message.Usage.Reasoning, previousUsage.Reasoning)
	next.Usage.ImageOutput = sharedCounter(message.Usage.ImageOutput, previousUsage.ImageOutput)
	cell.mu.Lock()
	defer cell.mu.Unlock()
	// Absent optional properties are not object references; adding or removing one is an assignment even without an explicit replacement flag.
	replacements.Content = replacements.Content || (cell.current.Content == nil) != (next.Content == nil)
	replacements.Diagnostics = replacements.Diagnostics || (cell.current.Diagnostics == nil) != (next.Diagnostics == nil)
	replacements.Deferred = replacements.Deferred || (cell.current.Deferred == nil) != (next.Deferred == nil)
	publishAssistantReference(&cell.nested.content, next.Content, replacements.Content)
	publishAssistantReference(&cell.nested.usage, next.Usage, replacements.Usage)
	publishAssistantReference(&cell.nested.diagnostics, next.Diagnostics, replacements.Diagnostics)
	publishAssistantReference(&cell.nested.deferred, next.Deferred, replacements.Deferred)
	cell.current = next
	cell.seq++
}

// sharedCounter is a copy of the counter value points to, or the earlier copy when it holds the same value.
func sharedCounter[T comparable](value, earlier *T) *T {
	switch {
	case value == nil:
		return nil
	case earlier != nil && *earlier == *value:
		return earlier
	}
	return compat.Ptr(*value)
}

func publishAssistantReference[T any](reference **T, value T, replace bool) {
	if *reference == nil || replace {
		*reference = compat.Ptr(value)
	} else {
		**reference = value
	}
}

func (cell *assistantMessageCell) view() *AssistantMessage {
	cell.mu.Lock()
	defer cell.mu.Unlock()
	if cell.full == nil {
		view := clonePublishedAssistantMessage(cell.current)
		view.observation = &assistantMessageObservation{cell: cell, seq: cell.seq}
		cell.full = &view
	}
	// Queue entries share this stable handle rather than retaining one public-field snapshot per publication.
	return cell.full
}

// Observe returns independently owned message data at the current publication. Full views advance all fields; shallow views retain copied scalars and the nested objects present at their copy boundary. An ordinary message is deep-copied; native JSON scalar values and nil containers retain their representation. Nil stays nil.
func (message *AssistantMessage) Observe() *AssistantMessage {
	if message == nil {
		return nil
	}
	if message.observation == nil {
		owned := cloneAssistantMessage(*message)
		return &owned
	}
	current, _, _ := message.observation.capture(message)
	owned := clonePublishedAssistantMessage(current)
	return &owned
}

// ObserveUsage returns an owned copy of the current referenced usage without traversing message content, arguments, diagnostics or deferred data.
func (message *AssistantMessage) ObserveUsage() Usage {
	if message == nil {
		return Usage{}
	}
	if observation := message.observation; observation != nil {
		observation.cell.mu.RLock()
		defer observation.cell.mu.RUnlock()
		usage := observation.cell.current.Usage
		if observation.shallow != nil {
			usage = *observation.shallow.usage
		}
		return cloneUsage(usage)
	}
	return cloneUsage(message.Usage)
}

// ObserveToolCallIdentity reads only the selected block's kind, ID and name. indexValid distinguishes an absent index from a present non-tool block. Full and shallow views use their retained content reference.
func (message *AssistantMessage) ObserveToolCallIdentity(index int) (id, name string, toolCall, indexValid bool) {
	if message == nil {
		return "", "", false, false
	}
	content := message.Content
	if observation := message.observation; observation != nil {
		observation.cell.mu.RLock()
		defer observation.cell.mu.RUnlock()
		content = observation.cell.current.Content
		if observation.shallow != nil {
			content = *observation.shallow.content
		}
	}
	if index < 0 || index >= len(content) {
		return "", "", false, false
	}
	call, ok := content[index].(ToolCall)
	if !ok {
		return "", "", false, true
	}
	return call.ID, call.Name, true, true
}

// Publication identifies the state message observes: the producer cell its live view reads and the number of publications the cell has made. While a message's cell and seq are unchanged, every observation of that message returns the same state (a shallow view adds its own top-level fields, which only its holder assigns), so a reader may reuse what it derived from an earlier one. A message that is not a live view returns (0, 0); its fields are the caller's to track.
func (message *AssistantMessage) Publication() (cell uintptr, seq uint64) {
	if message == nil || message.observation == nil {
		return 0, 0
	}
	observed := message.observation.cell
	observed.mu.RLock()
	seq = observed.seq
	observed.mu.RUnlock()
	return uintptr(unsafe.Pointer(observed)), seq //nolint:gosec // G103: the address is only an identity token for the publication cell; it is never converted back to a pointer or dereferenced
}

// AssistantContentProjection is what a renderer reads of one content block. Kind is the block's type ("text", "thinking" or "toolCall"); Text, Thinking, ToolCallID, ToolCallName and Arguments are set for the kind that holds them.
// The values are the observed state's own, not copies: a live view's published state never changes, and a plain message's are its own fields. Arguments must not be modified.
type AssistantContentProjection struct {
	Kind         string
	Text         string
	Thinking     string
	ToolCallID   string
	ToolCallName string
	Arguments    JsonObject
}

// ObserveProjection is Observe for a reader of block kinds, texts, thinking, tool calls, stop reason and error message: it appends one projection per content block to content, returns that slice with the stop reason and error message of the same publication, and copies nothing else. Full and shallow views read their current publication as Observe does.
// Returning the blocks as their own result keeps a caller's buffer on its stack when the caller stores the stop reason or error message.
func (message *AssistantMessage) ObserveProjection(content []AssistantContentProjection) (blocks []AssistantContentProjection, stopReason StopReason, errorMessage string) {
	if message == nil {
		return content, "", ""
	}
	observed := message.Content
	stopReason, errorMessage = message.StopReason, message.ErrorMessage
	if observation := message.observation; observation != nil {
		observation.cell.mu.RLock()
		defer observation.cell.mu.RUnlock()
		if observation.shallow == nil {
			current := &observation.cell.current
			observed, stopReason, errorMessage = current.Content, current.StopReason, current.ErrorMessage
		} else {
			// A shallow view keeps the scalars copied at its copy boundary and reads its retained content reference (capture).
			observed = *observation.shallow.content
		}
	}
	for _, block := range observed {
		switch block := block.(type) {
		case TextContent:
			content = append(content, AssistantContentProjection{Kind: block.contentType(), Text: block.Text})
		case ThinkingContent:
			content = append(content, AssistantContentProjection{Kind: block.contentType(), Thinking: block.Thinking})
		case ToolCall:
			content = append(content, AssistantContentProjection{Kind: block.contentType(), ToolCallID: block.ID, ToolCallName: block.Name, Arguments: block.Arguments})
		}
	}
	return content, stopReason, errorMessage
}

// ShallowCopy copies top-level fields. For a live view it retains synchronized nested references, as the Agent's object spread does in packages/agent/src/agent-loop.ts:416-438. For ordinary data it shares the existing nested values. Nil stays nil.
func (message *AssistantMessage) ShallowCopy() *AssistantMessage {
	if message == nil {
		return nil
	}
	if message.observation == nil {
		copy := *message
		// endTurn is an optional JavaScript boolean, not an object reference.
		if copy.EndTurn != nil {
			copy.EndTurn = compat.Ptr(*copy.EndTurn)
		}
		if copy.DurationMs != nil {
			copy.DurationMs = compat.Ptr(*copy.DurationMs)
		}
		return &copy
	}
	current, references, seq := message.observation.capture(message)
	copy := clonePublishedAssistantMessage(current)
	copy.observation = &assistantMessageObservation{cell: message.observation.cell, shallow: &references, seq: seq}
	return &copy
}

// capture reads the state message observes and the cell publication it belongs to.
func (observation *assistantMessageObservation) capture(message *AssistantMessage) (AssistantMessage, assistantMessageReferences, uint64) {
	observation.cell.mu.RLock()
	defer observation.cell.mu.RUnlock()
	return observation.captureLocked(message)
}

func (observation *assistantMessageObservation) captureLocked(message *AssistantMessage) (AssistantMessage, assistantMessageReferences, uint64) {
	cell := observation.cell
	if observation.shallow == nil {
		return cell.current, cell.nested, cell.seq
	}
	current := *message
	references := *observation.shallow
	current.Content = *references.content
	current.Usage = *references.usage
	current.Diagnostics = *references.diagnostics
	current.Deferred = *references.deferred
	return current, references, cell.seq
}

// delivered returns a handle whose exported fields equal the message's state at this call, keeping its link to the producer's cell so a later dispatch boundary can refresh it again. A handle whose fields were copied at the cell's current publication already holds that state and is returned as it is; otherwise the handle is fresh. Plain messages are returned unchanged.
func (message *AssistantMessage) delivered() *AssistantMessage {
	if message == nil || message.observation == nil {
		return message
	}
	observation := message.observation
	cell := observation.cell
	cell.mu.RLock()
	unchanged := observation.seq == cell.seq
	cell.mu.RUnlock()
	if unchanged {
		return message
	}
	current, _, seq := observation.capture(message)
	return newDeliveredMessage(current, cell, observation.shallow, seq)
}

// deliveredInlineBlocks is the number of content blocks a delivered handle holds in its own allocation.
const deliveredInlineBlocks = 2

// deliveredMessage is a delivered handle, its observation and the content of up to deliveredInlineBlocks blocks in one allocation.
type deliveredMessage struct {
	message     AssistantMessage
	observation assistantMessageObservation
	blocks      [deliveredInlineBlocks]AssistantContentBlock
}

// deliveredMessageWithCounters extends deliveredMessage with inline copies of Usage's optional counters when any is set.
type deliveredMessageWithCounters struct {
	deliveredMessage
	cacheWrite1h, reasoning, imageOutput int
}

// newDeliveredMessage is the independently owned copy of the cell publication current, at publication seq, that keeps its link to cell.
func newDeliveredMessage(current AssistantMessage, cell *assistantMessageCell, shallow *assistantMessageReferences, seq uint64) *AssistantMessage {
	content, usage := current.Content, current.Usage
	var holder *deliveredMessage
	var withCounters *deliveredMessageWithCounters
	if usage.CacheWrite1h != nil || usage.Reasoning != nil || usage.ImageOutput != nil {
		withCounters = new(deliveredMessageWithCounters)
		holder = &withCounters.deliveredMessage
	} else {
		holder = new(deliveredMessage)
	}
	current.Content = nil
	current.Usage.CacheWrite1h, current.Usage.Reasoning, current.Usage.ImageOutput = nil, nil, nil
	holder.message = cloneAssistantMessageWith(current, clonePublishedJSONValue)
	holder.message.Usage = usage
	if withCounters != nil {
		if usage.CacheWrite1h != nil {
			withCounters.cacheWrite1h = *usage.CacheWrite1h
			holder.message.Usage.CacheWrite1h = &withCounters.cacheWrite1h
		}
		if usage.Reasoning != nil {
			withCounters.reasoning = *usage.Reasoning
			holder.message.Usage.Reasoning = &withCounters.reasoning
		}
		if usage.ImageOutput != nil {
			withCounters.imageOutput = *usage.ImageOutput
			holder.message.Usage.ImageOutput = &withCounters.imageOutput
		}
	}
	switch {
	case content == nil:
	case len(content) <= len(holder.blocks):
		holder.message.Content = cloneAssistantContentInto(holder.blocks[:len(content):len(content)], content, clonePublishedJSONValue)
	default:
		holder.message.Content = cloneAssistantContentWith(content, clonePublishedJSONValue)
	}
	holder.observation = assistantMessageObservation{cell: cell, shallow: shallow, seq: seq}
	holder.message.observation = &holder.observation
	return &holder.message
}

// RefreshEvent returns the event with its partial's exported fields set to the stream state at this call. A host dispatcher calls it when it delivers a retained event to a listener after an awaited step, so the listener's direct field reads match what a JavaScript listener sees at that tick. Events without a partial are returned unchanged.
func RefreshEvent(event AssistantMessageEvent) AssistantMessageEvent {
	return mapAssistantEventPartial(event, (*AssistantMessage).delivered)
}

// Ports packages/ai/src/utils/event-stream.ts (the partial and final message references EventStream.push and end publish).
type assistantMessagePublication struct {
	cell    weak.Pointer[assistantMessageCell]
	cleanup compat.Cleanup
}

type assistantPublications map[weak.Pointer[AssistantMessage]]*assistantMessagePublication

type assistantPublicationCleanup struct {
	stream  weak.Pointer[AssistantMessageEventStream]
	message weak.Pointer[AssistantMessage]
}

func cleanupAssistantPublication(cleanup assistantPublicationCleanup) {
	if stream := cleanup.stream.Value(); stream != nil {
		stream.mu.Lock()
		delete(stream.publications, cleanup.message)
		stream.mu.Unlock()
	}
}

// The registry preserves source-object identity without retaining consumed messages or mutating caller-owned public structs. Builders publish their own cells; forwarded views keep the original cell.
func (stream *AssistantMessageEventStream) publishPartialLocked(message *AssistantMessage, replacements assistantMessageReplacements) *AssistantMessage {
	if message == nil || message.observation != nil {
		return message
	}
	if stream.producer == nil {
		// pig divergence (D82): a producer outside the JavaScript-order executor publishes an immutable emission-time snapshot. A live view would expose whatever revision a free-running goroutine reached when a consumer happened to observe it.
		// A tool call whose arguments hold a long string that grows is not validated from its start at each push: the string the last snapshot found valid is the prefix the next one skips (plainWalk.knownValid).
		validated := ""
		snapshot := cloneAssistantMessageWith(*message, func(value any) any {
			walk := plainWalk{knownValid: stream.validated}
			copied, ok := clonePlainJSON(value, &walk)
			if !ok {
				return cloneArgumentsValue(value)
			}
			if len(walk.longest) > len(validated) {
				validated = walk.longest
			}
			return copied
		})
		stream.validated = validated
		return &snapshot
	}
	if stream.publications == nil {
		stream.publications = make(assistantPublications)
	}
	key := weak.Make(message)
	publication := stream.publications[key]
	if publication == nil {
		publication = &assistantMessagePublication{}
		publication.cleanup = compat.AddCleanup(message, cleanupAssistantPublication, assistantPublicationCleanup{stream: weak.Make(stream), message: key})
		stream.publications[key] = publication
	}
	cell := publication.cell.Value()
	if cell == nil {
		cell = newAssistantMessageCell(message)
		publication.cell = weak.Make(cell)
	} else {
		cell.publish(message, replacements)
	}
	view := cell.view()
	runtime.KeepAlive(message)
	return view
}

func (stream *AssistantMessageEventStream) publishTerminalLocked(message *AssistantMessage, replacements assistantMessageReplacements) {
	if message == nil {
		return
	}
	if publication := stream.publications[weak.Make(message)]; publication != nil {
		if cell := publication.cell.Value(); cell != nil {
			cell.publish(message, replacements)
		}
	}
	runtime.KeepAlive(message)
}

func (stream *AssistantMessageEventStream) clearPublicationsLocked() {
	for _, publication := range stream.publications {
		publication.cleanup.Stop()
	}
	stream.publications = nil
}

// buildProviderErrorPattern is retry.ts buildProviderErrorPattern: new RegExp(patterns.join("|"), "i").
func buildProviderErrorPattern(patterns []string) *lazyregexp.Regexp {
	return lazyregexp.NewJSIgnoreCase(strings.Join(patterns, "|"))
}

var nonRetryableProviderLimitErrorPattern = buildProviderErrorPattern([]string{
	// OpenCode Go/free-tier limits returned as 429 JSON error types by
	// OpenCode's Zen API are subscription/account limits.
	"GoUsageLimitError",
	"FreeUsageLimitError",
	"Monthly usage limit reached",
	"available balance",
	// Generic quota/budget/billing exhaustion.
	"insufficient_quota",
	"out of budget",
	"quota exceeded",
	"billing",
	// Sign in with ChatGPT: the subscription's shared usage limit, which resets after hours rather than seconds (utils/retry.ts).
	"subscription_sharing_usage_limit_exceeded",
	// Sign in with ChatGPT on a ChatGPT Business plan: a usage limit set by the workspace admin. Only the admin can raise it (utils/retry.ts, Pi cedefc5326).
	"subscription_sharing_workplace_individual_usage_limit_exceeded",
	// Zhipu/Z.ai (open.bigmodel.cn) error code 1308: the plan's usage limit is reached, sent as HTTP 429. It resets after hours, not seconds (utils/retry.ts, #11537).
	// Upstream's `(?![0-9])` lookahead is `([^0-9]|$)` under RE2; \s is the JavaScript class (Go's is ASCII-only).
	`"code"` + jsSpaceClass + `*:` + jsSpaceClass + `*"?1308([^0-9]|$)`,
})

var retryableProviderErrorPattern = buildProviderErrorPattern([]string{
	// Generic provider load, HTTP status, and server-side transient failures.
	"overloaded",
	// #10543: a provider that answers server_busy or "servers are currently busy" is transient (utils/retry.ts).
	"server_busy",
	"servers are currently busy",
	"currently experiencing high demand",
	"model is at capacity",
	// A request that waited too long in the provider's queue, e.g. sference's "waited 73.4s in
	// queue, reaching this model's admission ceiling of 60s; retry after the hinted delay" (Pi a00a5048d).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"admission ceiling",
	"rate.?limit",
	"too many requests",
	// OpenAI 429 `slow_down` (Codex) and Alibaba Qwen throttle wording (#12240, #2952).
	"rate increased too quickly",
	// Status codes must not be part of a longer word or number, e.g. a request id or byte count (#11057, Pi 6e491cfa).
	// 520, 524 and 525 are Cloudflare's: an unknown error, a timeout, and a failed TLS
	// handshake between Cloudflare and the provider's origin, usually while it restarts (Pi fb62c069b).
	// Pi spells it (?<![a-z0-9])(?:429|500|502|503|504|520|524|525)(?![a-z0-9]); RE2 has no lookaround, so the neighbours are matched, which a boolean test cannot tell apart.
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"(?:^|[^a-z0-9])(?:429|500|502|503|504|520|524|525)(?:[^a-z0-9]|$)",
	// Also matches "The service is temporarily unavailable" (#10965, utils/retry.ts).
	"service.?(?:is.?)?(?:temporarily.?)?unavailable",
	// Gateway wording such as "The provider is temporarily unavailable. Retry shortly." (#12227, Pi 25190b72c).
	// "temporarily" is required: a plain "provider unavailable" is often a lasting routing error.
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"provider.?(?:is.?)?temporarily.?unavailable",
	"server.?error",
	"internal.?error",
	// Wrapper/provider text for transient upstream failures: "Provider returned error" (#2264) and gateway wording such as
	// "The upstream provider returned an error" (#10842, utils/retry.ts).
	"provider.?returned.?(?:an.?)?error",
	// Anthropic's internal error, which it sends as HTTP 500 before streaming and as an event
	// without a status once the stream has started, e.g. {"type":"error","error":{"type":
	// "api_error","message":"Unable to complete this request right now. Please try again."}} (Pi a00a5048d).
	// Gateways that copy Anthropic's format use it for their own upstream failures as well.
	// \s is the JavaScript class (Go's is ASCII-only).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	`"type"` + jsSpaceClass + `*:` + jsSpaceClass + `*"api_error"`,
	"exceeded request buffer limit while retrying upstream",
	// Gateway failure relaying the upstream response stream, sent as an OpenAI Responses response.failed event without an error code (#10920, Pi 7efebff1).
	"unable to forward upstream",
	// Other gateway upstream failures relayed as response.failed error codes (#10920, Pi 698a2d23).
	"upstream.?request.?failed",
	"upstream_stream_read_error",
	"stream was interrupted",
	"http/?2 stream failed",
	// Network, proxy, and fetch transport failures.
	"network.?error",
	"connection.?error",
	"connection.?refused",
	"connection.?lost",
	// A gateway's mid-stream drop, e.g. "Connection closed."; also the agent proxy's "Connection closed by proxy server before the response completed" (#12064, Pi 9b88b94e2, comment updated in Pi a00a5048d).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"connection.?closed",
	"other side closed",
	"fetch failed",
	// node-fetch system errors, e.g. the Google ADC OAuth token refresh used by google-vertex; the reason is often empty (#10996, Pi 0fbdbd3f).
	"request to \\S+ failed, reason:",
	"getaddrinfo",
	// Bare Node socket error codes, e.g. "read ECONNRESET", "write EPIPE", or "connect ETIMEDOUT 1.2.3.4:443" when a transport reports only the code (#12128, Pi 4699b5b26). The codes must not be part of a longer identifier.
	// Pi spells it (?<![a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE)(?![a-z0-9_]); RE2 has no lookaround, so the neighbours are matched, as for the status codes above.
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"(?:^|[^a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE)(?:[^a-z0-9_]|$)",
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"connection reset by peer",
	"ENOTFOUND",
	"EAI_AGAIN",
	"upstream.?connect",
	"reset before headers",
	"socket hang up",
	"socket connection was closed",
	"timed? out",
	"timeout",
	"terminated",
	// WebSocket transports can report close/error text.
	"websocket.?closed",
	"websocket.?error",
	// Codex 60-minute WebSocket lifetime limit, as code `websocket_connection_limit_reached` or as text "Responses websocket connection limit reached". A retry opens a fresh connection (#12124, Pi bb1a2b3542b5).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"websocket.?connection.?limit.?reached",
	// Premature stream endings from SDKs and transports.
	"ended without",
	"stream ended before message_stop",
	"stream ended before a terminal response event",
	"http2 request did not get a response",
	// An OpenAI-compatible stream that ended with `finish_reason: "error"`, which OpenRouter
	// sends when its provider fails mid-stream; see `mapStopReason` in openai-completions.ts (Pi a00a5048d).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"provider finish_reason: error",
	// OpenRouter: "Provider returned an empty response", and its wrapper for a provider that
	// gave up, e.g. "Upstream error from Relace: The model stopped before completing the response." (Pi a00a5048d).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"returned an empty response",
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"stopped before completing the response",
	// Codex CLI mid-stream disconnect, relayed by proxies that wrap the Codex CLI, e.g. "stream disconnected before completion: stream closed before response.completed" (#11057, Pi 29057ece).
	"stream disconnected before completion",
	// Magpie gateway relaying a dropped upstream Anthropic stream, for example "Claude Code's stream from Anthropic was cut short after the reply had begun" (#11879, Pi 566344046).
	"cut short after the reply had begun",
	// Gateway mid-stream failures relayed as SSE `event: error` frames without a
	// status code, e.g. "The provider ended the response before it was complete." (#12227, Pi 25190b72c).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"ended the response before it was complete",
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"connection to the provider was reset",
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"reported a failure while generating the response",
	// Node ERR_HTTP2_STREAM_CANCEL: the HTTP/2 session died before the request was sent, for example after the Bedrock SDK's 5-minute session timeout (utils/retry.ts, #10379).
	"pending stream has been canceled",
	// Provider-requested retry delay cap failures flow through the outer policy.
	"retry delay",
	// Explicit retry guidance emitted mid-stream.
	"you can retry your request",
	"try your request again",
	"please retry your request",
	// recursive: "Unable to process request. Repeat the request later." (Pi a00a5048d).
	// upstream: packages/ai/src/utils/retry.ts:RETRYABLE_PROVIDER_ERROR_PATTERN
	"repeat the request later",
	// gRPC based providers.
	"ResourceExhausted",
	// Sign in with ChatGPT: usage or user data temporarily unavailable. Usage failures can arrive mid-stream without an HTTP 503 in the message (utils/retry.ts).
	"subscription_sharing_usage_unavailable",
	"subscription_sharing_user_unavailable",
	// Mistral's `finish_reason: "error"` for a transient server failure; see `mapMistralStopReason` in mistral.go (#10487, #12455).
	"provider stopped with: error",
})

// RetryDecision is what a custom RetryDecider chooses for one failed assistant call.
type RetryDecision struct {
	Retry   bool
	DelayMs int
}

// RetryDecider classifies a failed assistant response and chooses the backoff delay before attempt (1-based).
type RetryDecider func(attempt, maxAttempts int, response AssistantMessage) RetryDecision

// RetryPolicy bounds attempts with exponential backoff
// (baseDelayMs * 2^(attempt-1)). MaxAgentDelayMs caps each computed delay and
// defaults to DefaultMaxAgentRetryDelayMs when nil. Decide, when non-nil,
// replaces IsRetryableAssistantError and RetryDelayMs.
type RetryPolicy struct {
	Enabled bool `json:"enabled"`
	// MaxRetries is the retry budget; the initial call never counts as a retry.
	MaxRetries      int          `json:"maxRetries"`
	BaseDelayMs     int          `json:"baseDelayMs"`
	MaxAgentDelayMs *int         `json:"maxAgentDelayMs,omitempty"`
	Decide          RetryDecider `json:"-"`
}

// DefaultMaxAgentRetryDelayMs is the default cap for one agent retry delay.
const DefaultMaxAgentRetryDelayMs = 60_000

// maxSafeInteger is JavaScript's Number.MAX_SAFE_INTEGER.
const maxSafeInteger = 1<<53 - 1

// RetryDelayMs returns the capped exponential delay for a 1-based attempt from the policy base delay and agent cap (only BaseDelayMs and MaxAgentDelayMs are read).
// Overflowing products saturate at Number.MAX_SAFE_INTEGER before the cap.
func RetryDelayMs(policy RetryPolicy, attempt int) int {
	delay := float64(policy.BaseDelayMs) * math.Pow(2, compat.Max(0, float64(attempt)-1))
	safeDelay := maxSafeInteger
	if math.Abs(delay) <= maxSafeInteger && delay == math.Trunc(delay) {
		safeDelay = int(delay)
	}
	limit := DefaultMaxAgentRetryDelayMs
	if policy.MaxAgentDelayMs != nil {
		limit = *policy.MaxAgentDelayMs
	}
	return compat.Min(safeDelay, limit)
}

// RetryCallbacks are emitted by RetryAssistantCall around each retry. A nil
// field is skipped; a returned error fails the retry call.
type RetryCallbacks struct {
	// OnRetryScheduled runs before the backoff sleep of each 1-indexed retry.
	OnRetryScheduled func(attempt, maxAttempts, delayMs int, errorMessage string) error
	// OnRetryAttemptStart runs after the backoff sleep, before the retried call.
	OnRetryAttemptStart func() error
	// OnRetryFinished runs once when a retried loop ends. finalError is empty
	// when upstream passes no final error.
	OnRetryFinished func(success bool, attempt int, finalError string) error
}

// RetryAssistantCall runs one assistant-producing call with bounded retry on
// transient errors. Successful and aborted responses return immediately; a
// non-retryable error or an exhausted budget returns the final error message.
// Cancellation during a backoff sleep returns the failed response normalized
// to stopReason "aborted" without its error message. A nil or disabled policy
// returns the first response unchanged.
func RetryAssistantCall(ctx context.Context, produce func() (AssistantMessage, error), policy *RetryPolicy, callbacks RetryCallbacks) (AssistantMessage, error) {
	maxAttempts := 0
	if policy != nil && policy.Enabled {
		maxAttempts = policy.MaxRetries
	}
	attempt := 0
	lastRetryAttempt := 0
	lastRetryMessage := ""
	for {
		response, err := produce()
		if err != nil {
			return AssistantMessage{}, err
		}
		if response.StopReason == StopReasonAborted {
			if lastRetryAttempt > 0 {
				if err := callFinished(callbacks, false, lastRetryAttempt, ""); err != nil {
					return AssistantMessage{}, err
				}
			}
			return response, nil
		}
		if response.StopReason != StopReasonError {
			if lastRetryAttempt > 0 {
				if err := callFinished(callbacks, true, lastRetryAttempt, ""); err != nil {
					return AssistantMessage{}, err
				}
			}
			return response, nil
		}
		var delayMs int
		// pig additive (D654): a decider replaces isRetryableAssistantError and retryDelayMs (retry.ts:238, :149).
		if policy != nil && policy.Decide != nil {
			decision := policy.Decide(attempt+1, maxAttempts, response)
			if attempt >= maxAttempts || !decision.Retry {
				if lastRetryAttempt > 0 {
					if err := callFinished(callbacks, false, lastRetryAttempt, response.ErrorMessage); err != nil {
						return AssistantMessage{}, err
					}
				}
				return response, nil
			}
			delayMs = decision.DelayMs
		} else {
			if attempt >= maxAttempts || !IsRetryableAssistantError(response) {
				if lastRetryAttempt > 0 {
					if err := callFinished(callbacks, false, lastRetryAttempt, response.ErrorMessage); err != nil {
						return AssistantMessage{}, err
					}
				}
				return response, nil
			}
			delayMs = RetryDelayMs(*policy, attempt+1)
		}

		attempt++
		lastRetryAttempt = attempt
		lastRetryMessage = response.ErrorMessage
		if lastRetryMessage == "" {
			lastRetryMessage = "Unknown error"
		}
		if callbacks.OnRetryScheduled != nil {
			if err := callbacks.OnRetryScheduled(attempt, maxAttempts, delayMs, lastRetryMessage); err != nil {
				return AssistantMessage{}, err
			}
		}
		if err := sleepContext(ctx, retryTimerDuration(delayMs)); err != nil {
			if finishErr := callFinished(callbacks, false, attempt, lastRetryMessage); finishErr != nil {
				return AssistantMessage{}, finishErr
			}
			response.ErrorMessage = ""
			response.StopReason = StopReasonAborted
			return response, nil
		}
		if callbacks.OnRetryAttemptStart != nil {
			if err := callbacks.OnRetryAttemptStart(); err != nil {
				return AssistantMessage{}, err
			}
		}
	}
}

func callFinished(callbacks RetryCallbacks, success bool, attempt int, finalError string) error {
	if callbacks.OnRetryFinished == nil {
		return nil
	}
	return callbacks.OnRetryFinished(success, attempt, finalError)
}

var errRetrySleepAborted = errors.New("Aborted")

// Node setTimeout uses one millisecond for delays outside its signed 32-bit
// millisecond range. Normalize before converting to nanoseconds to avoid overflow.
func retryTimerDuration(delayMs int) time.Duration {
	if delayMs < 1 || delayMs > 1<<31-1 {
		return time.Millisecond
	}
	return time.Duration(delayMs) * time.Millisecond
}

func sleepContext(ctx context.Context, delay time.Duration) error {
	if ctx.Err() != nil {
		return errRetrySleepAborted
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return errRetrySleepAborted
	}
}

// IsRetryableAssistantError classifies whether a failed assistant message looks
// like a transient provider or transport error. It does not implement retry
// policy; callers handle context overflow first.
// The socket error codes of the pattern are Node's text; a Go transport error (a syscall.Errno in a *net.OpError) reaches this text form through nodeNetErrorMessage, nodeConnectionFailure and WithCauseDetail, which name it with the same code, so there is no typed match here.
func IsRetryableAssistantError(message AssistantMessage) bool {
	if message.StopReason != StopReasonError || message.ErrorMessage == "" {
		return false
	}
	if nonRetryableProviderLimitErrorPattern.MatchString(message.ErrorMessage) {
		return false
	}
	return retryableProviderErrorPattern.MatchString(message.ErrorMessage)
}

// cloneAssistantMessageFrom is cloneAssistantMessage for the next snapshot of a message whose previous snapshot is previous. A tool call whose arguments equal the previous snapshot's shares its immutable copy instead of copying again, so publishing an event copies only what changed since the last event.
func cloneAssistantMessageFrom(message AssistantMessage, previous []AssistantContentBlock) AssistantMessage {
	return cloneAssistantMessageSharing(message, previous, nil)
}

// cloneAssistantMessageSharing is cloneAssistantMessageFrom that keeps the streamed arguments snapshots of cloneAssistantContentSharing.
func cloneAssistantMessageSharing(message AssistantMessage, previous []AssistantContentBlock, streamed map[int]JsonObject) AssistantMessage {
	content := message.Content
	message = cloneAssistantMessage(withoutContent(message))
	message.Content = cloneAssistantContentSharing(content, previous, streamed)
	return message
}

// withoutContent is message with no content, so cloneAssistantMessage skips the copy the caller makes itself.
func withoutContent(message AssistantMessage) AssistantMessage {
	message.Content = nil
	return message
}

// cloneAssistantContentFrom copies blocks as cloneAssistantContent does, reusing what the previous snapshot, previous, already holds of a block that has not changed; a block it has to copy it boxes once, and a block it reuses it does not box at all.
func cloneAssistantContentFrom(blocks, previous []AssistantContentBlock) []AssistantContentBlock {
	return cloneAssistantContentSharing(blocks, previous, nil)
}

// cloneAssistantContentSharing is cloneAssistantContentFrom keeping, for a tool call whose arguments are streamed's snapshot at its
// index, that snapshot instead of a copy of it.
func cloneAssistantContentSharing(blocks, previous []AssistantContentBlock, streamed map[int]JsonObject) []AssistantContentBlock {
	if blocks == nil || len(previous) == 0 {
		return cloneAssistantContent(blocks)
	}
	out := make([]AssistantContentBlock, len(blocks))
	for i, block := range blocks {
		switch value := block.(type) {
		case TextContent:
			out[i] = block
			if i < len(previous) {
				if earlier, ok := previous[i].(TextContent); ok && earlier == value {
					out[i] = previous[i]
				}
			}
		case ThinkingContent:
			out[i] = block
			if i < len(previous) {
				if earlier, ok := previous[i].(ThinkingContent); ok && earlier == value {
					out[i] = previous[i]
				}
			}
		case ToolCall:
			var earlier ToolCall
			hasEarlier := false
			if i < len(previous) {
				earlier, hasEarlier = previous[i].(ToolCall)
			}
			copiedArguments := value.Arguments != nil && !sharesStreamedArguments(streamed, i, value)
			if copiedArguments {
				value.Arguments = cloneArgumentsFrom(value.Arguments, earlier.Arguments)
			}
			switch {
			case hasEarlier && sameToolCall(earlier, value):
				out[i] = previous[i]
			case copiedArguments:
				out[i] = value
			default:
				// The call is the producer's block as it is: a boxed block is never written to, so the snapshot holds the same box.
				out[i] = block
			}
		default:
			out[i] = cloneAssistantContent([]AssistantContentBlock{block})[0]
		}
	}
	return out
}

// sharesStreamedArguments reports whether call's arguments are the immutable snapshot streamed names for its content index, still the
// map the producer gave the call: a message cell that publishes the call keeps that map as its copy. The parser built the snapshot with
// valid strings and finite numbers and never changes it, and a cell never hands out what it holds (a view, Observe and ShallowCopy copy
// it; ObserveProjection's arguments are read-only), so the copy would be equal and held by no one who can change it.
func sharesStreamedArguments(streamed map[int]JsonObject, index int, call ToolCall) bool {
	snapshot, ok := streamed[index]
	return ok && snapshot != nil && reflect.ValueOf(snapshot).Pointer() == reflect.ValueOf(call.Arguments).Pointer()
}

// cloneArgumentsFrom returns what cloneJSONValue returns for arguments, reusing the members of earlier, an immutable copy of an earlier state of the same arguments, that have not changed. It copies the whole tree the usual way unless every member is plain JSON.
func cloneArgumentsFrom(arguments, earlier JsonObject) JsonObject {
	if earlier == nil {
		return JsonObject(cloneArgumentsValue(arguments).(map[string]any))
	}
	if len(arguments) == len(earlier) && identicalPlainJSON(map[string]any(arguments), map[string]any(earlier)) {
		return earlier
	}
	out := make(map[string]any, len(arguments))
	for key, value := range arguments {
		if !utf8.ValidString(key) {
			return JsonObject(cloneArgumentsValue(arguments).(map[string]any))
		}
		previous, found := earlier[key]
		switch {
		case found && identicalPlainJSON(value, previous):
			out[key] = previous
		case found && extendsValidString(value, previous):
			out[key] = value
		default:
			copied, ok := clonePlainJSON(value, &plainWalk{})
			if !ok {
				return JsonObject(cloneArgumentsValue(arguments).(map[string]any))
			}
			out[key] = copied
		}
	}
	return out
}

// extendsValidString reports whether value is the valid UTF-8 string previous with more bytes appended; only the new bytes need checking.
func extendsValidString(value, previous any) bool {
	text, ok := value.(string)
	if !ok {
		return false
	}
	earlier, ok := previous.(string)
	// Strings that share a buffer compare equal without reading it.
	if !ok || len(earlier) == 0 || !strings.HasPrefix(text, earlier) {
		return false
	}
	return utf8.ValidString(text[len(earlier):])
}

// identicalPlainJSON reports whether two plain JSON trees are identical in shape, type and value. It is false for any value it does not know, so a false answer only costs a copy.
func identicalPlainJSON(left, right any) bool {
	switch left := left.(type) {
	case nil:
		return right == nil
	case bool:
		other, ok := right.(bool)
		return ok && left == other
	case string:
		other, ok := right.(string)
		return ok && left == other
	case float64:
		other, ok := right.(float64)
		return ok && math.Float64bits(left) == math.Float64bits(other)
	case map[string]any:
		other, ok := right.(map[string]any)
		if !ok || (left == nil) != (other == nil) || len(left) != len(other) {
			return false
		}
		for key, value := range left {
			counterpart, found := other[key]
			if !found || !identicalPlainJSON(value, counterpart) {
				return false
			}
		}
		return true
	case []any:
		other, ok := right.([]any)
		if !ok || (left == nil) != (other == nil) || len(left) != len(other) {
			return false
		}
		for index := range left {
			if !identicalPlainJSON(left[index], other[index]) {
				return false
			}
		}
		return true
	}
	return false
}

// sameToolCall reports whether the snapshot of a tool call is the same value as an earlier snapshot, which holds when its arguments and member order are the very objects the earlier one holds.
func sameToolCall(earlier, call ToolCall) bool {
	return sameToolCallIdentity(earlier, call) &&
		reflect.ValueOf(earlier.argumentOrder).Pointer() == reflect.ValueOf(call.argumentOrder).Pointer() &&
		bytes.Equal(earlier.nonObjectArguments, call.nonObjectArguments) &&
		(earlier.Arguments == nil) == (call.Arguments == nil) &&
		reflect.ValueOf(earlier.Arguments).Pointer() == reflect.ValueOf(call.Arguments).Pointer()
}

// sameToolCallIdentity reports whether two tool calls agree in everything but their arguments, member order and deferred argument text.
func sameToolCallIdentity(a, b ToolCall) bool {
	return a.ID == b.ID && a.Name == b.Name && a.ThoughtSignature == b.ThoughtSignature &&
		a.Namespace == b.Namespace && a.ArgumentsError == b.ArgumentsError
}
