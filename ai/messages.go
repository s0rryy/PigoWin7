package ai

import (
	"bytes"
	"container/list"
	"context"
	"encoding/json"
	"fmt"
	sdkjson "github.com/MichaelKinsy/PiG/extensions/sdk/json"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"math"
	"reflect"
	"strings"
	"sync"
	"unicode/utf16"
	"unicode/utf8"
	"unsafe"
)

// Message is the closed provider-facing transcript union.
type Message interface {
	messageRole() string
	MessageRole() string
	cloneMessage() Message
}

// SystemContent is the closed content union for system messages.
type SystemContent interface {
	isSystemContent()
	cloneSystemContent() SystemContent
}

// SystemText carries system instruction text.
type SystemText string

func (SystemText) isSystemContent()                       {}
func (text SystemText) cloneSystemContent() SystemContent { return text }

// SystemTextBlocks carries system instruction text blocks.
type SystemTextBlocks []TextContent

func (SystemTextBlocks) isSystemContent() {}
func (blocks SystemTextBlocks) cloneSystemContent() SystemContent {
	return append(SystemTextBlocks(nil), blocks...)
}

// UserContent is the closed content union for user messages.
type UserContent interface {
	isUserContent()
	cloneUserContent() UserContent
}

// UserText carries a plain user message.
type UserText string

func (UserText) isUserContent()                     {}
func (text UserText) cloneUserContent() UserContent { return text }

// UserContentBlock is valid inside a user message.
type UserContentBlock interface {
	ContentBlock
	isUserContentBlock()
}

func (TextContent) isUserContentBlock()  {}
func (ImageContent) isUserContentBlock() {}

// UserContentBlocks carries text and image user content.
type UserContentBlocks []UserContentBlock

func (UserContentBlocks) isUserContent() {}
func (blocks UserContentBlocks) cloneUserContent() UserContent {
	out := make(UserContentBlocks, len(blocks))
	for i, block := range blocks {
		out[i] = cloneUserContentBlock(block)
	}
	return out
}

// AssistantContentBlock is valid inside an assistant message.
type AssistantContentBlock interface {
	ContentBlock
	isAssistantContentBlock()
}

func (TextContent) isAssistantContentBlock()     {}
func (ThinkingContent) isAssistantContentBlock() {}
func (ToolCall) isAssistantContentBlock()        {}

// ToolResultMessageContent is valid inside a tool-result message.
type ToolResultMessageContent interface {
	ContentBlock
	isToolResultMessageContent()
}

func (TextContent) isToolResultMessageContent()  {}
func (ImageContent) isToolResultMessageContent() {}

// SystemMessage changes instructions and tool state at one transcript position.
type SystemMessage struct {
	Content      SystemContent   `json:"content"`
	Sections     OrderedSections `json:"sections,omitempty"`
	Timestamp    int64           `json:"timestamp"`
	ToolsAdded   []ToolSchema    `json:"toolsAdded,omitempty"`
	ToolsRemoved []ToolReference `json:"toolsRemoved,omitempty"`
}

func (SystemMessage) messageRole() string { return "system" }

// MessageRole is the role property of a message.
func (SystemMessage) MessageRole() string { return "system" }
func (message SystemMessage) cloneMessage() Message {
	message.Content = cloneSystemContent(message.Content)
	message.Sections = cloneSections(message.Sections)
	message.ToolsAdded = cloneTools(message.ToolsAdded)
	message.ToolsRemoved = append([]ToolReference(nil), message.ToolsRemoved...)
	return message
}

// UserMessage is one user turn.
type UserMessage struct {
	Content   UserContent `json:"content"`
	Timestamp int64       `json:"timestamp"`
}

func (UserMessage) messageRole() string { return "user" }

// MessageRole is the role property of a message.
func (UserMessage) MessageRole() string { return "user" }
func (message UserMessage) cloneMessage() Message {
	message.Content = cloneUserContent(message.Content)
	return message
}

// AssistantMessage is a complete or partial model response. A stream event delivers a partial whose exported fields equal the stream state at delivery; they do not change behind readers. Observe and RefreshEvent read the current state of a partial retained past its delivery.
type AssistantMessage struct {
	observation           *assistantMessageObservation
	Content               []AssistantContentBlock      `json:"content"`
	API                   API                          `json:"api"`
	Provider              string                       `json:"provider"`
	Model                 string                       `json:"model"`
	ResponseModel         string                       `json:"responseModel,omitempty"`
	ResponseID            string                       `json:"responseId,omitempty"`
	ProviderThinkingLevel string                       `json:"providerThinkingLevel,omitempty"`
	Diagnostics           []AssistantMessageDiagnostic `json:"diagnostics,omitempty"`
	Usage                 Usage                        `json:"usage"`
	StopReason            StopReason                   `json:"stopReason"`
	Deferred              *DeferredHandle              `json:"deferred,omitempty"`
	RawStopReason         string                       `json:"rawStopReason,omitempty"`
	EndTurn               *bool                        `json:"endTurn,omitempty"`
	Timestamp             int64                        `json:"timestamp"`
	// ErrorMessage follows the timestamp: a provider's catch block sets it on the output it built with its timestamp. A message
	// built with the error first (ErrorBeforeTimestamp) encodes it before the timestamp.
	ErrorMessage string `json:"errorMessage,omitempty"`
	// ErrorBeforeTimestamp records that the message was built with errorMessage before timestamp, as faux.ts builds its
	// messages (fauxAssistantMessage and createErrorMessage spread errorMessage, then timestamp), and as a stored record
	// that lists the keys in that order decodes. JavaScript keeps the order its source wrote, so the order is part of the
	// message; both encoders write it.
	ErrorBeforeTimestamp bool `json:"-"`
	// FailureResponse holds non-serialized response metadata for a failed request (status, headers, stream phase) so a
	// custom retry policy can inspect Retry-After and stream state without altering JSON wire encodings.
	FailureResponse *FailureResponse `json:"-"`
	// DurationMs is the milliseconds from the start of the request to the final message, measured with a monotonic clock by the AssistantMessageEventStream. Nil for legacy messages and for deferred results fetched later.
	// upstream: ai/src/types.ts:582 AssistantMessage.durationMs
	DurationMs *int64 `json:"durationMs,omitempty"`
	// ModelThinkingLevel is the thinking level the agent loop requested for this response. Absent outside the agent loop and for legacy responses. Mirrors upstream AssistantMessage.thinkingLevel (packages/ai/src/types.ts:557).
	ThinkingLevel ModelThinkingLevel `json:"thinkingLevel,omitempty"`
}

func (AssistantMessage) messageRole() string { return "assistant" }

// MessageRole is the role property of a message.
func (AssistantMessage) MessageRole() string { return "assistant" }
func (message AssistantMessage) cloneMessage() Message {
	return *message.Observe()
}

func cloneAssistantMessage(message AssistantMessage) AssistantMessage {
	return cloneAssistantMessageWith(message, cloneArgumentsValue)
}

// clonePublishedAssistantMessage is cloneAssistantMessage for a snapshot a message cell published. Publication already copied its tool arguments through cloneArgumentsValue, so their strings are valid and a copy need not read them again: without that, every observation of a streaming tool call would read all of its arguments so far.
func clonePublishedAssistantMessage(message AssistantMessage) AssistantMessage {
	return cloneAssistantMessageWith(message, clonePublishedJSONValue)
}

func cloneAssistantMessageWith(message AssistantMessage, cloneArguments func(any) any) AssistantMessage {
	message.observation = nil
	message.Content = cloneAssistantContentWith(message.Content, cloneArguments)
	message.Usage = cloneUsage(message.Usage)
	message.Diagnostics = cloneDiagnostics(message.Diagnostics)
	message.Deferred = cloneDeferredHandle(message.Deferred)
	if message.EndTurn != nil {
		message.EndTurn = compat.Ptr(*message.EndTurn)
	}
	if message.DurationMs != nil {
		message.DurationMs = compat.Ptr(*message.DurationMs)
	}
	if message.FailureResponse != nil {
		copied := *message.FailureResponse
		copied.Headers = maps.Clone(message.FailureResponse.Headers)
		message.FailureResponse = &copied
	}
	return message
}

// NestedToolCallStatus is the state of a [NestedToolCallRecord]. `unfinished` means the call was still running when the calling tool finished.
//
// upstream: .upstream/v0.99.1/packages/ai/src/types.ts:573-586 (NestedToolCallRecord.status)
type NestedToolCallStatus string

// The statuses of upstream's NestedToolCallRecord.status union.
const (
	NestedToolCallOK         NestedToolCallStatus = "ok"
	NestedToolCallError      NestedToolCallStatus = "error"
	NestedToolCallUnfinished NestedToolCallStatus = "unfinished"
)

// NestedToolCallRecord is a tool call that another tool made while it ran, for example from a codemode script. Arguments is nil when it was over the size limits; ArgumentsBytes then gives their size.
//
// upstream: .upstream/v0.99.1/packages/ai/src/types.ts:573-586 (NestedToolCallRecord)
type NestedToolCallRecord struct {
	ID     string               `json:"id"`
	Name   string               `json:"name"`
	Status NestedToolCallStatus `json:"status"`
	// Arguments is omitted when over the size limits.
	Arguments JsonObject `json:"arguments,omitempty"`
	// ArgumentsBytes is the UTF-8 size of the arguments as JSON, set when Arguments is omitted.
	ArgumentsBytes *int   `json:"argumentsBytes,omitempty"`
	DurationMs     *int64 `json:"durationMs,omitempty"`
	// Error is the error text, truncated.
	Error string `json:"error,omitempty"`

	// argumentOrder is the member order of Arguments, as ToolCall keeps it.
	argumentOrder schemaObjectOrder
}

// SetArgumentsJSON decodes a complete JSON object into Arguments and keeps its member order.
func (record *NestedToolCallRecord) SetArgumentsJSON(raw []byte) error {
	call := ToolCall{}
	if err := call.SetArgumentsJSON(raw); err != nil {
		return err
	}
	record.Arguments, record.argumentOrder = call.Arguments, call.argumentOrder
	return nil
}

// MarshalJSON keeps an empty `arguments` object, which differs from omitted arguments (over the size limits): only a nil Arguments is left out.
func (record NestedToolCallRecord) MarshalJSON() ([]byte, error) {
	wire := struct {
		ID             string               `json:"id"`
		Name           string               `json:"name"`
		Status         NestedToolCallStatus `json:"status"`
		Arguments      json.RawMessage      `json:"arguments,omitempty"`
		ArgumentsBytes *int                 `json:"argumentsBytes,omitempty"`
		DurationMs     *int64               `json:"durationMs,omitempty"`
		Error          string               `json:"error,omitempty"`
	}{ID: record.ID, Name: record.Name, Status: record.Status, ArgumentsBytes: record.ArgumentsBytes, DurationMs: record.DurationMs, Error: record.Error}
	if record.Arguments != nil {
		arguments, err := ToolCall{Arguments: record.Arguments, argumentOrder: record.argumentOrder}.ArgumentsJSON()
		if err != nil {
			return nil, err
		}
		wire.Arguments = arguments
	}
	return jsstring.MarshalKeepingSurrogates(wire)
}

// UnmarshalJSON decodes the record and keeps the member order of its arguments.
func (record *NestedToolCallRecord) UnmarshalJSON(data []byte) error {
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return nil
	}
	type plain NestedToolCallRecord
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	var members struct {
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(data, &members); err != nil {
		return err
	}
	if len(members.Arguments) > 0 {
		order, err := readSchemaObjectOrder(members.Arguments)
		if err != nil {
			return err
		}
		decoded.argumentOrder = order
	}
	*record = NestedToolCallRecord(decoded)
	return nil
}

// NestedToolCalls is the bounded record of the nested calls a tool made. Results are not recorded. Complete is false when calls were dropped, arguments omitted, or calls had not finished.
//
// upstream: .upstream/v0.99.1/packages/ai/src/types.ts:588-592 (NestedToolCalls)
type NestedToolCalls struct {
	Calls    []NestedToolCallRecord `json:"calls"`
	Complete bool                   `json:"complete"`
}

// ToolResultMessage carries one tool execution result.
type ToolResultMessage struct {
	ToolCallID string                     `json:"toolCallId"`
	ToolName   string                     `json:"toolName"`
	Content    []ToolResultMessageContent `json:"content"`
	// Details is the tool's details value. Nil is no details unless DetailsNull is set.
	Details any `json:"details,omitempty"`
	// DetailsNull marks a nil Details as an explicit JSON null, which JSON writes as `"details":null`; without it a nil
	// Details is absent and JSON omits the key, as JSON.stringify omits undefined. It has no effect when Details is set.
	DetailsNull bool   `json:"-"`
	Usage       *Usage `json:"usage,omitempty"`
	// NestedCalls are the calls this tool made to other tools. Kept for the session record; not sent to the model.
	// upstream: .upstream/v0.99.1/packages/ai/src/types.ts:604
	NestedCalls *NestedToolCalls `json:"nestedCalls,omitempty"`
	IsError     bool             `json:"isError"`
	// DurationMs is the milliseconds execute() took, measured with a monotonic clock. Nil when the tool did not run, and for results stored before it was recorded.
	// upstream: ai/src/types.ts ToolResultMessage.durationMs
	DurationMs *int64 `json:"durationMs,omitempty"`
	Timestamp  int64  `json:"timestamp"`
}

func (ToolResultMessage) messageRole() string { return "toolResult" }

// MessageRole is the role property of a message.
func (ToolResultMessage) MessageRole() string { return "toolResult" }
func (message ToolResultMessage) cloneMessage() Message {
	message.Content = cloneToolResultMessageContent(message.Content)
	message.Details = cloneJSONValue(message.Details)
	if message.Usage != nil {
		message.Usage = compat.Ptr(cloneUsage(*message.Usage))
	}
	message.NestedCalls = cloneNestedToolCalls(message.NestedCalls)
	if message.DurationMs != nil {
		message.DurationMs = compat.Ptr(*message.DurationMs)
	}
	return message
}

func cloneNestedToolCalls(calls *NestedToolCalls) *NestedToolCalls {
	if calls == nil {
		return nil
	}
	cloned := &NestedToolCalls{Calls: make([]NestedToolCallRecord, len(calls.Calls)), Complete: calls.Complete}
	for i, call := range calls.Calls {
		if call.Arguments != nil {
			call.Arguments = cloneArgumentsValue(map[string]any(call.Arguments)).(map[string]any)
		}
		if call.ArgumentsBytes != nil {
			call.ArgumentsBytes = compat.Ptr(*call.ArgumentsBytes)
		}
		if call.DurationMs != nil {
			call.DurationMs = compat.Ptr(*call.DurationMs)
		}
		cloned.Calls[i] = call
	}
	return cloned
}

func marshalMessage(role string, value any) ([]byte, error) {
	// A lone surrogate in a string (Details, an id, a name) is written as its escape, as the content blocks write it. Marshal, not
	// MarshalStringify: a value that is not JSON (NaN in Details) stays an error, as it was with encoding/json.
	body, err := jsstring.MarshalKeepingSurrogates(value)
	if err != nil {
		return nil, err
	}
	// Role is inserted before the message fields without decoding nested objects into maps.
	prefix := []byte(fmt.Sprintf(`{"role":%q`, role))
	if len(body) > 2 {
		prefix = append(prefix, ',')
	}
	return append(prefix, body[1:]...), nil
}

// MarshalJSON writes an empty but present sections object as {}, which Pi's durable store writes after a reset: an
// absent member and an empty object are different records.
func (message SystemMessage) MarshalJSON() ([]byte, error) {
	// The members are listed in the order Pi writes them. An embedded struct plus an overriding field would put sections last.
	type wire struct {
		Content      SystemContent    `json:"content"`
		Sections     *OrderedSections `json:"sections,omitempty"`
		Timestamp    int64            `json:"timestamp"`
		ToolsAdded   []ToolSchema     `json:"toolsAdded,omitempty"`
		ToolsRemoved []ToolReference  `json:"toolsRemoved,omitempty"`
	}
	out := wire{Content: message.Content, Timestamp: message.Timestamp, ToolsAdded: message.ToolsAdded, ToolsRemoved: message.ToolsRemoved}
	if message.Sections != nil {
		out.Sections = &message.Sections
	}
	return marshalMessage(message.messageRole(), out)
}

func (message UserMessage) MarshalJSON() ([]byte, error) {
	type plain UserMessage
	return marshalMessage(message.messageRole(), plain(message))
}

func (message AssistantMessage) MarshalJSON() ([]byte, error) {
	type plain AssistantMessage
	if message.observation != nil {
		message = *message.Observe()
	}
	if message.ErrorBeforeTimestamp && message.ErrorMessage != "" {
		return marshalMessage(message.messageRole(), assistantErrorFirst(message))
	}
	return marshalMessage(message.messageRole(), plain(message))
}

// assistantErrorFirst is AssistantMessage's wire form with errorMessage before timestamp; responseId follows errorMessage as fauxAssistantMessage writes it (faux.ts:97-99).
func assistantErrorFirst(message AssistantMessage) any {
	type head struct {
		Content               []AssistantContentBlock      `json:"content"`
		API                   API                          `json:"api"`
		Provider              string                       `json:"provider"`
		Model                 string                       `json:"model"`
		ResponseModel         string                       `json:"responseModel,omitempty"`
		ProviderThinkingLevel string                       `json:"providerThinkingLevel,omitempty"`
		Diagnostics           []AssistantMessageDiagnostic `json:"diagnostics,omitempty"` //portlint:allow emptydrop the errorMessage-first form emits the default form's members, whose diagnostics field the baseline lists
		Usage                 Usage                        `json:"usage"`
		StopReason            StopReason                   `json:"stopReason"`
		Deferred              *DeferredHandle              `json:"deferred,omitempty"`
		RawStopReason         string                       `json:"rawStopReason,omitempty"`
		EndTurn               *bool                        `json:"endTurn,omitempty"`
	}
	return struct {
		head
		ErrorMessage  string             `json:"errorMessage"`
		ResponseID    string             `json:"responseId,omitempty"`
		Timestamp     int64              `json:"timestamp"`
		DurationMs    *int64             `json:"durationMs,omitempty"`
		ThinkingLevel ModelThinkingLevel `json:"thinkingLevel,omitempty"`
	}{
		head{message.Content, message.API, message.Provider, message.Model, message.ResponseModel, message.ProviderThinkingLevel,
			message.Diagnostics, message.Usage, message.StopReason, message.Deferred, message.RawStopReason, message.EndTurn},
		message.ErrorMessage, message.ResponseID, message.Timestamp, message.DurationMs, message.ThinkingLevel,
	}
}

func (message ToolResultMessage) MarshalJSON() ([]byte, error) {
	type plain ToolResultMessage
	if message.Details == nil && message.DetailsNull {
		message.Details = json.RawMessage("null")
	}
	return marshalMessage(message.messageRole(), plain(message))
}

// UnmarshalJSON decodes a toolResult message. A details member that is JSON null sets DetailsNull; a missing one leaves
// Details nil and DetailsNull unset.
func (message *ToolResultMessage) UnmarshalJSON(data []byte) error {
	type plain ToolResultMessage
	var wire struct {
		plain
		Content []json.RawMessage `json:"content"`
		Details json.RawMessage   `json:"details"`
	}
	if err := jsstring.UnmarshalKeepingSurrogates(data, &wire); err != nil {
		return err
	}
	decoded := ToolResultMessage(wire.plain)
	if wire.Content != nil {
		decoded.Content = make([]ToolResultMessageContent, 0, len(wire.Content))
		for index, raw := range wire.Content {
			block, err := UnmarshalContentBlock(raw)
			if err != nil {
				return fmt.Errorf("tool result content[%d]: %w", index, err)
			}
			typed, ok := block.(ToolResultMessageContent)
			if !ok {
				return fmt.Errorf("tool result content[%d] is %T, not tool result content", index, block)
			}
			decoded.Content = append(decoded.Content, typed)
		}
	}
	if wire.Details != nil {
		if err := jsstring.UnmarshalKeepingSurrogates(wire.Details, &decoded.Details); err != nil {
			return fmt.Errorf("tool result details: %w", err)
		}
		decoded.DetailsNull = decoded.Details == nil
	}
	*message = decoded
	return nil
}

func cloneSystemContent(content SystemContent) SystemContent {
	if content == nil {
		return SystemText("")
	}
	return content.cloneSystemContent()
}

func cloneUserContent(content UserContent) UserContent {
	if content == nil {
		return UserText("")
	}
	return content.cloneUserContent()
}

func cloneUserContentBlock(block UserContentBlock) UserContentBlock {
	switch value := block.(type) {
	case TextContent:
		return value
	case ImageContent:
		return value
	default:
		panic(fmt.Sprintf("unsupported user content block %T", block))
	}
}

func cloneAssistantContent(blocks []AssistantContentBlock) []AssistantContentBlock {
	return cloneAssistantContentWith(blocks, cloneArgumentsValue)
}

func cloneAssistantContentWith(blocks []AssistantContentBlock, cloneArguments func(any) any) []AssistantContentBlock {
	if blocks == nil {
		return nil
	}
	return cloneAssistantContentInto(make([]AssistantContentBlock, len(blocks)), blocks, cloneArguments)
}

// cloneAssistantContentInto fills out, which has len(blocks) elements, with the copy cloneAssistantContentWith makes, and returns it.
func cloneAssistantContentInto(out, blocks []AssistantContentBlock, cloneArguments func(any) any) []AssistantContentBlock {
	for i, block := range blocks {
		switch value := block.(type) {
		case TextContent, ThinkingContent:
			// A struct held in an interface is never changed in place (callers replace the whole block), so the clone shares the boxed value.
			out[i] = block
		case ToolCall:
			if value.Arguments != nil {
				value.Arguments = JsonObject(cloneArguments(value.Arguments).(map[string]any))
			}
			out[i] = value
		default:
			panic(fmt.Sprintf("unsupported assistant content block %T", block))
		}
	}
	return out
}

func cloneToolResultMessageContent(blocks []ToolResultMessageContent) []ToolResultMessageContent {
	if blocks == nil {
		return nil
	}
	out := make([]ToolResultMessageContent, len(blocks))
	for i, block := range blocks {
		switch value := block.(type) {
		case TextContent:
			out[i] = value
		case ImageContent:
			out[i] = value
		default:
			panic(fmt.Sprintf("unsupported tool result content block %T", block))
		}
	}
	return out
}

func cloneDiagnostics(diagnostics []AssistantMessageDiagnostic) []AssistantMessageDiagnostic {
	if diagnostics == nil {
		return nil
	}
	out := make([]AssistantMessageDiagnostic, len(diagnostics))
	for i, diagnostic := range diagnostics {
		out[i] = diagnostic
		if diagnostic.Error != nil {
			errorInfo := *diagnostic.Error
			errorInfo.Code = cloneJSONValue(errorInfo.Code)
			out[i].Error = &errorInfo
		}
		if diagnostic.Details != nil {
			out[i].Details = cloneJSONValue(diagnostic.Details).(map[string]any)
		}
	}
	return out
}

func cloneDeferredHandle(handle *DeferredHandle) *DeferredHandle {
	if handle == nil {
		return nil
	}
	out := *handle
	if handle.ExpiresAt != nil {
		out.ExpiresAt = compat.Ptr(*handle.ExpiresAt)
	}
	if handle.PollAfterMS != nil {
		out.PollAfterMS = compat.Ptr(*handle.PollAfterMS)
	}
	out.Data = cloneJSONValue(handle.Data)
	return &out
}

// cloneUsage copies usage so the optional counters are not shared.
func cloneUsage(usage Usage) Usage {
	if usage.CacheWrite1h != nil {
		usage.CacheWrite1h = compat.Ptr(*usage.CacheWrite1h)
	}
	if usage.Reasoning != nil {
		usage.Reasoning = compat.Ptr(*usage.Reasoning)
	}
	if usage.ImageOutput != nil {
		usage.ImageOutput = compat.Ptr(*usage.ImageOutput)
	}
	return usage
}

// ContentBlocks is a slice alias that knows how to decode the
// discriminated-union JSON form.
//
// Use this when persisting/loading messages from disk:
//
//	var msg struct {
//	    Role    string        `json:"role"`
//	    Content ContentBlocks `json:"content"`
//	}
//
// When you only need the slice as `[]ContentBlock` (the historical
// shape used by streams + tool execution), call `.Blocks()`.
type ContentBlocks []ContentBlock

func (cb ContentBlocks) Blocks() []ContentBlock { return []ContentBlock(cb) }

// MarshalJSON delegates to the default slice encoder.
func (cb ContentBlocks) MarshalJSON() ([]byte, error) {
	return json.Marshal([]ContentBlock(cb))
}

// UnmarshalJSON sniffs each element's `type` field and decodes into
// the matching concrete type.
func (cb *ContentBlocks) UnmarshalJSON(data []byte) error {
	var raws []json.RawMessage
	if err := json.Unmarshal(data, &raws); err != nil {
		return fmt.Errorf("ContentBlocks: %w", err)
	}
	out := make([]ContentBlock, 0, len(raws))
	for i, r := range raws {
		blk, err := UnmarshalContentBlock(r)
		if err != nil {
			return fmt.Errorf("ContentBlocks[%d]: %w", i, err)
		}
		out = append(out, blk)
	}
	*cb = out
	return nil
}

// UnmarshalContentBlock decodes a single content-block JSON value into
// the appropriate concrete type. Unknown `type` values are accepted as
// TextContent with the JSON re-encoded as the text payload: this
// preserves data we don't recognise rather than silently dropping it.
func UnmarshalContentBlock(data []byte) (ContentBlock, error) {
	var probe struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(data, &probe); err != nil {
		return nil, fmt.Errorf("UnmarshalContentBlock: type probe: %w", err)
	}
	switch probe.Type {
	case "text":
		var t TextContent
		// sdkjson keeps a lone UTF-16 unit as JSON.parse does; encoding/json would replace it with U+FFFD.
		if err := sdkjson.Unmarshal(data, &t); err != nil {
			return nil, err
		}
		return t, nil
	case "image":
		var t ImageContent
		if err := sdkjson.Unmarshal(data, &t); err != nil {
			return nil, err
		}
		return t, nil
	case "toolCall":
		var content ToolCall
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "thinking":
		var t ThinkingContent
		if err := sdkjson.Unmarshal(data, &t); err != nil {
			return nil, err
		}
		return t, nil
	default:
		return nil, fmt.Errorf("unknown content block type %q", probe.Type)
	}
}

// BlockDeltas is the state a consumer of a streamed message keeps for its open blocks so that a delta costs the delta and not the block: the bytes of
// earlier deltas stay in one growing buffer. It is the machinery the provider stream builders use, for a consumer outside this package that applies
// `text += delta` per event (packages/agent/src/proxy.ts processProxyEvent). The zero value is ready to use. A block ends with Release.
type BlockDeltas struct{ blocks streamedBlocks }

// AppendContent is current+delta for the text or thinking of the block at contentIndex.
func (deltas *BlockDeltas) AppendContent(contentIndex int, current, delta string) string {
	return deltas.blocks.appendContent(contentIndex, current, delta)
}

// Release drops the buffers of the block at contentIndex.
func (deltas *BlockDeltas) Release(contentIndex int) {
	deltas.blocks.release(contentIndex)
}

// upstream: .upstream/v0.99.1/packages/ai/src/utils/validation.ts:317-339 (validateToolArguments returns structuredClone of
// toolCall.arguments) and utils/json-parse.ts (parseStreamingJson). A JavaScript object enumerates its members in insertion
// order, integer-like keys first and ascending, so JSON.stringify of a tool call's arguments writes the order the model sent.
// A Go map has no order. ToolCall keeps the model's order in an unexported sidecar next to the map, as ToolSchema keeps
// parameterOrder. The sidecar is recorded only for an object whose order differs from sorted order, so a call whose objects
// are all sorted carries none. A member the caller adds to the map afterwards, or removes, never invents or drops a member:
// the order lists the members of the model's text, and members it does not list follow them in sorted order.

// ArgumentsJSON encodes Arguments in the member order the model sent them. A nil Arguments is the empty object, as Pi's
// arguments are always an object. The bytes may be shared with other calls of ArgumentsJSON: the caller must not modify them.
func (content ToolCall) ArgumentsJSON() ([]byte, error) {
	if content.Arguments == nil {
		if content.nonObjectArguments != nil {
			return slices.Clone(content.nonObjectArguments), nil
		}
		return []byte("{}"), nil
	}
	if encoded := argumentEncodings.find(content.Arguments, content.argumentOrder); encoded != nil {
		return encoded, nil
	}
	encoded, err := marshalInRecordedOrder(map[string]any(content.Arguments), content.argumentOrder)
	if err != nil {
		return nil, err
	}
	argumentEncodings.keep(content.Arguments, content.argumentOrder, encoded)
	return slices.Clip(encoded), nil
}

// A tool call's arguments are written into every later request, and a large write call's arguments are hundreds of kilobytes, so
// encoding them on every turn made each request cost a pass over every argument of the history. The first ArgumentsJSON of an
// arguments object (the agent's, at toolcall_end) keeps its bytes, and every later request, session line and copy of the call
// reuses them. Pi stringifies the live object on every request, and a caller may still write to the map in place, so the bytes
// are kept with a copy of the object's tree (its maps and slices; strings, numbers and booleans are shared) and serve a call only
// while its arguments still equal that copy, member for member, and it records the same member order. Comparing strings that were
// never replaced compares two pointers, so a hit costs a walk of the tree's members and no pass over its text.
// An encoding lives as long as the arguments object it encodes: the runtime releases it once the arguments are unreachable, so the cache
// holds the encodings of the history a session keeps and never those of calls it has dropped.
// pig additive (D112): Pi stringifies the arguments for each request; the bytes are the same.
const argumentEncodingCacheBytes = 16 << 20

// argumentEncoding is the bytes ArgumentsJSON wrote for an arguments object.
type argumentEncoding struct {
	key uintptr
	// seq numbers the encodings the cache has kept; with key it names this one to release, which holds no reference to the entry.
	seq uint64
	// order is the member order the bytes follow; the entry holds it, so its address names it while the entry lives.
	order schemaObjectOrder
	// snapshot is a copy of the arguments' tree when they were encoded.
	snapshot map[string]any
	encoded  []byte
	// release is the cleanup that forgets this entry when its arguments are unreachable; the cache stops it when it forgets the entry first.
	release compat.Cleanup
}

func (entry *argumentEncoding) size() int { return 2*len(entry.encoded) + 256 }

// argumentEncodingCache holds the latest encodings, least recently used first out, keyed by the address of the arguments map. The
// address only finds a candidate: a map freed and another allocated at its address fails the comparison with the snapshot.
type argumentEncodingCache struct {
	mu      sync.Mutex
	limit   int
	held    int
	kept    uint64
	entries map[uintptr]*list.Element
	recency list.List // front is the most recently used *argumentEncoding
}

var argumentEncodings = &argumentEncodingCache{limit: argumentEncodingCacheBytes, entries: map[uintptr]*list.Element{}}

func argumentsKey(arguments JsonObject) uintptr { return reflect.ValueOf(arguments).Pointer() }

// find returns the bytes kept for arguments written in order, or nil.
func (c *argumentEncodingCache) find(arguments JsonObject, order schemaObjectOrder) []byte {
	c.mu.Lock()
	element, ok := c.entries[argumentsKey(arguments)]
	if !ok {
		c.mu.Unlock()
		return nil
	}
	c.recency.MoveToFront(element)
	entry := element.Value.(*argumentEncoding)
	c.mu.Unlock()
	// The entry is never modified after it is kept, so it is read outside the lock.
	if !sameOrder(entry.order, order) || !sameArgumentTree(map[string]any(arguments), entry.snapshot) {
		return nil
	}
	return slices.Clip(entry.encoded)
}

// keep remembers encoded as the bytes of arguments written in order, when the arguments' tree is one the comparison can check.
func (c *argumentEncodingCache) keep(arguments JsonObject, order schemaObjectOrder, encoded []byte) {
	snapshot, ok := snapshotArgumentObject(arguments)
	if !ok {
		return
	}
	entry := &argumentEncoding{key: argumentsKey(arguments), order: order, snapshot: snapshot, encoded: encoded}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.kept++
	entry.seq = c.kept
	// The entry holds a copy of the arguments' tree, never the arguments' own map, so it does not keep that map reachable.
	entry.release = compat.AddCleanup(argumentsObject(arguments), c.release, argumentEncodingName{key: entry.key, seq: entry.seq})
	if previous, ok := c.entries[entry.key]; ok {
		c.forget(previous)
	}
	c.entries[entry.key] = c.recency.PushFront(entry)
	c.held += entry.size()
	for c.held > c.limit && c.recency.Len() > 1 {
		c.forget(c.recency.Back())
	}
}

// argumentsObject is the heap object that holds the members of arguments, which a tool call and its copies share. AddCleanup forces it to the
// heap, so a map the caller built on its stack is moved there with it. Nothing reads or writes through the pointer.
func argumentsObject(arguments JsonObject) *byte {
	return (*byte)(reflect.ValueOf(arguments).UnsafePointer())
}

// argumentEncodingName names one kept encoding without referring to it, so the cleanup that releases it does not keep its bytes alive after the
// cache evicted it.
type argumentEncodingName struct {
	key uintptr
	seq uint64
}

// release forgets the named encoding once the arguments it encodes are gone, unless it was evicted or a later encoding of the same address
// replaced it.
func (c *argumentEncodingCache) release(name argumentEncodingName) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if element, ok := c.entries[name.key]; ok && element.Value.(*argumentEncoding).seq == name.seq {
		c.forget(element)
	}
}

func (c *argumentEncodingCache) forget(element *list.Element) {
	entry := c.recency.Remove(element).(*argumentEncoding)
	delete(c.entries, entry.key)
	c.held -= entry.size()
	entry.release.Stop()
}

// sameOrder reports whether two member orders are the same map: an order is never modified once recorded.
func sameOrder(a, b schemaObjectOrder) bool {
	return reflect.ValueOf(a).UnsafePointer() == reflect.ValueOf(b).UnsafePointer()
}

// snapshotArgumentObject copies the maps and slices of a tree of decoded JSON (nil, booleans, strings, finite float64 numbers,
// []any, map[string]any and JsonObject), sharing its scalars. ok is false for any other tree, a cyclic one included, whose bytes are
// then not kept.
func snapshotArgumentObject(object JsonObject) (map[string]any, bool) {
	return snapshotArgumentMap(object, 0)
}

// argumentSnapshotDepth bounds the copy: a tree nested deeper (or a cycle) is not kept.
// pig additive (D112): Pi stringifies the arguments for each request; an argument tree that is not kept is stringified again and gives the same bytes.
const argumentSnapshotDepth = 256

func snapshotArgumentMap(object map[string]any, depth int) (map[string]any, bool) {
	if object == nil || depth > argumentSnapshotDepth {
		return nil, false
	}
	out := make(map[string]any, len(object))
	for key, item := range object {
		copied, ok := snapshotArgumentValue(item, depth+1)
		if !ok {
			return nil, false
		}
		out[key] = copied
	}
	return out, true
}

// snapshotArgumentValue copies one value. A nested JsonObject stays a JsonObject: the ordered encoder applies a recorded member
// order to a map[string]any only, so the two types can write one object differently.
func snapshotArgumentValue(value any, depth int) (any, bool) {
	switch typed := value.(type) {
	case nil, bool, string:
		return value, true
	case float64:
		return value, !math.IsNaN(typed) && !math.IsInf(typed, 0)
	case JsonObject:
		copied, ok := snapshotArgumentMap(typed, depth)
		return JsonObject(copied), ok
	case map[string]any:
		return snapshotArgumentMap(typed, depth)
	case []any:
		if typed == nil || depth > argumentSnapshotDepth {
			return nil, false
		}
		out := make([]any, len(typed))
		for index, item := range typed {
			copied, ok := snapshotArgumentValue(item, depth+1)
			if !ok {
				return nil, false
			}
			out[index] = copied
		}
		return out, true
	}
	return nil, false
}

// sameArgumentTree reports whether current holds what snapshot does: the same members, the same elements, and equal scalars,
// maps and slices of the same types.
func sameArgumentTree(current, snapshot any) bool {
	switch want := snapshot.(type) {
	case nil:
		return current == nil
	case bool:
		got, ok := current.(bool)
		return ok && got == want
	case string:
		got, ok := current.(string)
		return ok && got == want
	case float64:
		got, ok := current.(float64)
		return ok && got == want
	case map[string]any:
		got, ok := current.(map[string]any)
		return ok && sameArgumentMap(got, want)
	case JsonObject:
		got, ok := current.(JsonObject)
		return ok && sameArgumentMap(got, want)
	case []any:
		got, ok := current.([]any)
		if !ok || got == nil || len(got) != len(want) {
			return false
		}
		for index, item := range want {
			if !sameArgumentTree(got[index], item) {
				return false
			}
		}
		return true
	}
	return false
}

func sameArgumentMap(current, snapshot map[string]any) bool {
	if current == nil || len(current) != len(snapshot) {
		return false
	}
	for key, item := range snapshot {
		value, present := current[key]
		if !present || !sameArgumentTree(value, item) {
			return false
		}
	}
	return true
}

// encodedArguments is the bytes ArgumentsJSON kept, which are JSON.stringify text: written as they are in the JSON.stringify mode.
type encodedArguments []byte

func (arguments encodedArguments) MarshalJSON() ([]byte, error) { return arguments, nil }

// AppendStringify appends the bytes, which are already JSON.stringify text, to dst.
func (arguments encodedArguments) AppendStringify(dst []byte) ([]byte, error) {
	return append(dst, arguments...), nil
}

// ArgumentMember is one member of a tool call's arguments: its key and the text JSON.stringify gives its value.
type ArgumentMember struct {
	Key  string
	JSON string
}

// ArgumentMembers lists the members of Arguments as `Object.entries(arguments).map(([key, value]) => [key, JSON.stringify(value)])` does:
// integer-like keys ascending first, then the others in the order the model sent them, each value written as JSON.stringify writes it
// (no HTML escaping, negative zero as 0, finite numbers in JavaScript form, lone surrogates kept).
func (content ToolCall) ArgumentMembers() ([]ArgumentMember, error) {
	values := map[string]any(content.Arguments)
	members := make([]ArgumentMember, 0, len(values))
	for _, key := range orderedSchemaKeys(values, content.argumentOrder, "") {
		encoded, err := marshalSchemaWithOrder(values[key], content.argumentOrder, schemaPath("", key))
		if err != nil {
			return nil, err
		}
		members = append(members, ArgumentMember{Key: key, JSON: string(encoded)})
	}
	return members, nil
}

// SetStreamingArguments parses a streamed tool-argument text as ParseStreamingJson does and keeps its member order.
func (content *ToolCall) SetStreamingArguments(input string) {
	content.Arguments, content.argumentOrder, content.nonObjectArguments = parseStreamingJsonValue(input)
}

// SetFinalArguments stores the complete arguments text of a finished tool call as Pi's parseToolCallArguments does: text that is not a valid JSON object leaves Arguments empty and ArgumentsError describing the problem, never the parsed prefix.
func (content *ToolCall) SetFinalArguments(input string) {
	content.Arguments, content.argumentOrder, content.ArgumentsError = parseToolCallArguments(input)
	content.nonObjectArguments = nil
}

// DefaultFalsyArguments is `arguments || {}`: a non-object value JavaScript treats as false (null, 0, false, "") becomes the empty object; [] and
// any other value stay.
func (content *ToolCall) DefaultFalsyArguments() {
	if falsyArgumentsJSON(content.nonObjectArguments) {
		content.Arguments, content.argumentOrder, content.nonObjectArguments = JsonObject{}, nil, nil
	}
}

// CopyArgumentsFrom gives content other's arguments, a non-object value included.
func (content *ToolCall) CopyArgumentsFrom(other ToolCall) {
	content.Arguments, content.argumentOrder, content.nonObjectArguments = nil, other.argumentOrder, slices.Clone(other.nonObjectArguments)
	content.ArgumentsError = other.ArgumentsError
	if other.Arguments != nil {
		content.Arguments = JsonObject(cloneArgumentsValue(map[string]any(other.Arguments)).(map[string]any))
	}
}

// defaultNullishArguments is `arguments ?? {}`: a null value becomes the empty object.
func (content *ToolCall) defaultNullishArguments() {
	if string(content.nonObjectArguments) == "null" {
		content.Arguments, content.argumentOrder, content.nonObjectArguments = JsonObject{}, nil, nil
	}
}

// argumentsJSONDefaulting is ArgumentsJSON of the call with the arguments a converter writes: `arguments ?? {}` when falsy is false, `arguments || {}`
// when it is true.
func (content ToolCall) argumentsJSONDefaulting(falsy bool) ([]byte, error) {
	if falsy {
		content.DefaultFalsyArguments()
	} else {
		content.defaultNullishArguments()
	}
	return content.ArgumentsJSON()
}

// argumentsValue is the arguments as a JSON value: the object, or the non-object value decoded.
func (content ToolCall) argumentsValue() any {
	if content.Arguments == nil && content.nonObjectArguments != nil {
		if value, ok := jsonParseValue(string(content.nonObjectArguments)); ok {
			return value
		}
	}
	return map[string]any(content.Arguments)
}

// falsyArgumentsJSON reports a JSON.stringify text JavaScript reads as false. -0 stringifies as 0.
func falsyArgumentsJSON(raw json.RawMessage) bool {
	switch string(raw) {
	case "null", "0", "false", `""`:
		return true
	}
	return false
}

// setParsedArguments stores what a streaming parse returned.
func (content *ToolCall) setParsedArguments(arguments JsonObject, order schemaObjectOrder, nonObject json.RawMessage) {
	content.Arguments, content.argumentOrder, content.nonObjectArguments = arguments, order, nonObject
}

// AppendStreamedArguments reads a piece of the call's argument text into stream, the call's argument stream, and shows the partial
// arguments so far (ToolCallArgumentsStream.append).
func (content *ToolCall) AppendStreamedArguments(stream *ToolCallArgumentsStream, delta string) {
	arguments, order := stream.Append(delta)
	content.setParsedArguments(arguments, order, nil)
}

// compactNonObjectArguments returns the JSON text of arguments that are not an object, as JSON.stringify writes the parsed value, and nil for an object or for text that is not JSON.
func compactNonObjectArguments(raw json.RawMessage) json.RawMessage {
	text := bytes.TrimSpace(raw)
	if len(text) == 0 || text[0] == '{' {
		return nil
	}
	value, ok := jsonParseValue(string(text))
	if !ok {
		return nil
	}
	order, err := readSchemaObjectOrder(text)
	if err != nil {
		order = nil
	}
	return nonObjectArgumentsJSON(value, order)
}

// nonObjectArgumentsJSON writes a parsed non-object value as JSON.stringify does.
func nonObjectArgumentsJSON(value any, order schemaObjectOrder) json.RawMessage {
	encoded, err := marshalSchemaWithOrder(nonFiniteToNull(value), order, "")
	if err != nil {
		return json.RawMessage("null")
	}
	return encoded
}

// SetArgumentsJSON decodes a complete JSON object into Arguments and keeps its member order. A text that is not a JSON object is an error and leaves the call unchanged.
func (content *ToolCall) SetArgumentsJSON(raw []byte) error {
	var decoded JsonObject
	if err := sdkjson.Unmarshal(raw, &decoded); err != nil {
		return err
	}
	order, err := readSchemaObjectOrder(raw)
	if err != nil {
		return err
	}
	content.Arguments, content.argumentOrder = decoded, order
	return nil
}

// MarshalJSONInSourceOrder encodes value with the object member order of the JSON text source. Members source does not have follow in sorted order. A source that is not JSON gives sorted order.
func MarshalJSONInSourceOrder(value any, source []byte) ([]byte, error) {
	order, err := readSchemaObjectOrder(source)
	if err != nil {
		order = nil
	}
	return marshalInRecordedOrder(value, order)
}

// marshalInRecordedOrder encodes value as JSON.stringify does, with order's member order; a nil order is sorted order with integer-like keys first.
func marshalInRecordedOrder(value any, order schemaObjectOrder) ([]byte, error) {
	// The ordered walk recurses without bound, so a cycle or a value with no JSON form is rejected first.
	if err := validateArgumentsValue(value); err != nil {
		return nil, err
	}
	return marshalSchemaWithOrder(value, order, "")
}

// Context is the public request shape accepted before provider normalization.
type Context struct {
	SystemPrompt string
	Messages     []Message
	Tools        []ToolSchema
	// Frozen declares that nothing modifies Messages, or anything they reference, while a request or stream made
	// from this context is live. Normalization then shares the messages instead of deep-copying them, as pi-ai's
	// normalizeContext does. TranscriptContext.Messages still returns copies.
	// pig additive (D104): pi-ai copies nothing; PiG copies unless the caller declares the messages immutable.
	Frozen bool
	// Validated lets a Frozen context skip validating a value an earlier request of the same transcript already
	// validated: it answers by the value's identity, so the caller promises that no value the memo has seen changes
	// while the memo is in use. It is ignored unless Frozen is set.
	// pig additive (D104): pi-ai validates nothing; PiG checks every tool result's details and call arguments for JSON, and a transcript that grows by one message per turn would otherwise check them all again every turn.
	Validated *ValidationMemo
	// validated is set only by TranscriptContext.FrozenContext: the messages are a normalized transcript's.
	validated bool
}

// TranscriptContext is the normalized provider-facing request. Only
// NormalizeContext and replay helpers construct one.
type TranscriptContext struct {
	messages []Message
	err      error
	// validated is set by the constructors that ran validateTranscriptContext on these messages. A transcript never
	// changes, so a later request check has nothing left to validate.
	validated bool
}

func newTranscriptContext(messages []Message) TranscriptContext {
	messages = normalizeMissingMessageContent(messages)
	context := TranscriptContext{messages: messages}
	if err := validateTranscriptContext(context); err != nil {
		return TranscriptContext{err: err}
	}
	return TranscriptContext{messages: cloneMessages(messages), validated: true}
}

// Len is the number of messages in the normalized transcript.
// pig additive (D104): reads transcript.messages without the copy Messages makes.
func (context TranscriptContext) Len() int {
	if context.err != nil {
		return 0
	}
	return len(context.messages)
}

// At returns the transcript's i-th message without copying it, as reading pi-ai's transcript.messages[i] does. The
// message shares its content with the transcript: modifying anything it references corrupts the transcript. Use Messages
// for a copy. It panics when i is out of range.
func (context TranscriptContext) At(i int) Message {
	if context.err != nil {
		panic("ai: At on a transcript that failed to normalize")
	}
	return context.messages[i]
}

// Messages returns a deep copy of the normalized transcript.
func (context TranscriptContext) Messages() []Message {
	if context.err != nil {
		return nil
	}
	return cloneMessages(context.messages)
}

// FrozenContext is a Context for a stream made from this transcript: its messages are shared, not copied, and
// normalizing it does not validate them again. The caller must not modify Messages or anything a message references.
// pig additive (D104): pi-ai's normalizeContext neither copies nor revalidates a transcript's messages.
func (context TranscriptContext) FrozenContext() Context {
	return Context{Messages: context.borrowed(), Frozen: true, validated: context.validated}
}

// borrowed returns the transcript's messages without copying them. A transcript never changes and nothing it references changes while it is live (Frozen documents the caller's half of that), so a provider that only reads the messages, or builds new slices and values from them, borrows them instead of paying for the deep copy Messages makes. The caller must not modify the slice, a message, or anything a message references; the converters' tests compare the transcript before and after every API's request build to hold them to it.
func (context TranscriptContext) borrowed() []Message {
	if context.err != nil {
		return nil
	}
	return context.messages
}

// NormalizeContext folds shorthand prompt/tools into a leading system message and normalizes missing content to empty block arrays.
func NormalizeContext(context Context) TranscriptContext {
	candidate := TranscriptContext{messages: normalizeMissingMessageContent(context.Messages)}
	if context.SystemPrompt != "" || len(context.Tools) > 0 {
		initial := SystemMessage{Content: SystemText(context.SystemPrompt), ToolsAdded: context.Tools, Timestamp: 0}
		candidate.messages = append([]Message{initial}, candidate.messages...)
	}
	// A re-wrapped transcript's messages are already validated; a prepended system message is not.
	candidate.validated = context.validated && context.SystemPrompt == "" && len(context.Tools) == 0
	var memo *ValidationMemo
	if context.Frozen {
		memo = context.Validated
	}
	if err := validateTranscriptContextWith(candidate, memo); err != nil {
		return TranscriptContext{err: err}
	}
	memo.finish()
	if context.Frozen {
		// The initial system message still holds the caller's tools, which Frozen does not cover.
		if len(candidate.messages) > 0 && (context.SystemPrompt != "" || len(context.Tools) > 0) {
			candidate.messages[0] = candidate.messages[0].cloneMessage()
		}
		candidate.validated = true
		return candidate
	}
	return TranscriptContext{messages: cloneMessages(candidate.messages), validated: true}
}

// Ports packages/ai/src/api/transform-messages.ts
// Null and omitted content share the empty-array normalization before provider conversion.
func normalizeMissingMessageContent(messages []Message) []Message {
	if !anyMissingMessageContent(messages) {
		return messages
	}
	result := append([]Message(nil), messages...)
	for index, message := range result {
		switch message := message.(type) {
		case SystemMessage:
			if message.Content == nil {
				message.Content = SystemTextBlocks{}
			}
			result[index] = message
		case UserMessage:
			if message.Content == nil {
				message.Content = UserContentBlocks{}
			}
			result[index] = message
		case AssistantMessage:
			if message.Content == nil {
				message.Content = []AssistantContentBlock{}
			}
			result[index] = message
		case ToolResultMessage:
			if message.Content == nil {
				message.Content = []ToolResultMessageContent{}
			}
			result[index] = message
		}
	}
	return result
}

// anyMissingMessageContent reports whether normalizeMissingMessageContent would change a message.
func anyMissingMessageContent(messages []Message) bool {
	for _, message := range messages {
		switch message := message.(type) {
		case SystemMessage:
			if message.Content == nil {
				return true
			}
		case UserMessage:
			if message.Content == nil {
				return true
			}
		case AssistantMessage:
			if message.Content == nil {
				return true
			}
		case ToolResultMessage:
			if message.Content == nil {
				return true
			}
		}
	}
	return false
}

func CreateInitialSystemMessage(systemPrompt string, tools []ToolSchema) *SystemMessage {
	if systemPrompt == "" && len(tools) == 0 {
		return nil
	}
	return &SystemMessage{Content: SystemText(systemPrompt), ToolsAdded: cloneTools(tools), Timestamp: 0}
}

func GetInitialSystemMessage[M RoleMessage](messages TranscriptMessages[M]) *SystemMessage {
	if len(messages) == 0 {
		return nil
	}
	message, ok := systemMessageOf(messages[0])
	if !ok {
		return nil
	}
	cloned := message.cloneMessage().(SystemMessage)
	return &cloned
}

// borrowedInitialSystemMessage is GetInitialSystemMessage without the copy of the message, for a request build that reads it: the message
// shares its tools and sections with the transcript, which does not change while the request is live (TranscriptContext.borrowed).
func borrowedInitialSystemMessage[M RoleMessage](messages TranscriptMessages[M]) *SystemMessage {
	if len(messages) == 0 {
		return nil
	}
	message, ok := systemMessageOf(messages[0])
	if !ok {
		return nil
	}
	return &message
}

func WithoutInitialSystemMessage(messages []Message) []Message {
	return withoutInitialSystemMessage(cloneMessages(messages))
}

// withoutInitialSystemMessage drops the leading system message without copying the messages that remain.
func withoutInitialSystemMessage(messages []Message) []Message {
	if len(messages) > 0 {
		if _, ok := messages[0].(SystemMessage); ok {
			messages = messages[1:]
		}
	}
	return messages
}

func GetCurrentTools[M RoleMessage](messages TranscriptMessages[M]) []ToolSchema {
	return replayTools(messages, true)
}

// borrowedCurrentTools is GetCurrentTools without the copy of every replayed tool: a request build only reads the declarations, and
// the transcript it builds from does not change while the request is live (TranscriptContext.borrowed), so the copies cost a deep
// clone of every tool schema per request and are read once.
func borrowedCurrentTools[M RoleMessage](messages TranscriptMessages[M]) []ToolSchema {
	return replayTools(messages, false)
}

// GetToolStateChangesFrom is GetToolStateChanges(GetCurrentTools(messages), current) without the copy of every replayed
// tool: the replayed declarations are only compared, never returned.
func GetToolStateChangesFrom[M RoleMessage](messages TranscriptMessages[M], current []ToolSchema) ToolStateChanges {
	return GetToolStateChanges(replayTools(messages, false), current)
}

// replayTools applies every transcript delta in order. With clone false the result shares the transcript's declarations,
// and the caller must not modify them.
func replayTools[M RoleMessage](messages TranscriptMessages[M], clone bool) []ToolSchema {
	order := []string{}
	tools := map[string]ToolSchema{}
	for _, item := range messages {
		message, ok := systemMessageOf(item)
		if !ok {
			continue
		}
		for _, removed := range message.ToolsRemoved {
			removed := removed
			delete(tools, removed.Name)
			order = slices.DeleteFunc(order, func(name string) bool { return name == removed.Name })
		}
		for _, tool := range message.ToolsAdded {
			if _, exists := tools[tool.Name]; !exists {
				order = append(order, tool.Name)
			}
			if clone {
				tool = cloneTool(tool)
			}
			tools[tool.Name] = tool
		}
	}
	out := make([]ToolSchema, 0, len(order))
	for _, name := range order {
		if tool, exists := tools[name]; exists {
			out = append(out, tool)
		}
	}
	return out
}

func GetCurrentSystemMessage[M RoleMessage](messages TranscriptMessages[M]) *SystemMessage {
	return currentSystemMessage(messages, true)
}

// currentSystemMessage is GetCurrentSystemMessage; with cloneTools false the message's ToolsAdded share the declarations of the
// messages replayed, which the caller must not modify.
func currentSystemMessage[M RoleMessage](messages TranscriptMessages[M], cloneTools bool) *SystemMessage {
	content := []string{}
	sections := OrderedSections{}
	var timestamp int64
	hasSystem := false
	for _, item := range messages {
		message, ok := systemMessageOf(item)
		if !ok {
			continue
		}
		if !hasSystem {
			timestamp = message.Timestamp
			hasSystem = true
		}
		if text := systemContentText(message.Content); text != "" {
			content = append(content, text)
		}
		for _, section := range message.Sections {
			section := section
			index := slices.IndexFunc(sections, func(current PromptSection) bool { return current.Name == section.Name })
			if section.Value == nil {
				if index >= 0 {
					sections = slices.Delete(sections, index, index+1)
				}
				continue
			}
			value := *section.Value
			if index >= 0 {
				sections[index].Value = &value
			} else {
				sections = append(sections, PromptSection{Name: section.Name, Value: &value})
			}
		}
	}
	tools := replayTools(messages, cloneTools)
	if !hasSystem && len(tools) == 0 {
		return nil
	}
	// Upstream adds sections only when a section remains (transcript.ts getCurrentSystemMessage); an empty object is a
	// different record once encoded.
	if len(sections) == 0 {
		sections = nil
	}
	// Object.fromEntries(sections) lists integer-like names first (types.ts SystemMessage.sections: "JSON objects reorder those").
	names := make([]string, len(sections))
	for i, section := range sections {
		names[i] = section.Name
	}
	ordered := make(OrderedSections, len(sections))
	for i, index := range jsObjectKeyOrder(names) {
		ordered[i] = sections[index]
	}
	if len(sections) > 0 {
		sections = ordered
	}
	return &SystemMessage{
		Content:    SystemText(strings.Join(content, "\n\n")),
		Sections:   sections,
		ToolsAdded: tools,
		Timestamp:  timestamp,
	}
}

// GetCurrentSystemPrompt renders replayed instructions and nonempty sections in order.
func GetCurrentSystemPrompt[M RoleMessage](messages TranscriptMessages[M]) string {
	message := currentSystemMessage(messages, false)
	if message == nil {
		return ""
	}
	parts := []string{}
	if text := systemContentText(message.Content); text != "" {
		parts = append(parts, text)
	}
	for _, section := range message.Sections {
		if section.Value != nil && *section.Value != "" {
			parts = append(parts, *section.Value)
		}
	}
	return strings.Join(parts, "\n\n")
}

// RenderSystemMessageUpdate joins instruction blocks with newlines and frames section changes using literal names.
func RenderSystemMessageUpdate(message SystemMessage) string {
	parts := []string{}
	if text := systemContentText(message.Content); text != "" {
		parts = append(parts, text)
	}
	for _, section := range message.Sections {
		if section.Value == nil {
			parts = append(parts, fmt.Sprintf("Removed system prompt section \"%s\".", section.Name))
		} else {
			parts = append(parts, fmt.Sprintf("Updated system prompt section \"%s\":\n\n%s", section.Name, *section.Value))
		}
	}
	return strings.Join(parts, "\n\n")
}

// CollapseSystemMessages and ResolveTranscript share the messages of the transcript they are given: nothing modifies a
// transcript's messages (Messages hands out copies, At's callers and borrowers must not modify), and every one of them is already
// normalized and validated, so only the collapsed system message is new. Providers borrow the result (collapsedMessages,
// resolvedMessages), so a request build copies no message it does not change.
// pi-ai shares the same way: resolveTranscript returns the context itself and collapseSystemMessages filters it.
// upstream: packages/ai/src/utils/transcript.ts:collapseSystemMessages
func CollapseSystemMessages(context TranscriptContext) TranscriptContext {
	// A failed transcript collapses to an empty one, as Messages reports it.
	var messages []Message
	if context.err == nil {
		messages = context.messages
	}
	head := currentSystemMessage(messages, false)
	out := make([]Message, 0, len(messages))
	if head != nil {
		// The collapsed message is built here, and its tool declarations are shared with the transcript as the other messages are.
		checked := normalizeMissingMessageContent([]Message{*head})
		if err := validateTranscriptContext(TranscriptContext{messages: checked}); err != nil {
			return TranscriptContext{err: err}
		}
		out = append(out, checked[0])
	}
	for _, message := range messages {
		if _, system := message.(SystemMessage); !system {
			out = append(out, message)
		}
	}
	return TranscriptContext{messages: out}
}

// collapsedMessages borrows the messages of CollapseSystemMessages: the system messages folded into one leading message, the
// others shared with the transcript. An invalid collapsed system message gives no messages, as the failed transcript's Messages does.
func collapsedMessages(context TranscriptContext) []Message {
	return CollapseSystemMessages(context).borrowed()
}

// resolvedMessages borrows the messages of ResolveTranscript: the transcript's own when the provider takes mid-conversation
// system messages, else the collapsed ones.
func resolvedMessages(context TranscriptContext, supportsMidConversationSystemMessages bool) []Message {
	if supportsMidConversationSystemMessages {
		return context.borrowed()
	}
	return collapsedMessages(context)
}

func ResolveTranscript(context TranscriptContext, supportsMidConversationSystemMessages bool) TranscriptContext {
	if supportsMidConversationSystemMessages {
		if context.err != nil {
			return newTranscriptContext(nil)
		}
		return context
	}
	return CollapseSystemMessages(context)
}

type ToolStateChanges struct {
	ToolsAdded   []ToolSchema
	ToolsRemoved []ToolReference
}

func ToToolDeclaration(tool ToolSchema) ToolSchema {
	tool = cloneTool(tool)
	tool.PromptGuidelines = nil
	return tool
}

// DeclarationsEqual reports whether two tools marshal to the same declaration, prompt guidelines aside. Plain trees are
// compared in place; anything else is marshaled, as before.
func DeclarationsEqual(left, right ToolSchema) bool {
	return declarationsEqualPlain(left, right) || declarationsEqualMarshaled(left, right)
}

// declarationsEqualMarshaled compares the declarations' JSON, as Pi's declarationsEqual compares JSON.stringify output.
func declarationsEqualMarshaled(left, right ToolSchema) bool {
	leftJSON, leftErr := json.Marshal(ToToolDeclaration(left))
	rightJSON, rightErr := json.Marshal(ToToolDeclaration(right))
	return leftErr == nil && rightErr == nil && bytes.Equal(leftJSON, rightJSON)
}

// declarationsEqualPlain proves two declarations marshal alike without marshaling them. It reports false when it cannot
// prove it, which is not a statement that they differ.
func declarationsEqualPlain(left, right ToolSchema) bool {
	if left.Name != right.Name || left.Description != right.Description {
		return false
	}
	if (left.ConstrainedSampling == nil) != (right.ConstrainedSampling == nil) {
		return false
	}
	if left.ConstrainedSampling != nil {
		if !reflect.DeepEqual(left.ConstrainedSampling, right.ConstrainedSampling) {
			return false
		}
	} else if left.ConstrainedSamplingDisabled != right.ConstrainedSamplingDisabled {
		return false
	}
	if (left.parameterOrder == nil) != (right.parameterOrder == nil) || !maps.EqualFunc(left.parameterOrder, right.parameterOrder, slices.Equal[[]string]) {
		return false
	}
	return equalPlainJSON(left.Parameters, right.Parameters, &plainWalk{})
}

func GetToolStateChanges(previous, current []ToolSchema) ToolStateChanges {
	previousByName := make(map[string]ToolSchema, len(previous))
	currentByName := make(map[string]ToolSchema, len(current))
	for _, tool := range previous {
		previousByName[tool.Name] = tool
	}
	for _, tool := range current {
		currentByName[tool.Name] = tool
	}
	changes := ToolStateChanges{}
	for _, tool := range current {
		old, exists := previousByName[tool.Name]
		if !exists || !DeclarationsEqual(old, tool) {
			changes.ToolsAdded = append(changes.ToolsAdded, ToToolDeclaration(tool))
		}
	}
	for _, tool := range previous {
		updated, exists := currentByName[tool.Name]
		if !exists || !DeclarationsEqual(tool, updated) {
			changes.ToolsRemoved = append(changes.ToolsRemoved, ToolReference{Name: tool.Name})
		}
	}
	return changes
}

func GetDeclaredTools[M RoleMessage](messages TranscriptMessages[M]) []ToolSchema {
	order := []string{}
	definitions := map[string]ToolSchema{}
	for _, item := range messages {
		message, ok := systemMessageOf(item)
		if !ok {
			continue
		}
		for _, tool := range message.ToolsAdded {
			if _, exists := definitions[tool.Name]; !exists {
				order = append(order, tool.Name)
			}
			definitions[tool.Name] = cloneTool(tool)
		}
	}
	out := make([]ToolSchema, 0, len(order))
	for _, name := range order {
		out = append(out, definitions[name])
	}
	return out
}

// HasToolRedefinitions reports whether a tool name was declared twice with
// different definitions. A transport that can only reference previously
// declared tools by name cannot replay such a history.
//
// Deprecated: No built-in transport needs this anymore: Anthropic expresses
// redefinitions with inline tool_definition blocks. Pi keeps it for API
// compatibility.
func HasToolRedefinitions[M RoleMessage](messages TranscriptMessages[M]) bool {
	declared := map[string]ToolSchema{}
	for _, item := range messages {
		message, ok := systemMessageOf(item)
		if !ok {
			continue
		}
		for _, tool := range message.ToolsAdded {
			if previous, exists := declared[tool.Name]; exists && !DeclarationsEqual(previous, tool) {
				return true
			}
			declared[tool.Name] = tool
		}
	}
	return false
}

func HasNonAdditiveToolChanges[M RoleMessage](messages TranscriptMessages[M]) bool {
	return scanToolChanges(messages, true).lastChange >= 0
}

// toolChangeScan is one walk over a transcript's system messages.
type toolChangeScan struct {
	// systemMessages is the number of system messages.
	systemMessages int
	// lastChange is the index, among the system messages, of the last one with a removal or same-name redeclaration, or -1.
	// A name declared before counts as a redeclaration even after its removal: Kimi K3 ignores a removed tool that a later tool
	// message declares again.
	lastChange int
	// lastChangeEnd is the transcript index just past that message; 0 without one.
	lastChangeEnd int
}

// scanToolChanges walks the transcript once, in place: replays run on every request, so it copies no system message into a slice
// of its own and boxes none. Without findChanges it only counts the system messages and keeps no record of declared names.
func scanToolChanges[M RoleMessage](messages TranscriptMessages[M], findChanges bool) toolChangeScan {
	scan := toolChangeScan{lastChange: -1}
	var declared map[string]struct{}
	for position, item := range messages {
		message, ok := systemMessageOf(item)
		if !ok {
			continue
		}
		if !findChanges {
			scan.systemMessages++
			continue
		}
		changed := len(message.ToolsRemoved) > 0
		for _, tool := range message.ToolsAdded {
			if _, exists := declared[tool.Name]; exists {
				changed = true
			}
			if declared == nil {
				declared = map[string]struct{}{}
			}
			declared[tool.Name] = struct{}{}
		}
		if changed {
			scan.lastChange, scan.lastChangeEnd = scan.systemMessages, position+1
		}
		scan.systemMessages++
	}
	return scan
}

// TranscriptToolSupport is how a transport can express tool changes after the first request.
//
//   - TranscriptToolSupportNone: only the top-level tool list exists; it always holds the current tools.
//   - TranscriptToolSupportAdditions: tools can be added at a later message, but not removed or redefined.
//   - TranscriptToolSupportChanges: every tool, including the initial ones, is declared in place, and a later declaration
//     under the same name replaces the earlier one. Removals are not expressible on the wire, so the transport announces
//     them as text and the removed tools stay declared.
type TranscriptToolSupport string

const (
	TranscriptToolSupportNone      TranscriptToolSupport = "none"
	TranscriptToolSupportAdditions TranscriptToolSupport = "additions"
	TranscriptToolSupportChanges   TranscriptToolSupport = "changes"
)

type TranscriptTools struct {
	// RequestTools are the tools sent in the top-level request field.
	RequestTools []ToolSchema
	// FoldedSystemMessages is the number of leading system messages whose tool changes RequestTools already holds. Every later
	// system message carries its own tool changes in place.
	FoldedSystemMessages int
}

// ResolveTranscriptTools splits tool declarations between the top-level request field and in-place changes.
//
// With TranscriptToolSupportChanges, the top-level list stays empty and every system message, including the leading one,
// declares its tools in place: an in-place declaration can replace an earlier in-place one, but not a top-level one. With
// TranscriptToolSupportAdditions, a removal or redefinition cannot be expressed in place, so the top-level list becomes the
// tool state after the last such change; later additions stay anchored, and the cached prefix is invalidated once per
// removal instead of on every later addition. With TranscriptToolSupportNone, the top-level list is the current tool set.
func ResolveTranscriptTools[M RoleMessage](messages TranscriptMessages[M], support TranscriptToolSupport) TranscriptTools {
	switch support {
	case TranscriptToolSupportNone:
		return TranscriptTools{RequestTools: GetCurrentTools(messages), FoldedSystemMessages: scanToolChanges(messages, false).systemMessages}
	case TranscriptToolSupportChanges:
		return TranscriptTools{}
	}
	scan := scanToolChanges(messages, true)
	folded, end := scan.lastChange+1, scan.lastChangeEnd
	if len(messages) > 0 && folded < 1 {
		if _, ok := systemMessageOf(messages[0]); ok {
			folded, end = 1, 1
		}
	}
	// Only system messages change tools, so the replay of the transcript up to the last folded message holds the same state as the
	// replay of the folded system messages alone.
	return TranscriptTools{RequestTools: GetCurrentTools(messages[:end]), FoldedSystemMessages: folded}
}

func systemContentText(content SystemContent) string {
	switch content := content.(type) {
	case SystemText:
		return ContentText(content)
	case SystemTextBlocks:
		return ContentText(content)
	default:
		return ""
	}
}

func cloneMessages(messages []Message) []Message {
	if messages == nil {
		return nil
	}
	out := make([]Message, len(messages))
	for i, message := range messages {
		out[i] = message.cloneMessage()
	}
	return out
}

func cloneSections(sections OrderedSections) OrderedSections {
	if sections == nil {
		return nil
	}
	out := make(OrderedSections, len(sections))
	for i, section := range sections {
		out[i].Name = section.Name
		if section.Value != nil {
			out[i].Value = compat.Ptr(*section.Value)
		}
	}
	return out
}

func cloneTools(tools []ToolSchema) []ToolSchema {
	if tools == nil {
		return nil
	}
	out := make([]ToolSchema, len(tools))
	for i, tool := range tools {
		out[i] = cloneTool(tool)
	}
	return out
}

func cloneTool(tool ToolSchema) ToolSchema {
	out := tool
	if tool.Parameters != nil {
		out.Parameters = cloneJSONValue(tool.Parameters).(map[string]any)
	}
	out.PromptGuidelines = append([]string(nil), tool.PromptGuidelines...)
	if tool.ConstrainedSampling != nil {
		value := *tool.ConstrainedSampling
		if value.Variants != nil {
			value.Variants = make(map[GrammarFormat]string, len(tool.ConstrainedSampling.Variants))
			maps.Copy(value.Variants, tool.ConstrainedSampling.Variants)
		}
		out.ConstrainedSampling = &value
	}
	return out
}

func validateProviderRequest(ctx context.Context, transcript TranscriptContext) error {
	if ctx == nil {
		return fmt.Errorf("provider context is nil")
	}
	if err := validateTranscriptContext(transcript); err != nil {
		return err
	}
	checkTranscriptFlow(ctx, transcript)
	return nil
}

func validateTranscriptContext(context TranscriptContext) error {
	return validateTranscriptContextWith(context, nil)
}

// validateTranscriptContextWith skips the values memo has already validated.
func validateTranscriptContextWith(context TranscriptContext, memo *ValidationMemo) error {
	if context.err != nil {
		return context.err
	}
	if context.validated {
		return nil
	}
	for messageIndex, message := range context.messages {
		switch message := message.(type) {
		case SystemMessage:
			for toolIndex, tool := range message.ToolsAdded {
				if err := memo.validate(tool.Parameters); err != nil {
					return fmt.Errorf("message %d tool %d parameters: %w", messageIndex, toolIndex, err)
				}
			}
		case AssistantMessage:
			for contentIndex, block := range message.Content {
				if call, ok := block.(ToolCall); ok {
					if err := memo.validateArguments(call.Arguments); err != nil {
						return fmt.Errorf("message %d content %d arguments: %w", messageIndex, contentIndex, err)
					}
				}
			}
			for diagnosticIndex, diagnostic := range message.Diagnostics {
				if err := memo.validate(diagnostic.Details); err != nil {
					return fmt.Errorf("message %d diagnostic %d details: %w", messageIndex, diagnosticIndex, err)
				}
				if diagnostic.Error != nil {
					if err := memo.validate(diagnostic.Error.Code); err != nil {
						return fmt.Errorf("message %d diagnostic %d error code: %w", messageIndex, diagnosticIndex, err)
					}
				}
			}
			if message.Deferred != nil {
				if err := memo.validate(message.Deferred.Data); err != nil {
					return fmt.Errorf("message %d deferred data: %w", messageIndex, err)
				}
			}
		case ToolResultMessage:
			if err := memo.validate(message.Details); err != nil {
				return fmt.Errorf("message %d details: %w", messageIndex, err)
			}
		}
	}
	return nil
}

func validateJsonValue(value any) error {
	if isPlainJSON(value, &plainWalk{}) || typeAlwaysMarshals(reflect.TypeOf(value)) {
		return nil
	}
	// Validation needs the marshaled bytes to be one valid JSON value, not a decoded copy: the decoder fails only where the scanner does.
	encoded, err := sdkjson.Marshal(value)
	if err != nil {
		return err
	}
	if sdkjson.Valid(encoded) {
		return nil
	}
	_, err = normalizeJSONValue(value)
	return err
}

// validateArgumentsValue is validateJsonValue for a tool call's arguments, where a non-finite number is valid: Pi keeps the Infinity JSON.parse reads for 1e999
// in them, and every serialization, JSON.stringify, writes null. A tool result's details stay strict.
func validateArgumentsValue(value any) error {
	err := validateJsonValue(value)
	if err != nil && hasNonFiniteNumber(value) {
		_, err = normalizeJSONValueWith(value, sdkjson.MarshalJS)
	}
	return err
}

func normalizeJSONValue(value any) (any, error) {
	return normalizeJSONValueWith(value, sdkjson.Marshal)
}

// normalizeJSONValueWith is normalizeJSONValue encoding with marshal. sdkjson writes a lone surrogate as its escape and reads it back as one, as JSON.stringify and JSON.parse do; encoding/json would turn it into U+FFFD.
func normalizeJSONValueWith(value any, marshal func(any) ([]byte, error)) (any, error) {
	encoded, err := marshal(value)
	if err != nil {
		return nil, err
	}
	decoder := sdkjson.NewDecoder(bytes.NewReader(encoded))
	decoder.UseNumber()
	var normalized any
	if err := decoder.Decode(&normalized); err != nil {
		return nil, err
	}
	return normalized, nil
}

// cloneJSONValue retains normalization's validation and single marshaler invocation, then restores native scalar types and nil containers without retaining mutable input objects.
func cloneJSONValue(value any) any {
	if copied, ok := clonePlainJSON(value, &plainWalk{}); ok {
		return copied
	}
	normalized, err := normalizeJSONValue(value)
	if err != nil {
		panic(fmt.Sprintf("clone validated JSON value: %v", err))
	}
	return preserveJSONValueTypes(value, normalized)
}

// cloneArgumentsValue is cloneJSONValue for a tool call's arguments, which may hold a non-finite number: Pi keeps the Infinity JSON.parse reads for 1e999
// in them as structuredClone copies it, and JSON.stringify writes null. The copy keeps the number; a value with another fault panics as cloneJSONValue does.
func cloneArgumentsValue(value any) any {
	if copied, ok := clonePlainJSON(value, &plainWalk{}); ok {
		return copied
	}
	normalized, err := normalizeJSONValue(value)
	if err != nil && hasNonFiniteNumber(value) {
		normalized, err = normalizeJSONValueWith(value, sdkjson.MarshalJS)
	}
	if err != nil {
		panic(fmt.Sprintf("clone validated JSON value: %v", err))
	}
	return preserveJSONValueTypes(value, normalized)
}

// clonePublishedJSONValue is cloneArgumentsValue for a value that is itself such a result: a plain tree copies without validating its strings again, and anything else takes cloneArgumentsValue.
func clonePublishedJSONValue(value any) any {
	if copied, ok := clonePlainJSON(value, &plainWalk{validatedStrings: true}); ok {
		return copied
	}
	return cloneArgumentsValue(value)
}

// nonFiniteNumber reports whether value is a float64 or float32 that is NaN or an infinity.
func nonFiniteNumber(value any) bool {
	switch number := value.(type) {
	case float64:
		return math.IsNaN(number) || math.IsInf(number, 0)
	case float32:
		return math.IsNaN(float64(number)) || math.IsInf(float64(number), 0)
	}
	return false
}

func preserveJSONValueTypes(value, normalized any) any {
	switch value := value.(type) {
	case float64, float32, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, uintptr:
		if nonFiniteNumber(value) {
			// JSON wrote it as null; structuredClone keeps the infinity or NaN, and so does the copy.
			if normalized == nil {
				return value
			}
			return normalized
		}
		// A custom marshaler can mutate a sibling after JSON captured it. Restore a native number's type only when its value still matches that captured value.
		if number, ok := normalized.(json.Number); ok {
			if encoded, err := json.Marshal(value); err == nil && string(encoded) == string(number) {
				return value
			}
		}
		return normalized
	case json.RawMessage:
		// Raw JSON is a value whose members keep the order it was written in, as JSON.parse keeps them; decoding it into a map would sort them. normalizeJSONValue has already proved it valid.
		if len(value) == 0 {
			return nil
		}
		var compact bytes.Buffer
		if err := json.Compact(&compact, value); err != nil {
			return normalized
		}
		return json.RawMessage(compact.Bytes())
	case JsonObject:
		return preserveJSONValueTypes(map[string]any(value), normalized)
	case map[string]any:
		if value == nil && normalized == nil {
			return value
		}
		copy, ok := normalized.(map[string]any)
		if !ok {
			return normalized
		}
		// Invalid UTF-8 keys can collide after JSON replacement. Keep the normalizer's key and last-value result rather than restoring a different original entry.
		for key := range value {
			if !utf8.ValidString(key) {
				return normalized
			}
		}
		for key, item := range copy {
			if original, exists := value[key]; exists {
				copy[key] = preserveJSONValueTypes(original, item)
			}
		}
		return copy
	case []any:
		if value == nil && normalized == nil {
			return value
		}
		copy, ok := normalized.([]any)
		if !ok {
			return normalized
		}
		{
			port120N1 := compat.Min(len(value), len(copy))
			for port120I2 := port120N1; port120I2 > 0; port120I2-- {
				i := port120N1 - port120I2
				copy[i] = preserveJSONValueTypes(value[i], copy[i])
			}
		}

		return copy
	default:
		return normalized
	}
}

// systemMessageOf reads a transcript entry as a system message. The replay helpers read only entries whose role is "system" (transcript.ts:35-37), so an entry of any other role, including an application-defined one, is skipped.
func systemMessageOf[M RoleMessage](entry M) (SystemMessage, bool) {
	// Boxing a message struct in an interface copies it to the heap, and a replay walks every message of the transcript on every turn: a struct entry whose role is not "system" is skipped before it is boxed. A pointer-sized entry boxes without a copy, and an interface entry (Message) is already boxed; either may be nil or hold a nil *SystemMessage, which the switch below skips, so neither calls MessageRole.
	if unsafe.Sizeof(entry) > unsafe.Sizeof(uintptr(0)) && reflect.TypeOf((*M)(nil)).Elem().Kind() != reflect.Interface && entry.MessageRole() != "system" {
		return SystemMessage{}, false
	}
	switch message := any(entry).(type) {
	case SystemMessage:
		return message, true
	case *SystemMessage:
		if message != nil {
			return *message, true
		}
	case interface{ AsSystemMessage() (SystemMessage, bool) }:
		// An app message type that wraps a system message (agent.AgentMessage) says so; Pi reads its role property alone.
		return message.AsSystemMessage()
	}
	return SystemMessage{}, false
}

// trimJSWhitespace matches String.prototype.trim: ECMAScript includes BOM but excludes NEL.
func trimJSWhitespace(value string) string { return jsstring.Trim(value) }

const errorToolImagePlaceholder = "(image attached after the tool results)"

// SplitErrorToolResult is an error tool result split into a text-only result and the images to send after the tool
// results (transform-messages.ts SplitErrorToolResult).
type SplitErrorToolResult struct {
	// Content is the result content with each run of images replaced by a note.
	Content []TextContent
	// Caption is the text naming the tool call, to send before Images.
	Caption string
	Images  []ImageContent
}

// SplitErrorToolResultImages splits the images out of an error tool result, for APIs that reject images in error
// results (Anthropic, and Claude on Bedrock). Send Content as the tool result and the caption and images after all tool
// results of the turn, in the same user message. It returns nil for a result that needs no split (Pi #10794,
// transform-messages.ts splitErrorToolResultImages).
func SplitErrorToolResultImages(message ToolResultMessage) *SplitErrorToolResult {
	if !message.IsError {
		return nil
	}
	var images []ImageContent
	for _, block := range message.Content {
		if image, ok := block.(ImageContent); ok {
			images = append(images, image)
		}
	}
	if len(images) == 0 {
		return nil
	}
	return &SplitErrorToolResult{
		Content: replaceImagesWithPlaceholder(message.Content, errorToolImagePlaceholder),
		Caption: "Images from the error result of tool call " + message.ToolCallID + " (" + message.ToolName + "):",
		Images:  images,
	}
}

func replaceImagesWithPlaceholder[T ContentBlock](content []T, placeholder string) []TextContent {
	result := make([]TextContent, 0, len(content))
	previousWasPlaceholder := false
	for _, value := range content {
		switch block := any(value).(type) {
		case ImageContent:
			if !previousWasPlaceholder {
				result = append(result, TextContent{Text: placeholder})
			}
			previousWasPlaceholder = true
		case TextContent:
			result = append(result, block)
			previousWasPlaceholder = block.Text == placeholder
		}
	}
	return result
}

// textBlocksOnly reports whether replaceImagesWithPlaceholder would return content's blocks unchanged: the slice exists and holds only text. A nil slice still becomes an empty one.
func textBlocksOnly[T ContentBlock](content []T) bool {
	if content == nil {
		return false
	}
	for _, value := range content {
		if _, ok := any(value).(TextContent); !ok {
			return false
		}
	}
	return true
}

// sameModelBlocksUnchanged reports whether the transformation below keeps every block of a same-model assistant message as it is: text, tool calls, and thinking that is redacted, signed or non-blank. The message then keeps the interface value it arrived as.
func sameModelBlocksUnchanged(content []AssistantContentBlock) bool {
	if content == nil {
		return false
	}
	for _, value := range content {
		switch block := value.(type) {
		case TextContent, ToolCall:
		case ThinkingContent:
			if !block.Redacted && block.ThinkingSignature == "" && trimJSWhitespace(block.Thinking) == "" {
				return false
			}
		default:
			return false
		}
	}
	return true
}

// TransformMessages prepares history for a target provider without changing retained messages. It preserves valid same-model signatures, drops another model's thinking, normalizes foreign content and paired IDs, drops incomplete assistant turns, and closes unanswered tool calls before the next turn while holding intervening system updates.
func TransformMessages(messages []Message, model *Model, normalizeToolCallId func(string, *Model, AssistantMessage) string) []Message {
	transformed := make([]Message, 0, len(messages))
	toolCallIdMap := make(map[string]string)
	supportsImages := slices.Contains(model.Input, "image")
	for _, value := range messages {
		switch message := value.(type) {
		case SystemMessage:
			if message.Content != nil {
				transformed = append(transformed, value)
				continue
			}
			message.Content = SystemTextBlocks{}
			transformed = append(transformed, message)
		case UserMessage:
			// A message that needs no change keeps the interface value it arrived as; boxing the copy would allocate it again.
			if blocks, isBlocks := message.Content.(UserContentBlocks); message.Content != nil && (supportsImages || !isBlocks || textBlocksOnly(blocks)) {
				transformed = append(transformed, value)
				continue
			}
			if message.Content == nil {
				message.Content = UserContentBlocks{}
			}
			if content, ok := message.Content.(UserContentBlocks); ok && !supportsImages {
				blocks := replaceImagesWithPlaceholder(content, "(image omitted: model does not support images)")
				result := make(UserContentBlocks, len(blocks))
				for i, block := range blocks {
					result[i] = block
				}
				message.Content = result
			}
			transformed = append(transformed, message)
		case ToolResultMessage:
			if id := toolCallIdMap[message.ToolCallID]; (supportsImages && message.Content != nil || textBlocksOnly(message.Content)) && (id == "" || id == message.ToolCallID) {
				transformed = append(transformed, value)
				continue
			}
			if message.Content == nil {
				message.Content = []ToolResultMessageContent{}
			}
			if !supportsImages {
				blocks := replaceImagesWithPlaceholder(message.Content, "(tool image omitted: model does not support images)")
				result := make([]ToolResultMessageContent, len(blocks))
				for i, block := range blocks {
					result[i] = block
				}
				message.Content = result
			}
			if id := toolCallIdMap[message.ToolCallID]; id != "" && id != message.ToolCallID {
				message.ToolCallID = id
			}
			transformed = append(transformed, message)
		case AssistantMessage:
			sameModel := message.Provider == model.ProviderMeta.ProviderID && message.API == model.ProviderMeta.API && message.Model == model.ID
			if sameModel && sameModelBlocksUnchanged(message.Content) {
				transformed = append(transformed, value)
				continue
			}
			blocks := make([]AssistantContentBlock, 0, len(message.Content))
			for _, value := range message.Content {
				switch block := value.(type) {
				case ThinkingContent:
					// Another model's thinking is dropped: signatures and encrypted reasoning only work for the model that produced them, and
					// readable thinking sent as text makes the new model treat it as part of its reply (transform-messages.ts:129-137, Pi #11000).
					// Redacted and signed thinking of the same model stays even when its text is empty (encrypted reasoning).
					switch {
					case !sameModel:
					case block.Redacted || block.ThinkingSignature != "":
						blocks = append(blocks, block)
					case trimJSWhitespace(block.Thinking) == "":
					default:
						blocks = append(blocks, block)
					}
				case TextContent:
					if !sameModel {
						block.TextSignature = ""
					}
					blocks = append(blocks, block)
				case ToolCall:
					if !sameModel {
						block.ThoughtSignature = ""
						if normalizeToolCallId != nil {
							id := normalizeToolCallId(block.ID, model, message)
							if id != block.ID {
								toolCallIdMap[block.ID] = id
								block.ID = id
							}
						}
					}
					blocks = append(blocks, block)
				}
			}
			message.Content = blocks
			transformed = append(transformed, message)
		}
	}
	return prepareProviderToolFlow(TranscriptContext{messages: transformed}).messages
}

// Ports packages/ai/src/utils/text.ts

// ContentText extracts text blocks in order and joins them with a newline, or the supplied separator. String content passes through unchanged.
func ContentText[T string | UserText | SystemText | []AssistantContentBlock | []ToolResultMessageContent | UserContentBlocks | SystemTextBlocks | ContentBlocks](content T, separator ...string) string {
	sep := "\n"
	if len(separator) != 0 {
		sep = separator[0]
	}
	switch value := any(content).(type) {
	case string:
		return value
	case UserText:
		return string(value)
	case SystemText:
		return string(value)
	case []AssistantContentBlock:
		return contentBlocksText(value, sep)
	case []ToolResultMessageContent:
		return contentBlocksText(value, sep)
	case UserContentBlocks:
		return contentBlocksText(value, sep)
	case SystemTextBlocks:
		return contentBlocksText(value, sep)
	case ContentBlocks:
		return contentBlocksText(value, sep)
	}
	panic("unreachable content type")
}

func contentBlocksText[T interface{ contentType() string }](blocks []T, separator string) string {
	var out strings.Builder
	first := true
	for _, block := range blocks {
		text, ok := any(block).(TextContent)
		if !ok {
			continue
		}
		if !first {
			out.WriteString(separator)
		}
		out.WriteString(text.Text)
		first = false
	}
	return out.String()
}

// Ports packages/ai/src/utils/sanitize-unicode.ts

// sanitizeSurrogates removes unpaired UTF-16 code units carried as WTF-8 in a Go string. Valid UTF-8 stays unchanged; paired WTF-8 code units become their Unicode scalar.
func sanitizeSurrogates(s string) string {
	//portlint:allow utf16units requestSpliceMinBytes is the Go-only request-string cache's threshold in bytes (request_body_splice.go:21), not a JS length
	if len(s) >= requestSpliceMinBytes && requestStrings != nil {
		// The request cache holds only valid UTF-8 strings, which have no surrogate to remove: a conversation's large strings come back with every request and are not scanned again.
		if _, held := requestStrings.known(s); held {
			return s
		}
	}
	first := strings.IndexByte(s, 0xed)
	for first >= 0 {
		if _, ok := wtf8SurrogateAt(s, first); ok {
			break
		}
		next := strings.IndexByte(s[first+1:], 0xed)
		if next < 0 {
			return s
		}
		first += next + 1
	}
	if first < 0 {
		return s
	}
	var out strings.Builder
	out.Grow(len(s))
	out.WriteString(s[:first])
	for i := first; i < len(s); {
		unit, ok := wtf8SurrogateAt(s, i)
		if !ok {
			out.WriteByte(s[i])
			i++
			continue
		}
		if unit < 0xdc00 {
			if low, ok := wtf8SurrogateAt(s, i+3); ok && low >= 0xdc00 {
				out.WriteRune(utf16.DecodeRune(unit, low))
				i += 6
				continue
			}
		}
		i += 3
	}
	return out.String()
}

func wtf8SurrogateAt(s string, i int) (rune, bool) {
	if i+2 >= len(s) || s[i] != 0xed || s[i+1] < 0xa0 || s[i+1] > 0xbf || s[i+2]&0xc0 != 0x80 {
		return 0, false
	}
	return 0xd000 | rune(s[i+1]&0x3f)<<6 | rune(s[i+2]&0x3f), true
}
