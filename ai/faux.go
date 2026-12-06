package ai

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	port120iter "github.com/MichaelKinsy/PiG/internal/stdlib/iter"
	"github.com/MichaelKinsy/PiG/internal/stdlib/randv2"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
	"unsafe"
)

const (
	fauxDefaultAPI          = "faux"
	fauxDefaultProvider     = "faux"
	fauxDefaultModelID      = "faux-1"
	fauxDefaultMinTokenSize = 3
	fauxDefaultMaxTokenSize = 5
)

// FauxContentBlockType is the "type" of a FauxContentBlock: the closed union of TextContent | ThinkingContent | ToolCall types (faux.ts FauxContentBlock).
type FauxContentBlockType string

// The FauxContentBlock types.
const (
	FauxContentText     FauxContentBlockType = "text"
	FauxContentThinking FauxContentBlockType = "thinking"
	FauxContentToolCall FauxContentBlockType = "toolCall"
)

type FauxContentBlock struct {
	Type FauxContentBlockType `json:"type"`
	Text string               `json:"text,omitempty"`
	// TextSignature is the optional TextContent member of a text block (types.ts TextContent.textSignature). Like the optional ToolCall members, only the final message keeps it.
	TextSignature string `json:"textSignature,omitempty"`
	Thinking      string `json:"thinking,omitempty"`
	// ThinkingSignature and Redacted are the optional ThinkingContent members of a thinking block (types.ts ThinkingContent). Only the final message keeps them.
	ThinkingSignature string         `json:"thinkingSignature,omitempty"`
	Redacted          bool           `json:"redacted,omitempty"`
	ID                string         `json:"id,omitempty"`
	Name              string         `json:"name,omitempty"`
	Arguments         map[string]any `json:"arguments,omitempty"`
	// ThoughtSignature and Namespace are the optional ToolCall members of a toolCall block (types.ts ToolCall). The stream carries them on the toolcall_end event and the final message, as faux.ts does; the partial message of the events keeps only id, name and arguments.
	ThoughtSignature string `json:"thoughtSignature,omitempty"`
	Namespace        string `json:"namespace,omitempty"`
	// ArgumentsError is the optional ToolCall member Pi 87f9a364 adds: why the final arguments text did not parse.
	ArgumentsError string `json:"argumentsError,omitempty"`
}

func FauxText(text string) FauxContentBlock {
	return FauxContentBlock{Type: FauxContentText, Text: text}
}
func FauxThinking(thinking string) FauxContentBlock {
	return FauxContentBlock{Type: FauxContentThinking, Thinking: thinking}
}

// FauxToolCallOptions are the options of faux.ts fauxToolCall.
type FauxToolCallOptions struct {
	// ID names the tool call; empty draws a random "tool:..." id.
	ID string
}

// FauxToolCall is faux.ts fauxToolCall(name, arguments, options = {}).
func FauxToolCall(name string, args map[string]any, options *FauxToolCallOptions) FauxContentBlock {
	id := ""
	if options != nil {
		id = options.ID
	}
	if id == "" {
		id = fauxRandomID("tool")
	}
	return FauxContentBlock{Type: FauxContentToolCall, ID: id, Name: name, Arguments: args}
}

// fauxRandomID is faux.ts randomId: `${prefix}:${Date.now()}:${Math.random().toString(36).slice(2)}`.
func fauxRandomID(prefix string) string {
	return fmt.Sprintf("%s:%d:%s", prefix, time.Now().UnixMilli(), strconv.FormatUint(rand.Uint64N(1<<52), 36))
}

// FauxAssistantMessageOptions are the options of faux.ts fauxAssistantMessage.
type FauxAssistantMessageOptions struct {
	StopReason   string
	Deferred     *DeferredHandle
	ErrorMessage string
	ResponseID   string
	Timestamp    *int64
}

// FauxAssistantContent is the `string | FauxContentBlock | FauxContentBlock[]` content of faux.ts fauxAssistantMessage: a [FauxContentString] becomes one text block, a
// [FauxContentBlock] one block and [FauxContentBlocks] the blocks as given. A nil content is no blocks.
type FauxAssistantContent interface {
	fauxBlocks() []FauxContentBlock
}

// FauxContentString is the string form of fauxAssistantMessage's content: one text block.
type FauxContentString string

// FauxContentBlocks is the array form of fauxAssistantMessage's content.
type FauxContentBlocks []FauxContentBlock

func (c FauxContentString) fauxBlocks() []FauxContentBlock {
	return []FauxContentBlock{FauxText(string(c))}
}
func (b FauxContentBlock) fauxBlocks() []FauxContentBlock  { return []FauxContentBlock{b} }
func (b FauxContentBlocks) fauxBlocks() []FauxContentBlock { return b }

// FauxAssistantMessage is faux.ts fauxAssistantMessage: a scripted response with the given content blocks, a "stop"
// stop reason unless options say otherwise, and the creation time as its timestamp unless options supply one.
func FauxAssistantMessage(content FauxAssistantContent, options FauxAssistantMessageOptions) AssistantMessage {
	stopReason := options.StopReason
	// upstream: packages/ai/src/providers/faux.ts:fauxAssistantMessage
	if stopReason == "" {
		stopReason = "stop"
	}
	timestamp := options.Timestamp
	if timestamp == nil {
		timestamp = compat.Ptr(time.Now().UnixMilli())
	}
	var blocks []FauxContentBlock
	if content != nil {
		blocks = content.fauxBlocks()
	}
	return FauxResponse{API: fauxDefaultAPI, Provider: fauxDefaultProvider, Model: fauxDefaultModelID, Content: blocks, StopReason: stopReason, Deferred: options.Deferred, ErrorMessage: options.ErrorMessage, ResponseID: options.ResponseID, Timestamp: timestamp}.AssistantMessage()
}

// AssistantMessage is the AssistantMessage a scripted FauxResponse stands for, the value faux.ts factories and fauxAssistantMessage return. A response without a timestamp takes the creation time, as
// fauxAssistantMessage does.
func (r FauxResponse) AssistantMessage() AssistantMessage {
	//portlint:allow clock faux.ts:99 fauxAssistantMessage `timestamp: options.timestamp ?? Date.now()`; FauxResponse.Timestamp is the injectable value
	timestamp := time.Now().UnixMilli()
	if r.Timestamp != nil {
		timestamp = *r.Timestamp
	}
	message := AssistantMessage{
		API: r.API, Provider: r.Provider, Model: r.Model, Usage: r.Usage, Deferred: cloneDeferredHandle(r.Deferred), Timestamp: timestamp,
		StopReason: StopReason(r.StopReason), ErrorMessage: r.ErrorMessage, ErrorBeforeTimestamp: true, ResponseID: r.ResponseID, ResponseModel: r.ResponseModel,
		ProviderThinkingLevel: r.ProviderThinkingLevel, ThinkingLevel: r.ThinkingLevel, Diagnostics: cloneDiagnostics(r.Diagnostics),
		RawStopReason: r.RawStopReason, DurationMs: cloneInt64Pointer(r.DurationMs),
		Content: make([]AssistantContentBlock, 0, len(r.Content)),
	}
	if r.EndTurn != nil {
		message.EndTurn = compat.Ptr(*r.EndTurn)
	}
	for _, block := range r.Content {
		switch block.Type {
		case FauxContentText:
			message.Content = append(message.Content, TextContent{Text: block.Text, TextSignature: block.TextSignature})
		case FauxContentThinking:
			message.Content = append(message.Content, ThinkingContent{Thinking: block.Thinking, ThinkingSignature: block.ThinkingSignature, Redacted: block.Redacted})
		case FauxContentToolCall:
			message.Content = append(message.Content, ToolCall{ID: block.ID, Name: block.Name, Arguments: block.Arguments, ThoughtSignature: block.ThoughtSignature, Namespace: block.Namespace, ArgumentsError: block.ArgumentsError})
		}
	}
	return message
}

// FauxResponse is the scripted AssistantMessage of faux.ts: a FauxResponseStep that carries one response. API, Provider, Model and Usage are the
// message's own members; the provider replaces them on every message it streams (faux.ts cloneMessage and withUsageEstimate), so a scripted value
// never reaches a caller.
type FauxResponse struct {
	API      API
	Provider string
	Model    string
	Usage    Usage
	Deferred *DeferredHandle
	usage    *Usage
	// Timestamp supplies the response's Unix-millisecond timestamp; nil keeps the provider clock.
	Timestamp    *int64
	Content      []FauxContentBlock
	StopReason   string
	ErrorMessage string
	ResponseID   string
	// The scripted message keeps these members on every partial and on the final message (faux.ts:282-291 overwrites only api, provider, model, timestamp and usage).
	ResponseModel         string
	ProviderThinkingLevel string
	ThinkingLevel         ModelThinkingLevel
	Diagnostics           []AssistantMessageDiagnostic
	RawStopReason         string
	EndTurn               *bool
	// DurationMs is the scripted message's durationMs; the event stream measures it only when the message has none (event-stream.ts:127).
	DurationMs *int64
}

// FauxProviderState is the live state of a faux provider (faux.ts FauxProviderState). A factory receives it while
// other streams run, so every member is read through a method that is safe across concurrent factories.
type FauxProviderState struct {
	callCount          atomic.Int64
	deferredFetchCount atomic.Int64
	mu                 sync.Mutex
	cancelledDeferred  []DeferredHandle
}

// CallCount is the number of streams started on the provider (faux.ts FauxProviderState.callCount).
func (s *FauxProviderState) CallCount() int { return int(s.callCount.Load()) }

// DeferredFetchCount is the number of deferred fetches started on the provider (faux.ts FauxProviderState.deferredFetchCount).
func (s *FauxProviderState) DeferredFetchCount() int { return int(s.deferredFetchCount.Load()) }

// CancelledDeferred returns copies of the handles passed to the provider's cancelDeferred, in call order
// (faux.ts FauxProviderState.cancelledDeferred).
func (s *FauxProviderState) CancelledDeferred() []DeferredHandle {
	s.mu.Lock()
	defer s.mu.Unlock()
	result := make([]DeferredHandle, len(s.cancelledDeferred))
	for i := range s.cancelledDeferred {
		result[i] = *cloneDeferredHandle(&s.cancelledDeferred[i])
	}
	return result
}

func (s *FauxProviderState) recordCancelledDeferred(handle DeferredHandle) {
	s.mu.Lock()
	s.cancelledDeferred = append(s.cancelledDeferred, *cloneDeferredHandle(&handle))
	s.mu.Unlock()
}

// FauxResponseFactory is awaited by its stream; a returned error terminates that stream before generation.
type FauxResponseFactory func(TranscriptContext, StreamOptions, *FauxProviderState, *Model) (AssistantMessage, error)

// FauxResponseStep is faux.ts FauxResponseStep, `AssistantMessage | FauxResponseFactory`: a scripted AssistantMessage (an ai.AssistantMessage or the
// FauxResponse that fauxAssistantMessage builds) or a FauxResponseFactory.
type FauxResponseStep interface {
	fauxResponseStep()
}

func (FauxResponse) fauxResponseStep()        {}
func (AssistantMessage) fauxResponseStep()    {}
func (FauxResponseFactory) fauxResponseStep() {}

// FauxStaticStep is the step for a scripted response.
func FauxStaticStep(response FauxResponse) FauxResponseStep { return response }

// FauxFactoryStep is the step for a function literal, which has no FauxResponseFactory methods until it is converted.
func FauxFactoryStep(factory FauxResponseFactory) FauxResponseStep { return factory }

// fauxResponseFromMessage is the scripted response an AssistantMessage step stands for: its content blocks and every member the stream keeps.
func fauxResponseFromMessage(message AssistantMessage) FauxResponse {
	response := FauxResponse{
		API: message.API, Provider: message.Provider, Model: message.Model, Usage: message.Usage,
		Deferred: message.Deferred, Timestamp: compat.Ptr(message.Timestamp), StopReason: string(message.StopReason), ErrorMessage: message.ErrorMessage, ResponseID: message.ResponseID,
		ResponseModel: message.ResponseModel, ProviderThinkingLevel: message.ProviderThinkingLevel, ThinkingLevel: message.ThinkingLevel,
		Diagnostics: message.Diagnostics, RawStopReason: message.RawStopReason, EndTurn: message.EndTurn, DurationMs: cloneInt64Pointer(message.DurationMs),
		Content: make([]FauxContentBlock, 0, len(message.Content)),
	}
	for _, block := range message.Content {
		switch block := block.(type) {
		case TextContent:
			response.Content = append(response.Content, FauxContentBlock{Type: FauxContentText, Text: block.Text, TextSignature: block.TextSignature})
		case ThinkingContent:
			response.Content = append(response.Content, FauxContentBlock{Type: FauxContentThinking, Thinking: block.Thinking, ThinkingSignature: block.ThinkingSignature, Redacted: block.Redacted})
		case ToolCall:
			response.Content = append(response.Content, FauxContentBlock{Type: FauxContentToolCall, ID: block.ID, Name: block.Name, Arguments: block.Arguments, ThoughtSignature: block.ThoughtSignature, Namespace: block.Namespace, ArgumentsError: block.ArgumentsError})
		}
	}
	return response
}

type FauxModelDefinition struct {
	ID        string
	Name      string
	Reasoning bool
	Input     []string
	// InputLimits mirrors upstream FauxModelDefinition.inputLimits.
	InputLimits *ModelInputLimits
	// Cost is the per-million-token price; nil is a free model. Its Tiers are ignored (upstream's cost has none).
	Cost          *ModelCost
	ContextWindow int
	MaxTokens     int
}

type FauxConfig struct {
	Deferred        *FauxDeferredConfig
	API             API
	ProviderID      string
	Model           string
	Models          []FauxModelDefinition
	TokensPerSecond int
	// TokenSize is faux.ts RegisterFauxProviderOptions.tokenSize: the streamed chunk size range in tokens. A nil bound takes the default (3, 5).
	TokenSize *FauxTokenSize
}

// FauxTokenSize is the faux.ts tokenSize option {min?, max?}. A nil Min or Max is absent (the TypeScript `??` default), so a set 0 is not the default.
type FauxTokenSize struct {
	Min *int
	Max *int
}

// RegisterFauxProviderOptions is faux.ts RegisterFauxProviderOptions: the options NewFauxProvider takes.
type RegisterFauxProviderOptions = FauxConfig

// FauxProviderHandle is faux.ts FauxProviderHandle: the registered faux provider with its models and shared response queue.
type FauxProviderHandle struct {
	cfg          FauxConfig
	minTokenSize int
	maxTokenSize int
	mu           sync.Mutex
	responses    []FauxResponseStep
	state        FauxProviderState
	models       []*Model
	promptCache  map[string]*fauxPrompt
	afterPush    func()
	unregistered bool
	// sourceID is the registry source id RegisterFauxProvider registered the handle's API under; empty for a handle NewFauxProvider returned.
	sourceID          string
	definition        *ModelsProvider
	deferredResponses map[string]*fauxDeferredResponse
}

// FauxProviderRegistration is faux.ts FauxProviderRegistration: the handle plus unregister, which [FauxProviderHandle.Unregister] is.
type FauxProviderRegistration = FauxProviderHandle

type fauxModelProvider struct {
	owner *FauxProviderHandle
	model *Model
}

func (p *fauxModelProvider) ID() string   { return p.owner.ID() }
func (p *fauxModelProvider) Close() error { return nil }
func (p *fauxModelProvider) Stream(ctx context.Context, request TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return p.owner.streamModel(ctx, p.model, request, options)
}

// RegisterFauxProvider is compat.ts registerFauxProvider: it creates the faux provider (createFauxCore) and registers its API in the global API registry under a
// generated `faux-provider-<id>` source id, so [Stream] and [StreamSimple] reach it for a model of its API. Unregister removes the registry entry.
func RegisterFauxProvider(options ...RegisterFauxProviderOptions) *FauxProviderRegistration {
	var cfg RegisterFauxProviderOptions
	if len(options) > 0 {
		cfg = options[0]
	}
	handle := CreateFauxCore(cfg).handle
	suffix := strconv.FormatUint(rand.Uint64N(1<<52), 36)
	handle.sourceID = "faux-provider-" + suffix[:compat.Min(len(suffix), 8)]
	RegisterAPIProvider(APIProvider{API: handle.cfg.API, Stream: handle.streamModel, StreamSimple: handle.streamModel}, handle.sourceID)
	return handle
}

// NewFauxProvider creates a deterministic response source with a shared queue and per-session cache simulation.
func NewFauxProvider(cfg FauxConfig) *FauxProviderHandle {
	if cfg.API == "" {
		cfg.API = API(fauxRandomID(fauxDefaultAPI))
	}
	if cfg.ProviderID == "" {
		cfg.ProviderID = fauxDefaultProvider
	}
	if cfg.Model == "" {
		cfg.Model = fauxDefaultModelID
	}
	// faux.ts createFauxCore: minTokenSize = max(1, min(tokenSize?.min ?? DEFAULT_MIN, tokenSize?.max ?? DEFAULT_MAX)); maxTokenSize = max(minTokenSize, tokenSize?.max ?? DEFAULT_MAX).
	tokenSize := cfg.TokenSize
	if tokenSize == nil {
		tokenSize = &FauxTokenSize{}
	}
	tokenSizeMax := fauxDefaultMaxTokenSize
	if tokenSize.Max != nil {
		tokenSizeMax = *tokenSize.Max
	}
	tokenSizeMin := fauxDefaultMinTokenSize
	if tokenSize.Min != nil {
		tokenSizeMin = *tokenSize.Min
	}
	minTokenSize := compat.Max(1, compat.Min(tokenSizeMin, tokenSizeMax))
	maxTokenSize := compat.Max(minTokenSize, tokenSizeMax)
	p := &FauxProviderHandle{cfg: cfg, minTokenSize: minTokenSize, maxTokenSize: maxTokenSize, promptCache: map[string]*fauxPrompt{}, deferredResponses: map[string]*fauxDeferredResponse{}}
	definitions := cfg.Models
	if len(definitions) == 0 {
		definitions = []FauxModelDefinition{{ID: cfg.Model, Name: "Faux Model"}}
	}
	for _, definition := range definitions {
		name := definition.Name
		if name == "" {
			name = definition.ID
		}
		input := definition.Input
		if input == nil {
			input = []string{"text", "image"}
		}
		window, tokens := definition.ContextWindow, definition.MaxTokens
		if window == 0 {
			window = 128000
		}
		if tokens == 0 {
			tokens = 16384
		}
		model := &Model{ID: definition.ID, DisplayName: name, Input: slices.Clone(input), Capabilities: ModelCapabilities{ContextWindow: window, MaxOutputTokens: tokens, SupportsImages: slices.Contains(input, "image"), SupportsToolUse: true}, ProviderMeta: ProviderMetadata{ProviderID: cfg.ProviderID, API: cfg.API, Reasoning: definition.Reasoning, BaseURL: "http://localhost:0"}, InputLimits: definition.InputLimits}
		if cost := definition.Cost; cost != nil {
			model.Capabilities.InputCostPer1M, model.Capabilities.OutputCostPer1M = cost.Input, cost.Output
			model.Capabilities.CacheReadCostPer1M, model.Capabilities.CacheWriteCostPer1M = cost.CacheRead, cost.CacheWrite
		}
		if definition.Reasoning {
			model.Capabilities.MaxThinking = ThinkingLevelHigh
		}
		model.Provider = &fauxModelProvider{owner: p, model: model}
		p.models = append(p.models, model)
	}
	p.definition = p.makeDefinition()
	return p
}
func (p *FauxProviderHandle) ID() string { return p.cfg.ProviderID }

// API is the API name every model of the handle carries (faux.ts FauxProviderHandle.api): the requested one, else "faux:<time>:<random>".
func (p *FauxProviderHandle) API() API { return p.cfg.API }

// State is the live call counters of the provider (faux.ts FauxProviderHandle.state).
func (p *FauxProviderHandle) State() *FauxProviderState { return &p.state }

func (p *FauxProviderHandle) Close() error     { return nil }
func (p *FauxProviderHandle) Models() []*Model { return slices.Clone(p.models) }

// GetModel returns a canonical model with its provider identity, or nil for an unknown ID.
func (p *FauxProviderHandle) GetModel(id ...string) *Model {
	if len(id) == 0 || id[0] == "" {
		return p.models[0]
	}
	for _, model := range p.models {
		if model.ID == id[0] {
			return model
		}
	}
	return nil
}
func (p *FauxProviderHandle) Unregister() {
	p.mu.Lock()
	p.unregistered = true
	sourceID := p.sourceID
	p.mu.Unlock()
	if sourceID != "" {
		UnregisterAPIProviders(sourceID)
	}
}
func (p *FauxProviderHandle) SetResponses(responses []FauxResponseStep) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.responses = slices.Clone(responses)
}
func (p *FauxProviderHandle) AppendResponses(responses []FauxResponseStep) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.responses = append(p.responses, responses...)
}
func (p *FauxProviderHandle) PendingResponseCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.responses)
}
func (p *FauxProviderHandle) CallCount() int { return p.state.CallCount() }
func (p *FauxProviderHandle) Stream(ctx context.Context, request TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return p.streamModel(ctx, p.models[0], request, options)
}

func (p *FauxProviderHandle) streamModel(ctx context.Context, model *Model, request TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	if err := validateProviderRequest(ctx, request); err != nil {
		return nil, fmt.Errorf("faux: invalid transcript: %w", err)
	}
	p.mu.Lock()
	if p.unregistered {
		p.mu.Unlock()
		return nil, fmt.Errorf("No API provider registered for api: %s", p.cfg.API)
	}
	var step *FauxResponseStep
	if len(p.responses) > 0 {
		value := p.responses[0]
		p.responses = p.responses[1:]
		step = &value
	}
	p.state.callCount.Add(1)
	p.mu.Unlock()
	return p.streamStep(ctx, model, request, options, step)
}

// streamStep ports faux.ts:stream. Pi creates the stream, then runs the response body from `queueMicrotask(async () => ...)`:
// the turn is reserved here, in the same reaction position, and every await below is one turn suspension in the same order.
func (p *FauxProviderHandle) streamStep(ctx context.Context, model *Model, request TranscriptContext, options StreamOptions, step *FauxResponseStep) (*AssistantMessageEventStream, error) {
	builder := newObservedProviderBuilder(ctx, p.cfg.API, p.cfg.ProviderID, model.ID)
	// streamWithDeltas spreads each partial envelope; its content arrays are replaced when a new block begins.
	builder.partialCopy = (*AssistantMessage).ShallowCopy
	builder.afterPush = p.afterPush
	turn := builder.stream.executor.newTurn()
	go turn.run(func(turn *continuationTurn) {
		defer builder.produceUnder(turn)()
		// faux.ts:stream `await streamOptions?.onResponse?.(...)`. The handler's own asynchronous work is a separate scoped wait.
		var hookErr error
		if options.OnResponse != nil {
			hookErr = options.OnResponse(ctx, ProviderResponse{Status: 200, Headers: map[string]string{}}, model)
		}
		suspendContinuation(turn)
		if hookErr != nil {
			builder.failFaux(StopReasonError, hookErr)
			return
		}
		if step == nil {
			builder.setUsage(p.estimateUsage(request, options, nil))
			builder.failFaux(StopReasonError, errors.New("No more faux responses queued"))
			return
		}
		if options.Deferred != nil && (options.Deferred.Enabled || options.Deferred.Object) {
			handle := p.submitDeferred(model, request, options, *step)
			builder.partial.Deferred = &handle
			p.streamWithDeltas(turn, ctx, builder, FauxResponse{StopReason: string(StopReasonDeferred), Deferred: &handle, usage: &Usage{}})
			return
		}
		response, err := p.resolveResponse(turn, *step, request, options, model)
		if err != nil {
			builder.failFaux(StopReasonError, err)
			return
		}
		p.streamWithDeltas(turn, ctx, builder, response)
	})
	return builder.stream, nil
}

// produceUnder makes turn the stream's producer, so pushes publish live cells whose fields the consumer's tick materializes: faux.ts pushes `{...partial}` copies that share the block objects it keeps mutating.
func (builder *assistantStreamBuilder) produceUnder(turn *continuationTurn) (release func()) {
	builder.managed = true
	builder.turn = turn
	stream := builder.stream
	stream.mu.Lock()
	stream.producer = turn
	stream.mu.Unlock()
	return func() {
		stream.mu.Lock()
		stream.producer = nil
		stream.mu.Unlock()
		builder.turn = nil
	}
}

// resolveResponse ports faux.ts:resolveResponse and its caller's `await resolveResponse(...)`. A static step returns an already resolved promise (one reaction); a factory adds the `await step(...)` inside the async function (a second).
func (p *FauxProviderHandle) resolveResponse(turn *continuationTurn, step FauxResponseStep, request TranscriptContext, options StreamOptions, model *Model) (FauxResponse, error) {
	var response FauxResponse
	var err error
	switch step := step.(type) {
	case FauxResponse:
		response = step
	case AssistantMessage:
		response = fauxResponseFromMessage(step)
	case FauxResponseFactory:
		var message AssistantMessage
		message, err = step(request, options, &p.state, model)
		response = fauxResponseFromMessage(message)
		suspendContinuation(turn)
	default:
		err = errors.New("faux response step has neither static nor factory")
	}
	suspendContinuation(turn)
	if err != nil {
		return FauxResponse{}, err
	}
	if response.usage == nil {
		response.usage = p.estimateUsage(request, options, response.Content)
	}
	return response, nil
}

// streamWithDeltas ports faux.ts:streamWithDeltas. Its synchronous prefix pushes start and the first block's start; each chunk waits in scheduleChunk. A thrown error settles the returned promise, so the caller's catch runs one reaction later.
//
//perf:hot
func (p *FauxProviderHandle) streamWithDeltas(turn *continuationTurn, ctx context.Context, builder *assistantStreamBuilder, response FauxResponse) {
	builder.setUsage(response.usage)
	builder.partial.Deferred = cloneDeferredHandle(response.Deferred)
	builder.partial.ErrorMessage = response.ErrorMessage
	// fauxAssistantMessage spreads errorMessage before timestamp, and createAbortedMessage spreads the partial that holds it.
	builder.partial.ErrorBeforeTimestamp = response.ErrorMessage != ""
	builder.setResponseMetadata(response.ResponseID, response.ResponseModel, response.RawStopReason, response.ProviderThinkingLevel, response.EndTurn)
	builder.partial.ThinkingLevel = response.ThinkingLevel
	builder.partial.Diagnostics = cloneDiagnostics(response.Diagnostics)
	builder.partial.DurationMs = cloneInt64Pointer(response.DurationMs)
	if response.Timestamp != nil {
		builder.partial.Timestamp = *response.Timestamp
	}
	if ctx.Err() != nil {
		abortFauxStream(builder)
		return
	}
	builder.start()
	pacer := newFauxPacer(turn.executor, p.cfg.TokensPerSecond)
	// finalToolCalls holds the toolCall blocks whose optional members only the final message keeps: faux.ts pushes `message`, which holds the response blocks, while the partial message holds {type, id, name, arguments}.
	finalToolCalls := map[int]FauxContentBlock{}
	// finalBlocks holds the text and thinking blocks whose optional members (textSignature, thinkingSignature, redacted) only the final message keeps, the same way.
	finalBlocks := map[int]FauxContentBlock{}
	for index, block := range response.Content {
		block := block
		if ctx.Err() != nil {
			abortFauxStream(builder)
			return
		}
		builder.replacements.Content = true
		switch block.Type {
		case "text":
			builder.endThinking()
			builder.endText()
			builder.activeText = builder.textBlockStart()
			textIndex := builder.activeText
			for _, chunk := range splitByTokenSize(block.Text, p.minTokenSize, p.maxTokenSize) {
				pacer.scheduleChunk(turn, chunk)
				if ctx.Err() != nil {
					abortFauxStream(builder)
					return
				}
				builder.textDelta(chunk)
			}
			builder.endText()
			if block.TextSignature != "" {
				finalBlocks[textIndex] = block
			}
		case "thinking":
			builder.endText()
			builder.endThinking()
			builder.activeThinking = builder.thinkingBlockStart()
			thinkingIndex := builder.activeThinking
			for _, chunk := range splitByTokenSize(block.Thinking, p.minTokenSize, p.maxTokenSize) {
				pacer.scheduleChunk(turn, chunk)
				if ctx.Err() != nil {
					abortFauxStream(builder)
					return
				}
				builder.thinkingDelta(chunk, false)
			}
			builder.endThinking()
			if block.ThinkingSignature != "" || block.Redacted {
				finalBlocks[thinkingIndex] = block
			}
		case "toolCall":
			builder.toolCallStart(streamToolCallDelta{index: index, id: block.ID, name: block.Name})
			arguments := SafeJsonStringify(block.Arguments)
			for _, chunk := range splitByTokenSize(arguments, p.minTokenSize, p.maxTokenSize) {
				pacer.scheduleChunk(turn, chunk)
				if ctx.Err() != nil {
					abortFauxStream(builder)
					return
				}
				state := builder.toolCalls[index]
				// Partial arguments come from the same parser real providers use, so consumers see them grow.
				call := builder.partial.Content[state.contentIndex].(ToolCall)
				arguments, order := state.args.Append(chunk)
				builder.showStreamedArguments(state.contentIndex, &call, state.args, arguments, order)
				builder.partial.Content[state.contentIndex] = call
				builder.push(ToolCallDeltaEvent{ContentIndex: state.contentIndex, Delta: chunk, Partial: builder.partial})
			}
			contentIndex := builder.toolCalls[index].contentIndex
			builder.endToolCallWith(index, func(call *ToolCall) {
				call.ThoughtSignature, call.Namespace, call.ArgumentsError = block.ThoughtSignature, block.Namespace, block.ArgumentsError
			})
			if block.ThoughtSignature != "" || block.Namespace != "" || block.ArgumentsError != "" {
				finalToolCalls[contentIndex] = block
			}
		}
	}
	if len(finalToolCalls) > 0 || len(finalBlocks) > 0 {
		builder.replacements.Content = true
	}
	for contentIndex, block := range finalBlocks {
		switch content := builder.partial.Content[contentIndex].(type) {
		case TextContent:
			content.TextSignature = block.TextSignature
			builder.partial.Content[contentIndex] = content
		case ThinkingContent:
			content.ThinkingSignature, content.Redacted = block.ThinkingSignature, block.Redacted
			builder.partial.Content[contentIndex] = content
		}
	}
	for contentIndex, block := range finalToolCalls {
		call := builder.partial.Content[contentIndex].(ToolCall)
		call.ThoughtSignature, call.Namespace, call.ArgumentsError = block.ThoughtSignature, block.Namespace, block.ArgumentsError
		builder.partial.Content[contentIndex] = call
	}
	reason := StopReason(response.StopReason)
	// upstream: packages/ai/src/providers/faux.ts:fauxAssistantMessage
	if reason == "" {
		reason = StopReasonStop
	}
	if reason == StopReasonPending {
		// The `throw` rejects streamWithDeltas' promise; the caller's `await` resumes into its catch one reaction later.
		suspendContinuation(turn)
		builder.partial.Content = []AssistantContentBlock{}
		builder.partial.Usage = Usage{}
		builder.replacements.Content = true
		builder.replacements.Usage = true
		// upstream: faux.ts createErrorMessage stamps the failure with Date.now(), not the scripted response's timestamp.
		//portlint:allow clock createErrorMessage reads Date.now() directly, not the injected clock
		builder.partial.Timestamp = time.Now().UnixMilli()
		builder.failFaux(StopReasonError, errors.New("Faux response ended without a stop reason"))
		return
	}
	if reason == StopReasonError || reason == StopReasonAborted {
		builder.failFaux(reason, errors.New(response.ErrorMessage))
		return
	}
	builder.done(reason, nil, response.ErrorMessage)
}

// Aborting a faux response preserves partial content without emitting block-end events.
func abortFauxStream(builder *assistantStreamBuilder) {
	builder.partial.StopReason = StopReasonAborted
	// createAbortedMessage spreads the partial and then sets errorMessage: a partial without one gets it after its timestamp.
	builder.partial.ErrorBeforeTimestamp = builder.partial.ErrorMessage != ""
	builder.partial.ErrorMessage = "Request was aborted"
	builder.partial.Timestamp = time.Now().UnixMilli()
	builder.push(ErrorEvent{Reason: StopReasonAborted, Error: builder.partial})
}

// fauxPacer is one stream's scheduleChunk: one timer, reset for every chunk, and callbacks bound once, so waiting for a chunk allocates only its promise.
type fauxPacer struct {
	executor        *continuationExecutor
	tokensPerSecond int
	timer           *time.Timer
	// scheduled is the promise the chunk being waited for resolves. Only one chunk is waited for at a time.
	scheduled *continuationPromise[struct{}]
	// fire is fired and resolve is resolveScheduled, bound once.
	fire, resolve func()
}

func newFauxPacer(executor *continuationExecutor, tokensPerSecond int) *fauxPacer {
	pacer := &fauxPacer{executor: executor, tokensPerSecond: tokensPerSecond}
	pacer.fire, pacer.resolve = pacer.fired, pacer.resolveScheduled
	return pacer
}

// scheduleChunk ports faux.ts:scheduleChunk and the `await` on it. Without a rate the promise resolves from `queueMicrotask`, so the await costs the queued resolve and then the resumption. With a rate it is a timer, an external completion.
//
//perf:hot
func (pacer *fauxPacer) scheduleChunk(turn *continuationTurn, chunk string) {
	pacer.scheduled = newContinuationPromise[struct{}](pacer.executor)
	if pacer.tokensPerSecond <= 0 {
		pacer.executor.post(pacer.resolve)
	} else {
		//portlint:allow numbers (n+3)/4 of a non-negative length is Math.ceil(n / 4) (faux.ts:158-159 estimateTokens)
		tokens := (utf16Length(chunk) + 3) / 4
		// Node clamps a timer delay below one millisecond to one (lib/internal/timers.js Timeout constructor).
		//portlint:allow numbers tokens >= 0 and tokensPerSecond > 0 are ints, so the delay is finite and non-negative; faux.ts:352 delayMs = tokens / tokensPerSecond * 1000
		delay := compat.Max(time.Duration(float64(tokens)/float64(pacer.tokensPerSecond)*float64(time.Second)), time.Millisecond)
		if pacer.timer == nil {
			//perf:ok created once per pacer; later chunks re-arm it with Reset
			pacer.timer = time.AfterFunc(delay, pacer.fire)
		} else {
			// The last chunk's timer fired before its await returned, so the timer is free to arm again.
			pacer.timer.Reset(delay)
		}
	}
	awaitContinuation(turn, pacer.scheduled)
}

// fired runs on the timer's goroutine: the chunk's resolution is an external completion.
func (pacer *fauxPacer) fired() { pacer.executor.postExternal(pacer.resolve) }

func (pacer *fauxPacer) resolveScheduled() { pacer.scheduled.resolve(struct{}{}) }

// splitByTokenSize ports faux.ts splitStringByTokenSize: chunks of tokenSize*4 UTF-16 units, the token size drawn per chunk from min to max. faux.ts slices a JavaScript string, so a chunk ends between two characters; a Go string is UTF-8, so the chunk ends at the first character boundary at or after its size (the 2 units of a character outside the Basic Multilingual Plane are never split, and a lone surrogate, in its 3-byte WTF-8 form, is 1 unit). A cut at a byte offset would end chunks inside a character: the partial arguments of a tool call that such a chunk extends are not valid text, which the stream's snapshots cannot share, so every one copied and checked all the arguments again.
func splitByTokenSize(text string, minSize, maxSize int) []string {
	if text == "" {
		return []string{""}
	}
	var chunks []string
	for index := 0; index < len(text); {
		units := compat.Max(1, (minSize+rand.IntN(maxSize-minSize+1))*4)
		end := index
		for units > 0 && end < len(text) {
			if text[end] < utf8.RuneSelf {
				// The run of ASCII bytes the chunk may take: one unit each.
				n := jsstring.ASCIIPrefix(text[end:compat.Min(len(text), end+units)])
				end += n
				units -= n
				continue
			}
			char, size := jsstring.DecodeRuneInString(text[end:])
			end += size
			units -= utf16Units(char)
		}
		chunks = append(chunks, text[index:end])
		index = end
	}
	return chunks
}

func fauxAssistantText(content []FauxContentBlock) string {
	parts := make([]string, 0, len(content))
	for _, block := range content {
		switch block.Type {
		case "text":
			parts = append(parts, block.Text)
		case "thinking":
			parts = append(parts, block.Thinking)
		case "toolCall":
			parts = append(parts, block.Name+":"+SafeJsonStringify(block.Arguments))
		}
	}
	return strings.Join(parts, "\n")
}

// estimateUsage is faux.ts withUsageEstimate. The prompt joins "role:"+messageToText(message) of every message with blank lines, and
// the cached part of a session's prompt is its common prefix with the session's previous prompt (commonPromptPrefixLength).
// A session remembers its previous prompt as its messages and the UTF-16 length of each one's text, not as the text: a message whose
// text-bearing fields hold the values of the remembered message at its index (sameFauxText) has the remembered length and is equal,
// so a model call writes out only the messages the request added or changed, and the session keeps no copy of its history.
func (p *FauxProviderHandle) estimateUsage(request TranscriptContext, options StreamOptions, content []FauxContentBlock) *Usage {
	var messages []Message
	if request.err == nil {
		messages = request.messages
	}
	output := (utf16Length(fauxAssistantText(content)) + 3) / 4
	if options.SessionID == "" || options.CacheRetention == CacheRetentionNone {
		var scratch bytes.Buffer
		units := 0
		for index, message := range messages {
			units += fauxPromptSeparatorUnits(index) + fauxPromptText(&scratch, message).units
		}
		//portlint:allow numbers (n+3)/4 is Math.ceil(n / 4) for n >= 0 (faux.ts estimateTokens)
		input := (units + 3) / 4
		return &Usage{Input: input, Output: output, TotalTokens: input + output}
	}
	entry := p.promptEntry(options.SessionID)
	// The entry stays locked from here to the swap, so overlapping requests of one session each compare with a whole previous prompt.
	entry.mu.Lock()
	defer entry.mu.Unlock()
	previous := entry.messages
	current := slices.Grow(entry.spare[:0], len(messages))[:len(messages)]
	// equal is Pi's index in commonPromptPrefixLength: the number of leading messages whose texts equal the previous prompt's.
	equal, units := 0, 0
	for index, message := range messages {
		same := index < len(previous) && sameFauxText(previous[index].message, message)
		var text fauxPromptMessage
		if same {
			text = previous[index]
			text.message = message
		} else {
			text = fauxPromptText(&entry.scratch[0], message)
		}
		if equal == index && index < len(previous) && (same || text.units == previous[index].units && entry.sameText(previous[index].message, message)) {
			equal++
		}
		current[index] = text
		units += fauxPromptSeparatorUnits(index) + text.units
	}
	//portlint:allow numbers (n+3)/4 is Math.ceil(n / 4) for n >= 0 (faux.ts estimateTokens)
	tokens := (units + 3) / 4
	usage := &Usage{Input: tokens, Output: output}
	if len(previous) > 0 {
		// joinedLength(previous, equal) plus the common prefix of the texts that follow, which starts inside message equal. The prefix
		// counts the units of utf16.Encode([]rune(text)), which differ from utf16Length's only for text that is not UTF-8.
		common := 0
		{
			port120N1 := equal
			for port120I2 := port120N1; port120I2 > 0; port120I2-- {
				index := port120N1 - port120I2
				common += fauxPromptSeparatorUnits(index) + previous[index].runeUnits
			}
		}

		if equal < len(previous) && equal < len(messages) {
			a, b := &entry.scratch[0], &entry.scratch[1]
			writeFauxPromptRest(a, previous[equal:], equal > 0)
			writeFauxPromptRest(b, current[equal:], equal > 0)
			common += commonUTF16Prefix(a.Bytes(), b.Bytes())
		}
		usage.CacheRead = (common + 3) / 4
		usage.CacheWrite = compat.Max(0, tokens-usage.CacheRead)
	} else {
		usage.CacheWrite = tokens
	}
	// Every prompt token is either read from or written to the simulated cache (Pi f3fa8bd92).
	usage.Input = 0
	compat.
		// The previous prompt's storage holds the next one; its messages are dropped so it does not keep them alive.
		Clear(previous)
	entry.messages, entry.spare = current, previous[:0]
	for index := range entry.scratch {
		if entry.scratch[index].Cap() > maxPooledSafeJSONBuffer {
			entry.scratch[index] = bytes.Buffer{}
		}
	}
	usage.TotalTokens = usage.Input + usage.Output + usage.CacheRead + usage.CacheWrite
	return usage
}

// fauxPrompt is what a session remembers of its previous prompt for the next request's prefix comparison: the messages and the length
// of each one's text. spare is the storage of the remembered messages before them, which the next request writes over; scratch holds
// the texts a request writes out, and is dropped once it grows past maxPooledSafeJSONBuffer.
type fauxPrompt struct {
	mu       sync.Mutex
	messages []fauxPromptMessage
	spare    []fauxPromptMessage
	scratch  [2]bytes.Buffer
}

// fauxPromptMessage is a message of a prompt and the UTF-16 length of its "role:"+messageToText(message): units as utf16Length counts
// them, runeUnits as utf16.Encode([]rune(text)) does.
type fauxPromptMessage struct {
	message   Message
	units     int
	runeUnits int
}

// sameText reports whether the prompt texts of a and b are equal, writing both out.
func (entry *fauxPrompt) sameText(a, b Message) bool {
	x, y := &entry.scratch[0], &entry.scratch[1]
	x.Reset()
	y.Reset()
	writeFauxPromptMessage(x, a)
	writeFauxPromptMessage(y, b)
	return bytes.Equal(x.Bytes(), y.Bytes())
}

// promptEntry returns the session's prompt entry, creating it on first use. Pi keeps each session's previous prompt in its promptCache
// for the life of the provider, as this does.
func (p *FauxProviderHandle) promptEntry(sessionID string) *fauxPrompt {
	p.mu.Lock()
	defer p.mu.Unlock()
	entry := p.promptCache[sessionID]
	if entry == nil {
		entry = &fauxPrompt{}
		p.promptCache[sessionID] = entry
	}
	return entry
}

// fauxPromptSeparatorUnits is the length of the blank line that joins the message at index to the one before it.
func fauxPromptSeparatorUnits(index int) int {
	if index == 0 {
		return 0
	}
	return len("\n\n")
}

// fauxPromptText is message with the lengths of its prompt text, written out in scratch.
func fauxPromptText(scratch *bytes.Buffer, message Message) fauxPromptMessage {
	scratch.Reset()
	writeFauxPromptMessage(scratch, message)
	units, ascii := utf16Count(scratch.Bytes())
	runeUnits := units
	if !ascii {
		runeUnits = runeUTF16Units(scratch.Bytes())
	}
	return fauxPromptMessage{message: message, units: units, runeUnits: runeUnits}
}

// writeFauxPromptMessage writes `${message.role}:${messageToText(message)}`.
func writeFauxPromptMessage(builder *bytes.Buffer, message Message) {
	switch message.(type) {
	case SystemMessage:
		builder.WriteString("system:")
	case UserMessage:
		builder.WriteString("user:")
	case AssistantMessage:
		builder.WriteString("assistant:")
	case ToolResultMessage:
		builder.WriteString("toolResult:")
	default:
		builder.WriteString(":")
	}
	writeFauxMessageText(builder, message)
}

// writeFauxPromptRest writes the rest of commonPromptPrefixLength: the prompt texts of messages joined with blank lines, after one when
// the messages follow others.
func writeFauxPromptRest(builder *bytes.Buffer, messages []fauxPromptMessage, follows bool) {
	builder.Reset()
	for index, item := range messages {
		if index > 0 || follows {
			builder.WriteString("\n\n")
		}
		writeFauxPromptMessage(builder, item.message)
	}
}

// sameFauxText reports whether b's prompt text is a's because every field the text reads holds the same value: a string by its data
// and length, as a Go string never changes, and tool call arguments by their map. It is false for a system message, whose text reads
// its sections and tool schemas, and whenever it cannot tell; the caller then writes the texts out.
// pig additive (D112): Pi compares the texts; a transcript's messages, arguments included, do not change once sent (TranscriptContext),
// so the same fields have the same text.
func sameFauxText(a, b Message) bool {
	switch a := a.(type) {
	case UserMessage:
		b, ok := b.(UserMessage)
		if !ok {
			return false
		}
		switch content := a.Content.(type) {
		case UserText:
			other, ok := b.Content.(UserText)
			return ok && sameString(string(content), string(other))
		case UserContentBlocks:
			other, ok := b.Content.(UserContentBlocks)
			return ok && sameFauxBlocks(content, other)
		}
	case AssistantMessage:
		b, ok := b.(AssistantMessage)
		return ok && sameFauxBlocks(a.Content, b.Content)
	case ToolResultMessage:
		b, ok := b.(ToolResultMessage)
		return ok && sameString(a.ToolName, b.ToolName) && sameFauxBlocks(a.Content, b.Content)
	}
	return false
}

func sameFauxBlocks[T any](a, b []T) bool {
	if len(a) != len(b) {
		return false
	}
	for index := range a {
		if !sameFauxBlock(a[index], b[index]) {
			return false
		}
	}
	return true
}

func sameFauxBlock(a, b any) bool {
	switch a := a.(type) {
	case TextContent:
		b, ok := b.(TextContent)
		return ok && sameString(a.Text, b.Text)
	case ThinkingContent:
		b, ok := b.(ThinkingContent)
		return ok && sameString(a.Thinking, b.Thinking)
	case ImageContent:
		b, ok := b.(ImageContent)
		return ok && sameString(a.MimeType, b.MimeType) && sameString(a.Data, b.Data)
	case ToolCall:
		b, ok := b.(ToolCall)
		return ok && sameString(a.Name, b.Name) && sameMap(a.Arguments, b.Arguments)
	}
	return false
}

// sameString reports whether a and b are the same string: the same bytes at the same address.
func sameString(a, b string) bool {
	return len(a) == len(b) && (len(a) == 0 || unsafe.StringData(a) == unsafe.StringData(b)) //nolint:gosec // G103: compares string data addresses for identity; the pointers are never dereferenced
}

// sameMap reports whether a and b are the same map.
func sameMap(a, b JsonObject) bool {
	return *(*unsafe.Pointer)(unsafe.Pointer(&a)) == *(*unsafe.Pointer)(unsafe.Pointer(&b)) //nolint:gosec // G103: compares map header words for identity; the pointers are never dereferenced
}

// commonUTF16Prefix is the number of leading UTF-16 units a and b share, counted as utf16.Encode([]rune(string(text))) counts them:
// an invalid byte is one U+FFFD. The texts are equal up to their first differing byte, and every rune that starts more than three
// bytes before it decodes from equal bytes; the runes from there are compared one by one.
func commonUTF16Prefix(a, b []byte) int {
	differ := commonPrefixBytes(a, b)
	start := compat.Max(0, differ-(utf8.UTFMax-1))
	// A byte that can start a rune is where a rune starts: the decoder takes only continuation bytes into a rune.
	for start > 0 && !utf8.RuneStart(a[start]) {
		start--
	}
	units := runeUTF16Units(a[:start])
	i, j := start, start
	for i < len(a) && j < len(b) {
		x, xWidth := utf8.DecodeRune(a[i:])
		y, yWidth := utf8.DecodeRune(b[j:])
		if x != y {
			// Two runes past U+FFFF whose high surrogates agree share their first unit.
			if x > 0xffff && y > 0xffff && (x-0x10000)>>10 == (y-0x10000)>>10 {
				units++
			}
			break
		}
		units += compat.UTF16RuneLen(x)
		i, j = i+xWidth, j+yWidth
	}
	return units
}

// runeUTF16Units is len(utf16.Encode([]rune(string(text)))).
func runeUTF16Units(text []byte) int {
	index := 0
	for index+8 <= len(text) && binary.LittleEndian.Uint64(text[index:])&0x8080808080808080 == 0 {
		index += 8
	}
	units := index
	for _, r := range string(text[index:]) {
		units += compat.UTF16RuneLen(r)
	}
	return units
}

// utf16Count is utf16Length plus whether the text is pure ASCII.
func utf16Count(value []byte) (units int, ascii bool) {
	for index := 0; index+8 <= len(value); index += 8 {
		if binary.LittleEndian.Uint64(value[index:])&0x8080808080808080 != 0 {
			return utf16Length(string(value)), false
		}
	}
	for index := len(value) &^ 7; index < len(value); index++ {
		if value[index] >= 0x80 {
			return utf16Length(string(value)), false
		}
	}
	return len(value), true
}

// commonPrefixBytes is the length of the longest common prefix of a and b.
func commonPrefixBytes(a, b []byte) int {
	limit := compat.Min(len(a), len(b))
	index := 0
	for index+4096 <= limit && bytes.Equal(a[index:index+4096], b[index:index+4096]) {
		index += 4096
	}
	for index < limit && a[index] == b[index] {
		index++
	}
	return index
}

// writeFauxMessageText writes faux.ts messageToText(message) into builder without building its parts.
func writeFauxMessageText(builder *bytes.Buffer, message Message) {
	first := true
	part := func(text string) {
		if !first {
			builder.WriteByte('\n')
		}
		first = false
		builder.WriteString(text)
	}
	image := func(block ImageContent) {
		part(fmt.Sprintf("[image:%s:%d]", block.MimeType, utf16Length(block.Data)))
	}
	switch message := message.(type) {
	case SystemMessage:
		if text := GetCurrentSystemPrompt([]Message{message}); text != "" {
			part(text)
		}
		for _, tool := range message.ToolsRemoved {
			part("tool-")
			builder.WriteByte(':')
			builder.Write(appendSafeJsonStringify(compat.AvailableBuffer(builder), tool))
		}
		for _, tool := range message.ToolsAdded {
			part("tool+")
			builder.WriteByte(':')
			builder.Write(appendSafeJsonStringify(compat.AvailableBuffer(builder), tool))
		}
	case UserMessage:
		if text, ok := message.Content.(UserText); ok {
			builder.WriteString(string(text))
			return
		}
		blocks, _ := message.Content.(UserContentBlocks)
		for _, block := range blocks {
			switch block := block.(type) {
			case TextContent:
				part(block.Text)
			case ImageContent:
				image(block)
			}
		}
	case AssistantMessage:
		for _, block := range message.Content {
			switch block := block.(type) {
			case TextContent:
				part(block.Text)
			case ThinkingContent:
				part(block.Thinking)
			case ToolCall:
				part(block.Name)
				builder.WriteByte(':')
				builder.Write(appendSafeJsonStringify(compat.AvailableBuffer(builder), block.Arguments))
			}
		}
	case ToolResultMessage:
		part(message.ToolName)
		for _, block := range message.Content {
			switch block := block.(type) {
			case TextContent:
				part(block.Text)
			case ImageContent:
				image(block)
			}
		}
	}
}

func cloneInt64Pointer(value *int64) *int64 {
	if value == nil {
		return nil
	}
	return compat.Ptr(*value)
}

// FauxCore is the object faux.ts createFauxCore returns (faux.ts:454-702): the faux provider's api and provider names, its models, the functions that serve them
// (stream, streamSimple, fetchDeferred, cancelDeferred, getModel), the call counters, and the response queue. fauxProvider and registerFauxProvider are built on it;
// here they are [NewFauxProvider] and [RegisterFauxProvider], whose handle shares this core's queue and state. Like upstream's object, every function is a field a
// caller keeps and calls on its own.
type FauxCore struct {
	// API is `api` (faux.ts:455): the requested API name, else "faux:<time>:<random>".
	API string
	// Provider is `provider` (faux.ts:456): the provider id, "faux" unless one was requested.
	Provider string
	// Models is `models` (faux.ts:477-492): the faux models, in definition order, with the core's api and provider.
	Models []*Model
	// Stream is `stream` (faux.ts:508-571): it shifts the next queued response and streams it for the model, or ends the stream with an error message when none is queued.
	Stream ModelsStreamFunction
	// StreamSimple is `streamSimple` (faux.ts:573-574): stream, which takes the same options.
	StreamSimple ModelsStreamFunction
	// FetchDeferred is `fetchDeferred` (faux.ts:576-638): it answers a fetch of a deferred submission, the original handle while fetches remain pending, then the scripted response.
	FetchDeferred func(ctx context.Context, model *Model, handle DeferredHandle, options DeferredFetchOptions) (*AssistantMessageEventStream, error)
	// CancelDeferred is `cancelDeferred` (faux.ts:640-650): it records the handle as cancelled, so a later fetch of it fails.
	CancelDeferred func(ctx context.Context, model *Model, handle DeferredHandle, options DeferredCancelOptions) error
	// GetModel is `getModel` (faux.ts:652-659): the first model, or the model with the id, nil for an unknown id.
	GetModel func(id ...string) *Model
	// State is `state` (faux.ts:665): the call, deferred fetch and cancelled deferred counters.
	State *FauxProviderState
	// SetResponses is `setResponses` (faux.ts:667-669): the queue becomes a copy of responses.
	SetResponses func(responses []FauxResponseStep)
	// AppendResponses is `appendResponses` (faux.ts:670-672): responses join the end of the queue.
	AppendResponses func(responses []FauxResponseStep)
	// GetPendingResponseCount is `getPendingResponseCount` (faux.ts:673-675): the number of queued responses.
	GetPendingResponseCount func() int

	handle *FauxProviderHandle
}

// CreateFauxCore is faux.ts createFauxCore(options): it builds the faux provider's core. A nil option field takes upstream's default.
func CreateFauxCore(options RegisterFauxProviderOptions) *FauxCore {
	handle := NewFauxProvider(options)
	return &FauxCore{
		API:                     string(handle.cfg.API),
		Provider:                handle.cfg.ProviderID,
		Models:                  slices.Clone(handle.models),
		Stream:                  handle.streamModel,
		StreamSimple:            handle.streamModel,
		FetchDeferred:           handle.fetchDeferred,
		CancelDeferred:          handle.cancelDeferred,
		GetModel:                handle.GetModel,
		State:                   handle.State(),
		SetResponses:            handle.SetResponses,
		AppendResponses:         handle.AppendResponses,
		GetPendingResponseCount: handle.PendingResponseCount,
		handle:                  handle,
	}
}

type FauxDeferredConfig struct {
	PendingFetches float64
	PollAfterMS    *int64
}
type fauxDeferredResponse struct {
	handle         DeferredHandle
	step           FauxResponseStep
	context        TranscriptContext
	options        StreamOptions
	model          *Model
	pendingFetches float64
	cancelled      bool
	final          *FauxResponse
}

// Provider exposes the model-aware provider definition for an explicit Models collection.
func (p *FauxProviderHandle) Provider() *ModelsProvider           { return p.definition }
func (p *FauxProviderHandle) DeferredFetchCount() int             { return p.state.DeferredFetchCount() }
func (p *FauxProviderHandle) CancelledDeferred() []DeferredHandle { return p.state.CancelledDeferred() }
func (p *FauxProviderHandle) makeDefinition() *ModelsProvider {
	stream := func(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
		return p.streamModel(ctx, model, transcript, options)
	}
	return CreateProvider(CreateProviderOptions{ID: p.ID(), Auth: ProviderAuth{APIKey: &APIKeyAuth{Name: "Faux", Resolve: func(context.Context, APIKeyAuthInput) (*AuthResult, error) { return &AuthResult{}, nil }}}, Models: AnyModels(p.models), API: &ProviderStreams{Stream: stream, StreamSimple: stream, FetchDeferred: p.fetchDeferred, CancelDeferred: p.cancelDeferred}})
}

func (p *FauxProviderHandle) submitDeferred(model *Model, request TranscriptContext, options StreamOptions, step FauxResponseStep) DeferredHandle {
	handle := DeferredHandle{Provider: modelProviderID(model), ModelID: model.ID, API: model.ProviderMeta.API, ID: fauxRandomID("deferred")}
	pending := 0.0
	if p.cfg.Deferred != nil {
		pending = math.Max(0, math.Floor(p.cfg.Deferred.PendingFetches))
		if p.cfg.Deferred.PollAfterMS != nil {
			handle.PollAfterMS = compat.Ptr(*p.cfg.Deferred.PollAfterMS)
		}
	}
	p.mu.Lock()
	p.deferredResponses[handle.ID] = &fauxDeferredResponse{handle: handle, step: step, context: request, options: options, model: model, pendingFetches: pending}
	p.mu.Unlock()
	return handle
}

// fetchDeferred ports faux.ts:fetchDeferred. As in stream, the response body is one microtask-started async function; its awaits are turn suspensions in source order.
func (p *FauxProviderHandle) fetchDeferred(ctx context.Context, model *Model, handle DeferredHandle, options DeferredFetchOptions) (*AssistantMessageEventStream, error) {
	p.state.deferredFetchCount.Add(1)
	options.Deferred = nil
	builder := newObservedProviderBuilder(ctx, p.cfg.API, p.cfg.ProviderID, model.ID)
	builder.partialCopy = (*AssistantMessage).ShallowCopy
	builder.afterPush = p.afterPush
	turn := builder.stream.executor.newTurn()
	go turn.run(func(turn *continuationTurn) {
		defer builder.produceUnder(turn)()
		var hookErr error
		if options.OnResponse != nil {
			hookErr = options.OnResponse(ctx, ProviderResponse{Status: 200, Headers: map[string]string{}}, model)
		}
		suspendContinuation(turn)
		if hookErr != nil {
			builder.failFaux(StopReasonError, hookErr)
			return
		}
		p.mu.Lock()
		entry := p.deferredResponses[handle.ID]
		if entry == nil || entry.handle.Provider != handle.Provider || entry.handle.ModelID != handle.ModelID || entry.handle.API != handle.API {
			p.mu.Unlock()
			builder.failFaux(StopReasonError, fmt.Errorf("Unknown faux deferred response: %s", handle.ID))
			return
		}
		if entry.cancelled {
			p.mu.Unlock()
			builder.failFaux(StopReasonError, fmt.Errorf("Faux deferred response was cancelled: %s", handle.ID))
			return
		}
		if entry.pendingFetches > 0 {
			entry.pendingFetches--
			pending := FauxResponse{Content: []FauxContentBlock{}, StopReason: string(StopReasonDeferred), Deferred: cloneDeferredHandle(&entry.handle), usage: &Usage{}}
			p.mu.Unlock()
			p.streamWithDeltas(turn, ctx, builder, pending)
			return
		}
		final := entry.final
		submissionOptions := entry.options
		submissionOptions.Deferred = nil
		submissionOptions.OnResponse = nil
		submissionOptions.Signal = nil
		p.mu.Unlock()
		if final == nil {
			// The await sits in a try/catch that stores an error message as the final response.
			response, err := p.resolveResponse(turn, entry.step, entry.context, submissionOptions, entry.model)
			if err != nil {
				response = FauxResponse{Content: []FauxContentBlock{}, StopReason: string(StopReasonError), ErrorMessage: err.Error(), usage: &Usage{}}
			}
			p.mu.Lock()
			entry.final = &response
			final = entry.final
			p.mu.Unlock()
		}
		// The resolved message carries the submitting model (cloneMessage(resolved, api, provider, entry.model.id)).
		builder.partial.Model = entry.model.ID
		p.streamWithDeltas(turn, ctx, builder, *final)
	})
	return builder.stream, nil
}

func (p *FauxProviderHandle) cancelDeferred(ctx context.Context, model *Model, handle DeferredHandle, options DeferredCancelOptions) error {
	p.state.recordCancelledDeferred(handle)
	p.mu.Lock()
	if entry := p.deferredResponses[handle.ID]; entry != nil {
		entry.cancelled = true
	}
	p.mu.Unlock()
	if options.OnResponse != nil {
		return options.OnResponse(ctx, ProviderResponse{Status: 200, Headers: map[string]string{}}, model)
	}
	return nil
}

// ─── Canned responses for compaction / branch summarization ──────────────────
// These must be identical in ai/test_faux.go (pig) and
// test/parity/testdata/test-faux-provider.ts (upstream pi).

const testFauxSummaryResponse = `## Goal
The user explored Go programming language features and error handling patterns.

## Constraints & Preferences
- (none)

## Progress
### Done
- [x] Discussed Go language features (goroutines, channels, GC, interfaces)
- [x] Covered error handling patterns (sentinel, wrapping, Is/As)

### In Progress
- [ ] (none)

### Blocked
- (none)

## Key Decisions
- (none)

## Next Steps
1. Continue exploring Go topics as needed

## Critical Context
- (none)`

const testFauxBranchSummaryResponse = `## Goal
The user was exploring a conversation branch.

## Constraints & Preferences
- (none)

## Progress
### Done
- [x] Explored branch topic

### In Progress
- [ ] (none)

### Blocked
- (none)

## Key Decisions
- (none)

## Next Steps
1. Return to main branch

## Critical Context
- (none)`

const testFauxTurnPrefixSummaryResponse = `## Original Request
The user asked a complex question requiring multi-step analysis.

## Early Progress
- Started analyzing the request

## Context for Suffix
- Analysis is ongoing`

// TestFauxProvider is a deterministic, test-only provider used by the
// integration parity harness. It is deliberately NOT part of the normal model
// catalog and is only enabled when the binary is launched with the
// PIG_TEST_FAUX=1 environment variable.
//
// Why this exists: live-model parity gates in tmux are prone to model/provider
// nondeterminism. Upstream is the source of truth, so parity gates must use a
// deterministic oracle when the live provider does not reliably materialize a
// scenario. This provider gives pig a stable scripted backend while upstream
// gets the same scripted behavior via a temp extension that registers an
// equivalent custom provider.
//
// Supported scenario values (via PIG_TEST_FAUX_SCENARIO):
//   - parity-basic
//
// Any other value returns an EventError.
// Test-faux model limits match the model the upstream side of the parity
// harness registers (test/parity/testdata/test-faux-provider.ts), so both sides
// report the same context window and output budget.
const (
	TestFauxContextWindow = 128000
	TestFauxMaxTokens     = 4096
)

// Tool-call IDs use a deterministic counter per StreamOptions.SessionID. An omitted session ID shares the provider's default counter; resumed history seeds a new counter.
type TestFauxProvider struct {
	Scenario string

	afterPush func()

	toolCallMu       sync.Mutex
	toolCallCounters map[string]uint64
}

// TestFauxToolStartedMarker is created in the working directory by the
// "Run: sleep for a while" scenario's tool as soon as it starts running, so a
// test can wait for the run to reach tool execution rather than sleeping for a
// guessed interval.
const TestFauxToolStartedMarker = ".pig-faux-tool-started"

var testFauxRetryState sync.Map

type testFauxToolCall struct {
	Name string
	Args map[string]any
	// ArgsJSON is the call's arguments as the model wrote them, for a call whose member order matters; Args is used when it is empty.
	ArgsJSON string
}

func (p *TestFauxProvider) ID() string   { return "test-faux" }
func (p *TestFauxProvider) Close() error { return nil }

func (p *TestFauxProvider) Stream(ctx context.Context, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	if err := validateProviderRequest(ctx, transcript); err != nil {
		return nil, fmt.Errorf("test-faux: invalid transcript: %w", err)
	}
	builder := newObservedProviderBuilder(ctx, "test-faux", p.ID(), "faux-1")
	builder.partial.StopReason = StopReasonStop
	builder.afterPush = p.afterPush
	messages := transcript.Messages()
	// test-faux-provider.ts:streamTestFaux emits from `queueMicrotask(emitPlan)`: the turn is reserved at that reaction position and the plan runs in one segment, so a consumer observes every push's shared output only after the last of them.
	turn := builder.stream.executor.newTurn()
	go turn.run(func(turn *continuationTurn) {
		defer builder.produceUnder(turn)()
		if err := ctx.Err(); err != nil {
			builder.fail(StopReasonAborted, err)
			return
		}
		scenario := p.Scenario
		if scenario == "" {
			scenario = "parity-basic"
		}
		if scenario != "parity-basic" {
			builder.fail(StopReasonError, fmt.Errorf("test-faux: unsupported scenario %q", scenario))
			return
		}

		lastText := ""
		if len(messages) > 0 {
			lastText = messageText(messages[len(messages)-1])
		}
		if strings.Contains(lastText, "TUI_LIVE_STREAM") {
			for i := 1; i <= 24; i++ {
				if err := ctx.Err(); err != nil {
					builder.fail(StopReasonAborted, err)
					return
				}
				builder.textDelta(fmt.Sprintf("LIVE-STREAM-%02d\n", i))
				if i == 8 && strings.Contains(lastText, "TUI_LIVE_STREAM_PAUSE") {
					testFauxWait(turn, ctx, time.Second)
					continue
				}
				testFauxWait(turn, ctx, 40*time.Millisecond)
			}
			builder.done(StopReasonStop, nil, "")
			return
		}
		// A retryable trigger fails its first request with the provider's wording and answers the retry. "Connection closed." is the gateway
		// drop Pi 9b88b94e2 (#12093) added to the retryable wordings.
		retryableError, retryableKey := "", ""
		switch {
		case strings.Contains(lastText, "Trigger: retryable provider error"):
			retryableError, retryableKey = "please retry your request", "retryable-provider-error"
		case strings.Contains(lastText, "Trigger: connection closed provider error"):
			retryableError, retryableKey = "Connection closed.", "connection-closed-provider-error"
		}
		if retryableKey != "" {
			if _, loaded := testFauxRetryState.LoadOrStore(retryableKey, true); !loaded {
				// test/parity/testdata/test-faux-provider.ts sets the error state on its output, then pushes `start` and `error`.
				builder.partial.StopReason = StopReasonError
				builder.partial.ErrorMessage = retryableError
				builder.start()
				builder.fail(StopReasonError, errors.New(retryableError))
				return
			}
			builder.textDelta("retry-ok")
			builder.done(StopReasonStop, nil, "")
			return
		}

		slowCompactionProbe := os.Getenv("TEST_FAUX_SLOW_COMPACTION") == "1" &&
			(strings.Contains(lastText, "Create a concise checkpoint of the user's request and the progress shown above.") ||
				strings.Contains(lastText, "Create a structured context checkpoint summary") ||
				strings.Contains(lastText, "NEW conversation messages to incorporate into the existing summary"))
		slowOverflowSummary := os.Getenv("TUI_LIVE_PROBE") == "1" &&
			strings.Contains(lastText, "Create a structured context checkpoint summary") ||
			strings.Contains(lastText, "Create a structured context checkpoint summary") &&
				strings.Contains(historyText(messages), "Trigger: overflow error with queued message")
		// TEST_FAUX_HOLD_COMPACTION holds a /compact summary until the run is
		// cancelled, so a probe of the in-progress screen captures a steady
		// state instead of racing a fixed delay. test/parity/testdata/
		// test-faux-provider.ts does the same for Pi.
		if os.Getenv("TEST_FAUX_HOLD_COMPACTION") == "1" &&
			strings.Contains(lastText, "Create a structured context checkpoint summary") {
			builder.start()
			testFauxWait(turn, ctx, -1)
			builder.fail(StopReasonAborted, errors.New("This operation was aborted"))
			return
		}
		if slowCompactionProbe || slowOverflowSummary {
			builder.start()
			if testFauxWait(turn, ctx, time.Second) {
				builder.fail(StopReasonAborted, errors.New("This operation was aborted"))
				return
			}
		}

		kind, text, toolCalls := classifyTestFauxRequest(messages)
		if kind == "text" && text == "over-window-ok" {
			builder.setUsage(&Usage{Input: 130000, Output: 1000, TotalTokens: 131000})
		}
		if !builder.started {
			// The paired fixture's emitPlan snapshots its initial event before mutating output; native provider reference behavior does not change that fixture contract.
			initial := builder.partial.Observe()
			initial.StopReason = StopReasonPending
			builder.started = true
			builder.push(StartEvent{Partial: initial})
		}
		switch kind {
		case "text":
			builder.textDelta(text)
			builder.done(StopReasonStop, nil, "")
		case "tool":
			firstID := p.reserveToolCallIDs(options.SessionID, messages, len(toolCalls))
			for index, call := range toolCalls {
				arguments := []byte(call.ArgsJSON)
				if call.ArgsJSON == "" {
					arguments, _ = json.Marshal(call.Args)
				}
				builder.toolCallDelta(streamToolCallDelta{
					index: index, id: fmt.Sprintf("call_test_faux_%d", firstID+uint64(index)), name: call.Name, argumentsDelta: string(arguments),
				})
				// The paired Pi fixture completes each call before emitting the next call's start.
				builder.endToolCall(index)
			}
			builder.done(StopReasonToolUse, nil, "")
		case "error":
			builder.start()
			builder.fail(StopReasonError, errors.New(text))
		default:
			builder.fail(StopReasonError, fmt.Errorf("test-faux: unknown kind %q", kind))
		}
	})
	return builder.stream, nil
}

// testFauxWait models `await new Promise((resolve) => setTimeout(resolve, d))`: a timer is an external completion, so the turn releases execution until it fires. A negative d waits for cancellation only. It reports whether ctx ended first.
func testFauxWait(turn *continuationTurn, ctx context.Context, d time.Duration) (canceled bool) {
	executor := turn.executor
	settled := newContinuationPromise[bool](executor)
	stop := compat.AfterFunc(ctx, func() { executor.postExternal(func() { settled.resolve(true) }) })
	defer stop()
	if d >= 0 {
		timer := time.AfterFunc(d, func() { executor.postExternal(func() { settled.resolve(false) }) })
		defer timer.Stop()
	}
	return awaitContinuation(turn, settled)
}

// Reserve a whole batch under one lock so concurrent requests cannot interleave its IDs. Keep only counters, not transcripts, for the provider's lifetime.
func (p *TestFauxProvider) reserveToolCallIDs(sessionID string, messages []Message, count int) uint64 {
	p.toolCallMu.Lock()
	defer p.toolCallMu.Unlock()
	if p.toolCallCounters == nil {
		p.toolCallCounters = make(map[string]uint64)
	}
	last, exists := p.toolCallCounters[sessionID]
	if !exists {
		seed := func(id string) {
			if suffix, ok := strings.CutPrefix(id, "call_test_faux_"); ok {
				if n, err := strconv.ParseUint(suffix, 10, 64); err == nil {
					last = compat.Max(last, n)
				}
			}
		}
		for _, message := range messages {
			switch message := message.(type) {
			case AssistantMessage:
				for _, block := range message.Content {
					if call, ok := block.(ToolCall); ok {
						seed(call.ID)
					}
				}
			case ToolResultMessage:
				seed(message.ToolCallID)
			}
		}
	}
	p.toolCallCounters[sessionID] = last + uint64(count)
	return last + 1
}

func classifyTestFauxRequest(msgs []Message) (kind, text string, toolCalls []testFauxToolCall) {
	if len(msgs) == 0 {
		// The pinned Pi provider reads an empty list as an empty last message and answers it as an unhandled request (test/parity/testdata/test-faux-provider.ts classify).
		return "error", `test-faux: unhandled request ""`, nil
	}
	last := msgs[len(msgs)-1]
	lastText := messageText(last)
	lastImages := messageImages(last)
	historyText := historyText(msgs)
	currentUserText := ""
	{
		port120Next0, port120Stop1 := port120iter.Pull2(slices.Backward(msgs))
		defer port120Stop1()
		for {
			_, message, port120OK2 := port120Next0()
			if !port120OK2 {
				break
			}
			if _, ok := message.(UserMessage); ok {
				currentUserText = messageText(message)
				break
			}
		}
	}

	// Compaction summarization: triggered by /compact or auto-compaction.
	// The summarization prompt contains this verbatim string from
	// compaction.go SUMMARIZATION_PROMPT / UPDATE_SUMMARIZATION_PROMPT.
	if strings.Contains(lastText, "Create a structured context checkpoint summary") ||
		strings.Contains(lastText, "NEW conversation messages to incorporate into the existing summary") {
		return "text", testFauxSummaryResponse, nil
	}
	// Branch summarization: triggered by tree navigation with summarize=true.
	if strings.Contains(lastText, "Create a structured summary of this conversation branch") {
		return "text", testFauxBranchSummaryResponse, nil
	}
	// Split-turn prefix summarization.
	if strings.Contains(lastText, "Create a concise checkpoint of the user's request and the progress shown above.") {
		return "text", testFauxTurnPrefixSummaryResponse, nil
	}

	// Deterministic Porter Profile activation probe. This response is used only
	// by the local headless smoke and does not stand in for closure evidence.
	if strings.Contains(lastText, "PORTER_HEADLESS_VERIFY") && strings.Contains(lastText, "/skill:pig-porter") {
		return "text", "pig-porter-headless-ok", nil
	}

	// Session-wire prompt.
	if strings.Contains(lastText, "What is 20+22?") {
		return "text", "42", nil
	}

	// Multi-turn memory, turn 1.
	if strings.Contains(lastText, "Remember this exact code:") {
		return "text", "Alpha", nil
	}

	// Multi-turn memory, turn 2: require the prior turn to be present in
	// history so the test proves context carry-over rather than a hardcoded
	// response.
	if strings.Contains(lastText, "What was the code I told you to remember?") {
		if strings.Contains(historyText, "letters A L P H A") && strings.Contains(historyText, "digits 7 7 4 9") {
			return "text", "ALPHA-7749", nil
		}
		return "error", "test-faux: missing memory context for code recall", nil
	}

	if strings.Contains(lastText, `<file name="`) && strings.Contains(lastText, "CLI_FILE_PAYLOAD") && strings.Contains(lastText, "prompt-after-file") {
		return "text", "cli-file-ok", nil
	}
	if strings.Contains(lastText, `</file>`) && strings.Contains(lastText, "describe sample image") {
		if len(lastImages) == 1 && lastImages[0].MimeType == "image/png" {
			return "text", "cli-image-mime-ok", nil
		}
		return "error", fmt.Sprintf("test-faux: expected one image/png attachment, got %+v", lastImages), nil
	}
	if strings.Contains(lastText, "original 4000x2000, displayed at 2000x1000") && strings.Contains(lastText, "describe resized image") {
		if len(lastImages) == 1 && lastImages[0].MimeType == "image/png" {
			return "text", "cli-image-resize-ok", nil
		}
		return "error", fmt.Sprintf("test-faux: expected resized image/png attachment, got %+v", lastImages), nil
	}

	if strings.Contains(lastText, "PT_ARGS:first|two words") {
		return "text", "prompt-template-ok", nil
	}

	if strings.Contains(lastText, "<skill name=\"sample-skill\"") && strings.Contains(lastText, "extra words") {
		return "text", "skill-command-ok", nil
	}

	// Tool execution parity.
	if strings.Contains(lastText, "Run: expr 20 + 22") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"expr 20 + 22"}`}}
	}

	// Long-running tool, for tests that must signal or abort a run while a
	// tool is still executing. The marker file lets a test wait until the tool
	// is actually running instead of guessing a delay. The shell creates the
	// marker with a redirection, not a child like touch: a test that kills the
	// call's process group at the marker would otherwise find a child that
	// had already exited, unreaped by the killed shell, among what it adopts.
	if strings.Contains(lastText, "Run: sleep for a while") {
		return "tool", "", []testFauxToolCall{{
			Name: "bash",
			Args: map[string]any{"command": ": > " + TestFauxToolStartedMarker + "; sleep 45"},
		}}
	}

	if strings.Contains(lastText, "Run: extension argument coercion") {
		return "tool", "", []testFauxToolCall{{Name: "coercion_probe", ArgsJSON: `{"native":{"integer":"2.9","flag":"TRUE","array":"3","optional":null},"plain":{"integer":"2","flag":"true","optional":null}}`}}
	}
	if strings.Contains(lastText, "Run: noncanonical read") {
		return "tool", "", []testFauxToolCall{{Name: "read", ArgsJSON: `{"path":"parity-read-target.txt","offset":"2","limit":null,"extra":true}`}}
	}

	// Read tool parity.
	if strings.Contains(lastText, "Run: read parity-read-target.txt") {
		return "tool", "", []testFauxToolCall{{Name: "read", ArgsJSON: `{"path":"parity-read-target.txt"}`}}
	}

	// Write tool parity.
	if strings.Contains(lastText, "Run: write parity-write-output.txt") {
		return "tool", "", []testFauxToolCall{{Name: "write", ArgsJSON: `{"path":"parity-write-output.txt","content":"hello from faux\nline two\n"}`}}
	}

	// Same-file write+edit batch parity. Upstream runs both calls in the
	// default parallel tool batch, so file-mutation-queue.ts must preserve
	// order for the edit to observe the freshly-written content.
	if strings.Contains(lastText, "Run: write then edit parity-batched-target.txt") {
		return "tool", "", []testFauxToolCall{
			{Name: "write", ArgsJSON: `{"path":"parity-batched-target.txt","content":"REPLACE_ME\n"}`},
			{Name: "edit", ArgsJSON: `{"path":"parity-batched-target.txt","edits":[{"oldText":"REPLACE_ME","newText":"DONE"}]}`},
		}
	}

	// Extension tool and built-in write and edit on one file in one parallel batch: file-mutation-queue.ts is shared by the built-in tools and every extension.
	if strings.Contains(lastText, "Run: parallel extension file mutation") {
		return "tool", "", []testFauxToolCall{
			{Name: "write", ArgsJSON: `{"path":"parity-parallel-mutation-target.txt","content":"base\n"}`},
			{Name: "patch_file", ArgsJSON: `{"path":"parity-parallel-mutation-target.txt","line":"patched-A"}`},
			{Name: "edit", ArgsJSON: `{"path":"parity-parallel-mutation-target.txt","edits":[{"oldText":"base","newText":"BASE"}]}`},
		}
	}

	// MCP tool card parity.
	if strings.Contains(lastText, "Run: mcp search cards") {
		return "tool", "", []testFauxToolCall{{Name: "mcp__docs__search", ArgsJSON: `{"query":"cards"}`}}
	}
	// Generic extension tool call: "Run: ext tool <name> [<json arguments>]" on one line calls that tool with those arguments, so a scenario can drive any extension tool without a dedicated script.
	if _, rest, ok := strings.Cut(lastText, "Run: ext tool "); ok {
		rest, _, _ = strings.Cut(rest, "\n")
		name, args, _ := strings.Cut(strings.TrimSpace(rest), " ")
		args = strings.TrimSpace(args)
		if args == "" {
			args = "{}"
		}
		return "tool", "", []testFauxToolCall{{Name: name, ArgsJSON: args}}
	}
	// Extension tool bridge parity.
	if strings.Contains(lastText, "Run: extension echo hello") {
		return "tool", "", []testFauxToolCall{{Name: "echo_bridge", ArgsJSON: `{"text":"hello"}`}}
	}
	if strings.Contains(lastText, "Run: extension details") {
		return "tool", "", []testFauxToolCall{{Name: "echo_bridge", ArgsJSON: `{"text":"DETAILS_ALPHA_BRAVO_CHARLIE_DELTA_ECHO_FOXTROT_GOLF_HOTEL_INDIA_JULIET_KILO_LIMA_TAIL"}`}}
	}
	if strings.Contains(lastText, "Run: extension UI dialogs") {
		return "tool", "", []testFauxToolCall{{Name: "ui_dialog_probe", ArgsJSON: `{}`}}
	}
	// One assistant message with two calls of a tool that waits on a UI dialog.
	if strings.Contains(lastText, "Run: two dialog tools") {
		return "tool", "", []testFauxToolCall{
			{Name: "dialog_pick", ArgsJSON: `{"title":"First?"}`},
			{Name: "dialog_pick", ArgsJSON: `{"title":"Second?"}`},
		}
	}
	if strings.Contains(lastText, "Run: extension render cards") {
		return "tool", "", []testFauxToolCall{
			{Name: "render_card", ArgsJSON: `{"topic":"alpha"}`},
			{Name: "render_self", ArgsJSON: `{"topic":"beta"}`},
			{Name: "render_throw", ArgsJSON: `{"topic":"gamma"}`},
			{Name: "render_fail", ArgsJSON: `{"topic":"delta"}`},
		}
	}

	// Failing bash parity: a non-zero exit is a RETURNED error result, which keeps `isError` inside tool_execution_end.result (bash.ts:403-409).
	if strings.Contains(lastText, "Run: bash failing exit") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"echo out; exit 3"}`}}
	}

	// Extension tool_call blocker parity.
	if strings.Contains(lastText, "Run: bash BLOCK_ME") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"echo BLOCK_ME"}`}}
	}

	// Extension tool_result modifier parity.
	if strings.Contains(lastText, "Run: bash modified") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"echo parity-base"}`}}
	}

	// Extension tool_call input member order parity: the arguments are not in sorted order.
	if strings.Contains(lastText, "Run: tool key order") {
		return "tool", "", []testFauxToolCall{{
			Name:     "key_order_probe",
			ArgsJSON: `{"zeta":1,"drop":true,"alpha":2}`,
		}}
	}

	// Slow parallel tools keep both live cards visible long enough for the
	// no-input rendering probe to observe independent streamed output.
	if strings.Contains(lastText, "Run: tui live parallel tools") {
		return "tool", "", []testFauxToolCall{
			{Name: "read", ArgsJSON: `{"path":".pig-live-parallel-a"}`},
			{Name: "read", ArgsJSON: `{"path":".pig-live-parallel-b"}`},
		}
	}

	// Compact read labels: a skill file, a context file with a line range,
	// and an ordinary file.
	if strings.Contains(lastText, "Run: compact reads") {
		return "tool", "", []testFauxToolCall{
			{Name: "read", ArgsJSON: `{"path":"skills/demo-skill/SKILL.md"}`},
			{Name: "read", ArgsJSON: `{"path":"AGENTS.md","offset":2,"limit":1}`},
			{Name: "read", ArgsJSON: `{"path":"notes.txt"}`},
		}
	}

	// Parallel tool call parity: two tools dispatched simultaneously.
	if strings.Contains(lastText, "Run: parallel reads") {
		return "tool", "", []testFauxToolCall{
			{Name: "read", ArgsJSON: `{"path":"parity-read-target.txt"}`},
			{Name: "bash", ArgsJSON: `{"command":"echo parallel-ok","timeout":10}`},
		}
	}

	// Grep tool parity.
	if strings.Contains(lastText, "Run: grep hello") {
		return "tool", "", []testFauxToolCall{{Name: "grep", ArgsJSON: `{"pattern":"hello","path":"parity-read-target.txt"}`}}
	}

	// Find results are echoed, not replaced with a success token: a failed search must fail the scenario.
	if strings.Contains(lastText, "Run: find txt files") || strings.Contains(lastText, "Run: find path glob") || strings.Contains(lastText, "Run: find dot slash glob") || strings.Contains(lastText, "Run: find anchored glob") || strings.Contains(lastText, "Run: find scoped ignores") {
		pattern := "*.txt"
		switch {
		case strings.Contains(lastText, "Run: find path glob"):
			pattern = "src/**/*.spec.ts"
		case strings.Contains(lastText, "Run: find dot slash glob"):
			pattern = "./src/**/*.spec.ts"
		case strings.Contains(lastText, "Run: find anchored glob"):
			pattern = "{src,parent}/**/*.spec.ts"
		case strings.Contains(lastText, "Run: find scoped ignores"):
			pattern = "**/*.txt"
		}
		// The pattern is written as JSON text whatever it holds (the fixture's order is pattern, path).
		raw, _ := json.Marshal(pattern)
		quoted, _ := jsonstringify.Canonicalize(raw)
		return "tool", "", []testFauxToolCall{{
			Name:     "find",
			ArgsJSON: `{"pattern":` + string(quoted) + `,"path":"."}`,
		}}
	}

	// Ls tool parity.
	if strings.Contains(lastText, "Run: ls here") {
		return "tool", "", []testFauxToolCall{{Name: "ls", ArgsJSON: `{"path":"."}`}}
	}

	// Edit tool parity.
	if strings.Contains(lastText, "Run: edit parity-edit-target.txt") {
		return "tool", "", []testFauxToolCall{{Name: "edit", ArgsJSON: `{"path":"parity-edit-target.txt","oldText":"REPLACE_ME","newText":"REPLACED"}`}}
	}

	// A short line, then one line that alone overflows the bash tool's rolling tail and ends the output with its newline (Pi 935f0ac0ccfc, #12092).
	if strings.Contains(lastText, "Run: bash long last line") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"echo short; head -c 219000 /dev/zero | tr '\\0' x; echo END"}`}}
	}

	// A short line, then one line over 50KB followed by a blank line (Pi 9e9609216, #12355).
	if strings.Contains(lastText, "Run: bash long line blank line") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"echo short; head -c 219000 /dev/zero | tr '\\0' y; printf 'END\\n\\n'"}`}}
	}

	// Long-output bash tool parity (exercises visual-truncate.ts via bash.ts collapse hint).
	if strings.Contains(lastText, "Run: bash long output") {
		return "tool", "", []testFauxToolCall{{Name: "bash", ArgsJSON: `{"command":"seq 1 30"}`}}
	}

	// Slow-output tool used by the live main-screen parity probe.
	if strings.Contains(lastText, "Run: tui live tool") {
		command := `for i in $(seq 1 24); do printf 'LIVE-TOOL-%02d\n' "$i"; sleep 0.04; done`
		if strings.Contains(lastText, "Run: tui live tool pause") {
			command = `for i in $(seq 1 24); do printf 'LIVE-TOOL-%02d\n' "$i"; if [ "$i" -eq 8 ]; then sleep 5; elif [ "$i" -eq 24 ]; then sleep 5; else sleep 0.04; fi; done`
		}
		return "tool", "", []testFauxToolCall{{
			Name: "bash",
			Args: map[string]any{"command": command},
		}}
	}

	// Tool result follow-ups dispatch from the latest user turn rather than
	// overlapping tool output or an older turn in a multi-turn fixture.
	if _, ok := last.(ToolResultMessage); ok {
		if strings.Contains(currentUserText, "Run: expr 20 + 22") {
			return "text", "42", nil
		}
		if strings.Contains(currentUserText, "Run: noncanonical read") || strings.Contains(currentUserText, "Run: extension argument coercion") {
			result := last.(ToolResultMessage)
			if result.IsError {
				return "error", lastText, nil
			}
			return "text", lastText, nil
		}
		if strings.Contains(currentUserText, "Run: read parity-read-target.txt") {
			return "text", "done", nil
		}
		if strings.Contains(currentUserText, "Run: write parity-write-output.txt") {
			return "text", "wrote", nil
		}
		if strings.Contains(currentUserText, "Run: parallel extension file mutation") {
			// The batch's results (write, patch_file, edit) lead to a read of the file; the read's result decides.
			if strings.Contains(lastText, "Successfully") || strings.Contains(lastText, "patch-file: appended") {
				return "tool", "", []testFauxToolCall{{Name: "read", ArgsJSON: `{"path":"parity-parallel-mutation-target.txt"}`}}
			}
			if strings.Contains(lastText, "BASE") && strings.Contains(lastText, "patched-A") {
				return "text", "parallel-mutation-done", nil
			}
			return "error", "test-faux: lost update: " + lastText, nil
		}
		if strings.Contains(currentUserText, "Run: write then edit parity-batched-target.txt") {
			if strings.Contains(historyText, "Successfully wrote") &&
				strings.Contains(historyText, "Successfully replaced 1 block(s) in parity-batched-target.txt.") {
				return "text", "batched-done", nil
			}
			return "error", "test-faux: batched mutation missing success markers", nil
		}
		if strings.Contains(currentUserText, "Run: mcp search cards") {
			if strings.Contains(historyText, "mcp-hit: cards guide") {
				return "text", "mcp-search-done", nil
			}
			return "error", "test-faux: mcp tool result missing the search hit", nil
		}
		if strings.Contains(currentUserText, "Run: ext tool ") {
			if last.(ToolResultMessage).IsError {
				return "text", "ext-tool-error: " + lastText, nil
			}
			return "text", "ext-tool-done: " + lastText, nil
		}
		if strings.Contains(currentUserText, "Run: extension echo hello") {
			if strings.Contains(historyText, "echo-bridge: hello") {
				return "text", "echo-bridge: hello", nil
			}
			return "error", "test-faux: extension tool result missing echo-bridge marker", nil
		}
		if strings.Contains(currentUserText, "Run: extension details") {
			if strings.Contains(historyText, "DETAILS_ALPHA_BRAVO_CHARLIE") && strings.Contains(historyText, "KILO_LIMA_TAIL") {
				return "text", "details-probe-done", nil
			}
			return "error", "test-faux: extension details marker missing", nil
		}
		if strings.Contains(currentUserText, "Run: extension render cards") {
			if strings.Contains(historyText, "done alpha") && strings.Contains(historyText, "cannot render delta") {
				return "text", "render-cards-done", nil
			}
			return "error", "test-faux: render card results missing", nil
		}
		if strings.Contains(currentUserText, "Run: extension UI dialogs") {
			for _, marker := range []string{"dialogs-ok:", "dialogs-cancelled:"} {
				if strings.Contains(historyText, marker) {
					return "text", marker + strings.SplitN(historyText, marker, 2)[1], nil
				}
			}
			return "error", "test-faux: extension UI result missing dialog marker", nil
		}
		if strings.Contains(currentUserText, "Run: two dialog tools") {
			return "text", "two-dialog-tools-done", nil
		}
		if strings.Contains(currentUserText, "Run: bash failing exit") {
			return "text", "failed-bash-done", nil
		}
		if strings.Contains(currentUserText, "Run: bash BLOCK_ME") {
			if strings.Contains(historyText, "parity-blocked") {
				return "text", "blocked:parity-blocked", nil
			}
			return "text", "not-blocked", nil
		}
		if strings.Contains(currentUserText, "Run: bash modified") {
			if strings.Contains(historyText, "[parity-modified]") {
				return "text", "modified:parity-modified", nil
			}
			return "text", "not-modified", nil
		}
		if strings.Contains(currentUserText, "Run: grep hello") {
			return "text", "found", nil
		}
		if strings.Contains(currentUserText, "Run: find txt files") || strings.Contains(currentUserText, "Run: find path glob") || strings.Contains(currentUserText, "Run: find dot slash glob") || strings.Contains(currentUserText, "Run: find anchored glob") || strings.Contains(currentUserText, "Run: find scoped ignores") {
			// fd traversal order is unspecified; upstream's find regression tests sort the paths too.
			paths := strings.Split(lastText, "\n")
			slices.Sort(paths)
			return "text", strings.Join(paths, "\n"), nil
		}
		if strings.Contains(currentUserText, "Run: ls here") {
			return "text", "listed-ls", nil
		}
		if strings.Contains(currentUserText, "Run: edit parity-edit-target.txt") {
			return "text", "edited", nil
		}
		if strings.Contains(currentUserText, "Run: tui live parallel tools") {
			return "text", "LIVE-PARALLEL-DONE", nil
		}
		if strings.Contains(currentUserText, "Run: tui live tool") {
			return "text", "LIVE-TOOL-DONE", nil
		}
		if strings.Contains(currentUserText, "Run: bash long last line") {
			// The tool's result is the answer, so the kept end of the line and the notice under it are what the scenario compares.
			return "text", lastText, nil
		}
		if strings.Contains(currentUserText, "Run: bash long line blank line") {
			return "text", lastText, nil
		}
		if strings.Contains(currentUserText, "Run: bash long output") {
			return "text", "ran", nil
		}
		if strings.Contains(currentUserText, "Run: parallel reads") {
			return "text", "parallel-done", nil
		}
		if strings.Contains(currentUserText, "Run: compact reads") {
			return "text", "compact-reads-done", nil
		}
		if strings.Contains(currentUserText, "Run: bash control-chars") {
			return "text", "sanitized", nil
		}
		if strings.Contains(currentUserText, "Run: bash with invalid args") || strings.Contains(currentUserText, "Run: tool key order") {
			return "text", lastText, nil
		}
	}

	if strings.Contains(lastText, "markdown parity fixture") {
		return "text", "# Fixture Heading\n\n> quoted line\ncontinued quote\n> - quoted bullet\n\n1. first item\n   1. nested ordered\n   - nested bullet\n\n| Name | Value |\n| --- | ---: |\n| alpha | 10 |\n| beta | `wrapped code sample` |\n\nRead [docs](https://example.com/docs)", nil
	}

	// Over-window threshold parity: normal response with usage above the
	// configured context window threshold. This must compact without retrying.
	if strings.Contains(lastText, "Trigger: over-window response") {
		return "text", "over-window-ok", nil
	}

	// Overflow error parity: provider returns an error matching the overflow
	// regex. Both binaries should detect it via IsContextOverflow.
	if strings.Contains(lastText, "Trigger: overflow error") {
		return "error", "prompt is too long: 500000 tokens > 200000 maximum", nil
	}
	if strings.Contains(lastText, "Send after overflow compaction") {
		return "text", "queued-after-compaction-ok", nil
	}

	// Sanitize parity: trigger bash with control-char output.
	if strings.Contains(lastText, "Run: bash control-chars") {
		return "tool", "", []testFauxToolCall{{
			Name: "bash",
			Args: map[string]any{"command": "printf 'hello\x01\x02world'"},
		}}
	}

	// Validation parity: trigger a tool call whose args fail schema validation.
	// Arrays cannot be coerced to a command string; numbers can.
	if strings.Contains(lastText, "Run: bash with invalid args") {
		return "tool", "", []testFauxToolCall{{
			Name: "bash",
			Args: map[string]any{"command": []any{}},
		}}
	}

	// Mermaid rendering parity: return a multi-line ```mermaid block so the
	// assistant markdown pipeline runs the Mermaid transformer + engine. The
	// rendered box-drawing diagram is theme-independent after ANSI
	// normalization, so pig and pi must produce the same plain art.
	if strings.Contains(lastText, "show mermaid flowchart") {
		return "text", "```mermaid\ngraph TD\n  A[Start] --> B[End]\n```", nil
	}

	// Generic "reply with exactly: <word>": used by tree parity scenarios
	// to populate session entries without a live model.
	if strings.Contains(lastText, "reply with exactly:") {
		after, ok := strings.CutPrefix(strings.TrimSpace(lastText), "reply with exactly:")
		if ok {
			return "text", strings.TrimSpace(after), nil
		}
		return "text", "done", nil
	}

	// Unknown slash parity: unresolved slash-prefixed text should reach the
	// model and produce a normal assistant response, not a local dispatcher
	// error. Keep this response generic; the test only cares that a response is
	// produced without the local error string.
	if strings.HasPrefix(strings.TrimSpace(lastText), "/help") {
		return "text", "Tell me what you want me to do and I will use the appropriate tools.", nil
	}

	return "error", `test-faux: unhandled request "` + lastText + `"`, nil
}

func historyText(msgs []Message) string {
	parts := make([]string, 0, len(msgs))
	for _, m := range msgs {
		parts = append(parts, messageText(m))
	}
	return strings.Join(parts, "\n\n")
}

func messageText(message Message) string {
	var parts []string
	switch message := message.(type) {
	case SystemMessage:
		return systemContentText(message.Content)
	case UserMessage:
		switch content := message.Content.(type) {
		case UserText:
			return string(content)
		case UserContentBlocks:
			for _, block := range content {
				if block, ok := block.(TextContent); ok {
					parts = append(parts, block.Text)
				}
			}
		}
	case AssistantMessage:
		for _, block := range message.Content {
			switch block := block.(type) {
			case TextContent:
				parts = append(parts, block.Text)
			case ThinkingContent:
				parts = append(parts, block.Thinking)
			case ToolCall:
				parts = append(parts, block.Name)
			}
		}
	case ToolResultMessage:
		for _, block := range message.Content {
			if block, ok := block.(TextContent); ok {
				parts = append(parts, block.Text)
			}
		}
	}
	return strings.Join(parts, "\n")
}

func messageImages(message Message) []ImageContent {
	var images []ImageContent
	switch message := message.(type) {
	case UserMessage:
		blocks, _ := message.Content.(UserContentBlocks)
		for _, block := range blocks {
			if block, ok := block.(ImageContent); ok {
				images = append(images, block)
			}
		}
	case ToolResultMessage:
		for _, block := range message.Content {
			if block, ok := block.(ImageContent); ok {
				images = append(images, block)
			}
		}
	}
	return images
}

// TestFauxInput is the input of the harness model faux-1 as test/parity/testdata/test-faux-provider.ts declares it: text and
// image, or text only under TEST_FAUX_TEXT_ONLY=1 (the scenarios of a read under a model without image input). The switch
// changes only the model's input.
func TestFauxInput() []string {
	//perf:ok read once per registration of the harness provider (coding/services.go registerHarnessTestFaux, the only caller), the moment test/parity/testdata/test-faux-provider.ts:727 reads process.env; a value kept for the process would outlive a test's Setenv
	if os.Getenv("TEST_FAUX_TEXT_ONLY") == "1" {
		return []string{"text"}
	}
	return []string{"text", "image"}
}
