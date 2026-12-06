package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/MichaelKinsy/PiG/durable/core/jv"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsjson"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonopts"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsonwire"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/lazyregexp"
	"github.com/MichaelKinsy/PiG/internal/orderedjson"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	port120iter "github.com/MichaelKinsy/PiG/internal/stdlib/iter"
	"github.com/MichaelKinsy/PiG/internal/stdlib/jsontext"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"io"
	"math"
	"net/http"
	"os"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
	"unicode/utf8"
)

// OpenAIConfig configures an OpenAI-compatible provider.
type OpenAIConfig struct {
	// BaseURL is the API base (default: https://api.openai.com/v1).
	BaseURL string
	// APIKey is the bearer token. May be empty for local endpoints.
	APIKey string
	// Model is the model name sent in the request.
	Model string
	// ModelMetadata supplies the selected model's capabilities and thinking map without falling back to a same-named catalog entry.
	ModelMetadata *Model
	// ThinkingLevelMap supplies an explicit map when selected ModelMetadata is absent.
	ThinkingLevelMap ThinkingLevelMap
	// ProviderID is the provider label (e.g. "openai", "openrouter", "ollama").
	ProviderID string
	// ExtraHeaders are added to every request.
	ExtraHeaders   map[string]string
	SamplingParams map[string]any
	// SamplingParamsByThinkingLevel overrides SamplingParams for the effective thinking level.
	SamplingParamsByThinkingLevel SamplingParamsByThinkingLevel
	// SamplingParamsOrder and SamplingParamsByThinkingLevelOrder are Model.SamplingParamsOrder and Model.SamplingParamsByThinkingLevelOrder.
	SamplingParamsOrder                []string
	SamplingParamsByThinkingLevelOrder map[ModelThinkingLevel][]string
	// Env holds provider-scoped environment overrides that take precedence over
	// the process environment when resolving provider configuration such as
	// PI_CACHE_RETENTION and Cloudflare base-URL placeholders. Mirrors the
	// upstream StreamOptions.env threaded into the provider.
	Env ProviderEnv

	// Compat controls behavior for non-standard OpenAI-compatible endpoints.
	// Mirrors upstream OpenAICompletionsCompat.
	Compat *OpenAICompat

	// GetAPIKey is an optional callback for dynamically obtaining the bearer
	// token (e.g. refreshing an OAuth access token). When set, takes precedence
	// over APIKey. Called once per Stream() invocation.
	GetAPIKey func(ctx context.Context) (string, error)
	// GetBaseURL is an optional callback for dynamically resolving the base URL
	// (e.g. extracting proxy-ep from a refreshed Copilot token). When set,
	// takes precedence over BaseURL. Called once per Stream() invocation.
	GetBaseURL func(ctx context.Context) (string, error)
	// DynamicHeaders, when set, is called per-request with the StreamOptions
	// and returns headers to add to that request (e.g. Copilot's X-Initiator).
	DynamicHeaders func(transcript TranscriptContext, opts StreamOptions) map[string]string
	// pig additive (D36): opt in to TLS without certificate verification.
	Insecure bool

	// requestModel is the model sent on the wire (an Azure deployment name) without changing the logical model.
	requestModel string
}

// OpenAICompat controls behavior for non-standard OpenAI-compatible endpoints
// (Ollama, vLLM, LiteLLM, MLX, etc.).
// Mirrors upstream OpenAICompletionsCompat (types.ts).
type OpenAICompat struct {
	SupportsDeveloperRole                       *bool  `json:"supportsDeveloperRole,omitempty"`
	SupportsReasoningEffort                     *bool  `json:"supportsReasoningEffort,omitempty"`
	SupportsStore                               *bool  `json:"supportsStore,omitempty"`
	SupportsUsageInStreaming                    *bool  `json:"supportsUsageInStreaming,omitempty"`
	SupportsFinishReason                        *bool  `json:"supportsFinishReason,omitempty"`
	MaxTokensField                              string `json:"maxTokensField,omitempty"`
	RequiresToolResultName                      *bool  `json:"requiresToolResultName,omitempty"`
	RequiresAssistantAfterToolResult            *bool  `json:"requiresAssistantAfterToolResult,omitempty"`
	RequiresNonNullAssistantContent             *bool  `json:"requiresNonNullAssistantContent,omitempty"`
	RequiresToolsWithToolHistory                *bool  `json:"requiresToolsWithToolHistory,omitempty"`
	RequiresThinkingAsText                      *bool  `json:"requiresThinkingAsText,omitempty"`
	RequiresReasoningContentOnAssistantMessages *bool  `json:"requiresReasoningContentOnAssistantMessages,omitempty"`
	SupportsOpenAIGrammarTools                  *bool  `json:"supportsOpenAIGrammarTools,omitempty"`
	SupportsExplicitPromptCacheMode             *bool  `json:"supportsExplicitPromptCacheMode,omitempty"`
	SupportsStrictTools                         *bool  `json:"supportsStrictTools,omitempty"`
	// ThinkingFormat controls how reasoning/thinking content is sent to the provider.
	// Values: "openai" (default), "deepseek", "zai", "qwen", "openrouter".
	// - "openai": standard reasoning_effort parameter
	// - "deepseek": thinking: {type:"enabled"|"disabled"} plus reasoning_effort
	// - "zai": zai-specific thinking format
	// - "qwen": QwenThinkingType with content_type: "thinking"
	// - "openrouter": openrouter reasoning with include_reasoning: true
	ThinkingFormat string `json:"thinkingFormat,omitempty"`
	// CacheControlFormat selects cache markers on the first instruction's last text part, last tool definition, and last user/assistant/tool text part.
	// Values: "" (none), "anthropic".
	CacheControlFormat         string `json:"cacheControlFormat,omitempty"`
	SendSessionAffinityHeaders *bool  `json:"sendSessionAffinityHeaders,omitempty"`
	SupportsStrictMode         *bool  `json:"supportsStrictMode,omitempty"`
	// SupportsReasoningReplay reports whether Bedrock Converse accepts reasoning blocks from earlier assistant messages (default true).
	SupportsReasoningReplay *bool `json:"supportsReasoningReplay,omitempty"`
	// OpenRouterRouting contains OpenRouter-specific routing config.
	OpenRouterRouting  OpenRouterRouting                 `json:"openRouterRouting,omitempty"`
	ChatTemplateKwargs map[string]ChatTemplateKwargValue `json:"chatTemplateKwargs,omitempty"`
	VLLMPriority       *float64                          `json:"vllmPriority,omitempty"`
	// VercelGatewayRouting contains Vercel AI Gateway routing preferences.
	VercelGatewayRouting            *VercelGatewayRouting `json:"vercelGatewayRouting,omitempty"`
	SupportsLongCacheRetention      *bool                 `json:"supportsLongCacheRetention,omitempty"`
	SendSessionIdHeader             *bool                 `json:"sendSessionIdHeader,omitempty"`
	SupportsEagerToolInputStreaming *bool                 `json:"supportsEagerToolInputStreaming,omitempty"`
	SupportsCacheControlOnTools     *bool                 `json:"supportsCacheControlOnTools,omitempty"`
	// ForceAdaptiveThinking forces adaptive thinking (type: "adaptive"
	// + output_config.effort) regardless of model ID. Built-in models
	// set this in generated metadata. Custom Anthropic-compatible
	// providers can set it for any model requiring adaptive format.
	ForceAdaptiveThinking *bool `json:"forceAdaptiveThinking,omitempty"`
	// AllowEmptySignature preserves thinking blocks with empty signatures
	// instead of converting them to text. For Anthropic-compatible
	// providers that return empty thinking signatures.
	AllowEmptySignature *bool `json:"allowEmptySignature,omitempty"`
	// SupportsTemperature indicates whether the model accepts temperature.
	// Claude Opus 4.7+ rejects non-default temperature values.
	SupportsTemperature *bool `json:"supportsTemperature,omitempty"`
	ZaiToolStream       *bool `json:"zaiToolStream,omitempty"`
	// DeferredToolsMode selects provider-specific deferred-tool
	// serialization on OpenAI Completions. Only "kimi" is defined
	// (Moonshot Kimi). Empty = no deferred-tool handling.
	DeferredToolsMode string `json:"deferredToolsMode,omitempty"`
	// SessionAffinityFormat selects which session-affinity headers are sent
	// from options.SessionID. "openai" sends session_id + x-client-request-id
	// + x-session-affinity (Completions) / session-id + x-client-request-id
	// (Responses); "openai-nosession" omits the session header; "openrouter" sends
	// x-session-id. Empty = auto-detect (openrouter base URL => "openrouter",
	// else "openai"). Replaces the pre-0.81 sendSessionIdHeader flag.
	SessionAffinityFormat SessionAffinityFormat `json:"sessionAffinityFormat,omitempty"`
	// PromptCacheKeyMode controls the prompt_cache_key request field. Empty = auto (see PromptCacheKeyAuto).
	PromptCacheKeyMode PromptCacheKeyMode `json:"promptCacheKeyMode,omitempty"`
	// SupportsToolSearch indicates the model supports client-executed tool
	// search for deferred tools (OpenAI Responses). Default: false.
	SupportsToolSearch      *bool `json:"supportsToolSearch,omitempty"`
	SupportsMaxOutputTokens *bool `json:"supportsMaxOutputTokens,omitempty"`
	// SupportsToolReferences indicates the provider supports deferred tools
	// loaded by tool_reference blocks in tool results (Anthropic Messages).
	// Default: true for first-party Anthropic except Haiku / pre-Claude-4.5.
	// ChatTemplateArgs are provider-specific vLLM/Baseten chat-template values.
	ChatTemplateArgs            map[string]any `json:"chatTemplateArgs,omitempty"`
	SupportsThinkingTokenBudget *bool          `json:"supportsThinkingTokenBudget,omitempty"`
	// ThinkingTokenBudgetField selects the budget wire field and takes precedence over SupportsThinkingTokenBudget.
	ThinkingTokenBudgetField       ThinkingTokenBudgetField `json:"thinkingTokenBudgetField,omitempty"`
	SupportsAdditionalTools        *bool                    `json:"supportsAdditionalTools,omitempty"`
	SupportsMidConvoEffort         *bool                    `json:"supportsMidConvoEffort,omitempty"`
	SupportsMidConvoSystemMessages *bool                    `json:"supportsMidConvoSystemMessages,omitempty"`
	SupportsMidConvoToolAdditions  *bool                    `json:"supportsMidConvoToolAdditions,omitempty"`
	SupportsMidConvoToolChanges    *bool                    `json:"supportsMidConvoToolChanges,omitempty"`
	// SupportsMessageThreads reports whether the endpoint supports Anthropic message threads. Unset, it is true for a baseUrl on api.anthropic.com and false otherwise.
	SupportsMessageThreads *bool                           `json:"supportsMessageThreads,omitempty"`
	AllowedFallbackModels  []AnthropicAllowedFallbackModel `json:"allowedFallbackModels,omitempty"`
	// Extra holds the members PiG does not model, as written. Pi's compat schemas allow additional properties and a compat object keeps
	// them (model-config.ts getProvider, provider-composer.ts mergeCompat), so a custom API can read its own compat settings.
	Extra map[string]json.RawMessage `json:"-"`
	// objectOrder is the member order of OpenRouterRouting, ChatTemplateKwargs and ChatTemplateArgs, nested objects included, where the JSON the
	// compat was decoded from or a merge of two compats lists them in another order than the sorted one encoding/json writes. A compat
	// built in Go has none.
	objectOrder schemaObjectOrder
}

func ptrBool(v bool) *bool { return compat.Ptr(v) }

type openAIProvider struct {
	cfg    OpenAIConfig
	client *http.Client

	// compatProviderID and compatBaseURL preserve the model's own provider ID
	// and base URL as given before NewOpenAIProvider applies HTTP defaults, so
	// detectOpenAICompletionsCompat mirrors Pi's detectCompat(model) (which
	// reads model.provider and model.baseUrl directly). When both ProviderID
	// and BaseURL are omitted, NewOpenAIProvider defaults both to OpenAI direct
	// (matching prompt_cache_key on the defaulted BaseURL). When constructed
	// via a struct literal, compatIdentitySet is false and compat() reads
	// p.cfg.ProviderID and p.cfg.BaseURL.
	compatIdentitySet bool
	compatProviderID  string
	compatBaseURL     string

	compatOnce     sync.Once
	resolvedCompat *OpenAICompat
}

// compat is the model's resolved compat settings (openai-completions.ts getCompat): detected from the provider, base URL and model id, then
// overlaid with the model's own. It is never nil.
func (p *openAIProvider) compat() *OpenAICompat {
	p.compatOnce.Do(func() {
		providerID, baseURL := p.cfg.ProviderID, p.cfg.BaseURL
		if p.compatIdentitySet {
			providerID, baseURL = p.compatProviderID, p.compatBaseURL
		}
		p.resolvedCompat = getOpenAICompletionsCompat(providerID, baseURL, p.cfg.Model, p.cfg.Compat)
	})
	return p.resolvedCompat
}

// NewOpenAIProvider creates a Provider backed by the OpenAI Completions API.
func NewOpenAIProvider(cfg OpenAIConfig) Provider {
	compatProviderID := cfg.ProviderID
	compatBaseURL := cfg.BaseURL
	if cfg.BaseURL == "" {
		cfg.BaseURL = "https://api.openai.com/v1"
	}
	if cfg.ProviderID == "" {
		cfg.ProviderID = "openai"
	}
	if compatProviderID == "" && compatBaseURL == "" {
		compatProviderID = cfg.ProviderID
		compatBaseURL = cfg.BaseURL
	}
	return &openAIProvider{
		cfg:               cfg,
		client:            newStreamingHTTPClient(cfg.Insecure),
		compatIdentitySet: true,
		compatProviderID:  compatProviderID,
		compatBaseURL:     compatBaseURL,
	}
}

func (p *openAIProvider) ID() string { return p.cfg.ProviderID }

// thinkingModel resolves the selected model's thinking metadata: the selected ModelMetadata, else the catalog entry for the configured model, with an explicit ThinkingLevelMap taking precedence.
func (p *openAIProvider) thinkingModel() *Model {
	if p.cfg.ModelMetadata != nil {
		return p.cfg.ModelMetadata
	}
	model := &Model{ID: p.cfg.Model, Capabilities: ModelCapabilities{MaxThinking: ThinkingLevelHigh}}
	if generated, ok := LookupModelExact(p.cfg.ProviderID + "/" + p.cfg.Model); ok {
		model = generated.ToModel()
	} else if p.cfg.ProviderID == "openrouter" {
		if generated, ok := LookupModel(p.cfg.Model); ok {
			model = generated.ToModel()
		} else if generated, ok := LookupModel(strings.TrimPrefix(p.cfg.Model, "openrouter/")); ok {
			model = generated.ToModel()
		}
	} else if generated, ok := LookupModel(p.cfg.ProviderID + "/" + p.cfg.Model); ok {
		model = generated.ToModel()
	} else if generated, ok := LookupModel(p.cfg.Model); ok {
		model = generated.ToModel()
	}
	if p.cfg.ThinkingLevelMap != nil {
		model.ThinkingLevelMap = cloneThinkingLevelMap(p.cfg.ThinkingLevelMap)
		model.Capabilities.MaxThinking = thinkingMaxLevel(true, model.ThinkingLevelMap)
	}
	return model
}

// samplingModel is the model view resolveSamplingParams reads: reasoning support and the thinking map clamp the level, and the configured defaults and per-level overrides are merged.
func (p *openAIProvider) samplingModel(reasoning bool) *Model {
	model := &Model{SamplingParams: p.cfg.SamplingParams, SamplingParamsByThinkingLevel: p.cfg.SamplingParamsByThinkingLevel, SamplingParamsOrder: p.cfg.SamplingParamsOrder, SamplingParamsByThinkingLevelOrder: p.cfg.SamplingParamsByThinkingLevelOrder}
	if reasoning {
		model.ProviderMeta.Reasoning = true
		model.ThinkingLevelMap = p.thinkingModel().ThinkingLevelMap
	}
	return model
}

// completionsSamplingLevel is the thinking level whose sampling overrides apply: the request effort, else the simple reasoning level, else off (openai-completions.ts buildParams).
func completionsSamplingLevel(opts StreamOptions) ModelThinkingLevel {
	switch {
	case opts.ReasoningEffort != "":
		return ModelThinkingLevel(opts.ReasoningEffort)
	case opts.Thinking != "":
		return ModelThinkingLevel(opts.Thinking)
	}
	return ThinkingOff
}

// systemPromptRole returns "developer" for reasoning models on supported endpoints,
// "system" otherwise. Mirrors upstream openai-completions.ts:683-684:
//
//	const useDeveloperRole = model.reasoning && compat.supportsDeveloperRole;
func (p *openAIProvider) systemPromptRole(isReasoning bool) string {
	if isReasoning && *p.compat().SupportsDeveloperRole {
		return "developer"
	}
	return "system"
}

// compatBool returns the compat flag value, or the default if the resolved compat does not set it.
func (p *openAIProvider) compatBool(getter func(*OpenAICompat) *bool, defaultVal bool) bool {
	if v := getter(p.compat()); v != nil {
		return *v
	}
	return defaultVal
}

// maxTokensField returns "max_completion_tokens" (OpenAI standard) or "max_tokens" (compat).
func (p *openAIProvider) maxTokensField() string {
	return p.compat().MaxTokensField
}

// cacheControlFormat returns the cache control format ("anthropic" or "").
func (p *openAIProvider) cacheControlFormat() string {
	return p.compat().CacheControlFormat
}

// toolAnchors says which of a conversation's system messages carry their own tool changes in place: those from index from on. The zero
// value anchors none. It is a value, not a function, so a request build allocates no closure for it.
type toolAnchors struct {
	enabled bool
	from    int
}

func (anchors toolAnchors) anchored(systemIndex int) bool {
	return anchors.enabled && systemIndex >= anchors.from
}

// convertMessagesWithCompat wraps convertMessages with compat-aware transformations:
// - requiresAssistantAfterToolResult: inserts assistant bridge messages
// - requiresToolResultName: adds name field to tool result messages
// - requiresThinkingAsText: converts thinking blocks to <thinking> text
// Mirrors upstream openai-completions.ts convertMessages (lines 680-870).
func (p *openAIProvider) convertMessagesWithCompat(msgs []Message, grammarProps map[string]string, instructionRole string, anchors toolAnchors, isReasoning bool, leadingSlots int) ([]oaiMessage, error) {
	requiresAssistant := p.compatBool(func(c *OpenAICompat) *bool { return c.RequiresAssistantAfterToolResult }, false)
	requiresNonNullContent := p.compatBool(func(c *OpenAICompat) *bool { return c.RequiresNonNullAssistantContent }, false)
	requiresName := p.compatBool(func(c *OpenAICompat) *bool { return c.RequiresToolResultName }, false)
	requiresThinkingAsText := p.compatBool(func(c *OpenAICompat) *bool { return c.RequiresThinkingAsText }, false)
	requiresReasoningContent := p.compatBool(func(c *OpenAICompat) *bool { return c.RequiresReasoningContentOnAssistantMessages }, false)
	out, err := convertCompletionsMessages(msgs, completionsConvertOptions{
		requiresToolResultName:           requiresName,
		reasoningContentOnAssistant:      requiresReasoningContent && isReasoning,
		supportsImages:                   p.modelSupportsImages(),
		grammarProps:                     grammarProps,
		thinkingAsText:                   requiresThinkingAsText,
		requiresAssistantAfterToolResult: requiresAssistant,
		requiresNonNullAssistantContent:  requiresNonNullContent,
		instructionRole:                  instructionRole,
		leadingSlots:                     leadingSlots,
		systemTools: func(systemIndex int, message SystemMessage) ([]oaiTool, error) {
			if !anchors.anchored(systemIndex) || len(message.ToolsAdded) == 0 {
				return nil, nil
			}
			return p.convertTools(message.ToolsAdded)
		},
	})
	if err != nil {
		return nil, err
	}
	if p.cfg.ProviderID == "opencode-go" {
		for index := range out {
			if out[index].Role == "assistant" && out[index].Reasoning != "" && out[index].ReasoningContent == nil {
				out[index].ReasoningContent = compat.Ptr(out[index].Reasoning)
				out[index].Reasoning = ""
			}
		}
	}

	return out, nil
}

func (p *openAIProvider) Close() error { return nil }

// ─── Request / response wire types ───────────────────────────────────────────

type oaiMessage struct {
	Role       string `json:"role"`
	Content    any    `json:"content"` // string | []oaiContentPart
	ToolCallID string `json:"tool_call_id,omitempty"`
	ToolName   string `json:"name,omitempty"` // for tool results when requiresToolResultName=true
	// The field a thinking block replays under is assigned before tool_calls (openai-completions.ts:1342, :1356).
	Reasoning        string               `json:"reasoning,omitempty"`
	ReasoningContent *string              `json:"reasoning_content,omitempty"`
	ReasoningText    string               `json:"reasoning_text,omitempty"`
	ToolCalls        []oaiRequestToolCall `json:"tool_calls,omitempty"`
	ReasoningDetails []json.RawMessage    `json:"reasoning_details,omitempty"`
	ReasoningOpaque  string               `json:"reasoning_opaque,omitempty"`
	// Tools makes a tool-bearing system message that loads tools in place
	// (Kimi mid-conversation tool additions).
	Tools []oaiTool `json:"tools,omitempty"`
	// reasoningContentLast marks the empty reasoning_content of compat.requiresReasoningContentOnAssistantMessages, which Pi assigns
	// after tool_calls and reasoning_details (openai-completions.ts:1383-1387).
	reasoningContentLast bool
}

// MarshalJSON sends a tool-bearing system message as {role, tools} without
// content. Mirrors upstream KimiToolSystemMessageParam.
func (oaiMessage) carriesRequestStrings() {}

// encodesRequestStrings: no field of the completions request, nor of a message in it, writes a string in another form than its own.
func (oaiRequest) encodesRequestStrings() {}

func (message oaiMessage) MarshalJSON() ([]byte, error) {
	return jsstring.MarshalKeepingSurrogates(message.wire())
}

func (message oaiMessage) wire() any {
	type wire oaiMessage
	switch {
	case message.Tools != nil:
		return struct {
			Role  string    `json:"role"`
			Tools []oaiTool `json:"tools"`
		}{message.Role, message.Tools}
	case message.reasoningContentLast:
		return struct {
			Role             string               `json:"role"`
			Content          any                  `json:"content"`
			Reasoning        string               `json:"reasoning,omitempty"`
			ReasoningText    string               `json:"reasoning_text,omitempty"`
			ToolCalls        []oaiRequestToolCall `json:"tool_calls,omitempty"`        //portlint:allow emptydrop Pi sets tool_calls only when the message has calls (openai-completions.ts:1355)
			ReasoningDetails []json.RawMessage    `json:"reasoning_details,omitempty"` //portlint:allow emptydrop Pi sets reasoning_details only when it kept some (openai-completions.ts:1378)
			ReasoningOpaque  string               `json:"reasoning_opaque,omitempty"`
			ReasoningContent *string              `json:"reasoning_content,omitempty"`
		}{message.Role, message.Content, message.Reasoning, message.ReasoningText, message.ToolCalls, message.ReasoningDetails, message.ReasoningOpaque, message.ReasoningContent}
	}
	return wire(message)
}

// oaiCacheControl mirrors Anthropic's cache_control annotation.
type oaiCacheControl struct {
	Type string `json:"type"` // "ephemeral"
	TTL  string `json:"ttl,omitempty"`
}

// oaiContentPart writes cache_control last: addCacheControlToMessage creates it after the text part's members (openai-completions.ts:1165-1186).
type oaiContentPart struct {
	Type string `json:"type"`
	// Text is a pointer so a text part whose sanitized text is empty keeps its "text":"" member, as Pi writes it; an image part has none.
	Text     *string `json:"text,omitempty"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url,omitempty"`
	CacheControl *oaiCacheControl `json:"cache_control,omitempty"`
}

// oaiRequestToolCall is a tool call in a request assistant message. Unlike the
// streaming delta tool call (oaiToolCall), it carries no index field: upstream
// ChatCompletionMessageToolCall (openai-completions.ts:1188-1210) emits only
// id, type, and function.
type oaiRequestToolCall struct {
	ID       string                      `json:"id"`
	Type     string                      `json:"type"` // "function" | "custom"
	Function *oaiRequestToolCallFunction `json:"function,omitempty"`
	Custom   *oaiRequestToolCallCustom   `json:"custom,omitempty"`
}

type oaiRequestToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// oaiRequestToolCallCustom replays a prior grammar tool call. Mirrors
// openai-completions.ts:1189-1198.
type oaiRequestToolCallCustom struct {
	Name  string `json:"name"`
	Input string `json:"input"`
}

type oaiToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type oaiToolCall struct {
	ID       string               `json:"id"`
	Type     string               `json:"type"` // "function" | "custom"
	Function *oaiToolCallFunction `json:"function"`
	// Custom carries a streamed grammar tool call. Its Input is a raw grammar
	// string that is reconstructed into JSON arguments. Mirrors
	// openai-completions.ts StreamingToolCallDelta.custom.
	Custom *struct {
		Name  string `json:"name"`
		Input string `json:"input"`
	} `json:"custom,omitempty"`
	Index *int `json:"index"`
}

// oaiTool writes cache_control last: applyAnthropicCacheControl assigns it to the tool convertTools built (openai-completions.ts:1125-1135).
type oaiTool struct {
	Type         string           `json:"type"` // "function" | "custom"
	Function     *oaiToolFunction `json:"function,omitempty"`
	Custom       *oaiCustomTool   `json:"custom,omitempty"`
	CacheControl *oaiCacheControl `json:"cache_control,omitempty"`
}

type oaiToolFunction struct {
	parameterOrder schemaObjectOrder
	Name           string         `json:"name"`
	Description    string         `json:"description"`
	Parameters     map[string]any `json:"parameters"`
	Strict         *bool          `json:"strict,omitempty"`
}

// MarshalJSON writes the parameters with the tool schema's own member order (convertTools passes tool.parameters through).
func (f oaiToolFunction) MarshalJSON() ([]byte, error) {
	wire, err := f.wire()
	if err != nil {
		return nil, err
	}
	// The name and the description are written as JSON.stringify writes them: a lone UTF-16 surrogate as its escape (openai-completions.ts convertTools).
	return jsstring.MarshalKeepingSurrogates(wire)
}

// oaiToolFunctionWire is the value oaiToolFunction's MarshalJSON writes.
type oaiToolFunctionWire struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
	Strict      *bool           `json:"strict,omitempty"`
}

func (f oaiToolFunction) wire() (oaiToolFunctionWire, error) {
	parameters, err := marshalToolParameters(f.Parameters, f.parameterOrder)
	if err != nil {
		return oaiToolFunctionWire{}, err
	}
	return oaiToolFunctionWire{f.Name, f.Description, parameters, f.Strict}, nil
}

// oaiCustomTool is a grammar-constrained-sampling tool. Unlike responses, the
// completions API nests the grammar under custom.format.grammar. Mirrors
// openai-completions.ts:1345-1358.
type oaiCustomTool struct {
	Name        string              `json:"name"`
	Description string              `json:"description"`
	Format      oaiCustomToolFormat `json:"format"`
}

type oaiCustomToolFormat struct {
	Type    string               `json:"type"` // "grammar"
	Grammar oaiCustomToolGrammar `json:"grammar"`
}

type oaiCustomToolGrammar struct {
	Syntax     string `json:"syntax"` // "lark" | "regex"
	Definition string `json:"definition"`
}

// oaiRequest is the openai-completions request body. JSON.stringify writes params in the order buildParams creates its keys, so the fields
// follow that order (openai-completions.ts:822-1001): the literal (model, messages, stream, prompt_cache_key, prompt_cache_retention), then
// stream_options, store, the max-tokens field, temperature, tools, tool_stream, tool_choice, priority, the thinking-format members, the
// thinking budget field, provider and providerOptions. Each thinking format sets a subset of its members in this order.
type oaiRequest struct {
	Model    string       `json:"model"`
	Messages []oaiMessage `json:"messages"`
	Stream   bool         `json:"stream"`
	// PromptCacheKey enables server-side prompt caching (OpenAI). Value is
	// the session ID; repeated calls with the same key skip re-processing
	// the unchanged prefix. Mirrors upstream openai-completions.ts:826-829.
	PromptCacheKey *string `json:"prompt_cache_key,omitempty"`
	// PromptCacheRetention controls how long cached prompts are kept.
	// Value "24h" for long retention. Mirrors upstream :830.
	PromptCacheRetention *string `json:"prompt_cache_retention,omitempty"`
	StreamOptions        *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options,omitempty"`
	// Store enables server-side storage of the conversation. Gated on compat.supportsStore.
	Store *bool `json:"store,omitempty"`
	// MaxTokens and MaxCompletionTokens are mutually exclusive: one is set
	// based on compat.maxTokensField. Default: "max_completion_tokens" for
	// api.openai.com, "max_tokens" for everything else.
	MaxTokens           int      `json:"max_tokens,omitempty"`
	MaxCompletionTokens int      `json:"max_completion_tokens,omitempty"`
	Temperature         *float64 `json:"temperature,omitempty"`
	// Tools is a pointer so the request can express the three states upstream
	// separates (openai-completions.ts:855-863): a populated array, an explicit
	// empty array required by Anthropic-via-proxy backends once the conversation
	// carries tool history, and the omitted field. A plain slice with omitempty
	// cannot represent the empty-but-present case.
	Tools      *[]oaiTool `json:"tools,omitempty"`
	ToolStream *bool      `json:"tool_stream,omitempty"`
	ToolChoice any        `json:"tool_choice,omitempty"`
	Priority   *float64   `json:"priority,omitempty"`
	Thinking   any        `json:"thinking,omitempty"`
	// EnableThinking / ChatTemplateKwargs carry the qwen and qwen-chat-template
	// thinking formats. Mirrors openai-completions.ts:893-910.
	EnableThinking     *bool `json:"enable_thinking,omitempty"`
	ChatTemplateKwargs any   `json:"chat_template_kwargs,omitempty"`
	ChatTemplateArgs   any   `json:"chat_template_args,omitempty"`
	Reasoning          any   `json:"reasoning,omitempty"`
	// ReasoningEffort maps to upstream reasoning_effort for models that support
	// extended reasoning (o1, o3, claude via Copilot, etc.).
	// Values: "low", "medium", "high" (or absent for no extended reasoning). A thinkingLevelMap entry that is the empty string is sent as "".
	ReasoningEffort *string `json:"reasoning_effort,omitempty"`
	// The thinking budget goes to the one field compat.thinkingTokenBudgetField names (openai-completions.ts:982-984).
	ThinkingTokenBudget  int `json:"thinking_token_budget,omitempty"`
	ThinkingBudget       int `json:"thinking_budget,omitempty"`
	ThinkingBudgetTokens int `json:"thinking_budget_tokens,omitempty"`
	// Provider/ProviderOptions carry OpenRouter / Vercel AI Gateway routing
	// preferences. Mirrors openai-completions.ts:988-1000.
	Provider        any `json:"provider,omitempty"`
	ProviderOptions any `json:"providerOptions,omitempty"`
}

// oaiThinkingToggle is the `thinking` member of the zai and deepseek formats, with the members in the order of Pi's literals
// (openai-completions.ts:876, :917-919).
type oaiThinkingToggle struct {
	Type          string `json:"type"`
	ClearThinking *bool  `json:"clear_thinking,omitempty"`
}

// SSE chunk types
type oaiDelta struct {
	Role             string            `json:"role,omitempty"`
	Content          string            `json:"content,omitempty"`
	ToolCalls        []oaiToolCall     `json:"tool_calls,omitempty"`
	ReasoningDetails []json.RawMessage `json:"reasoning_details,omitempty"`
	ReasoningContent string            `json:"reasoning_content,omitempty"`
	Reasoning        string            `json:"reasoning,omitempty"`
	ReasoningText    string            `json:"reasoning_text,omitempty"`
	ReasoningOpaque  string            `json:"reasoning_opaque,omitempty"`
}

type oaiChunkChoice struct {
	Delta              oaiDelta `json:"delta"`
	FinishReason       string   `json:"finish_reason"`
	NativeFinishReason string   `json:"native_finish_reason"`
	// finishReasonNotString marks a FinishReason that is the String() form of a finish_reason that was not a string.
	finishReasonNotString bool
	Index                 int `json:"index"`
	// Usage is the Moonshot-style usage carried on the choice instead of the chunk.
	Usage *oaiUsage `json:"usage"`
}

// oaiUsage is the raw chunk usage. Cache-read counts are pointers because
// upstream picks the first one that is present (??), including a present 0.
type oaiUsage struct {
	PromptTokens         int  `json:"prompt_tokens"`
	CompletionTokens     int  `json:"completion_tokens"`
	CachedTokens         *int `json:"cached_tokens,omitempty"`
	PromptCacheHitTokens *int `json:"prompt_cache_hit_tokens,omitempty"`
	PromptTokensDetails  *struct {
		CachedTokens     *int `json:"cached_tokens,omitempty"`
		CacheWriteTokens int  `json:"cache_write_tokens,omitempty"`
	} `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens,omitempty"`
	} `json:"completion_tokens_details,omitempty"`
	// ReasoningTokens is the count at the top level of usage, where GitHub Copilot reports it (Pi 86918f9eeb, #12019).
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// parseChunkUsage mirrors upstream openai-completions.ts parseChunkUsage.
// cached_tokens counts cache reads; a separately reported cache_write_tokens
// is not subtracted from it, and both leave the uncached input.
func parseChunkUsage(raw *oaiUsage, cost ModelCost) *Usage {
	cacheReadTokens := 0
	cacheWriteTokens := 0
	if raw.PromptTokensDetails != nil {
		cacheWriteTokens = raw.PromptTokensDetails.CacheWriteTokens
	}
	switch {
	case raw.PromptTokensDetails != nil && raw.PromptTokensDetails.CachedTokens != nil:
		cacheReadTokens = *raw.PromptTokensDetails.CachedTokens
	case raw.PromptCacheHitTokens != nil:
		cacheReadTokens = *raw.PromptCacheHitTokens
	case raw.CachedTokens != nil:
		cacheReadTokens = *raw.CachedTokens
	}
	input := compat.Max(0, raw.PromptTokens-cacheReadTokens-cacheWriteTokens)
	// `completion_tokens_details?.reasoning_tokens || rawUsage.reasoning_tokens || 0`: the top-level count when the nested one is missing or 0.
	reasoning := 0
	if raw.CompletionTokensDetails != nil {
		reasoning = raw.CompletionTokensDetails.ReasoningTokens
	}
	if reasoning == 0 {
		reasoning = raw.ReasoningTokens
	}
	usage := &Usage{
		Input:       input,
		Output:      raw.CompletionTokens,
		CacheRead:   cacheReadTokens,
		CacheWrite:  cacheWriteTokens,
		Reasoning:   &reasoning,
		TotalTokens: input + raw.CompletionTokens + cacheReadTokens + cacheWriteTokens,
	}
	calculateUsageCost(cost, usage)
	return usage
}

type oaiChunk struct {
	ID      string           `json:"id"`
	Model   json.RawMessage  `json:"model"`
	Choices []oaiChunkChoice `json:"choices"`
	Usage   *oaiUsage        `json:"usage"`
	Error   json.RawMessage  `json:"error,omitempty"`
}

// UnmarshalJSON rejects a JSON null choice element so the slow path routes it to normalizeOpenAIChunkJS
// (matching openai 7.59.0 normalizeChatCompletionChunk throwing TypeError on choice.finish_reason).
func (c *oaiChunkChoice) UnmarshalJSON(data []byte) error {
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return &json.UnmarshalTypeError{Value: "null", Type: reflect.TypeOf((*oaiChunkChoice)(nil)).Elem()}
	}
	type rawChoice oaiChunkChoice
	return jsstring.UnmarshalKeepingSurrogates(data, (*rawChoice)(c))
}

// ─── Message conversion ───────────────────────────────────────────────────────

// qwenReasoningEffort mirrors the qwen thinkingFormat branch of
// openai-completions.ts: enable_thinking always, plus reasoning_effort (mapped
// through thinkingLevelMap) when reasoning is on and the model supports it.
func qwenReasoningEffort(reasoningOn, supportsReasoningEffort bool, mappedEffort func() string) *string {
	if !reasoningOn || !supportsReasoningEffort {
		return nil
	}
	return compat.Ptr(mappedEffort())
}

// thinkingToReasoningEffort maps a ModelThinkingLevel to an OpenAI-compatible
// reasoning_effort string using the model's thinkingLevelMap when present.
// Returns "" when the requested level maps to disabled reasoning so callers
// can omit the field entirely.
func thinkingToReasoningEffort(model *Model, level ModelThinkingLevel) string {
	if model == nil {
		if level == ThinkingOff || level == "" {
			return ""
		}
		return string(level)
	}
	clamped := ClampThinkingLevel(model, level)
	if clamped == ThinkingOff || clamped == "" {
		return ""
	}
	if mapped, ok := model.ThinkingLevelMap[ModelThinkingLevel(clamped)]; ok && mapped != nil {
		return *mapped
	}
	return string(clamped)
}

// modelSupportsImages reports whether the configured model accepts image
// input. Mirrors upstream's `model.input.includes("image")` gate, resolving the
// catalog entry with the same precedence as reasoning-level resolution.
func (p *openAIProvider) modelSupportsImages() bool {
	if p.cfg.ModelMetadata != nil {
		return slices.Contains(p.cfg.ModelMetadata.Input, "image")
	}
	if generated, ok := LookupModelExact(p.cfg.ProviderID + "/" + p.cfg.Model); ok {
		return generated.ToCapabilities().SupportsImages
	}
	var generated *GeneratedModel
	var ok bool
	if p.cfg.ProviderID == "openrouter" {
		if generated, ok = LookupModel(p.cfg.Model); !ok {
			generated, ok = LookupModel(strings.TrimPrefix(p.cfg.Model, "openrouter/"))
		}
	} else if generated, ok = LookupModel(p.cfg.ProviderID + "/" + p.cfg.Model); !ok {
		generated, ok = LookupModel(p.cfg.Model)
	}
	if !ok || generated == nil {
		return false
	}
	return generated.ToCapabilities().SupportsImages
}

// convertMessages lowers the neutral message list into OpenAI Completions wire
// messages. supportsImages gates whether tool-result images are forwarded as a
// trailing user turn (OpenAI tool messages cannot carry image parts).
func convertMessages(messages []Message, supportsImages bool, grammarProps map[string]string) ([]oaiMessage, error) {
	return convertMessagesInternal(messages, supportsImages, grammarProps, false)
}

func convertMessagesInternal(messages []Message, supportsImages bool, grammarProps map[string]string, thinkingAsText bool) ([]oaiMessage, error) {
	return convertCompletionsMessages(messages, completionsConvertOptions{supportsImages: supportsImages, grammarProps: grammarProps, thinkingAsText: thinkingAsText, instructionRole: "system"})
}

// completionsConvertOptions are the inputs of upstream openai-completions.ts
// convertMessages that vary by model.
type completionsConvertOptions struct {
	supportsImages                   bool
	grammarProps                     map[string]string
	thinkingAsText                   bool
	requiresAssistantAfterToolResult bool
	// requiresNonNullAssistantContent sends "" instead of null content on replayed assistant messages that carry no text.
	requiresNonNullAssistantContent bool
	// requiresToolResultName adds the tool result's tool name to its message.
	requiresToolResultName bool
	// reasoningContentOnAssistant sets an empty reasoning_content on assistant messages that carry none (compat.requiresReasoningContentOnAssistantMessages with a reasoning model).
	reasoningContentOnAssistant bool
	instructionRole             string
	// leadingSlots is the number of zero messages the conversion leaves at the start of what it returns, for the caller to fill with the
	// messages that lead the request, so those are not prepended by copying every converted message.
	leadingSlots int
	// systemTools converts the tools a later system message loads in place, or returns none when the transcript does not anchor
	// additions. systemIndex counts the conversation's system messages from 0.
	systemTools func(systemIndex int, message SystemMessage) ([]oaiTool, error)
}

// convertCompletionsMessages converts the conversation after the leading
// system message. A later system message becomes a tool-bearing system
// message for its anchored additions, then its update text in the
// instruction role.
func convertCompletionsMessages(messages []Message, options completionsConvertOptions) ([]oaiMessage, error) {
	supportsImages, grammarProps, thinkingAsText := options.supportsImages, options.grammarProps, options.thinkingAsText
	out := make([]oaiMessage, options.leadingSlots, options.leadingSlots+len(messages))
	// lastRole is the role of the previous message that reached the end of the loop body; a message skipped as empty leaves it (openai-completions.ts convertMessages).
	lastRole, skipped := "", false
	systemIndex := 0
	for index := 0; index < len(messages); index++ {
		if _, user := messages[index].(UserMessage); user && options.requiresAssistantAfterToolResult && lastRole == "toolResult" {
			out = append(out, oaiMessage{Role: "assistant", Content: "I have processed the tool results."})
		}
		skipped = false
		switch message := messages[index].(type) {
		case SystemMessage:
			if options.systemTools != nil {
				tools, err := options.systemTools(systemIndex, message)
				if err != nil {
					return nil, err
				}
				if len(tools) > 0 {
					out = append(out, oaiMessage{Role: "system", Tools: tools})
				}
			}
			systemIndex++
			if text := RenderSystemMessageUpdate(message); text != "" {
				out = append(out, oaiMessage{Role: options.instructionRole, Content: sanitizeSurrogates(text)})
			}
		case UserMessage:
			switch content := message.Content.(type) {
			case UserText:
				out = append(out, oaiMessage{Role: "user", Content: sanitizeSurrogates(string(content))})
			case UserContentBlocks:
				var parts []oaiContentPart
				for _, block := range content {
					switch block := block.(type) {
					case TextContent:
						// Pi drops empty text parts so image-only messages stay valid for
						// compatible providers; the message is dropped only when empty.
						if block.Text != "" {
							parts = append(parts, oaiContentPart{Type: "text", Text: compat.Ptr(sanitizeSurrogates(block.Text))})
						}
					case ImageContent:
						parts = append(parts, oaiContentPart{Type: "image_url", ImageURL: &struct {
							URL string `json:"url"`
						}{URL: "data:" + block.MimeType + ";base64," + block.Data}})
					}
				}
				if len(parts) > 0 {
					out = append(out, oaiMessage{Role: "user", Content: parts})
				} else {
					skipped = true
				}
			}
		case AssistantMessage:
			converted := oaiMessage{Role: "assistant"}
			if options.requiresAssistantAfterToolResult || options.requiresNonNullAssistantContent {
				converted.Content = ""
			}
			// texts holds the sanitized text of each text block that is not blank; the array keeps the usual few off the heap.
			var textsInline [4]string
			texts := textsInline[:0]
			var thinking []ThinkingContent
			var legacyReasoningDetails []json.RawMessage
			for _, block := range message.Content {
				switch block := block.(type) {
				case TextContent:
					if trimJSWhitespace(block.Text) != "" {
						texts = append(texts, sanitizeSurrogates(block.Text))
					}
				case ThinkingContent:
					thinking = append(thinking, block)
				case ToolCall:
					if property, ok := grammarProps[block.Name]; ok {
						input, err := getGrammarToolInput(block.Name, block.Arguments, property)
						if err != nil {
							return nil, err
						}
						converted.ToolCalls = append(converted.ToolCalls, oaiRequestToolCall{ID: block.ID, Type: "custom", Custom: &oaiRequestToolCallCustom{Name: block.Name, Input: sanitizeSurrogates(input)}})
					} else {
						arguments, _ := block.ArgumentsJSON()
						converted.ToolCalls = append(converted.ToolCalls, oaiRequestToolCall{ID: block.ID, Type: "function", Function: &oaiRequestToolCallFunction{Name: block.Name, Arguments: keptArgumentsString(arguments)}})
					}
					if detail := parseLegacyOpenAIReasoningDetail(block.ThoughtSignature); detail != nil {
						legacyReasoningDetails = append(legacyReasoningDetails, detail)
					}
				}
			}
			var thinkingText []string
			for _, block := range thinking {
				if trimJSWhitespace(block.Thinking) != "" {
					thinkingText = append(thinkingText, block.Thinking)
				}
			}
			reasoningReplay := resolveOpenAICompletionsReasoningReplay(thinking, legacyReasoningDetails)
			if thinkingAsText && len(thinkingText) > 0 {
				sanitized := make([]string, len(thinkingText))
				for i, text := range thinkingText {
					sanitized[i] = sanitizeSurrogates(text)
				}
				parts := make([]oaiContentPart, 0, 1+len(texts))
				parts = append(parts, oaiContentPart{Type: "text", Text: compat.Ptr(strings.Join(sanitized, "\n\n"))})
				for _, text := range texts {
					parts = append(parts, oaiContentPart{Type: "text", Text: compat.Ptr(text)})
				}
				converted.Content = parts
			} else {
				// The content is the text parts joined (openai-completions.ts: textParts.map((part) => part.text).join("")). One part, the usual
				// message, is that part's string itself; several are joined into a string of their exact size.
				if joined := joinTexts(texts); joined != "" {
					converted.Content = joined
				}
				if (reasoningReplay == nil || reasoningReplay.kind != completionsThinkingSignatureDetails) && len(thinkingText) > 0 {
					var field string
					if reasoningReplay != nil {
						field = reasoningReplay.field
					}
					reasoning := strings.Join(thinkingText, "\n")
					switch field {
					case "reasoning":
						converted.Reasoning = reasoning
					case "reasoning_content":
						converted.ReasoningContent = compat.Ptr(reasoning)
					case "reasoning_text":
						converted.ReasoningText = reasoning
					}
				}
			}
			if reasoningReplay != nil {
				switch reasoningReplay.kind {
				case completionsThinkingSignatureDetails:
					converted.ReasoningDetails = reasoningReplay.details
				case completionsThinkingSignatureOpaque:
					converted.ReasoningOpaque = reasoningReplay.opaque
				}
			}
			if options.reasoningContentOnAssistant && converted.ReasoningContent == nil {
				converted.ReasoningContent = compat.Ptr("")
				converted.reasoningContentLast = true
			}
			// An assistant message needs content or tool calls; reasoning fields alone do not keep it.
			hasContent := false
			switch content := converted.Content.(type) {
			case string:
				hasContent = content != ""
			case []oaiContentPart:
				hasContent = len(content) > 0
			}
			if hasContent || len(converted.ToolCalls) > 0 {
				out = append(out, converted)
			} else {
				skipped = true
			}
		case ToolResultMessage:
			var images []oaiContentPart
			for index < len(messages) {
				result, ok := messages[index].(ToolResultMessage)
				if !ok {
					break
				}
				var textParts []string
				hasImages := false
				for _, block := range result.Content {
					switch block := block.(type) {
					case TextContent:
						textParts = append(textParts, block.Text)
					case ImageContent:
						hasImages = true
						if supportsImages {
							images = append(images, oaiContentPart{Type: "image_url", ImageURL: &struct {
								URL string `json:"url"`
							}{URL: "data:" + block.MimeType + ";base64," + block.Data}})
						}
					}
				}
				textResult := strings.Join(textParts, "\n")
				// Whitespace-only text counts as no text (openai-completions.ts hasText: textResult.trim(), Pi 4dd2b149).
				if trimJSWhitespace(textResult) == "" {
					if hasImages {
						textResult = "(see attached image)"
					} else {
						textResult = "(no tool output)"
					}
				}
				toolMessage := oaiMessage{Role: "tool", Content: sanitizeSurrogates(textResult), ToolCallID: result.ToolCallID}
				if options.requiresToolResultName && result.ToolName != "" {
					toolMessage.ToolName = result.ToolName
				}
				out = append(out, toolMessage)
				index++
			}
			index--
			if len(images) > 0 {
				if options.requiresAssistantAfterToolResult {
					out = append(out, oaiMessage{Role: "assistant", Content: "I have processed the tool results."})
				}
				parts := append([]oaiContentPart{{Type: "text", Text: compat.Ptr("Attached image(s) from tool result:")}}, images...)
				out = append(out, oaiMessage{Role: "user", Content: parts})
				lastRole, skipped = "user", true
			} else {
				lastRole, skipped = "toolResult", true
			}
		}
		if !skipped {
			lastRole = completionsRole(messages[index])
		}
	}
	return out, nil
}

// joinTexts is strings.Join(texts, "") without a copy for one text.
func joinTexts(texts []string) string {
	if len(texts) == 1 {
		return texts[0]
	}
	size := 0
	for _, text := range texts {
		size += len(text)
	}
	if size == 0 {
		return ""
	}
	var joined strings.Builder
	joined.Grow(size)
	for _, text := range texts {
		joined.WriteString(text)
	}
	return joined.String()
}

type openAIReasoningDetail struct {
	fields []openAIReasoningDetailField
	typ    string
	// Once a later delta merges into a text or summary entry, the entry's content lives in mergedContent and the
	// field named mergedField holds only the position; marshalling writes the content once.
	mergedField   string
	mergedContent strings.Builder
}

type openAIReasoningDetailField struct {
	name  string
	value json.RawMessage
}

func decodeOpenAIReasoningDetail(raw json.RawMessage) (*openAIReasoningDetail, bool) {
	var values map[string]json.RawMessage
	if json.Unmarshal(raw, &values) != nil || values == nil {
		return nil, false
	}
	stringOrNull := func(name string) bool {
		value, ok := values[name]
		if !ok || bytes.Equal(value, []byte("null")) {
			return true
		}
		var decoded string
		return json.Unmarshal(value, &decoded) == nil
	}
	if !stringOrNull("id") {
		return nil, false
	}
	if value, ok := values["format"]; ok {
		if bytes.Equal(value, []byte("null")) {
			return nil, false
		}
		var decoded string
		if json.Unmarshal(value, &decoded) != nil {
			return nil, false
		}
	}
	if value, ok := values["index"]; ok {
		if bytes.Equal(value, []byte("null")) {
			return nil, false
		}
		var decoded float64
		if json.Unmarshal(value, &decoded) != nil {
			return nil, false
		}
	}
	var typ string
	if json.Unmarshal(values["type"], &typ) != nil {
		return nil, false
	}
	required := ""
	switch typ {
	case "reasoning.text":
		if !stringOrNull("signature") {
			return nil, false
		}
		required = "text"
	case "reasoning.summary":
		required = "summary"
	case "reasoning.encrypted":
		required = "data"
	default:
		return nil, false
	}
	var requiredValue string
	requiredRaw, hasRequired := values[required]
	// pig divergence (D122): OpenRouter streams the signature of a reasoning.text block in a delta without text (pi-mono #9534); Pi drops it.
	signatureOnly := typ == "reasoning.text" && !hasRequired && isJSONString(values["signature"])
	if !signatureOnly && (bytes.Equal(requiredRaw, []byte("null")) || json.Unmarshal(requiredRaw, &requiredValue) != nil) {
		return nil, false
	}

	decoder := jsontext.NewDecoder(bytes.NewReader(raw), jsonopts.Parse)
	if token, err := decoder.ReadToken(); err != nil || token.Kind() != '{' {
		return nil, false
	}
	detail := &openAIReasoningDetail{typ: typ}
	positions := map[string]int{}
	for decoder.PeekKind() != '}' {
		name, err := jsonopts.ReadName(decoder) // the JavaScript key: "\ud800" and "\ud801" stay two keys, as in JSON.parse
		if err != nil {
			return nil, false
		}
		valueBytes, err := decoder.ReadValue()
		if err != nil {
			return nil, false
		}
		value := json.RawMessage(bytes.Clone(valueBytes))
		if position, exists := positions[name]; exists {
			detail.fields[position].value = value
			continue
		}
		positions[name] = len(detail.fields)
		detail.fields = append(detail.fields, openAIReasoningDetailField{name: jsonopts.ValidName(name), value: value})
	}
	return detail, true
}

func isJSONString(raw json.RawMessage) bool {
	var value string
	return len(raw) > 0 && !bytes.Equal(raw, []byte("null")) && json.Unmarshal(raw, &value) == nil
}

func (detail *openAIReasoningDetail) field(name string) (json.RawMessage, bool) {
	for _, field := range detail.fields {
		if field.name == name {
			return field.value, true
		}
	}
	return nil, false
}

func (detail *openAIReasoningDetail) stringField(name string) string {
	raw, ok := detail.field(name)
	if !ok {
		return ""
	}
	var value string
	_ = json.Unmarshal(raw, &value)
	return value
}

func (detail *openAIReasoningDetail) setField(name string, value json.RawMessage) {
	for index := range detail.fields {
		if detail.fields[index].name == name {
			detail.fields[index].value = slices.Clone(value)
			return
		}
	}
	detail.fields = append(detail.fields, openAIReasoningDetailField{name: name, value: slices.Clone(value)})
}

func marshalOpenAIJSONString(value string) json.RawMessage {
	var encoded bytes.Buffer
	encoder := json.NewEncoder(&encoded)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value)
	return bytes.TrimSuffix(encoded.Bytes(), []byte{'\n'})
}

func (detail *openAIReasoningDetail) nullishField(name string) bool {
	value, ok := detail.field(name)
	return !ok || bytes.Equal(value, []byte("null"))
}

func appendOpenAIReasoningDetail(details []*openAIReasoningDetail, raw json.RawMessage) ([]*openAIReasoningDetail, bool) {
	detail, ok := decodeOpenAIReasoningDetail(raw)
	if !ok {
		return details, false
	}
	if len(details) == 0 || details[len(details)-1].typ != detail.typ || (detail.typ != "reasoning.text" && detail.typ != "reasoning.summary") {
		return append(details, detail), true
	}
	last := details[len(details)-1]
	contentField := "text"
	if detail.typ == "reasoning.summary" {
		contentField = "summary"
	}
	if last.mergedField == "" {
		last.mergedField = contentField
		last.mergedContent.WriteString(last.stringField(contentField))
	}
	last.mergedContent.WriteString(detail.stringField(contentField))
	if detail.typ == "reasoning.text" && last.stringField("signature") == "" {
		if value, exists := detail.field("signature"); exists {
			last.setField("signature", value)
		}
	}
	for _, name := range []string{"id", "format", "index"} {
		if !last.nullishField(name) {
			continue
		}
		if value, exists := detail.field(name); exists {
			last.setField(name, value)
		}
	}
	return details, true
}

func marshalOpenAIReasoningDetails(details []*openAIReasoningDetail) string {
	var encoded bytes.Buffer
	encoded.WriteByte('[')
	for detailIndex, detail := range details {
		if detailIndex > 0 {
			encoded.WriteByte(',')
		}
		encoded.WriteByte('{')
		for fieldIndex, field := range detail.fields {
			if fieldIndex > 0 {
				encoded.WriteByte(',')
			}
			encoded.Write(marshalOpenAIJSONString(field.name))
			encoded.WriteByte(':')
			if detail.mergedField == field.name {
				encoded.Write(marshalOpenAIJSONString(detail.mergedContent.String()))
				continue
			}
			_ = json.Compact(&encoded, field.value)
		}
		encoded.WriteByte('}')
	}
	encoded.WriteByte(']')
	return encoded.String()
}

func parseOpenAIReasoningDetails(signature string) []json.RawMessage {
	if signature == "" {
		return nil
	}
	var rawDetails []json.RawMessage
	if json.Unmarshal([]byte(signature), &rawDetails) != nil || len(rawDetails) == 0 {
		return nil
	}
	details := make([]json.RawMessage, 0, len(rawDetails))
	for _, raw := range rawDetails {
		if _, ok := decodeOpenAIReasoningDetail(raw); !ok {
			return nil
		}
		details = append(details, raw)
	}
	return details
}

func parseLegacyOpenAIReasoningDetail(signature string) json.RawMessage {
	if signature == "" || !jsonwire.Valid(signature) {
		return nil
	}
	detail, ok := decodeOpenAIReasoningDetail(json.RawMessage(signature))
	if !ok || detail.typ != "reasoning.encrypted" || detail.stringField("id") == "" || detail.stringField("data") == "" {
		return nil
	}
	return json.RawMessage(signature)
}

// isOpenAIDirectURL returns true when the base URL targets OpenAI's own API
// (where prompt_cache_key is supported). Mirrors upstream's
// `model.baseUrl.includes("api.openai.com")` check.
func isOpenAIDirectURL(baseURL string) bool {
	return strings.Contains(baseURL, "api.openai.com")
}

// DetectCompat is the compat flags a provider name and base URL imply (openai-completions.ts detectCompat for a model without an id).
func DetectCompat(providerID, baseURL string) *OpenAICompat {
	detected := detectOpenAICompletionsCompat(providerID, baseURL, "")
	return &detected
}

var toolCallIDForbidden = lazyregexp.New(`[^a-zA-Z0-9_-]`)

// ShortHash ports upstream packages/ai/src/utils/hash.ts shortHash: a 32-bit
// non-cryptographic hash rendered as two base36 numbers. Iterating UTF-16 code
// units with uint32 arithmetic (matching JS Math.imul low-32-bit wrap and `>>>`)
// keeps the output byte-identical to upstream for the tool-call ids it hashes.
func ShortHash(s string) string {
	var h1 uint32 = 0xdeadbeef
	var h2 uint32 = 0x41c6ce57
	for _, unit := range utf16.Encode([]rune(s)) {
		ch := uint32(unit)
		h1 = (h1 ^ ch) * 2654435761
		h2 = (h2 ^ ch) * 1597334677
	}
	h1 = (h1^(h1>>16))*2246822507 ^ (h2^(h2>>13))*3266489909
	h2 = (h2^(h2>>16))*2246822507 ^ (h1^(h1>>13))*3266489909
	return strconv.FormatUint(uint64(h2), 36) + strconv.FormatUint(uint64(h1), 36)
}

// normalizeCompletionsToolCallID mirrors upstream openai-completions.ts
// normalizeToolCallId. OpenAI Responses providers (github-copilot, openai-codex,
// opencode) emit ids as {call_id}|{item_id} where item_id can be 400+ chars with
// +,/,=: Chat Completions backends reject those as "call_id too long". Extract
// and sanitize the parts, keep them under the 40-char limit, and fall back to a
// hashed id when the combination is still too long. Tool-call ids are ASCII, so
// byte length matches upstream's UTF-16 length.
func normalizeCompletionsToolCallID(id, providerID string) string {
	if before, after, ok := strings.Cut(id, "|"); ok {
		callID := toolCallIDForbidden.ReplaceAllString(before, "_")
		itemID := toolCallIDForbidden.ReplaceAllString(after, "_")
		combined := callID
		if len(itemID) > 0 {
			combined = callID + "_" + itemID
		}
		if len(combined) <= 40 {
			return combined
		}
		hash := ShortHash(id)
		if len(hash) > 8 {
			hash = hash[:8]
		}
		prefixLen := compat.Min(compat.Max(40-len(hash)-1, 1), len(callID))
		return callID[:prefixLen] + "_" + hash
	}
	if providerID == "openai" && len(id) > 40 {
		return id[:40]
	}
	return id
}

// hasToolHistory reports whether the transcript, before the provider's message transformation drops error and aborted turns, already references
// tools via a tool result or an assistant tool call. Mirrors upstream openai-completions.ts
// hasToolHistory: some OpenAI-compatible proxies (Anthropic via LiteLLM) require
// the tools param to be present, even empty, once the history references tools.
func hasToolHistory(transcript TranscriptContext) bool {
	{
		port120N1 := transcript.Len()
		for port120I2 := port120N1; port120I2 > 0; port120I2-- {
			i := port120N1 - port120I2
			switch message := transcript.At(i).(type) {
			case ToolResultMessage:
				return true
			case AssistantMessage:
				for _, block := range message.Content {
					if _, ok := block.(ToolCall); ok {
						return true
					}
				}
			}
		}
	}

	return false
}

// resolveRequestTools returns the value for the request `tools` field, mirroring
// upstream openai-completions.ts:729-737: the converted tools when any are
// present, an explicit empty array when the conversation has tool history so
// Anthropic-via-proxy backends accept the request, otherwise nil so the field is
// omitted (some compatible backends reject `tools: []` outright).
func (p *openAIProvider) resolveRequestTools(transcript TranscriptContext, tools []ToolSchema) (*[]oaiTool, error) {
	if len(tools) > 0 {
		converted, err := p.convertTools(tools)
		if err != nil {
			return nil, err
		}
		return &converted, nil
	}
	if p.compatBool(func(c *OpenAICompat) *bool { return c.RequiresToolsWithToolHistory }, false) && hasToolHistory(transcript) {
		return &[]oaiTool{}, nil
	}
	return nil, nil
}

func (p *openAIProvider) convertTools(tools []ToolSchema) ([]oaiTool, error) {
	// supportsStrictMode defaults to true (OpenAI supports strict mode). When it
	// is true, every function tool carries strict = resolveJSONSchemaStrictSampling
	// (false for a plain tool without json-schema constrained sampling). When it
	// is false, strict is omitted entirely because some providers reject the
	// unknown field. A grammar-constrained-sampling tool serializes as a custom
	// tool instead. Mirrors openai-completions.ts:1340-1372.
	supportsGrammar := p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsOpenAIGrammarTools }, false)
	// Upstream detectCompat defaults supportsStrictMode to false: without compat
	// enabling it, tools carry no strict field at all.
	supportsStrict := p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsStrictMode }, false)
	out := make([]oaiTool, 0, len(tools))
	for _, t := range tools {
		grammar, err := resolveGrammarConstrainedSampling(t, supportsGrammar)
		if err != nil {
			return nil, err
		}
		if grammar != nil {
			out = append(out, oaiTool{
				Type: "custom",
				Custom: &oaiCustomTool{
					Name:        t.Name,
					Description: t.Description,
					Format: oaiCustomToolFormat{
						Type: "grammar",
						Grammar: oaiCustomToolGrammar{
							Syntax:     grammar.Format,
							Definition: grammar.Definition,
						},
					},
				},
			})
			continue
		}
		fn := &oaiToolFunction{
			Name:        t.Name,
			Description: t.Description,
		}
		// Upstream resolves strict sampling for every tool, so strict "require" fails on
		// a provider without strict mode; strict is only sent when supported.
		strict, err := resolveJSONSchemaStrictSampling(t, supportsStrict, nil)
		if err != nil {
			return nil, err
		}
		toolParameters, err := getJSONSchemaToolParameters(t, strict)
		if err != nil {
			return nil, err
		}
		fn.Parameters, fn.parameterOrder = toolParameters.Schema, toolParameters.order
		if supportsStrict {
			v := strict != nil && *strict
			fn.Strict = &v
		}
		out = append(out, oaiTool{Type: "function", Function: fn})
	}
	return out, nil
}

// ─── Stream ───────────────────────────────────────────────────────────────────

// completionsConversion is a transcript converted for a chat-completions request.
type completionsConversion struct {
	// messages is the resolved and transformed transcript, the leading system message included.
	messages []Message
	tools    TranscriptTools
	// grammarProps is the grammar tool input property map the conversion used.
	grammarProps map[string]string
	// chat is the request's messages: the instruction message first, then the conversation.
	chat []oaiMessage
}

// convertTranscript resolves, transforms and converts a transcript for the provider's model and compat. A nil
// grammarProps is derived from the transcript's declared tools, as Pi's createGrammarToolInputProperties default does.
func (p *openAIProvider) convertTranscript(transcript TranscriptContext, grammarProps map[string]string, isReasoning bool) (completionsConversion, error) {
	supportsMidConversation := p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsMidConvoSystemMessages }, false)
	messages := resolvedMessages(transcript, supportsMidConversation)
	target := &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{API: APIOpenAICompletions, ProviderID: p.cfg.ProviderID}, Input: []string{"text"}}
	if p.modelSupportsImages() {
		target.Input = append(target.Input, "image")
	}
	// upstream: packages/ai/src/api/openai-completions.ts:convertMessages passes normalizeToolCallId to transformMessages, which applies it to the calls of other models only.
	messages = TransformMessages(messages, target, func(id string, _ *Model, _ AssistantMessage) string {
		return normalizeCompletionsToolCallID(id, p.cfg.ProviderID)
	})
	conversation := withoutInitialSystemMessage(messages)
	// Kimi loads later tool additions in tool-bearing system messages; the
	// request tools then hold only the initial tools. Pi's buildParams resolves them, and the declared tools, from context.messages as given
	// (openai-completions.ts:813, :808): a transcript whose first message is an aborted assistant has no initial system message there, even
	// though transformMessages drops that assistant.
	given := transcript.borrowed()
	toolSupport := TranscriptToolSupportNone
	if supportsMidConversation && p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsMidConvoToolAdditions }, false) {
		toolSupport = TranscriptToolSupportAdditions
	}
	transcriptTools := ResolveTranscriptTools(given, toolSupport)
	if grammarProps == nil {
		// grammarProps maps a grammar tool's name to the single string property that
		// carries its constrained input. It is derived once from every declared tool and
		// threaded into message replay, tool conversion, and stream reconstruction so
		// custom (grammar) tool calls round-trip. Mirrors api/openai-completions.ts:343-346 (stream) and :806-811 (buildParams).
		supportsGrammar := p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsOpenAIGrammarTools }, false)
		var err error
		grammarProps, err = createGrammarToolInputProperties(GetDeclaredTools(given), supportsGrammar)
		if err != nil {
			return completionsConversion{}, err
		}
	}
	// The conversation drops the leading system message, but system messages count from the transcript's start.
	leadingSystemMessages := len(messages) - len(conversation)
	// The leading system message becomes up to two messages ahead of the conversation's: its anchored tools, then the system prompt. The
	// conversion leaves room for them, so they are written in place instead of every converted message being copied behind them.
	var leadTools []ToolSchema
	systemPrompt := ""
	leadingSlots := 0
	if leadingSystemMessages == 1 {
		// Only a transcript whose tool changes the request's tool list does not already hold anchors the leading message's tools.
		if message, ok := messages[0].(SystemMessage); ok && transcriptTools.FoldedSystemMessages == 0 && len(message.ToolsAdded) > 0 {
			leadTools = message.ToolsAdded
			leadingSlots++
		}
		if systemPrompt = GetCurrentSystemPrompt(messages[:1]); systemPrompt != "" {
			leadingSlots++
		}
	}
	msgs, err := p.convertMessagesWithCompat(conversation, grammarProps, p.systemPromptRole(isReasoning), toolAnchors{enabled: true, from: transcriptTools.FoldedSystemMessages - leadingSystemMessages}, isReasoning, leadingSlots)
	if err != nil {
		return completionsConversion{}, err
	}
	slot := 0
	if leadTools != nil {
		tools, err := p.convertTools(leadTools)
		if err != nil {
			return completionsConversion{}, err
		}
		msgs[slot] = oaiMessage{Role: "system", Tools: tools}
		slot++
	}
	if systemPrompt != "" {
		msgs[slot] = oaiMessage{Role: p.systemPromptRole(isReasoning), Content: sanitizeSurrogates(systemPrompt)}
	}
	return completionsConversion{messages: messages, tools: transcriptTools, grammarProps: grammarProps, chat: msgs}, nil
}

// OpenAIChatMessage is one message of a chat-completions request.
type OpenAIChatMessage = oaiMessage

// ConvertCompletionsMessagesOptions are the options of [ConvertCompletionsMessages].
//
// Ports packages/ai/src/api/openai-completions.ts (ConvertCompletionsMessagesOptions).
type ConvertCompletionsMessagesOptions struct {
	// GrammarToolInputProperties maps a grammar tool's name to its constrained input property. Nil derives it from the transcript.
	GrammarToolInputProperties map[string]string
}

// ConvertCompletionsMessages converts a transcript to the messages of an openai-completions request for model and
// compat: the transcript is resolved and transformed for the model, and the instruction message leads. A nil compat
// resolves every flag to its default.
//
// Ports packages/ai/src/api/openai-completions.ts (convertMessages).
func ConvertCompletionsMessages(model *Model, transcript TranscriptContext, compat *OpenAICompat, options ConvertCompletionsMessagesOptions) ([]OpenAIChatMessage, error) {
	p := &openAIProvider{cfg: OpenAIConfig{
		BaseURL:       model.ProviderMeta.BaseURL,
		Model:         model.ID,
		ModelMetadata: model,
		ProviderID:    model.ProviderMeta.ProviderID,
		Compat:        compat,
	}}
	conversion, err := p.convertTranscript(transcript, options.GrammarToolInputProperties, model.ProviderMeta.Reasoning)
	if err != nil {
		return nil, err
	}
	return conversion.chat, nil
}

// Stream returns before HTTP setup settles. Successful setup admits start before waiting for body data.
func (p *openAIProvider) Stream(ctx context.Context, transcript TranscriptContext, opts StreamOptions) (*AssistantMessageEventStream, error) {
	ctx = withProviderRequestOptions(ctx, opts)
	// pig divergence (D48): the agent loop asks for the tool-flow repair.
	if opts.RepairToolFlow {
		transcript = transcript.withRepairedToolFlow()
	}
	if err := validateProviderRequest(ctx, transcript); err != nil {
		return nil, fmt.Errorf("openai: invalid transcript: %w", err)
	}
	conversion, err := p.convertTranscript(transcript, nil, opts.IsReasoning)
	if err != nil {
		return nil, err
	}
	msgs, tools, grammarProps := conversion.chat, conversion.tools.RequestTools, conversion.grammarProps
	if msgs == nil {
		// convertMessages returns an array: a transcript that converts to no message is "messages":[] (openai-completions.ts:804-806, :816-818).
		msgs = []oaiMessage{}
	}

	req := oaiRequest{
		Model:    cmp.Or(p.cfg.requestModel, p.cfg.Model),
		Messages: msgs,
		Stream:   true,
	}
	requestTools, err := p.resolveRequestTools(transcript, tools)
	if err != nil {
		return nil, err
	}
	req.Tools = requestTools
	// openai-completions.ts:869 `if (options?.toolChoice)`: an empty choice is falsy and is not sent.
	if name, ok := toolChoiceName(opts.ToolChoice); !ok || name != "" {
		req.ToolChoice = opts.ToolChoice
	}
	if len(tools) > 0 && p.compat().ZaiToolStream != nil && *p.compat().ZaiToolStream {
		req.ToolStream = compat.Ptr(true)
	}
	// Diagnostic: log tool count for debugging.
	if os.Getenv("PIG_DEBUG_TOOLS") == "1" {
		sent := 0
		if req.Tools != nil {
			sent = len(*req.Tools)
		}
		fmt.Fprintf(os.Stderr, "openai.Stream: sending %d tools (tools=%d)\n", sent, len(tools))
	}
	if opts.TemperatureSet || opts.Temperature != 0 {
		req.Temperature = compat.Ptr(opts.Temperature)
	}
	// max_tokens vs max_completion_tokens: upstream defaults to max_completion_tokens
	// for standard OpenAI endpoints, max_tokens for non-standard (Ollama, etc.).
	// Gated on compat.maxTokensField.
	if opts.MaxTokens > 0 {
		if p.maxTokensField() == "max_tokens" {
			req.MaxTokens = opts.MaxTokens
		} else {
			req.MaxCompletionTokens = opts.MaxTokens
		}
	}
	if p.compat().VLLMPriority != nil {
		priority := *p.compat().VLLMPriority
		req.Priority = &priority
	}
	// Upstream sends store: false whenever compat.supportsStore holds, which by
	// default is every provider except the non-standard ones. PiG used to send
	// store: true, which asks OpenAI to retain the conversation.
	if *p.compat().SupportsStore {
		f := false
		req.Store = &f
	}
	// Wire thinking/reasoning level when the model supports extended reasoning.
	// Explicit compat overrides the provider/URL-based detectCompat default.
	thinkingBudgetField := ""
	thinkingBudget := 0
	if opts.IsReasoning {
		model := p.thinkingModel()
		if model.Capabilities.MaxThinking == "" {
			model = compat.Ptr(*model)
			model.Capabilities.MaxThinking = ThinkingLevelHigh
		}
		// Native API effort is mapped without clamping. Omitted and disabled reasoning stay off.
		clamped := ModelThinkingLevel(opts.Thinking)
		if opts.ReasoningEffort != "" {
			clamped = ModelThinkingLevel(opts.ReasoningEffort)
		} else if clamped != ThinkingOff && clamped != "" {
			clamped = ClampThinkingLevel(model, ModelThinkingLevel(opts.Thinking))
		}
		thinkingFormat := p.compat().ThinkingFormat
		supportsRE := *p.compat().SupportsReasoningEffort
		reasoningOn := clamped != ThinkingOff && clamped != ""
		if reasoningOn {
			ceiling := req.MaxTokens
			if ceiling == 0 {
				ceiling = req.MaxCompletionTokens
			}
			if ceiling == 0 {
				ceiling = model.Capabilities.MaxOutputTokens
			}
			thinkingBudget = resolveClampedThinkingBudget(clamped, opts.ThinkingBudgets, ceiling)
		}
		// mappedEffort resolves the wire effort string via thinkingLevelMap.
		mappedEffort := func() string {
			e := string(clamped)
			if m, ok := model.ThinkingLevelMap[ModelThinkingLevel(clamped)]; ok && m != nil {
				e = *m
			}
			return e
		}
		// offEffort mirrors `model.thinkingLevelMap?.off` with `?? "none"`, plus
		// the `!== null` guard: returns (value, emit) where emit is false only
		// when off is explicitly null (present-and-nil in the map).
		offEffort := func() (string, bool) {
			v, ok := model.ThinkingLevelMap[ModelThinkingLevel(ThinkingOff)]
			if ok && v == nil {
				return "", false // explicit null → skip
			}
			if ok && v != nil {
				return *v, true
			}
			return "none", true // absent/undefined → "none"
		}
		// templateEffort is resolveChatTemplateKwargValue's effort (openai-completions.ts:1073-1074): thinkingLevelMap[level] for the requested level, or
		// thinkingLevelMap.off when reasoning is off; an absent entry is the requested level itself (nothing when off), and a null entry is nothing.
		templateEffort := func() (string, bool) {
			level := ModelThinkingLevel(clamped)
			if !reasoningOn {
				level = ThinkingOff
			}
			mapped, present := model.ThinkingLevelMap[level]
			switch {
			case !present && reasoningOn:
				return string(clamped), true
			case mapped == nil:
				return "", false
			}
			return *mapped, true
		}
		// Mirrors openai-completions.ts:555-615 thinkingFormat dispatch.
		switch thinkingFormat {
		case "zai":
			if reasoningOn {
				// Z.ai clears prior-turn reasoning_content by default; Pi opts out.
				req.Thinking = oaiThinkingToggle{Type: "enabled", ClearThinking: compat.Ptr(false)}
			} else {
				req.Thinking = oaiThinkingToggle{Type: "disabled"}
			}
			if reasoningOn && supportsRE {
				if mapped, exists := model.ThinkingLevelMap[ModelThinkingLevel(clamped)]; !exists || mapped != nil {
					req.ReasoningEffort = compat.Ptr(mappedEffort())
				}
			}
		case "qwen":
			req.EnableThinking = &reasoningOn
			req.ReasoningEffort = qwenReasoningEffort(reasoningOn, supportsRE, mappedEffort)
		case "qwen-chat-template":
			req.ChatTemplateKwargs = oaiQwenChatTemplateKwargs{EnableThinking: reasoningOn, PreserveThinking: true}
		case "chat-template":
			if resolved := resolveChatTemplateValues(p.compat().ChatTemplateKwargs, reasoningOn, templateEffort, thinkingBudget); resolved != nil {
				req.ChatTemplateKwargs = p.compat().requestObject(resolved, "chatTemplateKwargs")
			}
		case "baseten":
			if resolved := resolveChatTemplateValues(p.compat().ChatTemplateArgs, reasoningOn, templateEffort, thinkingBudget); resolved != nil {
				req.ChatTemplateArgs = p.compat().requestObject(resolved, "chatTemplateArgs")
			}
			// openai-completions.ts:919-924: the requested level's mapped value, or the off value when reasoning is off; a null entry is unsupported and an absent off entry sends nothing.
			if value, emit := templateEffort(); supportsRE && emit {
				req.ReasoningEffort = compat.Ptr(value)
			}
		case "deepseek":
			if reasoningOn {
				req.Thinking = oaiThinkingToggle{Type: "enabled"}
			} else if _, emit := offEffort(); emit {
				// 0.79.5: suppress thinking:{disabled} when thinkingLevelMap.off is
				// explicitly null; still send it when off is absent or a value.
				req.Thinking = oaiThinkingToggle{Type: "disabled"}
			}
			if reasoningOn && supportsRE {
				req.ReasoningEffort = compat.Ptr(mappedEffort())
			}
		case "openrouter":
			if reasoningOn {
				req.Reasoning = map[string]any{"effort": mappedEffort()}
			} else if v, emit := offEffort(); emit {
				req.Reasoning = map[string]any{"effort": v}
			}
		case "together":
			req.Reasoning = map[string]any{"enabled": reasoningOn}
			if reasoningOn && supportsRE {
				req.ReasoningEffort = compat.Ptr(mappedEffort())
			}
		case "string-thinking":
			if reasoningOn {
				req.Thinking = mappedEffort()
			} else if v, emit := offEffort(); emit {
				req.Thinking = v
			}
		default: // "openai"
			if reasoningOn && supportsRE {
				req.ReasoningEffort = compat.Ptr(mappedEffort())
			} else if !reasoningOn && supportsRE {
				if v, ok := model.ThinkingLevelMap[ModelThinkingLevel(ThinkingOff)]; ok && v != nil {
					req.ReasoningEffort = compat.Ptr(*v)
				}
			}
		}

		thinkingBudgetField = string(p.compat().ThinkingTokenBudgetField)
		if thinkingBudgetField == "" && p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsThinkingTokenBudget }, false) {
			thinkingBudgetField = string(ThinkingTokenBudgetFieldThinkingTokenBudget)
		}
		if thinkingBudget > 0 {
			switch ThinkingTokenBudgetField(thinkingBudgetField) {
			case ThinkingTokenBudgetFieldThinkingTokenBudget:
				req.ThinkingTokenBudget = thinkingBudget
			case ThinkingTokenBudgetFieldThinkingBudget:
				req.ThinkingBudget = thinkingBudget
			case ThinkingTokenBudgetFieldThinkingBudgetTokens:
				req.ThinkingBudgetTokens = thinkingBudget
			}
		}
	}
	// OpenRouter provider routing preferences. Mirrors openai-completions.ts:613
	// (no baseURL gate as of 0.79.1: applies whenever compat sets it).
	if p.compat().OpenRouterRouting != nil {
		req.Provider = p.compat().requestObject(p.compat().OpenRouterRouting, "openRouterRouting")
	}
	// Vercel AI Gateway provider routing preferences. Pi applies them to every request whose compat sets them, with no base URL gate (openai-completions.ts:992-1001).
	if p.compat().VercelGatewayRouting != nil && (p.compat().VercelGatewayRouting.Only != nil || p.compat().VercelGatewayRouting.Order != nil) {
		routing := p.compat().VercelGatewayRouting
		gatewayOptions := map[string]any{}
		if routing.Only != nil {
			gatewayOptions["only"] = routing.Only
		}
		if routing.Order != nil {
			gatewayOptions["order"] = routing.Order
		}
		req.ProviderOptions = map[string]any{"gateway": gatewayOptions}
	}
	// Prompt-cache body fields and session-affinity headers have independent provider gates.
	cacheRetention := resolveCompletionsCacheRetention(opts.CacheRetention, mergeProviderEnv(p.cfg.Env, opts.Env))
	longCache := cacheRetention == CacheRetentionLong && p.supportsLongCacheRetention()
	promptCacheKeyMode := cmp.Or(p.compat().PromptCacheKeyMode, PromptCacheKeyAuto)
	supportsPromptCacheKey := promptCacheKeyMode == PromptCacheKeyEnabled ||
		promptCacheKeyMode == PromptCacheKeyAuto && (isOpenAIDirectURL(p.cfg.BaseURL) || longCache)
	if opts.SessionID != "" && cacheRetention != CacheRetentionNone && supportsPromptCacheKey {
		sid := ClampOpenAIPromptCacheKey(opts.SessionID)
		req.PromptCacheKey = &sid
	}
	if longCache {
		req.PromptCacheRetention = compat.Ptr("24h")
	}
	// Request streaming usage tokens: gated on compat.supportsUsageInStreaming (default: true).
	supportsUsage := p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsUsageInStreaming }, true)
	if supportsUsage {
		req.StreamOptions = &struct {
			IncludeUsage bool `json:"include_usage"`
		}{IncludeUsage: true}
	}
	if cc := p.getCompatCacheControl(opts); cc != nil {
		applyAnthropicCacheControl(req.Messages, req.Tools, cc)
	}

	payload := any(req)
	// Last so model and request sampling parameters override named request fields (openai-completions.ts:1004-1007).
	if keys, samplingParams := resolveSamplingParamsInOrder(p.samplingModel(opts.IsReasoning), completionsSamplingLevel(opts), opts.SamplingParams, opts.SamplingParamsOrder); samplingParams != nil {
		assigned, err := assignSamplingParams(req, oaiRequestLiteralKeys, keys, samplingParams)
		if err != nil {
			return nil, fmt.Errorf("openai: %w", err)
		}
		payload = assigned
	}
	// Pi resolves the API key and builds the client (Azure's base URL resolver included) before it calls onPayload.
	baseURL := p.cfg.BaseURL
	if p.cfg.GetBaseURL != nil {
		if u, err := p.cfg.GetBaseURL(ctx); err != nil {
			// The resolver's own error is the rejection (azure-openai-config.ts throws it from the provider's stream setup).
			return nil, err
		} else if u != "" {
			baseURL = u
		}
	}

	apiKey := p.cfg.APIKey
	if p.cfg.GetAPIKey != nil {
		if k, err := p.cfg.GetAPIKey(ctx); err != nil {
			return nil, fmt.Errorf("%s: resolve API key: %w", p.cfg.ProviderID, err)
		} else {
			apiKey = k
		}
	}

	if opts.OnPayload != nil {
		next, err := opts.OnPayload(payload, providerEventModel(p.cfg.ModelMetadata, APIOpenAICompletions, p.cfg.ProviderID, p.cfg.Model))
		if err != nil {
			return nil, fmt.Errorf("openai: onPayload: %w", err)
		}
		if next != nil {
			payload = payloadReplacement(next)
		}
	}

	body, err := marshalSpliced(payload, requestStrings, marshalRequestBody)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal request: %w", err)
	}
	checkRequestSegments(ctx, APIOpenAICompletions, body)

	endpoint, err := openaiBuildURL(baseURL, "/chat/completions")
	if err != nil {
		return nil, err
	}
	httpReq, err := newSDKFetchRequest(ctx, http.MethodPost, endpoint, body.reader(), opts.Fetch != nil)
	if err != nil {
		return nil, err
	}
	body.prepare(httpReq)
	httpReq.Header.Set("Content-Type", "application/json")
	// The OpenAI SDK's default `accept` header.
	httpReq.Header.Set("Accept", "application/json")
	// The identity headers are the lowest layer: model, provider and request headers override them (utils/identity.ts getIdentityHeaders).
	applyIdentityHeaders(httpReq.Header, ClientIdentityTarget{Provider: p.cfg.ProviderID, BaseURL: p.cfg.BaseURL}, opts.Identity)
	if apiKey != "" {
		if p.cfg.ProviderID == "cloudflare-ai-gateway" {
			httpReq.Header.Set("cf-aig-authorization", "Bearer "+apiKey)
		} else {
			httpReq.Header.Set("Authorization", "Bearer "+apiKey)
		}
	}
	for k, v := range p.cfg.ExtraHeaders {
		if strings.EqualFold(k, "Host") {
			httpReq.Host = v
		} else {
			httpReq.Header.Set(k, v)
		}
	}
	if p.cfg.DynamicHeaders != nil {
		for k, v := range p.cfg.DynamicHeaders(transcript, opts) {
			if strings.EqualFold(k, "Host") {
				httpReq.Host = v
			} else {
				httpReq.Header.Set(k, v)
			}
		}
	}
	if opts.SessionID != "" && cacheRetention != CacheRetentionNone && *p.compat().SendSessionAffinityHeaders {
		applyOpenAISessionAffinityHeaders(httpReq.Header, opts.SessionID, p.compat().SessionAffinityFormat, true)
	}
	applyProviderHeaders(httpReq, opts.Headers)

	builder := newObservedProviderBuilder(ctx, outputAPI(p.cfg.ModelMetadata, APIOpenAICompletions), p.cfg.ProviderID, p.cfg.Model)
	builder.transportCauseDetail = true
	builder.modelCost = opts.ModelCost
	builder.setProviderEventObserver(opts, providerEventModel(p.cfg.ModelMetadata, APIOpenAICompletions, p.cfg.ProviderID, p.cfg.Model))
	requestContext, abort := context.WithCancel(httpReq.Context())
	builder.abort = abort
	httpReq = httpReq.WithContext(requestContext)
	//portlint:allow asyncorder Pi's stream() starts a detached async IIFE and returns the stream (openai-completions.ts:320, :717); the stream owns this goroutine, which sends the request and runs the body pipeline as a turn of the stream's continuation executor (responseTurn in streamResponse), the ordering point with the consumer; coding's TestRPC33ObservationMatrix holds every observation of an immediate, delayed or held consumer of this API to Pi's
	go builder.runResponse(func() error { return p.streamResponse(ctx, httpReq, opts, builder, grammarProps) })
	return builder.stream, nil
}

func (p *openAIProvider) streamResponse(ctx context.Context, request *http.Request, opts StreamOptions, builder *assistantStreamBuilder, grammarProps map[string]string) error {
	var responseModel *Model
	if onResp := opts.OnResponse; onResp != nil {
		responseModel = &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: APIOpenAICompletions}}
		request = request.WithContext(withRetryErrorResponse(request.Context(), func(r *http.Response) error {
			return onResp(ctx, ProviderResponse{Status: r.StatusCode, Headers: headersToRecord(r.Header)}, responseModel)
		}))
	}
	resp, err := providerHTTPClient(p.client, opts.Fetch).Do(request)
	if err != nil {
		return openAIRequestError(ctx, err, "openai: request")
	}
	defer func() { _ = resp.Body.Close() }()
	// Go 1.20 port: continuation/executor turns are built on iter.Pull runtime
	// coroutines and deadlock in the loop's settle calls. Run the provider
	// synchronously instead.
	builder.managed = false
	// The synchronous consumer path has no executor turns.
	builder.stream.executor = nil
	return builder.responseTurn(func() error {
		if resp.StatusCode != http.StatusOK {
			if responseModel != nil {
				if obsErr := observeProviderResponse(ctx, opts, resp, responseModel); obsErr != nil {
					return obsErr
				}
			}
			body, _ := readWebText(resp.Body)
			noteFailureResponse(ctx, resp)
			return openAIHTTPError(resp.StatusCode, body)
		}
		if responseModel != nil {
			if err := observeProviderResponse(ctx, opts, resp, responseModel); err != nil {
				return err
			}
		}
		// Go 1.20 port: the native body iterator is built on iter.Pull's
		// runtime coroutines, and the goroutine-based shim can deadlock in
		// its readiness handshake. Read the body synchronously in the turn.
		body := io.Reader(resp.Body)
		builder.start()
		p.parseSSE(ctx, body, builder, grammarProps)
		return nil
	})
}

func resolveClampedThinkingBudget(level ModelThinkingLevel, custom *ThinkingBudgets, ceiling int) int {
	// Levels without a token budget of their own (xhigh, max and anything above) read the high budget.
	if clamped := ClampReasoning(level); clamped != ThinkingMinimal && clamped != ThinkingLow && clamped != ThinkingMedium {
		level = ThinkingHigh
	}
	budget := ThinkingBudgetForLevel(string(level), custom)
	return ClampThinkingBudgetToAnswerRoom(budget, ceiling)
}

func resolveChatTemplateValues(config map[string]any, reasoningOn bool, effort func() (string, bool), budget int) map[string]any {
	if len(config) == 0 {
		return nil
	}
	resolved := make(map[string]any, len(config))
	for key, value := range config {
		variable, ok := value.(map[string]any)
		if _, isArray := value.([]any); isArray {
			// resolveChatTemplateKwargValue treats every non-null object, an array included, as a placeholder.
			variable, ok = nil, true
		}
		if !ok {
			resolved[key] = value
			continue
		}
		if omit, _ := variable["omitWhenOff"].(bool); omit && !reasoningOn {
			continue
		}
		switch variable["$var"] {
		case "thinking.enabled":
			resolved[key] = reasoningOn
		case "thinking.budget":
			if reasoningOn && budget > 0 {
				resolved[key] = budget
			}
		default:
			// resolveChatTemplateKwargValue maps any other object, "thinking.effort" included, to the mapped effort.
			if value, emit := effort(); emit {
				resolved[key] = value
			}
		}
	}
	if len(resolved) == 0 {
		return nil
	}
	return resolved
}

func resolveCompletionsCacheRetention(retention CacheRetention, env ProviderEnv) CacheRetention {
	if retention != "" {
		return retention
	}
	if getProviderEnvValue("PI_CACHE_RETENTION", env) == "long" {
		return CacheRetentionLong
	}
	return CacheRetentionShort
}

// supportsLongCacheRetention is the resolved compat flag (openai-completions.ts:1731 `model.compat.supportsLongCacheRetention ?? detected.supportsLongCacheRetention`); the detection lives in
// detectOpenAICompletionsCompat, which always sets it.
func (p *openAIProvider) supportsLongCacheRetention() bool {
	return p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsLongCacheRetention }, true)
}

func applyOpenAISessionAffinityHeaders(headers http.Header, sessionID string, format SessionAffinityFormat, completions bool) {
	if format == SessionAffinityOpenRouter {
		headers.Set("x-session-id", sessionID)
		return
	}
	if format == SessionAffinityOpenAI {
		if completions {
			headers.Set("session_id", sessionID)
		} else {
			// upstream: Pi c5d397835 sends session-id on Responses; nginx drops an underscored header by default and Envoy can reject it.
			headers.Set("session-id", sessionID)
		}
	}
	headers.Set("x-client-request-id", sessionID)
	if completions {
		headers.Set("x-session-affinity", sessionID)
	}
}

func (p *openAIProvider) parseSSE(ctx context.Context, r io.Reader, builder *assistantStreamBuilder, grammarProps map[string]string) {
	// Track partial tool calls by index
	type partialTool struct {
		streamIndex int
		wireIndex   *int
		id          string
		name        string
	}
	partialsByWireIndex := map[int]*partialTool{}
	partialsByID := map[string]*partialTool{}
	nextStreamIndex := 0
	var streamedReasoningDetails []*openAIReasoningDetail
	var streamedReasoningField string
	var streamedReasoningOpaque string
	thinkingContentIndex := -1
	textContentIndex := -1
	ensureThinkingBlock := func(signature string) int {
		if thinkingContentIndex < 0 {
			thinkingContentIndex = builder.thinkingBlockStart()
			builder.thinkingBlockSignature(thinkingContentIndex, signature)
			builder.touch()
		}
		return thinkingContentIndex
	}
	// reasoning_details and reasoning_opaque are replay metadata: they accumulate in memory and are serialized once,
	// when the thinking block ends or the stream fails (openai-completions.ts applyStreamedReplayData).
	applyStreamedReasoningDetails := func() {
		if thinkingContentIndex < 0 {
			return
		}
		if streamedReasoningDetails != nil {
			builder.thinkingBlockSignature(thinkingContentIndex, marshalOpenAIReasoningDetails(streamedReasoningDetails))
		} else if streamedReasoningOpaque != "" {
			builder.thinkingBlockSignature(thinkingContentIndex, encodeCompletionsThinkingSignature(completionsThinkingSignature{
				kind:   completionsThinkingSignatureOpaque,
				field:  streamedReasoningField,
				opaque: streamedReasoningOpaque,
			}))
		}
	}
	finishStreamedBlocks := func() {
		builder.activeText = textContentIndex
		applyStreamedReasoningDetails()
		if thinkingContentIndex >= 0 {
			builder.finishBlocksWithThinking(thinkingContentIndex)
		} else {
			builder.finishBlocks()
		}
		textContentIndex = -1
		thinkingContentIndex = -1
	}
	fail := func(reason StopReason, err error) {
		applyStreamedReasoningDetails()
		builder.failUnfinished(reason, err)
	}
	done := func(reason StopReason) {
		finishStreamedBlocks()
		builder.done(reason, nil, builder.partial.ErrorMessage)
	}
	hasFinishReason := false
	var finishReason string
	finishReasonNotString := false
	supportsFinishReason := p.compatBool(func(c *OpenAICompat) *bool { return c.SupportsFinishReason }, true)
	inferredStopReason := func() StopReason {
		if nextStreamIndex > 0 {
			return StopReasonToolUse
		}
		return StopReasonStop
	}

	// Go 1.20 port: the decoder's microtask suspends are built on continuation
	// turns and iter.Pull runtime coroutines, which the Go 1.20 shim cannot
	// reproduce without deadlocking. Parse synchronously instead.
	var suspend func()
	// The decoder publishes the message before it reads the next record only when the record changed it outside a push: each direct change
	// below touches the builder.
	decoder := newOpenAIStreamDecoder(r, builder.publishPending, suspend)
	decoder.decodeChunks()
	decoder.wrapNormalizeChatCompletionStream()
	for decoder.Next() {
		data := decoder.Event().Data

		var thrown string
		// The decoder decoded the common chunk while it checked the record; the chunk is valid until the next record.
		chunk, decodedFast := decoder.Chunk()
		if !decodedFast {
			chunk = oaiChunk{}
			text := jsjson.NormalizeIntegers([]byte(data))
			if err := jsstring.UnmarshalKeepingSurrogates(text, &chunk); err != nil {
				normalized, read, normalizable := []byte(nil), openAIChunkRead{}, false
				if _, ok := compat.AsType[*json.UnmarshalTypeError](err); ok {
					normalized, read, normalizable = normalizeOpenAIChunkJS(text)
				}
				chunk = oaiChunk{}
				if !normalizable || json.Unmarshal(normalized, &chunk) != nil {
					builder.settleDeferred()
					fail(StopReasonError, fmt.Errorf("openai-completions: invalid SSE JSON: %w", err))
					return
				}
				thrown = read.thrown
				if thrown == nullChoiceFinishReason {
					builder.settleDeferred()
					fail(StopReasonError, errors.New(thrown))
					return
				}
				if read.finishReason != nil && len(chunk.Choices) > 0 {
					chunk.Choices[0].FinishReason, chunk.Choices[0].finishReasonNotString = *read.finishReason, true
				}
			}
		}
		// The stream decoder accepted the record as valid JSON before yielding it: with json.Valid, or by the chunk decode, which reads only valid JSON
		// and answered validJSONParsesAsValue for it.
		var observeErr error
		if decodedFast {
			observeErr = builder.observeDecodedOpenAICompletionsProviderEvent(data, decoder.ChunkParsesAsValue(), decoder.ChunkHasAllFinishReasons())
		} else {
			observeErr = builder.observeOpenAICompletionsProviderEvent(data)
		}
		if observeErr != nil {
			fail(StopReasonError, observeErr)
			return
		}

		responseModel := openAIChunkResponseModel(chunk.Model, p.cfg.Model)
		if chunk.ID != "" && builder.partial.ResponseID == "" || responseModel != "" && builder.partial.ResponseModel == "" {
			builder.touch()
		}
		responseID := chunk.ID
		if decodedFast && responseID != "" && builder.partial.ResponseID == "" {
			// The fast decode's strings are substrings of the record. The message keeps its own copy of the id, so it does not hold the record's line buffer.
			responseID = strings.Clone(responseID)
		}
		builder.setResponseMetadata(responseID, responseModel, "", "", nil)

		if errorMessage, ok := openAIStreamErrorMessage(chunk.Error); ok {
			fail(StopReasonError, errors.New(errorMessage))
			return
		}

		// Usage replaces the current object only when this chunk supplies it; content-bearing usage chunks still process their choices.
		if chunk.Usage != nil {
			builder.setUsage(parseChunkUsage(chunk.Usage, builder.modelCost))
			builder.touch()
		} else if len(chunk.Choices) > 0 && chunk.Choices[0].Usage != nil {
			// Fallback: some providers (e.g., Moonshot) return usage in
			// choice.usage instead of the standard chunk.usage.
			builder.setUsage(parseChunkUsage(chunk.Choices[0].Usage, builder.modelCost))
			builder.touch()
		}

		for _, choice := range chunk.Choices[:compat.Min(1, len(chunk.Choices))] {
			if choice.FinishReason != "" || choice.finishReasonNotString {
				hasFinishReason = true
				finishReason, finishReasonNotString = choice.FinishReason, choice.finishReasonNotString
				if decodedFast {
					// The message keeps its own copy of the raw finish reason, as it does of the id.
					finishReason = strings.Clone(finishReason)
				}
				builder.setResponseMetadata("", "", finishReason, "", nil)
				stopReason, errorMessage := mapChunkFinishReason(finishReason, finishReasonNotString)
				builder.partial.StopReason = stopReason
				if errorMessage != "" {
					builder.partial.ErrorMessage = errorMessage
				}
				builder.touch()
			}
			delta := choice.Delta
			// Pi 63035734: reasoning and reasoning_details come before content and tool calls, so a chunk that carries both orders thinking before text.
			for _, reasoning := range []struct {
				field string
				value string
			}{
				{field: "reasoning_content", value: delta.ReasoningContent},
				{field: "reasoning", value: delta.Reasoning},
				{field: "reasoning_text", value: delta.ReasoningText},
			} {
				if reasoning.value != "" {
					signature := reasoning.field
					if p.cfg.ProviderID == "opencode-go" && signature == "reasoning" {
						signature = "reasoning_content"
					}
					streamedReasoningField = signature
					contentIndex := ensureThinkingBlock(signature)
					builder.thinkingBlockDelta(contentIndex, reasoning.value)
					break
				}
			}
			if delta.ReasoningOpaque != "" {
				ensureThinkingBlock("")
				streamedReasoningOpaque = delta.ReasoningOpaque
				builder.touch()
			}
			for _, raw := range delta.ReasoningDetails {
				var appended bool
				streamedReasoningDetails, appended = appendOpenAIReasoningDetail(streamedReasoningDetails, raw)
				if !appended {
					continue
				}
				ensureThinkingBlock("")
				builder.touch()
			}
			if delta.Content != "" {
				if textContentIndex < 0 {
					textContentIndex = builder.textBlockStart()
				}
				builder.textBlockDelta(textContentIndex, delta.Content)
			}
			for _, tc := range delta.ToolCalls {
				functionName, functionArguments := "", ""
				if tc.Function != nil {
					functionName, functionArguments = tc.Function.Name, tc.Function.Arguments
				} else if tc.Custom != nil {
					functionName = tc.Custom.Name
				}
				var pt *partialTool
				if tc.Index != nil {
					pt = partialsByWireIndex[*tc.Index]
				}
				if pt == nil && tc.ID != "" {
					pt = partialsByID[tc.ID]
				}
				if pt == nil {
					pt = &partialTool{streamIndex: nextStreamIndex}
					nextStreamIndex++
				}
				if tc.Index != nil && pt.wireIndex == nil {
					pt.wireIndex = compat.Ptr(*tc.Index)
					partialsByWireIndex[*tc.Index] = pt
				}
				if tc.ID != "" {
					if pt.id == "" {
						pt.id = tc.ID
						if decodedFast {
							// The call keeps its own copy of the id and of the name, as the message does of the response id.
							pt.id = strings.Clone(tc.ID)
						}
					}
					partialsByID[tc.ID] = pt
				}
				if pt.name == "" {
					pt.name = functionName
					if decodedFast {
						pt.name = strings.Clone(functionName)
					}
				}
				// A call is a custom (grammar) call from the first delta that says so, or at once when it is created by one.
				var custom *customToolInput
				if tc.Custom != nil && tc.Function == nil {
					property := grammarProps[pt.name]
					if property == "" {
						property = "input"
					}
					custom = newCustomToolInput(property, "")
				}
				builder.toolCallStart(streamToolCallDelta{index: pt.streamIndex, id: pt.id, name: pt.name, custom: custom})
				if custom != nil {
					builder.convertToCustomToolCall(pt.streamIndex, custom)
				}
				argsDelta := ""
				if state := builder.toolCalls[pt.streamIndex]; state.custom == nil {
					if functionArguments != "" {
						argsDelta = functionArguments
					}
				} else if tc.Custom != nil && tc.Custom.Input != "" {
					var err error
					argsDelta, _, err = builder.appendCustomToolCallInput(pt.streamIndex, tc.Custom.Input)
					if err != nil {
						fail(StopReasonError, err)
						return
					}
				}
				builder.toolCallDelta(streamToolCallDelta{index: pt.streamIndex, id: pt.id, name: pt.name, argumentsDelta: argsDelta, skipEmpty: true})
			}
		}
		if thrown != "" {
			fail(StopReasonError, errors.New(thrown))
			return
		}
	}
	// The decoder's last awaits come before the abort check and the end of the message.
	builder.settleDeferred()
	if err := decoder.Err(); err != nil && !errors.Is(err, io.EOF) {
		reason := StopReasonError
		if ctx.Err() != nil {
			reason = StopReasonAborted
		}
		fail(reason, err)
		return
	}
	finishStreamedBlocks()
	if err := ctx.Err(); err != nil {
		fail(StopReasonAborted, errors.New("Request was aborted"))
		return
	}
	// The SDK consumes DONE and drains its body before provider finalization. A missing finish reason is checked after block ends, as in the upstream producer.
	finishStreamedBlocks()
	switch {
	case hasFinishReason:
		if builder.partial.StopReason == StopReasonError {
			msg := builder.partial.ErrorMessage
			if msg == "" {
				msg = "Provider returned an error stop reason"
			}
			fail(StopReasonError, errors.New(msg))
			return
		}
		done(builder.partial.StopReason)
	case !supportsFinishReason:
		builder.partial.StopReason = inferredStopReason()
		if builder.partial.StopReason == StopReasonError {
			fail(StopReasonError, errors.New(builder.partial.ErrorMessage))
			return
		}
		done(builder.partial.StopReason)
	default:
		fail(StopReasonError, errors.New("Stream ended without finish_reason"))
	}
}

// openAIChunkResponseModel is the response model a chunk reports, "" when it reports none, one that is not a string, or the configured model. A model without escapes is compared in place, so the configured model costs no allocation.
func openAIChunkResponseModel(raw json.RawMessage, configured string) string {
	if model, ok := simpleJSONString(raw); ok {
		if string(model) == configured {
			return ""
		}
		return string(model)
	}
	var model string
	if json.Unmarshal(raw, &model) != nil || model == configured {
		return ""
	}
	return model
}

// mapChunkFinishReason is mapOAIFinishReason for a chunk's finish_reason; one that was not a string matches no case of mapStopReason's === switch, whatever
// its String() form.
func mapChunkFinishReason(reason string, notString bool) (StopReason, string) {
	if notString {
		return StopReasonError, "Provider finish_reason: " + reason
	}
	return mapOAIFinishReason(reason)
}

// mapOAIFinishReason maps OpenAI finish_reason values to canonical stop
// reasons and preserves provider failures for the assistant error boundary.
func mapOAIFinishReason(reason string) (StopReason, string) {
	switch reason {
	case "", "stop", "end":
		return StopReasonStop, ""
	case "length":
		return StopReasonLength, ""
	case "tool_calls", "function_call":
		return StopReasonToolUse, ""
	default:
		return StopReasonError, "Provider finish_reason: " + reason
	}
}

// completionsRole is the role name convertMessages tracks in lastRole.
func completionsRole(message Message) string {
	switch message.(type) {
	case SystemMessage:
		return "system"
	case UserMessage:
		return "user"
	case AssistantMessage:
		return "assistant"
	}
	return "toolResult"
}

func (p *openAIProvider) getCompatCacheControl(opts StreamOptions) *oaiCacheControl {
	if p.cacheControlFormat() != "anthropic" {
		return nil
	}
	retention := opts.CacheRetention
	if retention == "" {
		retention = CacheRetentionShort
		if getProviderEnvValue("PI_CACHE_RETENTION", mergeProviderEnv(p.cfg.Env, opts.Env)) == "long" {
			retention = CacheRetentionLong
		}
	}
	if retention == CacheRetentionNone {
		return nil
	}
	cc := &oaiCacheControl{Type: "ephemeral"}
	if retention == CacheRetentionLong && *p.compat().SupportsLongCacheRetention {
		cc.TTL = "1h"
	}
	return cc
}

// applyAnthropicCacheControl annotates text parts, not messages or images. The conversation breakpoint searches backward past messages without text.
func applyAnthropicCacheControl(messages []oaiMessage, tools *[]oaiTool, cc *oaiCacheControl) {
	for i := range messages {
		if messages[i].Role == "system" || messages[i].Role == "developer" {
			addCacheControlToTextContent(&messages[i], cc)
			break
		}
	}
	if tools != nil && len(*tools) > 0 {
		(*tools)[len(*tools)-1].CacheControl = cc
	}
	for i := len(messages) - 1; i >= 0; i-- {
		switch messages[i].Role {
		case "user", "assistant", "tool":
			if addCacheControlToTextContent(&messages[i], cc) {
				return
			}
		}
	}
}

func addCacheControlToTextContent(message *oaiMessage, cc *oaiCacheControl) bool {
	switch content := message.Content.(type) {
	case string:
		if content == "" {
			return false
		}
		message.Content = []oaiContentPart{{Type: "text", Text: &content, CacheControl: cc}}
		return true
	case []oaiContentPart:
		for i := len(content) - 1; i >= 0; i-- {
			if content[i].Type == "text" {
				content[i].CacheControl = cc
				return true
			}
		}
	}
	return false
}

// parseOpenAIChunkFast decodes the common streamed chat-completion chunk without reflection: an object whose members
// are the ones oaiChunk reads, or scalars that decoding ignores, with one text delta. It answers false for anything
// else (an unknown or misspelled-case member, a tool call, usage, an error, a value of an unexpected type, malformed
// JSON), and the caller then decodes with json.Unmarshal, so the two agree wherever this answers true. The chunk owns
// its slices; openAIChunkDecoder.decode reuses them instead.
func parseOpenAIChunkFast(data string) (oaiChunk, bool) {
	return new(openAIChunkDecoder).decode(data)
}

// openAIChunkDecoder is parseOpenAIChunkFast for a stream of records: the chunk's slices and pointers (choices, tool
// calls, functions, indexes, the model bytes) live in arrays that the next decode overwrites, so a chunk is valid only
// until then. Its strings are substrings of the record or decoded copies, and stay valid.
type openAIChunkDecoder struct {
	choices   []oaiChunkChoice
	calls     []oaiToolCall
	functions []oaiToolCallFunction
	indexes   []int
	model     []byte
	// parsesAsValue is validJSONParsesAsValue of the record the last decode read: false when it holds a number with an exponent or of more
	// than 300 characters. A record the decode reads is valid JSON, so this stands in for the provider event observer's own scan.
	parsesAsValue bool
	// allChoicesHaveFinishReason is true when every choice in the decoded record already carried a finish_reason member
	// (or choices was absent/empty), so openai 7.59.0's normalizeChatCompletionStream is a no-op for the record.
	allChoicesHaveFinishReason bool
}

//perf:hot
func (d *openAIChunkDecoder) decode(data string) (oaiChunk, bool) {
	var chunk oaiChunk
	d.choices, d.calls, d.functions, d.indexes = d.choices[:0], d.calls[:0], d.functions[:0], d.indexes[:0]
	p := chunkScanner{s: data, arena: d}
	p.ws()
	if !p.byte('{') {
		return chunk, false
	}
	var seen [5]bool
	var modelRaw string
	p.ws()
	if p.peek() == '}' {
		p.i++
	} else {
		for {
			p.ws()
			key, ok := p.str()
			if !ok {
				return chunk, false
			}
			p.ws()
			if !p.byte(':') {
				return chunk, false
			}
			p.ws()
			slot := -1
			switch key {
			case "id":
				slot = 0
			case "model":
				slot = 1
			case "choices":
				slot = 2
			case "usage":
				slot = 3
			case "error":
				slot = 4
			default:
				if foldsToChunkField(key) {
					return chunk, false
				}
			}
			if slot >= 0 {
				if seen[slot] {
					return chunk, false
				}
				seen[slot] = true
			}
			switch slot {
			case 0:
				id, ok := p.str()
				if !ok {
					return chunk, false
				}
				chunk.ID = id
			case 1:
				start := p.i
				if _, ok := p.str(); !ok {
					return chunk, false
				}
				modelRaw = p.s[start:p.i]
			case 2:
				choices, ok := p.choices(d.choices[:0])
				if !ok {
					return chunk, false
				}
				if len(choices) > 0 {
					d.choices = choices
				}
				chunk.Choices = choices
			case 3:
				if !p.literal("null") {
					return chunk, false
				}
			case 4:
				return chunk, false
			default:
				if !p.scalar() {
					return chunk, false
				}
			}
			p.ws()
			if p.byte(',') {
				continue
			}
			if !p.byte('}') {
				return chunk, false
			}
			break
		}
	}
	p.ws()
	if p.i != len(p.s) {
		return oaiChunk{}, false
	}
	// The strings are substrings of data, which the caller owns for as long as it keeps them; the model bytes are copied into the decoder's array.
	if modelRaw != "" {
		d.model = append(d.model[:0], modelRaw...)
		chunk.Model = d.model
	}
	d.parsesAsValue = !p.inexact
	d.allChoicesHaveFinishReason = !p.missingFinishReason
	return chunk, true
}

// foldsToChunkField reports a member name that encoding/json matches to a field of the chunk case-insensitively although it is not spelled like it.
func foldsToChunkField(key string) bool {
	for _, field := range [...]string{"id", "model", "choices", "usage", "error"} {
		if namesAlike(key, field) {
			return true
		}
	}
	return false
}

func foldsToChoiceField(key string) bool {
	for _, field := range [...]string{"delta", "finish_reason", "index", "native_finish_reason", "usage"} {
		if namesAlike(key, field) {
			return true
		}
	}
	return false
}

func foldsToDeltaField(key string) bool {
	for _, field := range [...]string{"role", "content", "tool_calls", "reasoning_details", "reasoning_content", "reasoning", "reasoning_text", "reasoning_opaque"} {
		if namesAlike(key, field) {
			return true
		}
	}
	return false
}

// choices reads the array of choice objects.
func (p *chunkScanner) choices(choices []oaiChunkChoice) ([]oaiChunkChoice, bool) {
	if !p.byte('[') {
		return nil, false
	}
	p.ws()
	if p.byte(']') {
		return []oaiChunkChoice{}, true
	}
	for {
		p.ws()
		choice, ok := p.choice()
		if !ok {
			return nil, false
		}
		choices = append(choices, choice)
		p.ws()
		if p.byte(',') {
			continue
		}
		if !p.byte(']') {
			return nil, false
		}
		return choices, true
	}
}

func (p *chunkScanner) choice() (oaiChunkChoice, bool) {
	var choice oaiChunkChoice
	if !p.byte('{') {
		return choice, false
	}
	var seen [4]bool
	p.ws()
	if p.byte('}') {
		p.missingFinishReason = true
		return choice, true
	}
	for {
		p.ws()
		key, ok := p.str()
		if !ok {
			return choice, false
		}
		p.ws()
		if !p.byte(':') {
			return choice, false
		}
		p.ws()
		slot := -1
		switch key {
		case "delta":
			slot = 0
		case "finish_reason":
			slot = 1
		case "index":
			slot = 2
		case "native_finish_reason":
			slot = 3
		case "usage":
			return choice, false
		default:
			if foldsToChoiceField(key) {
				return choice, false
			}
		}
		if slot >= 0 {
			if seen[slot] {
				return choice, false
			}
			seen[slot] = true
		}
		switch slot {
		case 0:
			delta, ok := p.delta()
			if !ok {
				return choice, false
			}
			choice.Delta = delta
		case 1:
			if p.literal("null") {
				break
			}
			reason, ok := p.str()
			if !ok {
				return choice, false
			}
			choice.FinishReason = reason
		case 2:
			index, ok := p.int()
			if !ok {
				return choice, false
			}
			choice.Index = index
		case 3:
			if p.literal("null") {
				break
			}
			native, ok := p.str()
			if !ok {
				return choice, false
			}
			choice.NativeFinishReason = native
		default:
			if !p.scalar() {
				return choice, false
			}
		}
		p.ws()
		if p.byte(',') {
			continue
		}
		if !p.byte('}') {
			return choice, false
		}
		if !seen[1] {
			p.missingFinishReason = true
		}
		return choice, true
	}
}

func (p *chunkScanner) delta() (oaiDelta, bool) {
	var delta oaiDelta
	if !p.byte('{') {
		return delta, false
	}
	var seen [7]bool
	p.ws()
	if p.byte('}') {
		return delta, true
	}
	for {
		p.ws()
		key, ok := p.str()
		if !ok {
			return delta, false
		}
		p.ws()
		if !p.byte(':') {
			return delta, false
		}
		p.ws()
		var target *string
		slot := -1
		switch key {
		case "role":
			slot, target = 0, &delta.Role
		case "content":
			slot, target = 1, &delta.Content
		case "reasoning_content":
			slot, target = 2, &delta.ReasoningContent
		case "reasoning":
			slot, target = 3, &delta.Reasoning
		case "reasoning_text":
			slot, target = 4, &delta.ReasoningText
		case "reasoning_opaque":
			slot, target = 6, &delta.ReasoningOpaque
		case "tool_calls":
			if seen[5] {
				return delta, false
			}
			seen[5] = true
			if !p.literal("null") {
				calls, ok := p.toolCalls()
				if !ok {
					return delta, false
				}
				delta.ToolCalls = calls
			}
			p.ws()
			if p.byte(',') {
				continue
			}
			return delta, p.byte('}')
		default:
			if foldsToDeltaField(key) {
				return delta, false
			}
		}
		if slot >= 0 {
			if seen[slot] {
				return delta, false
			}
			seen[slot] = true
			if !p.literal("null") {
				text, ok := p.str()
				if !ok {
					return delta, false
				}
				*target = text
			}
		} else if !p.scalar() {
			return delta, false
		}
		p.ws()
		if p.byte(',') {
			continue
		}
		return delta, p.byte('}')
	}
}

// chunkScanner reads JSON text strictly: it answers false at the first byte that is not valid JSON of the shape asked for.
type chunkScanner struct {
	s string
	i int
	// arena holds the slices and pointers an OpenAI chunk decode returns; nil allocates them.
	arena *openAIChunkDecoder
	// inexact marks a number with an exponent or of more than 300 characters, which may overflow a float64.
	inexact bool
	// missingFinishReason marks a decoded choice that omitted finish_reason.
	missingFinishReason bool
}

func (p *chunkScanner) peek() byte {
	if p.i < len(p.s) {
		return p.s[p.i]
	}
	return 0
}

func (p *chunkScanner) byte(c byte) bool {
	if p.i < len(p.s) && p.s[p.i] == c {
		p.i++
		return true
	}
	return false
}

func (p *chunkScanner) ws() {
	for p.i < len(p.s) {
		switch p.s[p.i] {
		case ' ', '\t', '\r', '\n':
			p.i++
		default:
			return
		}
	}
}

func (p *chunkScanner) literal(word string) bool {
	if strings.HasPrefix(p.s[p.i:], word) {
		p.i += len(word)
		return true
	}
	return false
}

// scalar skips a string, number, true, false or null.
func (p *chunkScanner) scalar() bool {
	switch p.peek() {
	case '"':
		_, ok := p.str()
		return ok
	case 't':
		return p.literal("true")
	case 'f':
		return p.literal("false")
	case 'n':
		return p.literal("null")
	default:
		return p.number()
	}
}

// number skips a JSON number.
func (p *chunkScanner) number() bool {
	start := p.i
	p.byte('-')
	switch c := p.peek(); {
	case c == '0':
		p.i++
	case c >= '1' && c <= '9':
		p.digits()
	default:
		return false
	}
	if p.byte('.') && !p.digits() {
		return false
	}
	if c := p.peek(); c == 'e' || c == 'E' {
		p.inexact = true
		p.i++
		if c := p.peek(); c == '+' || c == '-' {
			p.i++
		}
		if !p.digits() {
			return false
		}
	}
	if p.i-start > 300 {
		p.inexact = true
	}
	return true
}

func (p *chunkScanner) digits() bool {
	start := p.i
	for p.i < len(p.s) && p.s[p.i] >= '0' && p.s[p.i] <= '9' {
		p.i++
	}
	return p.i > start
}

// int reads a JSON integer that fits an int without an exponent or fraction.
func (p *chunkScanner) int() (int, bool) {
	neg := p.byte('-')
	start := p.i
	if !p.digits() || (p.s[start] == '0' && p.i-start > 1) || p.i-start > 15 {
		return 0, false
	}
	if c := p.peek(); c == '.' || c == 'e' || c == 'E' {
		return 0, false
	}
	n := 0
	for _, c := range []byte(p.s[start:p.i]) {
		n = n*10 + int(c-'0')
	}
	if neg {
		n = -n
	}
	return n, true
}

// str reads a JSON string. A string with no escape is a substring of the input. Invalid UTF-8, a control character and a
// lone surrogate escape answer false (encoding/json replaces the first and rejects the second). Plain ASCII runs are skipped
// eight bytes at a time, and only a string with a byte from 0x80 is checked for valid UTF-8.
func (p *chunkScanner) str() (string, bool) {
	if !p.byte('"') {
		return "", false
	}
	start := p.i
	ascii := true
	for i := jv.PlainEnd(p.s, start); i < len(p.s); i = jv.PlainEnd(p.s, i+1) {
		switch c := p.s[i]; {
		case c == '"':
			text := p.s[start:i]
			if !ascii && !utf8.ValidString(text) {
				return "", false
			}
			p.i = i + 1
			return text, true
		case c == '\\':
			return p.escaped(start)
		case c < 0x20:
			return "", false
		}
		ascii = false
	}
	return "", false
}

// escaped finishes a string whose first escape was found after start. The text is decoded into a stack buffer and copied once into the string.
func (p *chunkScanner) escaped(start int) (string, bool) {
	var stack [256]byte
	b := stack[:0]
	i := start
	for i < len(p.s) {
		c := p.s[i]
		switch {
		case c == '"':
			p.i = i + 1
			if !utf8.Valid(b) {
				return "", false
			}
			return string(b), true
		case c < 0x20:
			return "", false
		case c != '\\':
			run := i + 1
			for run < len(p.s) && p.s[run] != '"' && p.s[run] != '\\' && p.s[run] >= 0x20 {
				run++
			}
			b = append(b, p.s[i:run]...)
			i = run
			continue
		}
		i++
		if i >= len(p.s) {
			return "", false
		}
		switch p.s[i] {
		case '"', '\\', '/':
			b = append(b, p.s[i])
		case 'b':
			b = append(b, '\b')
		case 'f':
			b = append(b, '\f')
		case 'n':
			b = append(b, '\n')
		case 'r':
			b = append(b, '\r')
		case 't':
			b = append(b, '\t')
		case 'u':
			r, ok := hex4(p.s, i+1)
			if !ok {
				return "", false
			}
			i += 4
			if r >= 0xD800 && r < 0xE000 {
				if r >= 0xDC00 || i+6 >= len(p.s) || p.s[i+1] != '\\' || p.s[i+2] != 'u' {
					return "", false
				}
				low, ok := hex4(p.s, i+3)
				if !ok || low < 0xDC00 || low >= 0xE000 {
					return "", false
				}
				r = 0x10000 + (r-0xD800)<<10 + (low - 0xDC00)
				i += 6
			}
			b = utf8.AppendRune(b, r)
		default:
			return "", false
		}
		i++
	}
	return "", false
}

func hex4(s string, at int) (rune, bool) {
	if at+4 > len(s) {
		return 0, false
	}
	var r rune
	for _, c := range []byte(s[at : at+4]) {
		switch {
		case c >= '0' && c <= '9':
			r = r<<4 | rune(c-'0')
		case c >= 'a' && c <= 'f':
			r = r<<4 | rune(c-'a'+10)
		case c >= 'A' && c <= 'F':
			r = r<<4 | rune(c-'A'+10)
		default:
			return 0, false
		}
	}
	return r, true
}

// namesAlike reports that encoding/json might match member name key to the field name, under any case folding it
// applies, with or without the underscores and dashes a folding may ignore. A name with a non-ASCII byte might fold to
// anything, so it counts as alike.
func namesAlike(key, field string) bool {
	i, j := 0, 0
	for {
		for i < len(key) && (key[i] == '_' || key[i] == '-') {
			i++
		}
		for j < len(field) && (field[j] == '_' || field[j] == '-') {
			j++
		}
		if i == len(key) || j == len(field) {
			break
		}
		a, b := key[i], field[j]
		if a >= 0x80 {
			return true
		}
		if 'A' <= a && a <= 'Z' {
			a += 'a' - 'A'
		}
		if a != b {
			return strings.IndexFunc(key, func(r rune) bool { return r >= 0x80 }) >= 0
		}
		i++
		j++
	}
	if i == len(key) && j == len(field) {
		return true
	}
	return strings.IndexFunc(key, func(r rune) bool { return r >= 0x80 }) >= 0
}

// simpleJSONString returns the text of raw when it is a JSON string with no escape and valid UTF-8, the case json.Unmarshal would decode to the same text, and reports whether it is.
func simpleJSONString(raw []byte) ([]byte, bool) {
	if len(raw) < 2 || raw[0] != '"' || raw[len(raw)-1] != '"' {
		return nil, false
	}
	inner := raw[1 : len(raw)-1]
	for _, c := range inner {
		if c == '\\' || c == '"' || c < 0x20 {
			return nil, false
		}
	}
	if !utf8.Valid(inner) {
		return nil, false
	}
	return inner, true
}

// toolCalls reads a delta's tool_calls array of function calls into the arena: the calls are a slice of its array, capped so that an append to them cannot overwrite the arena.
func (p *chunkScanner) toolCalls() ([]oaiToolCall, bool) {
	if !p.byte('[') {
		return nil, false
	}
	p.ws()
	if p.byte(']') {
		return []oaiToolCall{}, true
	}
	start := len(p.arena.calls)
	for {
		p.ws()
		call, ok := p.toolCall()
		if !ok {
			return nil, false
		}
		p.arena.calls = append(p.arena.calls, call)
		p.ws()
		if p.byte(',') {
			continue
		}
		calls := p.arena.calls[start:len(p.arena.calls):len(p.arena.calls)]
		return calls, p.byte(']')
	}
}

func (p *chunkScanner) toolCall() (oaiToolCall, bool) {
	var call oaiToolCall
	if !p.byte('{') {
		return call, false
	}
	var seen [4]bool
	p.ws()
	if p.byte('}') {
		return call, true
	}
	for {
		p.ws()
		key, ok := p.str()
		if !ok {
			return call, false
		}
		p.ws()
		if !p.byte(':') {
			return call, false
		}
		p.ws()
		slot := -1
		switch key {
		case "id":
			slot = 0
		case "type":
			slot = 1
		case "function":
			slot = 2
		case "index":
			slot = 3
		default:
			for _, field := range [...]string{"id", "type", "function", "custom", "index"} {
				if namesAlike(key, field) {
					return call, false
				}
			}
		}
		if slot >= 0 {
			if seen[slot] {
				return call, false
			}
			seen[slot] = true
		}
		switch slot {
		case 0, 1:
			text, ok := p.str()
			if !ok {
				return call, false
			}
			if slot == 0 {
				call.ID = text
			} else {
				call.Type = text
			}
		case 2:
			if p.literal("null") {
				break
			}
			function, ok := p.toolCallFunction()
			if !ok {
				return call, false
			}
			call.Function = function
		case 3:
			index, ok := p.int()
			if !ok {
				return call, false
			}
			p.arena.indexes = append(p.arena.indexes, index)
			call.Index = &p.arena.indexes[len(p.arena.indexes)-1]
		default:
			if !p.scalar() {
				return call, false
			}
		}
		p.ws()
		if p.byte(',') {
			continue
		}
		return call, p.byte('}')
	}
}

func (p *chunkScanner) toolCallFunction() (*oaiToolCallFunction, bool) {
	p.arena.functions = append(p.arena.functions, oaiToolCallFunction{})
	function := &p.arena.functions[len(p.arena.functions)-1]
	if !p.byte('{') {
		return nil, false
	}
	var seen [2]bool
	p.ws()
	if p.byte('}') {
		return function, true
	}
	for {
		p.ws()
		key, ok := p.str()
		if !ok {
			return nil, false
		}
		p.ws()
		if !p.byte(':') {
			return nil, false
		}
		p.ws()
		var target *string
		switch key {
		case "name":
			target = &function.Name
		case "arguments":
			target = &function.Arguments
		default:
			if namesAlike(key, "name") || namesAlike(key, "arguments") || !p.scalar() {
				return nil, false
			}
		}
		if target != nil {
			slot := 0
			if key == "arguments" {
				slot = 1
			}
			if seen[slot] {
				return nil, false
			}
			seen[slot] = true
			if !p.literal("null") {
				text, ok := p.str()
				if !ok {
					return nil, false
				}
				*target = text
			}
		}
		p.ws()
		if p.byte(',') {
			continue
		}
		if !p.byte('}') {
			return nil, false
		}
		return function, true
	}
}

// A chunk of an openai-completions stream that is valid JSON but holds a member of an unexpected type is read by Pi's JavaScript member by member, so the turn
// continues, ignores the member, coerces it with `+=`, or throws, depending on the expression that reads it (openai-completions.ts:558-700). normalizeOpenAIChunkJS
// rewrites such a chunk into the shape the typed decoder expects for exactly the cases whose JS result it reproduces. A member Pi stores or adds as the raw value
// (an id or name, a completion or cache count that is not a number, a prompt count whose Number() is not an integer, a non-integer tool call index) is not
// rewritten, so the typed decode fails again and the turn ends with the decode error.
// upstream: openai-completions.ts:558-700

// notIterableToolCalls is the TypeError V8 throws for `for (const toolCall of choice.delta.tool_calls)` when the value is not iterable (:640-641).
const notIterableToolCalls = "choice.delta.tool_calls is not iterable"

// nullChoiceFinishReason is the TypeError V8 throws in openai 7.59.0 normalizeChatCompletionChunk
// (lib/chat-completions/streaming.mjs:9) when chunk.choices holds a null element: `choice.finish_reason ?? null`.
const nullChoiceFinishReason = "Cannot read properties of null (reading 'finish_reason')"

func jsTruthy(value any) bool {
	switch value := value.(type) {
	case nil:
		return false
	case bool:
		return value
	case string:
		return value != ""
	case json.Number:
		return jsnumber.FromJSON([]byte(value)) != 0
	default:
		return true
	}
}

// jsToString is String(value) for a parsed JSON value.
func jsToString(value any) string {
	switch value := value.(type) {
	case nil:
		return ""
	case bool:
		if value {
			return "true"
		}
		return "false"
	case string:
		return value
	case json.Number:
		return jsnumber.StringFromJSON([]byte(value))
	case []any:
		parts := make([]string, len(value))
		for i, element := range value {
			parts[i] = jsToString(element)
		}
		return strings.Join(parts, ",")
	default:
		return "[object Object]"
	}
}

// openAIChunkRead is what the JS read of a mistyped chunk yields beyond the rewritten chunk.
type openAIChunkRead struct {
	// thrown is the message of a TypeError Pi throws after the chunk's content and reasoning were processed.
	thrown string
	// finishReason is String(finish_reason) for a truthy finish_reason that is not a string: mapStopReason's switch matches no case and records
	// `Provider finish_reason: ${reason}` (openai-completions.ts:1562-1585).
	finishReason *string
}

// normalizeOpenAIChunkJS returns the chunk as the typed decoder reads it and what the JS read yields beyond it. ok is false when a mistyped member is not one
// of the modeled cases.
func normalizeOpenAIChunkJS(data []byte) (normalized []byte, read openAIChunkRead, ok bool) {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var value any
	if err := decoder.Decode(&value); err != nil {
		return nil, read, false
	}
	chunk, isObject := value.(map[string]any)
	if !isObject {
		// `if (!chunk || typeof chunk !== "object") continue` and an array has none of the members read below.
		return []byte("{}"), read, true
	}
	if !normalizeOpenAIChunkMembers(chunk, &read) {
		return nil, read, false
	}
	// JSON.parse keeps the chunk's member order; the rewritten chunk keeps it too.
	out, err := orderedjson.MarshalInSourceOrder(chunk, data)
	if err != nil {
		return nil, read, false
	}
	return out, read, true
}

func normalizeOpenAIChunkMembers(chunk map[string]any, read *openAIChunkRead) bool {
	if !stringOrDrop(chunk, "id") {
		return false
	}
	if !normalizeOpenAIUsageMember(chunk) {
		return false
	}
	choices, isArray := chunk["choices"].([]any)
	if !isArray || len(choices) == 0 {
		delete(chunk, "choices")
		return true
	}
	// openai 7.59.0 normalizeChatCompletionChunk maps every element of chunk.choices and reads
	// choice.finish_reason without a null check, throwing before Pi sees the chunk.
	for _, element := range choices {
		if element == nil {
			read.thrown = nullChoiceFinishReason
			chunk["choices"] = []any{}
			return true
		}
	}
	choice, isObject := choices[0].(map[string]any)
	if !isObject {
		// A falsy first choice ends the chunk; any other value has none of the members read below.
		chunk["choices"] = []any{}
		return true
	}
	chunk["choices"] = []any{choice}
	delete(choice, "index")
	if native, present := choice["native_finish_reason"]; present {
		if _, isString := native.(string); !isString {
			delete(choice, "native_finish_reason")
		}
	}
	if reason, present := choice["finish_reason"]; present {
		if _, isString := reason.(string); !isString && reason != nil {
			if jsTruthy(reason) {
				text := jsToString(reason)
				read.finishReason = &text
			}
			delete(choice, "finish_reason")
		}
	}
	if !normalizeOpenAIUsageMember(choice) {
		return false
	}
	delta, present := choice["delta"]
	if !present {
		return true
	}
	deltaObject, isObject := delta.(map[string]any)
	if !isObject {
		// A falsy delta is skipped; a truthy non-object reads every member below as undefined.
		delete(choice, "delta")
		return true
	}
	return normalizeOpenAIDelta(deltaObject, &read.thrown)
}

// normalizeOpenAIUsageMember rewrites the usage member of a chunk or a choice as parseChunkUsage reads it (openai-completions.ts:1519-1560). A falsy usage is
// absent; any other value that is not an object reads every count as undefined, so it is an empty usage that resets the counts to 0.
func normalizeOpenAIUsageMember(owner map[string]any) bool {
	usage, present := owner["usage"]
	if !present || usage == nil {
		return true
	}
	usageObject, isObject := usage.(map[string]any)
	if !isObject {
		if jsTruthy(usage) {
			owner["usage"] = map[string]any{}
		} else {
			delete(owner, "usage")
		}
		return true
	}
	// `rawUsage.prompt_tokens || 0` is subtracted from, so a truthy value that is not a number counts as its Number() when that is an integer.
	if prompt, present := usageObject["prompt_tokens"]; present && prompt != nil {
		if _, isNumber := prompt.(json.Number); !isNumber {
			if !jsTruthy(prompt) {
				delete(usageObject, "prompt_tokens")
			} else {
				number, ok := jsIntegerNumber(prompt)
				if !ok {
					return false
				}
				usageObject["prompt_tokens"] = number
			}
		}
	}
	if !numberOrFalsy(usageObject, "completion_tokens") {
		return false
	}
	details, _ := usageObject["prompt_tokens_details"].(map[string]any)
	if details == nil {
		// `prompt_tokens_details?.x` of a value that is not an object is undefined.
		delete(usageObject, "prompt_tokens_details")
	} else if !numberOrFalsy(details, "cache_write_tokens") {
		return false
	}
	// `details?.cached_tokens ?? prompt_cache_hit_tokens ?? cached_tokens ?? 0` takes the first that is not null or undefined, whatever its type.
	readCached := false
	for _, member := range []struct {
		object map[string]any
		key    string
	}{{details, "cached_tokens"}, {usageObject, "prompt_cache_hit_tokens"}, {usageObject, "cached_tokens"}} {
		value, present := member.object[member.key]
		if !present || value == nil {
			continue
		}
		if readCached {
			delete(member.object, member.key)
			continue
		}
		if _, isNumber := value.(json.Number); !isNumber {
			return false
		}
		readCached = true
	}
	// `completion_tokens_details?.reasoning_tokens || rawUsage.reasoning_tokens || 0` reads the top-level count only when the nested one is falsy.
	completion, _ := usageObject["completion_tokens_details"].(map[string]any)
	switch {
	case completion == nil:
		delete(usageObject, "completion_tokens_details")
	case !numberOrFalsy(completion, "reasoning_tokens"):
		return false
	case jsTruthy(completion["reasoning_tokens"]):
		delete(usageObject, "reasoning_tokens")
		return true
	}
	return numberOrFalsy(usageObject, "reasoning_tokens")
}

// jsIntegerNumber is Number(value) as a JSON number when it is an integer a Go int holds exactly.
func jsIntegerNumber(value any) (json.Number, bool) {
	raw, err := json.Marshal(value)
	if err != nil {
		return "", false
	}
	number := jsnumber.FromJSON(raw)
	if number != math.Trunc(number) || math.Abs(number) > 1<<53 {
		return "", false
	}
	return json.Number(strconv.FormatInt(int64(number), 10)), true
}

// stringOrDrop keeps a string or null member, drops a falsy member that is not one, and reports false for any other value.
func stringOrDrop(object map[string]any, key string) bool {
	value, present := object[key]
	if !present {
		return true
	}
	if _, isString := value.(string); isString || value == nil {
		return true
	}
	if jsTruthy(value) {
		return false
	}
	delete(object, key)
	return true
}

func normalizeOpenAIDelta(delta map[string]any, thrown *string) bool {
	// The stream never reads delta.role.
	if _, isString := delta["role"].(string); !isString {
		delete(delta, "role")
	}
	if content, present := delta["content"]; present {
		switch content := content.(type) {
		case string, nil:
		case []any:
			// `content.length > 0`, then `block.text += content` appends String(content).
			if len(content) > 0 {
				delta["content"] = jsToString(content)
			} else {
				delete(delta, "content")
			}
		case map[string]any:
			if length, hasLength := content["length"]; hasLength && jsGreaterThanZero(length) {
				delta["content"] = jsToString(content)
			} else {
				delete(delta, "content")
			}
		default:
			// A number or boolean has no length, so `content.length > 0` is false.
			delete(delta, "content")
		}
	}
	for _, field := range []string{"reasoning_content", "reasoning", "reasoning_text", "reasoning_opaque"} {
		if _, isString := delta[field].(string); !isString {
			delete(delta, field)
		}
	}
	if _, isArray := delta["reasoning_details"].([]any); !isArray {
		delete(delta, "reasoning_details")
	}
	toolCalls, present := delta["tool_calls"]
	if !present {
		return true
	}
	if !jsTruthy(toolCalls) {
		delete(delta, "tool_calls")
		return true
	}
	items, isArray := toolCalls.([]any)
	if text, isString := toolCalls.(string); isString {
		// for-of iterates a string's code points, and every member of a one-character string reads undefined, as for an empty object.
		items, isArray = make([]any, 0, len(text)), true
		for range text {
			items = append(items, map[string]any{})
		}
		delta["tool_calls"] = items
	}
	if !isArray {
		// The for-of throws after the reasoning, reasoning_details and content of this chunk (Pi 63035734 moved reasoning_details before the tool calls).
		*thrown = notIterableToolCalls
		delete(delta, "tool_calls")
		return true
	}
	for i, item := range items {
		if item == nil {
			return false
		}
		toolCall, isObject := item.(map[string]any)
		if !isObject {
			// Every member of a primitive or an array element reads undefined, as for an empty object.
			items[i] = map[string]any{}
			continue
		}
		if !normalizeOpenAIToolCall(toolCall) {
			return false
		}
	}
	return true
}

func normalizeOpenAIToolCall(toolCall map[string]any) bool {
	if index, present := toolCall["index"]; present {
		if number, isNumber := index.(json.Number); isNumber {
			if _, err := number.Int64(); err != nil {
				return false
			}
		} else {
			// `typeof toolCall.index === "number" ? toolCall.index : undefined`
			delete(toolCall, "index")
		}
	}
	if !stringOrDrop(toolCall, "id") {
		return false
	}
	// The stream never reads toolCall.type.
	if _, isString := toolCall["type"].(string); !isString {
		delete(toolCall, "type")
	}
	if custom, present := toolCall["custom"]; present {
		if _, isObject := custom.(map[string]any); !isObject {
			if jsTruthy(custom) {
				return false
			}
			// `toolCall.custom?.name` and `if (toolCall.custom && ...)` read a falsy custom as absent.
			delete(toolCall, "custom")
		}
	}
	function, present := toolCall["function"]
	if !present {
		return true
	}
	functionObject, isObject := function.(map[string]any)
	if !isObject {
		// `toolCall.function?.name` of a primitive or an array reads undefined; a falsy function is absent.
		delete(toolCall, "function")
		return true
	}
	if name, present := functionObject["name"]; present && name != nil {
		if _, isString := name.(string); !isString {
			return false
		}
	}
	if arguments, present := functionObject["arguments"]; present && arguments != nil {
		if _, isString := arguments.(string); !isString {
			if jsTruthy(arguments) {
				// `block.partialArgs = (block.partialArgs ?? "") + toolCall.function.arguments`
				functionObject["arguments"] = jsToString(arguments)
			} else {
				delete(functionObject, "arguments")
			}
		}
	}
	return true
}

// jsGreaterThanZero is `value > 0` for a parsed JSON value.
func jsGreaterThanZero(value any) bool {
	raw, err := json.Marshal(value)
	return err == nil && jsnumber.FromJSON(raw) > 0
}

// compatObjectMembers are the compat members whose value is an object that a catalog entry, models.json or an extension supplies and that
// Pi hands on as it is: openRouterRouting is the request's provider member (openai-completions.ts:979-980), and buildChatTemplateValues
// enumerates chatTemplateKwargs and chatTemplateArgs (:1033). JSON.stringify writes an object's members in the order its source listed
// them, and a Go map has no order, so OpenAICompat keeps that order beside the maps (objectOrder), under the member's name as the path.
var compatObjectMembers = [...]string{"openRouterRouting", "chatTemplateKwargs", "chatTemplateArgs"}

// object is the value of one of compatObjectMembers.
func (compat *OpenAICompat) object(member string) map[string]any {
	switch member {
	case "openRouterRouting":
		return compat.OpenRouterRouting
	case "chatTemplateKwargs":
		return compat.ChatTemplateKwargs
	}
	return compat.ChatTemplateArgs
}

// readCompatObjectOrder is the member order of the compat objects among members, the members of a compat object's JSON text: nil when
// every object lists its members in the sorted order encoding/json writes.
func readCompatObjectOrder(members map[string]json.RawMessage) (schemaObjectOrder, error) {
	var order schemaObjectOrder
	for _, member := range compatObjectMembers {
		raw, ok := members[member]
		if !ok {
			continue
		}
		read, err := readSchemaObjectOrder(raw)
		if err != nil {
			return nil, err
		}
		for path, keys := range read {
			if order == nil {
				order = make(schemaObjectOrder, len(read))
			}
			order[schemaPath("", member)+path] = keys
		}
	}
	return order, nil
}

// records reports whether order holds the member order of the object at path or of an object inside it.
func (order schemaObjectOrder) records(path string) bool {
	for recorded := range order {
		if strings.HasPrefix(recorded, path) && (len(recorded) == len(path) || recorded[len(path)] == '/') {
			return true
		}
	}
	return false
}

// compatObject is one of the compat objects, or the chat-template values resolved from one, as a request member: its members are written in
// the recorded order, the order Pi's object has.
type compatObject struct {
	value map[string]any
	order schemaObjectOrder
	path  string
}

func (object compatObject) MarshalJSON() ([]byte, error) {
	return marshalSchemaWithOrder(object.value, object.order, object.path)
}

// requestObject is value, the compat object member or the values resolved from it, as the request carries it: the map itself when no order
// is recorded for it, which encoding/json writes sorted.
func (compat *OpenAICompat) requestObject(value map[string]any, member string) any {
	if path := schemaPath("", member); compat.objectOrder.records(path) {
		return compatObject{value: value, order: compat.objectOrder, path: path}
	}
	return value
}

// marshalObjectsInOrder is data, the compat's encoding with every map written sorted, with each compat object that has a recorded order
// written in it. A member keeps its place.
func (compat *OpenAICompat) marshalObjectsInOrder(data []byte) ([]byte, error) {
	object, err := orderedjson.Parse(data)
	if err != nil {
		return nil, err
	}
	for _, member := range compatObjectMembers {
		path := schemaPath("", member)
		if !object.Has(member) || !compat.objectOrder.records(path) {
			continue
		}
		ordered, err := marshalSchemaWithOrder(compat.object(member), compat.objectOrder, path)
		if err != nil {
			return nil, err
		}
		object.Set(member, ordered)
	}
	return object.MarshalJSON()
}

// oaiQwenChatTemplateKwargs is the chat_template_kwargs literal of the qwen-chat-template thinking format (openai-completions.ts:893-896).
type oaiQwenChatTemplateKwargs struct {
	EnableThinking   bool `json:"enable_thinking"`
	PreserveThinking bool `json:"preserve_thinking"`
}

// MergeOpenAICompat merges two compats, a setting of override replacing base's, and returns nil when both are nil. It is Pi's mergeCompat
// (provider-composer.ts:124-146): `{ ...base, ...override }`, with openRouterRouting, vercelGatewayRouting, chatTemplateKwargs and
// chatTemplateArgs merged member by member (`{ ...base.x, ...override.x }`). A spread keeps base's members in base's order, an overridden
// member in its place, and puts override's new members after them in override's order; the merged compat records that order with the values.
func MergeOpenAICompat(base, override *OpenAICompat) *OpenAICompat {
	if base == nil && override == nil {
		return nil
	}
	if base == nil {
		merged := *override
		return &merged
	}
	if override == nil {
		merged := *base
		return &merged
	}
	merged := *base
	ovr := override
	merged.objectOrder = nil
	if ovr.SupportsDeveloperRole != nil {
		merged.SupportsDeveloperRole = ovr.SupportsDeveloperRole
	}
	if ovr.SupportsReasoningEffort != nil {
		merged.SupportsReasoningEffort = ovr.SupportsReasoningEffort
	}
	if ovr.SupportsStore != nil {
		merged.SupportsStore = ovr.SupportsStore
	}
	if ovr.SupportsUsageInStreaming != nil {
		merged.SupportsUsageInStreaming = ovr.SupportsUsageInStreaming
	}
	if ovr.SupportsFinishReason != nil {
		merged.SupportsFinishReason = ovr.SupportsFinishReason
	}
	if ovr.MaxTokensField != "" {
		merged.MaxTokensField = ovr.MaxTokensField
	}
	if ovr.RequiresToolResultName != nil {
		merged.RequiresToolResultName = ovr.RequiresToolResultName
	}
	if ovr.RequiresAssistantAfterToolResult != nil {
		merged.RequiresAssistantAfterToolResult = ovr.RequiresAssistantAfterToolResult
	}
	if ovr.RequiresNonNullAssistantContent != nil {
		merged.RequiresNonNullAssistantContent = ovr.RequiresNonNullAssistantContent
	}
	if ovr.RequiresToolsWithToolHistory != nil {
		merged.RequiresToolsWithToolHistory = ovr.RequiresToolsWithToolHistory
	}
	if ovr.RequiresThinkingAsText != nil {
		merged.RequiresThinkingAsText = ovr.RequiresThinkingAsText
	}
	if ovr.RequiresReasoningContentOnAssistantMessages != nil {
		merged.RequiresReasoningContentOnAssistantMessages = ovr.RequiresReasoningContentOnAssistantMessages
	}
	if ovr.SupportsReasoningReplay != nil {
		merged.SupportsReasoningReplay = ovr.SupportsReasoningReplay
	}
	if ovr.SupportsOpenAIGrammarTools != nil {
		merged.SupportsOpenAIGrammarTools = ovr.SupportsOpenAIGrammarTools
	}
	if ovr.SupportsExplicitPromptCacheMode != nil {
		merged.SupportsExplicitPromptCacheMode = ovr.SupportsExplicitPromptCacheMode
	}
	if ovr.SupportsStrictTools != nil {
		merged.SupportsStrictTools = ovr.SupportsStrictTools
	}
	if ovr.ThinkingFormat != "" {
		merged.ThinkingFormat = ovr.ThinkingFormat
	}
	if ovr.CacheControlFormat != "" {
		merged.CacheControlFormat = ovr.CacheControlFormat
	}
	if ovr.SendSessionAffinityHeaders != nil {
		merged.SendSessionAffinityHeaders = ovr.SendSessionAffinityHeaders
	}
	if ovr.SupportsStrictMode != nil {
		merged.SupportsStrictMode = ovr.SupportsStrictMode
	}
	merged.OpenRouterRouting = mergeCompatObject(&merged.objectOrder, "openRouterRouting", base, ovr)
	merged.ChatTemplateKwargs = mergeCompatObject(&merged.objectOrder, "chatTemplateKwargs", base, ovr)
	if ovr.VLLMPriority != nil {
		merged.VLLMPriority = ovr.VLLMPriority
	}
	merged.VercelGatewayRouting = mergeVercelGatewayRouting(base.VercelGatewayRouting, ovr.VercelGatewayRouting)
	if ovr.SupportsLongCacheRetention != nil {
		merged.SupportsLongCacheRetention = ovr.SupportsLongCacheRetention
	}
	if ovr.SendSessionIdHeader != nil {
		merged.SendSessionIdHeader = ovr.SendSessionIdHeader
	}
	if ovr.SupportsEagerToolInputStreaming != nil {
		merged.SupportsEagerToolInputStreaming = ovr.SupportsEagerToolInputStreaming
	}
	if ovr.SupportsCacheControlOnTools != nil {
		merged.SupportsCacheControlOnTools = ovr.SupportsCacheControlOnTools
	}
	if ovr.ForceAdaptiveThinking != nil {
		merged.ForceAdaptiveThinking = ovr.ForceAdaptiveThinking
	}
	if ovr.AllowEmptySignature != nil {
		merged.AllowEmptySignature = ovr.AllowEmptySignature
	}
	if ovr.SupportsTemperature != nil {
		merged.SupportsTemperature = ovr.SupportsTemperature
	}
	if ovr.ZaiToolStream != nil {
		merged.ZaiToolStream = ovr.ZaiToolStream
	}
	if ovr.DeferredToolsMode != "" {
		merged.DeferredToolsMode = ovr.DeferredToolsMode
	}
	if ovr.SessionAffinityFormat != "" {
		merged.SessionAffinityFormat = ovr.SessionAffinityFormat
	}
	if ovr.PromptCacheKeyMode != "" {
		merged.PromptCacheKeyMode = ovr.PromptCacheKeyMode
	}
	if ovr.SupportsToolSearch != nil {
		merged.SupportsToolSearch = ovr.SupportsToolSearch
	}
	if ovr.SupportsMaxOutputTokens != nil {
		merged.SupportsMaxOutputTokens = ovr.SupportsMaxOutputTokens
	}
	merged.ChatTemplateArgs = mergeCompatObject(&merged.objectOrder, "chatTemplateArgs", base, ovr)
	if ovr.SupportsThinkingTokenBudget != nil {
		merged.SupportsThinkingTokenBudget = ovr.SupportsThinkingTokenBudget
	}
	if ovr.ThinkingTokenBudgetField != "" {
		merged.ThinkingTokenBudgetField = ovr.ThinkingTokenBudgetField
	}
	if ovr.SupportsAdditionalTools != nil {
		merged.SupportsAdditionalTools = ovr.SupportsAdditionalTools
	}
	if ovr.SupportsMidConvoEffort != nil {
		merged.SupportsMidConvoEffort = ovr.SupportsMidConvoEffort
	}
	if ovr.SupportsMidConvoSystemMessages != nil {
		merged.SupportsMidConvoSystemMessages = ovr.SupportsMidConvoSystemMessages
	}
	if ovr.SupportsMidConvoToolAdditions != nil {
		merged.SupportsMidConvoToolAdditions = ovr.SupportsMidConvoToolAdditions
	}
	if ovr.SupportsMidConvoToolChanges != nil {
		merged.SupportsMidConvoToolChanges = ovr.SupportsMidConvoToolChanges
	}
	if ovr.SupportsMessageThreads != nil {
		merged.SupportsMessageThreads = ovr.SupportsMessageThreads
	}
	if base.Extra != nil || ovr.Extra != nil {
		merged.Extra = maps.Clone(base.Extra)
		if merged.Extra == nil {
			merged.Extra = make(map[string]json.RawMessage, len(ovr.Extra))
		}
		maps.Copy(merged.Extra, ovr.Extra)
	}
	if ovr.AllowedFallbackModels != nil {
		merged.AllowedFallbackModels = slices.Clone(ovr.AllowedFallbackModels)
		for i := range merged.AllowedFallbackModels {
			merged.AllowedFallbackModels[i].Cost.Tiers = slices.Clone(merged.AllowedFallbackModels[i].Cost.Tiers)
		}
	}
	return &merged
}

// mergeCompatObject is `{ ...base, ...override }` for one of the compat objects of two compats: the merged map, with its member order
// recorded in order when it is not the sorted one. Each member's value, a nested object's order with it, is the override's when it has
// the member and base's otherwise.
func mergeCompatObject(order *schemaObjectOrder, member string, base, override *OpenAICompat) map[string]any {
	baseObject, overrideObject := base.object(member), override.object(member)
	if baseObject == nil && overrideObject == nil {
		return nil
	}
	merged := maps.Clone(baseObject)
	if merged == nil {
		merged = make(map[string]any, len(overrideObject))
	}
	maps.Copy(merged, overrideObject)
	path := schemaPath("", member)
	keys := orderedSchemaKeys(baseObject, base.objectOrder, path)
	for _, key := range orderedSchemaKeys(overrideObject, override.objectOrder, path) {
		if _, inBase := baseObject[key]; !inBase {
			keys = append(keys, key)
		}
	}
	record := func(recorded string, keys []string) {
		if *order == nil {
			*order = make(schemaObjectOrder)
		}
		(*order)[recorded] = keys
	}
	if enumerated := unsortedKeyOrder(keys); enumerated != nil {
		record(path, enumerated)
	}
	for recorded, keys := range override.objectOrder {
		if _, nested := compatObjectMemberOf(recorded, path); nested {
			record(recorded, keys)
		}
	}
	for recorded, keys := range base.objectOrder {
		if key, nested := compatObjectMemberOf(recorded, path); nested {
			if _, overridden := overrideObject[key]; !overridden {
				record(recorded, keys)
			}
		}
	}
	return merged
}

// compatObjectMemberOf is the member of the object at path that recorded, a path below it, lies in.
func compatObjectMemberOf(recorded, path string) (string, bool) {
	if len(recorded) <= len(path) || !strings.HasPrefix(recorded, path) || recorded[len(path)] != '/' {
		return "", false
	}
	segment, _, _ := strings.Cut(recorded[len(path)+1:], "/")
	return strings.ReplaceAll(strings.ReplaceAll(segment, "~1", "/"), "~0", "~"), true
}

// mergeVercelGatewayRouting merges key by key, as mergeCompatObject does: a list the override sets replaces the base list, and an absent list keeps it.
func mergeVercelGatewayRouting(base, override *VercelGatewayRouting) *VercelGatewayRouting {
	if base == nil && override == nil {
		return nil
	}
	merged := VercelGatewayRouting{}
	if base != nil {
		merged = VercelGatewayRouting{Only: slices.Clone(base.Only), Order: slices.Clone(base.Order)}
	}
	if override != nil {
		if override.Only != nil {
			merged.Only = slices.Clone(override.Only)
		}
		if override.Order != nil {
			merged.Order = slices.Clone(override.Order)
		}
	}
	return &merged
}

// detectOpenAICompletionsCompat is openai-completions.ts detectCompat: the compat flags a provider name, base URL and model id imply.
func detectOpenAICompletionsCompat(providerID, baseURL, modelID string) OpenAICompat {
	has := func(parts ...string) bool {
		for _, part := range parts {
			if strings.Contains(baseURL, part) {
				return true
			}
		}
		return false
	}
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isZai := providerID == "zai" || providerID == "zai-coding-cn" || has("api.z.ai", "open.bigmodel.cn")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isTogether := providerID == "together" || has("api.together.ai", "api.together.xyz")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isMoonshot := providerID == "moonshotai" || providerID == "moonshotai-cn" || has("api.moonshot.")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isOpenRouter := providerID == "openrouter" || has("openrouter.ai")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isCloudflareWorkersAI := providerID == "cloudflare-workers-ai" || has("api.cloudflare.com")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isCloudflareAIGateway := providerID == "cloudflare-ai-gateway" || has("gateway.ai.cloudflare.com")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isNvidia := providerID == "nvidia" || has("integrate.api.nvidia.com")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isAntLing := providerID == "ant-ling" || has("api.ant-ling.com")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isCerebras := providerID == "cerebras" || has("cerebras.ai")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isDeepSeek := providerID == "deepseek" || strings.Contains(jsstring.ToLower(baseURL), "deepseek.com")
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isNonStandard := isNvidia || isCerebras || providerID == "xai" || has("api.x.ai") || isTogether || has("chutes.ai") || isDeepSeek || isZai || isMoonshot ||
		//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
		providerID == "opencode" || has("opencode.ai") || isCloudflareWorkersAI || isCloudflareAIGateway || isAntLing
	useMaxTokens := has("chutes.ai") || isDeepSeek || isMoonshot || isCloudflareAIGateway || isTogether || isNvidia || isAntLing || isZai
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isGrok := providerID == "xai" || has("api.x.ai")
	// The developer role is OpenAI's. Other hosts' chat templates often reject it (#10741),
	// and every host accepts system, so only OpenAI's own API gets developer by default.
	// Mirrors packages/ai/src/api/openai-completions.ts:1643 (Pi b82477b7b).
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	isOpenAI := providerID == "openai" || has("api.openai.com")

	maxTokensField := "max_completion_tokens"
	if useMaxTokens {
		maxTokensField = "max_tokens"
	}
	thinkingFormat := "openai"
	switch {
	case isDeepSeek || isAntLing:
		thinkingFormat = "deepseek"
	case isZai:
		thinkingFormat = "zai"
	case isTogether:
		thinkingFormat = "together"
	case isOpenRouter:
		thinkingFormat = "openrouter"
	}
	cacheControlFormat := ""
	//portlint:allow providerliteral detectCompat special-cases these providers by name and base URL in Pi (openai-completions.ts:1593-1694)
	if providerID == "openrouter" && strings.HasPrefix(modelID, "anthropic/") {
		cacheControlFormat = "anthropic"
	}
	sessionAffinityFormat := SessionAffinityOpenAI
	if isOpenRouter {
		sessionAffinityFormat = SessionAffinityOpenRouter
	}
	return OpenAICompat{
		SupportsStore:                               compat.Ptr(!isNonStandard),
		SupportsDeveloperRole:                       compat.Ptr(isOpenAI),
		SupportsReasoningEffort:                     compat.Ptr(!isGrok && !isZai && !isMoonshot && !isTogether && !isCloudflareAIGateway && !isNvidia && !isAntLing),
		SupportsUsageInStreaming:                    compat.Ptr(true),
		SupportsFinishReason:                        compat.Ptr(true),
		MaxTokensField:                              maxTokensField,
		RequiresToolResultName:                      compat.Ptr(false),
		RequiresAssistantAfterToolResult:            compat.Ptr(false),
		RequiresNonNullAssistantContent:             compat.Ptr(false),
		RequiresToolsWithToolHistory:                compat.Ptr(false),
		RequiresThinkingAsText:                      compat.Ptr(false),
		RequiresReasoningContentOnAssistantMessages: compat.Ptr(isDeepSeek),
		ThinkingFormat:                              thinkingFormat,
		ZaiToolStream:                               compat.Ptr(false),
		SupportsThinkingTokenBudget:                 compat.Ptr(false),
		// OpenAI compatibility alone does not imply strict JSON-schema tool support.
		SupportsStrictMode:             compat.Ptr(false),
		SupportsOpenAIGrammarTools:     compat.Ptr(false),
		SupportsMidConvoSystemMessages: compat.Ptr(false),
		SupportsMidConvoToolAdditions:  compat.Ptr(false),
		CacheControlFormat:             cacheControlFormat,
		SendSessionAffinityHeaders:     compat.Ptr(isOpenRouter),
		SessionAffinityFormat:          sessionAffinityFormat,
		SupportsLongCacheRetention:     compat.Ptr(!isTogether && !isCloudflareWorkersAI && !isCloudflareAIGateway && !isNvidia && !isAntLing),
	}
}

// getOpenAICompletionsCompat is openai-completions.ts getCompat: the detected compat with each setting the model's own compat gives overlaid.
func getOpenAICompletionsCompat(providerID, baseURL, modelID string, model *OpenAICompat) *OpenAICompat {
	detected := detectOpenAICompletionsCompat(providerID, baseURL, modelID)
	if model == nil {
		return &detected
	}
	merged := reflect.ValueOf(&detected).Elem()
	overlay := reflect.ValueOf(*model)
	{
		port120N1 := overlay.NumField()
		for port120I2 := port120N1; port120I2 > 0; port120I2-- {
			i := port120N1 - port120I2
			if field := merged.Type().Field(i); field.IsExported() && !overlay.Field(i).IsZero() {
				merged.Field(i).Set(overlay.Field(i))
			}
		}
	}

	// The overlay sets exported fields; the member order of the model's compat objects goes with them.
	if detected.ThinkingFormat == "ant-ling" {
		// Deprecated alias: keep existing models.json files valid now that Ant Ling uses the DeepSeek toggle.
		detected.ThinkingFormat = "deepseek"
	}
	detected.objectOrder = model.objectOrder
	return &detected
}

// openAICompletionsReasoningFields are the assistant message fields that carry plain reasoning text,
// in the order the stream prefers them.
var openAICompletionsReasoningFields = []string{"reasoning_content", "reasoning", "reasoning_text"}

type completionsThinkingSignatureKind string

const (
	completionsThinkingSignatureField   completionsThinkingSignatureKind = "field"
	completionsThinkingSignatureDetails completionsThinkingSignatureKind = "details"
	completionsThinkingSignatureOpaque  completionsThinkingSignatureKind = "opaque"
)

// completionsThinkingSignature is the decoded replay data stored in a thinking block's `thinkingSignature`.
type completionsThinkingSignature struct {
	kind    completionsThinkingSignatureKind
	field   string
	details []json.RawMessage
	opaque  string
}

func isOpenAICompletionsReasoningField(field string) bool {
	return slices.Contains(openAICompletionsReasoningFields, field)
}

// decodeCompletionsThinkingSignature decodes a stored `thinkingSignature`; returns nil when it is empty
// or not one of the known formats.
func decodeCompletionsThinkingSignature(signature string) *completionsThinkingSignature {
	if signature == "" {
		return nil
	}
	if isOpenAICompletionsReasoningField(signature) {
		return &completionsThinkingSignature{kind: completionsThinkingSignatureField, field: signature}
	}
	switch signature[0] {
	case '[':
		details := parseOpenAIReasoningDetails(signature)
		if len(details) == 0 {
			return nil
		}
		return &completionsThinkingSignature{kind: completionsThinkingSignatureDetails, details: details}
	case '{':
		return decodeOpaqueThinkingSignature(signature)
	default:
		return nil
	}
}

func decodeOpaqueThinkingSignature(signature string) *completionsThinkingSignature {
	if !jsonwire.Valid(signature) {
		return nil
	}
	var parsed map[string]json.RawMessage
	if json.Unmarshal([]byte(signature), &parsed) != nil {
		return nil
	}
	opaqueRaw, hasOpaque := parsed["reasoning_opaque"]
	if !hasOpaque || len(opaqueRaw) == 0 || opaqueRaw[0] != '"' {
		return nil
	}
	var opaque string
	if json.Unmarshal(opaqueRaw, &opaque) != nil || opaque == "" {
		return nil
	}
	fieldRaw, hasField := parsed["field"]
	if !hasField {
		return &completionsThinkingSignature{kind: completionsThinkingSignatureOpaque, opaque: opaque}
	}
	if len(fieldRaw) == 0 || fieldRaw[0] != '"' {
		return nil
	}
	var field string
	if json.Unmarshal(fieldRaw, &field) != nil || !isOpenAICompletionsReasoningField(field) {
		return nil
	}
	return &completionsThinkingSignature{kind: completionsThinkingSignatureOpaque, field: field, opaque: opaque}
}

type opaqueThinkingSignatureWire struct {
	Field           string `json:"field,omitempty"`
	ReasoningOpaque string `json:"reasoning_opaque"`
}

// encodeCompletionsThinkingSignature encodes replay data for `thinkingSignature`,
// in the format `decodeCompletionsThinkingSignature` reads.
func encodeCompletionsThinkingSignature(sig completionsThinkingSignature) string {
	switch sig.kind {
	case completionsThinkingSignatureField:
		return sig.field
	case completionsThinkingSignatureDetails:
		details := sig.details
		if details == nil {
			details = []json.RawMessage{}
		}
		encoded, err := jsstring.MarshalJSON(details)
		if err != nil {
			return ""
		}
		return string(encoded)
	case completionsThinkingSignatureOpaque:
		encoded, err := jsstring.MarshalJSON(opaqueThinkingSignatureWire{
			Field:           sig.field,
			ReasoningOpaque: sig.opaque,
		})
		if err != nil {
			return ""
		}
		return string(encoded)
	default:
		return ""
	}
}

// decodeLegacyToolCallReasoningDetail reads the encrypted `reasoning_details` entry that older sessions
// stored in a tool call's `thoughtSignature` before details moved to the thinking block.
func decodeLegacyToolCallReasoningDetail(thoughtSignature string) json.RawMessage {
	if len(thoughtSignature) == 0 || thoughtSignature[0] != '{' {
		return nil
	}
	return parseLegacyOpenAIReasoningDetail(thoughtSignature)
}

// resolveOpenAICompletionsReasoningReplay resolves the reasoning replay data of one assistant message:
// the first `reasoning_details` (or, for older sessions, the encrypted details on its tool calls),
// else the latest Copilot `reasoning_opaque`, else the reasoning field of the first thinking block with text.
func resolveOpenAICompletionsReasoningReplay(thinkingBlocks []ThinkingContent, legacyDetails []json.RawMessage) *completionsThinkingSignature {
	signatures := make([]*completionsThinkingSignature, len(thinkingBlocks))
	for i, block := range thinkingBlocks {
		signatures[i] = decodeCompletionsThinkingSignature(block.ThinkingSignature)
	}
	for _, sig := range signatures {
		if sig != nil && sig.kind == completionsThinkingSignatureDetails {
			return sig
		}
	}
	if len(legacyDetails) > 0 {
		return &completionsThinkingSignature{kind: completionsThinkingSignatureDetails, details: legacyDetails}
	}
	{
		port120Next0, port120Stop1 := port120iter.Pull2(slices.Backward(signatures))
		defer port120Stop1()
		for {
			_, signature, port120OK2 := port120Next0()
			if !port120OK2 {
				break
			}
			if signature != nil && signature.kind == completionsThinkingSignatureOpaque {
				return signature
			}
		}
	}

	for i, block := range thinkingBlocks {
		if trimJSWhitespace(block.Thinking) != "" {
			if signatures[i] != nil && signatures[i].kind == completionsThinkingSignatureField {
				return signatures[i]
			}
			return nil
		}
	}
	return nil
}

const openAIDecisionsLabel = "OpenAI Decisions"

// openAIDecisionsMaxImages is the number of image parts the endpoint accepts in one request.
const openAIDecisionsMaxImages = 128

// openAIDecisionsNoRetryStatuses is Cloudflare in front of api.openai.com answering 504 with an HTML page when a request
// runs longer than about five seconds. Large inputs, currently above roughly 600K tokens, hit this limit, and retrying
// the same input runs into it again, so 504 is not retried.
var openAIDecisionsNoRetryStatuses = []int{http.StatusGatewayTimeout}

type openAIDecisionChoice struct {
	Value       string `json:"value"`
	Description string `json:"description,omitempty"`
}

type openAIDecisionLevel struct {
	Label string `json:"label"`
}

type openAIChoiceDecision struct {
	Type         string                 `json:"type"`
	Name         string                 `json:"name"`
	Instructions string                 `json:"instructions"`
	Choices      []openAIDecisionChoice `json:"choices"`
}

type openAIScoreDecision struct {
	Type         string                `json:"type"`
	Name         string                `json:"name"`
	Instructions string                `json:"instructions"`
	Levels       []openAIDecisionLevel `json:"levels"`
}

type openAIPredicateDecision struct {
	Type         string `json:"type"`
	Name         string `json:"name"`
	Instructions string `json:"instructions"`
}

func openAIPredicateInstructions(question ClassifierBoolQuestion) string {
	var meanings []string
	if question.Criteria.True != "" {
		meanings = append(meanings, "True means: "+question.Criteria.True)
	}
	if question.Criteria.False != "" {
		meanings = append(meanings, "False means: "+question.Criteria.False)
	}
	if len(meanings) == 0 {
		return question.Instructions
	}
	return question.Instructions + "\n\n" + strings.Join(meanings, "\n")
}

func openAIDecisionWireQuestion(name string, question ClassifierQuestion) any {
	switch question := question.(type) {
	case ClassifierChoiceQuestion:
		choices := make([]openAIDecisionChoice, 0, len(question.Criteria))
		for _, criterion := range orderedChoiceCriteria(question.Criteria) {
			choices = append(choices, openAIDecisionChoice{Value: criterion.Key, Description: criterion.Description})
		}
		return openAIChoiceDecision{Type: "choice", Name: name, Instructions: question.Instructions, Choices: choices}
	case ClassifierScoreQuestion:
		levels := make([]openAIDecisionLevel, len(question.Criteria))
		for i, label := range question.Criteria {
			levels[i] = openAIDecisionLevel{Label: label}
		}
		return openAIScoreDecision{Type: "score", Name: name, Instructions: question.Instructions, Levels: levels}
	}
	return openAIPredicateDecision{Type: "predicate", Name: name, Instructions: openAIPredicateInstructions(question.(ClassifierBoolQuestion))}
}

// openAIDecisionsInput is the request input: the state as JSON text, or one user message carrying the state and images.
func openAIDecisionsInput(request ClassifierContext) (any, error) {
	state := request.State
	if state == nil {
		state = JsonObject{}
	}
	encoded, err := marshalJSONValue(state)
	if err != nil {
		return nil, err
	}
	if len(request.Images) == 0 {
		return string(encoded), nil
	}
	if len(request.Images) > openAIDecisionsMaxImages {
		return nil, fmt.Errorf("%s accepts at most %d images, got %d", openAIDecisionsLabel, openAIDecisionsMaxImages, len(request.Images))
	}
	content := []any{openAIDecisionsTextPart{Type: "input_text", Text: string(encoded)}}
	for _, image := range request.Images {
		content = append(content, openAIDecisionsImagePart{Type: "input_image", ImageURL: "data:" + image.MimeType + ";base64," + image.Data})
	}
	return []openAIDecisionsMessage{{Role: "user", Content: content}}, nil
}

// The members of the user message in the order wireInput creates them (openai-decisions.ts:101-113).
type openAIDecisionsMessage struct {
	Role    string `json:"role"`
	Content []any  `json:"content"`
}

type openAIDecisionsTextPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type openAIDecisionsImagePart struct {
	Type     string `json:"type"`
	ImageURL string `json:"image_url"`
}

func openAIDecisionsProbabilities(raw json.RawMessage, id string) ([]ClassifierProbability, error) {
	invalid := fmt.Errorf("%s returned invalid probabilities for %s", openAIDecisionsLabel, id)
	entries, ok := jsonArrayOf(raw)
	if !ok {
		return nil, invalid
	}
	// Object.fromEntries: a repeated value keeps its first position and takes the last probability.
	var probabilities []ClassifierProbability
	for _, entry := range entries {
		object, ok := jsonObjectOf(entry)
		if !ok {
			return nil, invalid
		}
		value, ok := jsonStringOf(object["value"])
		if !ok {
			return nil, invalid
		}
		probability, err := RequiredNumber(openAIDecisionsLabel, object["probability"], fmt.Sprintf("probability for %s.%s", id, value))
		if err != nil {
			return nil, err
		}
		replaced := false
		for i := range probabilities {
			if probabilities[i].Key == value {
				probabilities[i].Probability, replaced = probability, true
			}
		}
		if !replaced {
			probabilities = append(probabilities, ClassifierProbability{Key: value, Probability: probability})
		}
	}
	return orderProbabilities(probabilities), nil
}

func parseOpenAIDecisionsAnswer(id string, question ClassifierQuestion, answer map[string]json.RawMessage) (ClassifierAnswer, error) {
	answerType, _ := jsonStringOf(answer["type"])
	if answerType == "refusal" {
		return nil, fmt.Errorf("%s refused to answer %s", openAIDecisionsLabel, id)
	}
	switch question.(type) {
	case ClassifierChoiceQuestion:
		choice, isString := jsonStringOf(answer["choice"])
		if answerType != "choice" || !isString {
			return nil, fmt.Errorf("%s did not return a choice answer for %s", openAIDecisionsLabel, id)
		}
		probabilities, err := openAIDecisionsProbabilities(answer["probabilities"], id)
		if err != nil {
			return nil, err
		}
		confidence, err := RequiredNumber(openAIDecisionsLabel, answer["confidence"], "confidence for "+id)
		if err != nil {
			return nil, err
		}
		return ClassifierChoiceAnswer{Choice: choice, Probabilities: probabilities, Confidence: confidence}, nil
	case ClassifierScoreQuestion:
		if answerType != "score" {
			return nil, fmt.Errorf("%s did not return a score answer for %s", openAIDecisionsLabel, id)
		}
		score, err := RequiredNumber(openAIDecisionsLabel, answer["score"], "score for "+id)
		if err != nil {
			return nil, err
		}
		confidence, err := RequiredNumber(openAIDecisionsLabel, answer["confidence"], "confidence for "+id)
		if err != nil {
			return nil, err
		}
		return ClassifierScoreAnswer{Score: score, Confidence: confidence}, nil
	}
	if answerType != "predicate" {
		return nil, fmt.Errorf("%s did not return a predicate answer for %s", openAIDecisionsLabel, id)
	}
	probability, err := RequiredNumber(openAIDecisionsLabel, answer["probability"], "probability for "+id)
	if err != nil {
		return nil, err
	}
	return ClassifierBoolAnswer{Probability: probability}, nil
}

func parseOpenAIDecisionsAnswers(raw json.RawMessage, request ClassifierContext) (ClassifierAnswers, error) {
	values, ok := jsonArrayOf(raw)
	if !ok {
		return nil, fmt.Errorf("%s returned an unexpected response", openAIDecisionsLabel)
	}
	byName := map[string]map[string]json.RawMessage{}
	for _, value := range values {
		if answer, ok := jsonObjectOf(value); ok {
			if name, ok := jsonStringOf(answer["name"]); ok {
				byName[name] = answer
			}
		}
	}
	answers := make(ClassifierAnswers, 0, len(request.Questions))
	for _, entry := range request.Questions.inJSOrder() {
		answer, ok := byName[entry.ID]
		if !ok {
			return nil, fmt.Errorf("%s did not return an answer for %s", openAIDecisionsLabel, entry.ID)
		}
		parsed, err := parseOpenAIDecisionsAnswer(entry.ID, entry.Question, answer)
		if err != nil {
			return nil, err
		}
		answers = append(answers, ClassifierAnswerEntry{ID: entry.ID, Answer: parsed})
	}
	return orderAnswers(answers), nil
}

func openAIDecisionsErrorMessage(err error) string {
	if request, ok := compat.AsType[*ClassifierHTTPError](err); ok && request.Status != nil && *request.Status == http.StatusGatewayTimeout {
		return openAIDecisionsLabel + " error (504): the request timed out at the gateway. Very large inputs (above roughly 600K tokens) currently exceed its time limit."
	}
	return classifierErrorMessage(err, openAIDecisionsLabel)
}

// ClassifyOpenAIDecisions classifies through OpenAI's Decisions API.
func ClassifyOpenAIDecisions(ctx context.Context, model ClassifierModel, request ClassifierContext, options ClassifierOptions) ClassifierResult {
	//portlint:allow clock openai-decisions.ts:168 `timestamp: Date.now()`; ai's clock seams are per-struct (oauth, bedrock backoff), none covers classifiers
	output := ClassifierResult{API: model.API, Provider: model.Provider, Model: model.ID, Answers: ClassifierAnswers{}, StopReason: ClassifierStopReasonStop, Timestamp: time.Now().UnixMilli()}
	fail := func(err error) ClassifierResult {
		output.Answers = ClassifierAnswers{}
		output.StopReason = ClassifierStopReasonError
		if ctx.Err() != nil {
			output.StopReason = ClassifierStopReasonAborted
		}
		output.ErrorMessage = openAIDecisionsErrorMessage(err)
		return output
	}
	if model.API != ClassifierAPIOpenAIDecisions {
		return fail(fmt.Errorf("Unsupported classifier API: %s", model.API))
	}
	input, err := openAIDecisionsInput(request)
	if err != nil {
		return fail(err)
	}
	questions := make([]any, 0, len(request.Questions))
	for _, entry := range request.Questions.inJSOrder() {
		questions = append(questions, openAIDecisionWireQuestion(entry.ID, entry.Question))
	}
	payload := struct {
		Model     string `json:"model"`
		Input     any    `json:"input"`
		Questions []any  `json:"questions"`
	}{model.ID, input, questions}
	body, err := PostClassifierRequest(ctx, openAIDecisionsLabel, serviceURL(model.BaseURL, "decisions"), model, payload, options, openAIDecisionsNoRetryStatuses)
	if err != nil {
		return fail(err)
	}
	response, ok := jsonObjectOf(body)
	if !ok {
		return fail(fmt.Errorf("%s returned an unexpected response", openAIDecisionsLabel))
	}
	// Set before parsing answers: a request with malformed or refused answers was still billed.
	output.Usage = ParseClassifierUsage(response["usage"], model)
	answers, err := parseOpenAIDecisionsAnswers(response["answers"], request)
	if err != nil {
		return fail(err)
	}
	output.Answers = answers
	return output
}

// OpenAIDecisionsAPI is the openai-decisions classifier module.
func OpenAIDecisionsAPI() *ProviderClassifier { return classifierModule(ClassifyOpenAIDecisions) }

// openAIRequestError preserves the OpenAI SDK's setup timeout message and provider-retry.ts's caller-abort message while retaining the Go cause. retryProviderRequest replaces whatever the SDK threw with createAbortError() once the signal is aborted (provider-retry.ts:68-72,124-125), so an abort before headers reads "Request aborted", not the SDK's "Request was aborted.". A fetch rejection that is neither is classified as the SDK does (openAISDKTransportError); any other failure keeps the provider prefix.
func openAIRequestError(ctx context.Context, err error, prefix string) error {
	if cbErr, ok := compat.AsType[*retryCallbackError](err); ok {
		return cbErr.err
	}
	wrapped := fmt.Errorf("%s: %w", prefix, err)
	if ctx.Err() != nil {
		return &nodeTransportError{message: "Request aborted", cause: wrapped}
	}
	// retryProviderRequest throws validateServerRetryDelayMs's error with the SDK error's own message appended.
	if exceeded, ok := compat.AsType[*providerRetryDelayError](err); ok && exceeded.status != 0 {
		if sdkErr, ok := compat.AsType[*providerError](openAIHTTPError(exceeded.status, exceeded.body)); ok {
			return &nodeTransportError{message: exceeded.head + ". " + sdkErr.message, cause: wrapped}
		}
	}
	if _, ok := compat.AsType[*providerRequestTimeoutError](err); ok {
		return &nodeTransportError{message: "Request timed out.", cause: wrapped}
	}
	if sdkErr := openAISDKTransportError(ctx, err); sdkErr != nil {
		return sdkErr
	}
	return wrapped
}

// openAIHTTPError reconstructs the openai SDK's thrown status error: OpenAI.makeStatusError followed by APIError.generate's message and inner error object. Pi's shared error-body policy owns status/body composition and truncation.
func openAIHTTPError(status int, raw []byte, prefix ...string) error {
	parsed := json.Valid(raw) && jsonValueTruthy(raw)
	var sdkError json.RawMessage
	if parsed {
		if canonical, err := jsonstringify.Canonicalize(raw); err == nil {
			sdkError = openAIStatusErrorObject(canonical)
		}
	}
	message, hasMessage := openAIStreamErrorMessage(sdkError)
	if !hasMessage && !parsed {
		message = string(raw)
	}
	if message == "" {
		message = fmt.Sprintf("%d status code (no body)", status)
	} else {
		message = fmt.Sprintf("%d %s", status, message)
	}
	return &providerError{status: compat.Ptr(status), body: sdkError, message: message, prefix: prefix}
}

// openAIStatusErrorObject returns APIError.error for a parsed, truthy response body. openai 7.x makeStatusError wraps an object or array body whose `error` member is null or absent as `{ error: body }`, so the whole body becomes the error object; APIError.generate then reads `body.error`, which is undefined for a string, number or boolean body.
func openAIStatusErrorObject(canonical []byte) json.RawMessage {
	switch canonical[0] {
	case '{':
		var envelope map[string]json.RawMessage
		if json.Unmarshal(canonical, &envelope) != nil {
			return nil
		}
		if inner, ok := envelope["error"]; ok && !bytes.Equal(inner, []byte("null")) {
			return inner
		}
		return canonical
	case '[':
		return canonical
	default:
		return nil
	}
}

// oaiMessageKey records every value of m that its encoding reads (messageKey). It reports false for a message it cannot record whole, which is then encoded each time.
//
// A field added to oaiMessage or what it holds must be written here: TestMessageKeysReadEveryField fails for a field the record does not read.
func oaiMessageKey(k *messageKey, m *oaiMessage) bool {
	k.text(m.Role)
	if !k.oaiValue(m.Content) {
		return false
	}
	k.text(m.ToolCallID)
	k.text(m.ToolName)
	k.length(len(m.ToolCalls), m.ToolCalls == nil)
	for i := range m.ToolCalls {
		call := &m.ToolCalls[i]
		k.text(call.ID)
		k.text(call.Type)
		k.present(call.Function != nil)
		if call.Function != nil {
			k.text(call.Function.Name)
			k.text(call.Function.Arguments)
		}
		k.present(call.Custom != nil)
		if call.Custom != nil {
			k.text(call.Custom.Name)
			k.text(call.Custom.Input)
		}
	}
	k.length(len(m.ReasoningDetails), m.ReasoningDetails == nil)
	for _, detail := range m.ReasoningDetails {
		k.present(detail != nil)
		k.raw(detail)
	}
	k.optionalText(m.ReasoningContent)
	k.present(m.reasoningContentLast)
	k.text(m.Reasoning)
	k.text(m.ReasoningText)
	k.text(m.ReasoningOpaque)
	k.length(len(m.Tools), m.Tools == nil)
	for i := range m.Tools {
		if !k.oaiTool(&m.Tools[i]) {
			return false
		}
	}
	return k.ok()
}

// oaiValue writes the content of a message: text, or the parts of one.
func (k *messageKey) oaiValue(value any) bool {
	parts, isParts := value.([]oaiContentPart)
	if !isParts {
		return k.json(value)
	}
	k.tag(keyParts)
	k.length(len(parts), parts == nil)
	for i := range parts {
		part := &parts[i]
		k.text(part.Type)
		k.optionalText(part.Text)
		k.present(part.ImageURL != nil)
		if part.ImageURL != nil {
			k.text(part.ImageURL.URL)
		}
		k.oaiCacheControl(part.CacheControl)
	}
	return k.ok()
}

func (k *messageKey) oaiTool(t *oaiTool) bool {
	k.text(t.Type)
	k.present(t.Function != nil)
	if function := t.Function; function != nil {
		k.order(function.parameterOrder)
		k.text(function.Name)
		k.text(function.Description)
		if !k.object(function.Parameters) {
			return false
		}
		k.optionalBool(function.Strict)
	}
	k.present(t.Custom != nil)
	if custom := t.Custom; custom != nil {
		k.text(custom.Name)
		k.text(custom.Description)
		k.text(custom.Format.Type)
		k.text(custom.Format.Grammar.Syntax)
		k.text(custom.Format.Grammar.Definition)
	}
	k.oaiCacheControl(t.CacheControl)
	return k.ok()
}

func (k *messageKey) oaiCacheControl(c *oaiCacheControl) {
	k.present(c != nil)
	if c != nil {
		k.text(c.Type)
		k.text(c.TTL)
	}
}

const openAIPromptCacheKeyMaxLength = 64

// ClampOpenAIPromptCacheKey clamps an OpenAI prompt cache/session key to
// upstream's 64-Unicode-scalar limit without splitting UTF-8 sequences.
func ClampOpenAIPromptCacheKey(key string) string {
	if utf8.RuneCountInString(key) <= openAIPromptCacheKeyMaxLength {
		return key
	}
	i := 0
	for pos := range key {
		if i == openAIPromptCacheKeyMaxLength {
			return key[:pos]
		}
		i++
	}
	return key
}

// openAIStreamDecoder translates openai core/streaming.mjs's iterSSEChunks, _iterSSEMessages, and fromSSEResponse generators. It follows 7.19.0 (Pi 1.1.0): the exact "[DONE]" sentinel ends the stream without reading further, an event that lacks its blank line is flushed at EOF, an "error" event and a malformed record throw the SDK's errors, and each suspension point is one of 7.19's awaits, including the return and cleanup awaits of createAbortableSSESource. A body read's awaits belong to the reader: the native read and source.iterator.next's Promise.race over it, which iterSSEChunks's for-await awaits.
type openAIStreamDecoder struct {
	messages   openAISSEMessages
	beforeNext func()
	suspend    func()
	current    serverSentEvent
	err        error
	done       bool
	finished   bool
	// record holds the bytes of the record being parsed, reused across records up to openAIStreamRecordReuse bytes.
	record []byte
	// chunks, when set, decodes each record as a chat completion chunk while parse checks it; chunk is the last one it decoded, when chunkOK.
	chunks  *openAIChunkDecoder
	chunk   oaiChunk
	chunkOK bool
	// normalizeWrapper models openai 7.59.0 normalizeChatCompletionStream's outer async function*
	// (lib/chat-completions/streaming.mjs:12-22) on chat.completions.create streams: +2 ticks per
	// yielded chunk (for-await + AsyncGeneratorYield) and +1 tick on completion/rejection.
	normalizeWrapper bool
}

// openAIStreamRecordReuse is the largest record buffer the decoder keeps for the next record.
const openAIStreamRecordReuse = 64 << 10

// openAIStreamChunkReader preserves a native body iterator value regardless of its size. The returned bytes remain owned by the reader until its next call.
type openAIStreamChunkReader interface {
	ReadChunk() ([]byte, error)
}

// openAIStreamDecodeError retains the SSE record for the provider's SyntaxError diagnostics or APIError formatting.
type openAIStreamDecodeError struct {
	SSE      serverSentEvent
	APIError json.RawMessage
	Cause    error
}

// Error is the SDK's text: a record that is not JSON throws SyntaxError("Error reading response: malformed server-sent event JSON.") (openai core/streaming.ts fromSSEResponse); an error member is the APIError message.
func (err *openAIStreamDecodeError) Error() string {
	if _, syntax := compat.AsType[*json.SyntaxError](err.Cause); syntax && err.APIError == nil {
		return "Error reading response: malformed server-sent event JSON."
	}
	return err.Cause.Error()
}
func (err *openAIStreamDecodeError) Unwrap() error { return err.Cause }

func newOpenAIStreamDecoder(reader io.Reader, beforeNext, suspend func()) *openAIStreamDecoder {
	return &openAIStreamDecoder{
		beforeNext: beforeNext,
		suspend:    suspend,
		messages: openAISSEMessages{
			chunks:  openAISSEChunks{reader: reader, suspend: suspend},
			suspend: suspend,
		},
	}
}

//perf:hot
func (decoder *openAIStreamDecoder) Next() bool {
	if decoder.beforeNext != nil {
		decoder.beforeNext()
	}
	// The provider awaits the JSON iterator's next promise, including completion and rejection.
	defer openAIStreamSuspend(decoder.suspend)
	if decoder.finished {
		return false
	}
	sse, ok, err := decoder.messages.next()
	openAIStreamSuspend(decoder.suspend) // fromSSEResponse awaits _iterSSEMessages.next().
	if !ok {
		decoder.finished = true
		if err == nil {
			decoder.done = true
		}
		if !errors.Is(err, context.Canceled) && (err == nil || !strings.Contains(err.Error(), "FetchRequestCanceledException")) {
			decoder.err = err
		}
		if decoder.normalizeWrapper {
			openAIStreamSuspend(decoder.suspend) // normalizeChatCompletionStream's for-await awaits inner completion/rejection.
		}
		return false
	}
	if sse.Data == "[DONE]" {
		// 7.19..7.59 breaks at the sentinel; the loop's AsyncIteratorClose returns _iterSSEMessages without aborting the request, so the body is not read to its end.
		decoder.messages.close(true)
		openAIStreamSuspend(decoder.suspend) // AsyncIteratorClose awaits _iterSSEMessages.return().
		if decoder.normalizeWrapper {
			openAIStreamSuspend(decoder.suspend) // normalizeChatCompletionStream's for-await awaits inner completion.
		}
		decoder.done = true
		decoder.finished = true
		return false
	}
	if err := decoder.parse(&sse); err != nil {
		decoder.messages.close(false)
		openAIStreamSuspend(decoder.suspend) // AsyncIteratorClose awaits _iterSSEMessages.return().
		if decoder.normalizeWrapper {
			openAIStreamSuspend(decoder.suspend) // normalizeChatCompletionStream's for-await awaits inner rejection.
		}
		decoder.err = err
		decoder.finished = true
		return false
	}
	decoder.current = sse
	openAIStreamSuspend(decoder.suspend) // AsyncGeneratorYield awaits the JSON value.
	if decoder.normalizeWrapper {
		openAIStreamSuspend(decoder.suspend) // normalizeChatCompletionStream's for-await awaits inner chunk.
		openAIStreamSuspend(decoder.suspend) // normalizeChatCompletionStream's AsyncGeneratorYield awaits normalized chunk.
	}
	return true
}

// Event is the current record. Its Raw lines are the decoder's array, which the next Next overwrites.
func (decoder *openAIStreamDecoder) Event() serverSentEvent { return decoder.current }
func (decoder *openAIStreamDecoder) Err() error             { return decoder.err }

// decodeChunks makes the decoder decode each record as a chat completion chunk (parseOpenAIChunkFast) as it checks it. A record the chunk decode reads is valid JSON without a top-level "error" member, which is everything parse checks for an event that is neither "error" nor "thread.*", so json.Valid and the member probe are skipped for it.
func (decoder *openAIStreamDecoder) decodeChunks() { decoder.chunks = &openAIChunkDecoder{} }

// wrapNormalizeChatCompletionStream enables the extra microtask ticks of openai 7.59.0's
// normalizeChatCompletionStream outer async generator wrapper (lib/chat-completions/streaming.mjs:12-22),
// which wraps chat.completions.create({stream: true}) but not responses.create.
func (decoder *openAIStreamDecoder) wrapNormalizeChatCompletionStream() {
	decoder.normalizeWrapper = true
}

// Chunk is the current record's chunk and true when decodeChunks is on and the chunk decode read the record; the caller decodes the other records itself. The chunk's slices are valid until the next Next.
func (decoder *openAIStreamDecoder) Chunk() (oaiChunk, bool) { return decoder.chunk, decoder.chunkOK }

// ChunkParsesAsValue is validJSONParsesAsValue of the current record when Chunk answers true, which the chunk decode read off while it scanned the record.
func (decoder *openAIStreamDecoder) ChunkParsesAsValue() bool {
	return decoder.chunkOK && decoder.chunks.parsesAsValue
}

// ChunkHasAllFinishReasons reports whether the fast-decoded chunk already carries finish_reason on every choice (or has no choices).
func (decoder *openAIStreamDecoder) ChunkHasAllFinishReasons() bool {
	return decoder.chunkOK && decoder.chunks.allChoicesHaveFinishReason
}

func (decoder *openAIStreamDecoder) parse(sse *serverSentEvent) error {
	decoder.chunkOK = false
	if decoder.chunks != nil && sse.Event != "error" && !strings.HasPrefix(sse.Event, "thread.") {
		if decoder.chunk, decoder.chunkOK = decoder.chunks.decode(sse.Data); decoder.chunkOK {
			return nil
		}
	}
	// A record that is valid JSON is checked in place; the decode that names the syntax error runs only for one that is not.
	data := append(decoder.record[:0], sse.Data...) //nolint:gocritic // appendAssign: the capacity-capped reuse stores the buffer only when it is small; an oversized record is dropped
	if cap(data) <= openAIStreamRecordReuse {
		decoder.record = data
	}
	if !jsonValidRecord(data) {
		var invalid json.RawMessage
		err := json.Unmarshal(data, &invalid)
		return &openAIStreamDecodeError{SSE: *sse, Cause: err}
	}
	if strings.HasPrefix(sse.Event, "thread.") {
		// The SDK's event == "error" check inside this branch is unreachable: the branch requires thread.*.
		wrapped, err := json.Marshal(struct {
			Event string          `json:"event"`
			Data  json.RawMessage `json:"data"`
		}{sse.Event, data})
		if err != nil {
			return err
		}
		sse.Data = string(wrapped)
		return nil
	}
	var apiError json.RawMessage
	if sse.Event == "error" {
		// fromSSEResponse throws new APIError(undefined, data?.error ?? data) for an error event before any other check.
		if value := bytes.TrimLeft(data, " \t\r\n"); len(value) > 0 && value[0] == '{' {
			member, err := openAIStreamErrorMember(data)
			if err != nil {
				return err
			}
			apiError = member
		}
		if len(apiError) == 0 || string(apiError) == "null" {
			apiError = json.RawMessage(sse.Data)
		}
		err := openAIStreamAPIError(apiError)
		if err == nil {
			err = errors.New("(no status code or body)")
		}
		return &openAIStreamDecodeError{SSE: *sse, APIError: apiError, Cause: err}
	}
	// Only the "error" member is read. The members are decoded only when the object has a top-level member named "error", found by a walk that unescapes nothing but member names (an escape could spell the key); the record is valid JSON, so decoding them cannot fail. JSON whitespace may precede the object, as JSON.parse in the SDK's stream accepts.
	if value := bytes.TrimLeft(data, " \t\r\n"); len(value) > 0 && value[0] == '{' && (bytes.Contains(data, []byte("error")) || bytes.IndexByte(data, '\\') >= 0) && jsonObjectHasMember(sse.Data, "error") {
		member, err := openAIStreamErrorMember(data)
		if err != nil {
			return err
		}
		apiError = member
	}
	if err := openAIStreamAPIError(apiError); err != nil {
		return &openAIStreamDecodeError{SSE: *sse, APIError: apiError, Cause: err}
	}
	return nil
}

// openAIStreamErrorMember is the "error" member of the JSON object data, decoded as the SDK's `data?.error` reads it; nil when there is none. The member is a copy, so data may be reused.
func openAIStreamErrorMember(data []byte) (json.RawMessage, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(data, &object); err != nil {
		return nil, err
	}
	return object["error"], nil
}

// jsonObjectHasMember reports whether the JSON object data, already validated, has a top-level member named name. A member name matches as a map key of encoding/json matches: exactly, after unescaping, so the answer is whether decoding data into a map would set name. It reads member values only to skip them.
func jsonObjectHasMember(data, name string) bool {
	i := anthropicSkipSpace(data, 0)
	if i >= len(data) || data[i] != '{' {
		return false
	}
	for i = anthropicSkipSpace(data, i+1); i < len(data) && data[i] == '"'; {
		end, escaped := anthropicStringEnd(data, i)
		key := data[i+1 : end-1]
		if escaped {
			var decoded string
			if json.Unmarshal(jsonwire.Bytes(data[i:end]), &decoded) != nil {
				return true // not reached for valid JSON; the caller's decode decides
			}
			key = decoded
		}
		if key == name {
			return true
		}
		i = anthropicSkipSpace(data, end)
		if i >= len(data) || data[i] != ':' {
			return true // not reached for valid JSON
		}
		i = anthropicSkipSpace(data, anthropicValueEnd(data, anthropicSkipSpace(data, i+1)))
		if i >= len(data) || data[i] != ',' {
			return false
		}
		i = anthropicSkipSpace(data, i+1)
	}
	return false
}

// openAIStreamAPIError mirrors core/error.mjs APIError.makeMessage for an error discovered in a JSON stream record.
func openAIStreamAPIError(raw json.RawMessage) error {
	if !openAIStreamTruthy(raw) {
		return nil
	}
	value := raw
	if len(raw) > 0 && raw[0] == '{' {
		var object map[string]json.RawMessage
		if err := json.Unmarshal(raw, &object); err != nil {
			return err
		}
		if message := object["message"]; openAIStreamTruthy(message) {
			var text string
			if json.Unmarshal(message, &text) == nil {
				return errors.New(text)
			}
			value = message
		}
	}
	encoded, err := jsonstringify.Canonicalize(value)
	if err != nil {
		return err
	}
	return errors.New(string(encoded))
}

func openAIStreamTruthy(raw json.RawMessage) bool {
	value := bytes.TrimSpace(raw)
	if len(value) > 0 && (value[0] == '-' || value[0] >= '0' && value[0] <= '9') {
		// JSON.parse accepts overflow to Infinity, which is truthy even though JSON.stringify subsequently emits null.
		number, _ := strconv.ParseFloat(string(value), 64)
		return number != 0
	}
	return jsonValueTruthy(value)
}

func openAIStreamSuspend(suspend func()) {
	if suspend != nil {
		suspend()
	}
}

type openAISSEChunks struct {
	reader  io.Reader
	suspend func()
	data    []byte
	// owned reports that data is the splitter's own buffer. Otherwise data is what the reader returned, which the reader may reuse on its next call: a body value that holds whole events is split in place and never copied.
	owned      bool
	scanFrom   int
	readBuffer []byte
	pendingErr error
	bodyEnded  bool
	closed     bool // The body reported its end; createAbortableSSESource's closed.
	canceled   bool
	finished   bool
}

//perf:hot
func (chunks *openAISSEChunks) next() ([]byte, bool, error) {
	for !chunks.finished {
		if index := openAIDoubleNewlineIndex(chunks.data[chunks.scanFrom:]); index >= 0 {
			index += chunks.scanFrom
			chunk := chunks.data[:index]
			chunks.data = chunks.data[index:]
			chunks.scanFrom = 0
			openAIStreamSuspend(chunks.suspend)
			return chunk, true, nil
		}
		// A delimiter can straddle the next body value by at most three bytes (CR LF CR LF).
		chunks.scanFrom = compat.Max(0, len(chunks.data)-3)
		if chunks.bodyEnded {
			if len(chunks.data) > 0 {
				chunk := chunks.data
				chunks.data = nil
				chunks.scanFrom = 0
				openAIStreamSuspend(chunks.suspend)
				return chunk, true, nil
			}
			chunks.finished = true
			return nil, false, nil
		}
		if len(chunks.data) > 0 && !chunks.owned {
			// The bytes left of the reader's last value must outlive its next call; the copy has room for the value that completes them.
			owned := make([]byte, len(chunks.data), compat.Max(2*len(chunks.data), 4096))
			copy(owned, chunks.data)
			chunks.data, chunks.owned = owned, true
		}
		data, err := chunks.read()
		if err != nil {
			chunks.bodyEnded = true
			chunks.closed = errors.Is(err, io.EOF)
			if !chunks.closed {
				chunks.data = nil
				chunks.finished = true
				return nil, false, err
			}
		}
		if len(chunks.data) == 0 {
			chunks.data, chunks.owned = data, false
		} else {
			chunks.data = append(chunks.data, data...)
		}
	}
	return nil, false, nil
}

func (chunks *openAISSEChunks) read() ([]byte, error) {
	if chunks.pendingErr != nil {
		err := chunks.pendingErr
		chunks.pendingErr = nil
		return nil, err
	}
	var data []byte
	var err error
	if reader, ok := chunks.reader.(openAIStreamChunkReader); ok {
		data, err = reader.ReadChunk()
	} else {
		if chunks.readBuffer == nil {
			chunks.readBuffer = make([]byte, 4096)
		}
		var n int
		n, err = chunks.reader.Read(chunks.readBuffer)
		data = chunks.readBuffer[:n]
	}
	if len(data) > 0 && err != nil {
		chunks.pendingErr = err
		err = nil
	}
	return data, err
}

// cancel is createAbortableSSESource's cancel: the first call returns the body, which the SDK never reads past. A body that reached its end is not returned; one whose read failed is.
func (chunks *openAISSEChunks) cancel() {
	if !chunks.closed && !chunks.canceled {
		if closer, ok := chunks.reader.(io.Closer); ok {
			// AsyncIteratorClose preserves the pending JSON/API exception over an iterator-return error.
			_ = closer.Close()
		}
	}
	chunks.canceled = true
	chunks.data, chunks.readBuffer = nil, nil
	chunks.finished = true
}

// openAIDoubleNewlineIndex is internal/decoders/line.mjs findDoubleNewlineIndex (7.19): the end of the first two consecutive line endings, each LF, CRLF or a lone CR.
func openAIDoubleNewlineIndex(data []byte) int {
	// A line ending starts only at a CR or an LF.
	for i := 0; i+1 < len(data); i++ {
		if i = nextLineEnding(data, i); i+1 >= len(data) {
			return -1
		}
		first := openAILineEndingLength(data, i)
		if second := openAILineEndingLength(data, i+first); second > 0 {
			return i + first + second
		}
	}
	return -1
}

// openAILineEndingFirstSpan is the length of the first span nextLineEnding searches; each further span is twice the last. The span lengths change how far a search reads ahead, not what it finds.
const openAILineEndingFirstSpan = 256

// nextLineEnding is the index of the first CR or LF in data at or after from, or len(data). It searches spans that grow from openAILineEndingFirstSpan, so finding a line ending costs about the distance to it: a buffer that holds many records is not searched to its end for a CR on every record.
func nextLineEnding(data []byte, from int) int {
	for length := openAILineEndingFirstSpan; from < len(data); length *= 2 {
		span := data[from:compat.Min(len(data), from+length)]
		if lf := bytes.IndexByte(span, '\n'); lf >= 0 {
			span = span[:lf]
			if cr := bytes.IndexByte(span, '\r'); cr >= 0 {
				return from + cr
			}
			return from + lf
		}
		if cr := bytes.IndexByte(span, '\r'); cr >= 0 {
			return from + cr
		}
		from += len(span)
	}
	return len(data)
}

// nextByte is the index of the first c in data at or after from, or len(data).
func nextByte(data []byte, from int, c byte) int {
	if index := bytes.IndexByte(data[from:], c); index >= 0 {
		return from + index
	}
	return len(data)
}

func openAILineEndingLength(data []byte, index int) int {
	if index >= len(data) {
		return 0
	}
	switch data[index] {
	case '\n':
		return 1
	case '\r':
		if index+1 < len(data) && data[index+1] == '\n' {
			return 2
		}
		return 1
	}
	return 0
}

type openAISSEMessages struct {
	chunks   openAISSEChunks
	lines    openAILineDecoder
	sse      openAISSEDecoder
	suspend  func()
	pending  []string
	flushed  bool
	drained  bool // SSEDecoder.flush ran.
	finished bool
}

//perf:hot
func (messages *openAISSEMessages) next() (serverSentEvent, bool, error) {
	for !messages.finished {
		for len(messages.pending) > 0 {
			line := messages.pending[0]
			messages.pending[0] = ""
			messages.pending = messages.pending[1:]
			if event, ok := messages.sse.decode(line); ok {
				openAIStreamSuspend(messages.suspend)
				return event, true, nil
			}
		}
		if messages.flushed {
			if !messages.drained {
				messages.drained = true
				// SSEDecoder.flush delivers an event whose terminating blank line the stream omitted.
				if event, ok := messages.sse.decode(""); ok {
					openAIStreamSuspend(messages.suspend)
					return event, true, nil
				}
			}
			messages.finished = true
			openAIStreamSuspend(messages.suspend) // The finally clause awaits source.cleanup(false); the body ended, so cleanup awaits nothing.
			return serverSentEvent{}, false, nil
		}
		chunk, ok, err := messages.chunks.next()
		openAIStreamSuspend(messages.suspend) // _iterSSEMessages awaits iterSSEChunks.next().
		if err != nil {
			// The catch marks the failure; the finally clause's source.cleanup(true) cancels the body without awaiting it, and is awaited.
			messages.finished = true
			messages.chunks.cancel()
			openAIStreamSuspend(messages.suspend)
			return serverSentEvent{}, false, err
		}
		if ok {
			messages.pending = messages.lines.decode(chunk)
		} else {
			messages.flushed = true
			messages.pending = messages.lines.flush()
		}
	}
	return serverSentEvent{}, false, nil
}

// close is fromSSEResponse's AsyncIteratorClose of _iterSSEMessages, which is suspended at a yield. At the sentinel the request stays open: the body is returned through source.return(), whose Promise.race and the cleanup's await of that cancellation are awaited. On a malformed or error record the patched return aborts the controller first, and the abort listener returns the body one microtask later, so nothing awaits it.
func (messages *openAISSEMessages) close(sentinel bool) {
	if messages.finished {
		return
	}
	openAIStreamSuspend(messages.suspend) // AsyncGeneratorAwaitReturn: the return resumes the yield one tick later.
	if messages.chunks.finished {
		// The body ended, so neither the abort nor the cleanup returns it.
		openAIStreamSuspend(messages.suspend) // await source.cleanup(failed)
		messages.pending = nil
		messages.finished = true
		return
	}
	if sentinel {
		openAIStreamSuspend(messages.suspend) // iterSSEChunks.return() resumes its yield.
		messages.chunks.cancel()              // source.iterator.return() calls cancel().
		openAIStreamSuspend(messages.suspend) // Promise.race([cancellation, aborted]) settles.
		openAIStreamSuspend(messages.suspend) // return() resumes from awaiting the race.
		openAIStreamSuspend(messages.suspend) // iterSSEChunks's AsyncIteratorClose awaits return().
		openAIStreamSuspend(messages.suspend) // _iterSSEMessages's AsyncIteratorClose awaits iterSSEChunks.return().
		openAIStreamSuspend(messages.suspend) // cleanup awaits the pending cancellation.
		openAIStreamSuspend(messages.suspend) // await source.cleanup(false)
	} else {
		messages.chunks.cancel()              // The abort listener's microtask cancels the body.
		openAIStreamSuspend(messages.suspend) // iterSSEChunks.return() resumes its yield.
		openAIStreamSuspend(messages.suspend) // iterSSEChunks's AsyncIteratorClose awaits source.iterator.return(), which awaits nothing once aborted.
		openAIStreamSuspend(messages.suspend) // _iterSSEMessages's AsyncIteratorClose awaits iterSSEChunks.return().
		openAIStreamSuspend(messages.suspend) // await source.cleanup(false), which awaits nothing once aborted.
	}
	messages.pending = nil
	messages.finished = true
}

type openAISSEDecoder struct {
	event string
	data  []string
	// raw holds the lines of the pending event. A dispatched event's Raw is this array, which the next event's lines overwrite.
	raw []string
}

// openAIRawLinesReuse is the most raw lines the decoder keeps an array for after an event.
const openAIRawLinesReuse = 1024

func (decoder *openAISSEDecoder) decode(line string) (serverSentEvent, bool) {
	line = strings.TrimSuffix(line, "\r")
	if line == "" {
		if decoder.event == "" && len(decoder.data) == 0 {
			return serverSentEvent{}, false
		}
		raw := decoder.raw[:len(decoder.raw):len(decoder.raw)]
		event := serverSentEvent{Event: decoder.event, Data: strings.Join(decoder.data, "\n"), Raw: raw}
		compat.
			// The data lines are joined into the event; their slice is reused for the next event, and so is the raw lines' array.
			Clear(decoder.data)
		decoder.event, decoder.data, decoder.raw = "", decoder.data[:0], decoder.raw[:0]
		if cap(decoder.raw) > openAIRawLinesReuse {
			decoder.raw = nil
		}
		return event, true
	}
	decoder.raw = append(decoder.raw, line)
	if strings.HasPrefix(line, ":") {
		return serverSentEvent{}, false
	}
	field, value, _ := strings.Cut(line, ":")
	value = strings.TrimPrefix(value, " ")
	switch field {
	case "event":
		decoder.event = value
	case "data":
		decoder.data = append(decoder.data, value)
	}
	return serverSentEvent{}, false
}

// openAILineDecoder is internal/decoders/line.mjs LineDecoder (7.19): a CR, LF or CRLF ends a line, and a CR at the end of the buffered bytes ends its line at once; an LF that starts the next chunk is then its continuation.
type openAILineDecoder struct {
	// buffer holds the bytes after the last line end, which no line end follows yet.
	buffer        []byte
	searchFrom    int
	skipLeadingLF bool
	// lines is the slice decode returns, reused: the caller takes every line before it decodes again.
	lines []string
}

// openAILineBufferReuse is the largest partial-line buffer the line decoder keeps once its line ends.
const openAILineBufferReuse = 64 << 10

// decode returns the lines that chunk completes. The bytes up to the last line end become one string, and each line is a substring of it; only the bytes after the last line end are copied for the next chunk.
func (decoder *openAILineDecoder) decode(chunk []byte) []string {
	if len(chunk) == 0 {
		return nil
	}
	if decoder.skipLeadingLF {
		decoder.skipLeadingLF = false
		if chunk[0] == '\n' {
			chunk = chunk[1:]
		}
		if len(chunk) == 0 {
			return nil
		}
	}
	text, from := chunk, 0
	if len(decoder.buffer) > 0 {
		decoder.buffer = append(decoder.buffer, chunk...)
		text, from = decoder.buffer, decoder.searchFrom
	}
	last := bytes.LastIndexAny(text[from:], "\r\n")
	if last < 0 {
		if len(decoder.buffer) == 0 {
			decoder.buffer = append(decoder.buffer, chunk...)
		}
		decoder.searchFrom = len(decoder.buffer)
		return nil
	}
	consumed := from + last + 1
	if text[consumed-1] == '\r' && consumed == len(text) {
		decoder.skipLeadingLF = true
	}
	valid := utf8.Valid(text[:consumed])
	segment := string(text[:consumed])
	if remainder := text[consumed:]; len(remainder) > 0 || cap(decoder.buffer) <= openAILineBufferReuse {
		decoder.buffer = append(decoder.buffer[:0], remainder...)
	} else {
		decoder.buffer = nil
	}
	decoder.searchFrom = len(decoder.buffer)
	lines := decoder.lines[:0]
	// cr and lf are the next CR and LF at or after start, len(segment) when none is left; each is searched again only once passed.
	cr, lf := -1, -1
	for start := 0; start < len(segment); {
		if cr < start {
			cr = nextStringByte(segment, start, '\r')
		}
		if lf < start {
			lf = nextStringByte(segment, start, '\n')
		}
		end := compat.Min(cr, lf)
		line := segment[start:end]
		if valid {
			line = strings.TrimPrefix(line, "\ufeff")
		} else {
			line = decodeOpenAILine([]byte(line))
		}
		lines = append(lines, line)
		start = end + 1
		if segment[end] == '\r' && start < len(segment) && segment[start] == '\n' {
			start++
		}
	}
	decoder.lines = lines
	return lines
}

// nextStringByte is the index of the first c in s at or after from, or len(s).
func nextStringByte(s string, from int, c byte) int {
	if index := strings.IndexByte(s[from:], c); index >= 0 {
		return from + index
	}
	return len(s)
}

func (decoder *openAILineDecoder) flush() []string {
	decoder.skipLeadingLF = false
	if len(decoder.buffer) == 0 {
		return nil
	}
	return decoder.decode([]byte{'\n'})
}

// decodeOpenAILine follows a non-streaming TextDecoder.decode: strip the initial BOM and replace each malformed UTF-8 subsequence.
func decodeOpenAILine(data []byte) string {
	data = bytes.TrimPrefix(data, []byte{0xef, 0xbb, 0xbf})
	if utf8.Valid(data) {
		return string(data)
	}
	var decoded strings.Builder
	for len(data) > 0 {
		r, size := utf8.DecodeRune(data)
		if r == utf8.RuneError && size == 1 {
			size = openAIInvalidUTF8Prefix(data)
		}
		decoded.WriteRune(r)
		data = data[size:]
	}
	return decoded.String()
}

func openAIInvalidUTF8Prefix(data []byte) int {
	first := data[0]
	length := 0
	switch {
	case first >= 0xc2 && first <= 0xdf:
		length = 2
	case first >= 0xe0 && first <= 0xef:
		length = 3
	case first >= 0xf0 && first <= 0xf4:
		length = 4
	default:
		return 1
	}
	for i := 1; i < length && i < len(data); i++ {
		b := data[i]
		if b < 0x80 || b > 0xbf || i == 1 && (first == 0xe0 && b < 0xa0 || first == 0xed && b > 0x9f || first == 0xf0 && b < 0x90 || first == 0xf4 && b > 0x8f) {
			return i
		}
	}
	return compat.Min(length, len(data))
}
