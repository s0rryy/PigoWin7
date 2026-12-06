package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsjson"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsonwire"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/orderedjson"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

// AnthropicConfig configures the Anthropic Messages API provider.
type AnthropicConfig struct {
	// APIKey is the Anthropic API key, sent as X-Api-Key. A subscription
	// (sk-ant-oat) token is sent as an Authorization bearer token with the
	// Claude Code identity instead. When APIKey is empty, the anthropic
	// provider sends ANTHROPIC_AUTH_TOKEN as an Authorization bearer header.
	APIKey string
	// Model is the model name sent in the request (e.g. "claude-sonnet-4-20250514").
	Model string
	// ModelMetadata retains the caller-selected model's capabilities and API metadata instead of resolving an ID through the catalog.
	ModelMetadata *Model
	// ProviderID is the provider label (default: "anthropic").
	ProviderID string
	// BaseURL is the API base (default: https://api.anthropic.com).
	BaseURL string
	// ExtraHeaders are added to every request.
	ExtraHeaders map[string]string
	// Env holds provider-scoped environment overrides that take precedence over
	// the process environment when resolving provider configuration such as
	// PI_CACHE_RETENTION. Mirrors the upstream StreamOptions.env threaded into
	// the provider.
	Env ProviderEnv
	// Compat controls Anthropic-API-specific capability quirks for proxied
	// Anthropic-compatible providers.
	Compat *AnthropicMessagesCompat

	// GetAPIKey dynamically obtains the auth token. Takes precedence over
	// APIKey. Called once per Stream() invocation. Used by GitHub Copilot
	// to auto-refresh the bearer token.
	GetAPIKey func(ctx context.Context) (string, error)
	// GetBaseURL dynamically resolves the base URL. Takes precedence over
	// BaseURL. Used by GitHub Copilot to extract proxy-ep from the
	// refreshed token.
	GetBaseURL func(ctx context.Context) (string, error)
	// DynamicHeaders returns per-request headers (e.g. Copilot X-Initiator).
	// They apply only with UseBearerAuth, the Copilot client.
	DynamicHeaders func(transcript TranscriptContext, opts StreamOptions) map[string]string
	// UseBearerAuth selects the Copilot client: the token is sent as
	// Authorization: Bearer instead of X-Api-Key, with DynamicHeaders and
	// without the Claude Code identity.
	UseBearerAuth bool
}

type anthropicProvider struct {
	cfg    AnthropicConfig
	client *http.Client
}

// NewAnthropicProvider creates a Provider backed by the Anthropic Messages API.
func NewAnthropicProvider(cfg AnthropicConfig) Provider {
	if cfg.BaseURL == "" {
		cfg.BaseURL = "https://api.anthropic.com"
	}
	if cfg.ProviderID == "" {
		cfg.ProviderID = "anthropic"
	}
	return &anthropicProvider{cfg: cfg, client: streamingHTTPClient()}
}

func (p *anthropicProvider) ID() string { return p.cfg.ProviderID }

func (p *anthropicProvider) Close() error { return nil }

// ─── Request wire types ──────────────────────────────────────────────────────

type anthSystemBlock struct {
	Type         string            `json:"type"`
	Text         string            `json:"text"`
	CacheControl *anthCacheControl `json:"cache_control,omitempty"`
}

type anthCacheControl struct {
	Type string `json:"type"` // "ephemeral"
	TTL  string `json:"ttl,omitempty"`
}

type anthRequest struct {
	Model     string        `json:"model"`
	Messages  []anthMessage `json:"messages"`
	MaxTokens int           `json:"max_tokens"`
	Stream    bool          `json:"stream"`
	// Betas is visible to OnPayload as upstream params.betas. The wire body
	// omits it and sends it as the anthropic-beta header instead.
	//portlint:allow emptydrop buildParams adds betas only when there is a beta feature (anthropic-messages.ts:1487): Pi sends no empty array
	Betas []string `json:"betas,omitempty" requestsplice:"read"`
	// The members below follow in the order buildParams assigns them to the literal of the members above (anthropic-messages.ts:1487-1597):
	// JSON.stringify writes an object's members in the order they were created.
	//portlint:allow emptydrop buildParams sets system only to a non-empty array, the OAuth identity block or a non-empty prompt (anthropic-messages.ts:1491-1508)
	System []anthSystemBlock `json:"system,omitempty"`
	// Temperature is incompatible with extended thinking.
	Temperature *float64 `json:"temperature,omitempty"`
	//portlint:allow emptydrop buildParams sets tools to the definitions and the placeholder, or only when there is a tool (anthropic-messages.ts:1533-1537)
	Tools    []anthTool    `json:"tools,omitempty"`
	Thinking *anthThinking `json:"thinking,omitempty"`
	// OutputConfig controls output quality knobs like thinking effort.
	// Used with adaptive thinking (Opus 4.6+, Sonnet 4.6) to set effort level.
	// Mirrors upstream anthropic.ts output_config.
	OutputConfig *anthOutputConfig `json:"output_config,omitempty"`
	Metadata     *anthMetadata     `json:"metadata,omitempty"`
	// ToolChoice is { type } for a named choice, or the caller's object as the caller wrote it.
	ToolChoice any `json:"tool_choice,omitempty"`
	//portlint:allow emptydrop buildParams sets fallbacks only when the model allows a fallback model (anthropic-messages.ts:1593-1594)
	Fallbacks []anthFallback `json:"fallbacks,omitempty"`
}

type anthFallback struct {
	Model string `json:"model"`
}

type anthMetadata struct {
	UserID string `json:"user_id"`
}

type anthThinking struct {
	Type         string            `json:"type"`                    // "enabled" | "adaptive" | "disabled"
	BudgetTokens int               `json:"budget_tokens,omitempty"` // for "enabled"
	Display      string            `json:"display,omitempty"`
	BlockBinding *anthBlockBinding `json:"block_binding,omitempty"`
}

type anthBlockBinding struct {
	PrefixMismatchBehavior string `json:"prefix_mismatch_behavior"`
}

type anthOutputConfig struct {
	Effort AnthropicEffort `json:"effort"`
}

type anthMessage struct {
	Role         string            `json:"role"`
	Content      any               `json:"content"` // string | []anthContentBlock
	OutputConfig *anthOutputConfig `json:"output_config,omitempty"`
}

// anthImageSource is the source of an image block, with its members in the order convertImageBlock writes them (anthropic-messages.ts:150-154).
type anthImageSource struct {
	Type      string `json:"type"` // "base64"
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

// anthContentBlock is the union type for Anthropic content blocks.
// Fields are selectively present depending on Type.
type anthContentBlock struct {
	Type string `json:"type"`
	// text
	Text string `json:"text,omitempty"`
	// tool_use
	ID    string `json:"id,omitempty"`
	Name  string `json:"name,omitempty"`
	Input any    `json:"input,omitempty"`
	// tool_result
	ToolUseID string `json:"tool_use_id,omitempty"`
	Content   any    `json:"content,omitempty"` // string | []block for tool_result
	IsError   *bool  `json:"is_error,omitempty"`
	// image
	Source *anthImageSource `json:"source,omitempty"`
	// thinking
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
	// redacted_thinking
	Data string `json:"data,omitempty"`
	// tool_addition / tool_removal
	Tool *anthToolChange `json:"tool,omitempty"`
	// cache_control
	CacheControl *anthCacheControl `json:"cache_control,omitempty"`
}

func (anthContentBlock) carriesRequestStrings() {}

// encodesRequestStrings: no field of the request, nor of anything in it, writes a string in another form than its own, and the request's own marshalers (anthContentBlock, anthTool) write theirs as JSON strings under the caller's options.
func (anthRequest) encodesRequestStrings() {}

// Text and thinking blocks retain their required string fields, including explicit empty values.
func (block anthContentBlock) MarshalJSON() ([]byte, error) {
	// A block can name a tool, and a name can hold a lone UTF-16 surrogate that Pi does not sanitize (anthropic-messages.ts convertMessages
	// sanitizes text and thinking only): the block is written as JSON.stringify writes it.
	return jsstring.MarshalKeepingSurrogates(block.wire())
}

// wire is the value MarshalJSON writes.
func (block anthContentBlock) wire() any {
	type payload anthContentBlock
	if block.Type == "text" {
		// A text block is the literal { type, text }, and the conversation's cache breakpoint is assigned to the built block, so cache_control follows text (anthropic-messages.ts:1811, :1815-1819).
		return struct {
			Type         string            `json:"type"`
			Text         string            `json:"text"`
			CacheControl *anthCacheControl `json:"cache_control,omitempty"`
		}{block.Type, block.Text, block.CacheControl}
	}
	if block.Type != "thinking" {
		return payload(block)
	}
	// upstream: packages/ai/src/api/anthropic-messages.ts:convertMessages retains empty thinking and signature fields on thinking blocks.
	return struct {
		Type         string            `json:"type"`
		Thinking     string            `json:"thinking"`
		Signature    string            `json:"signature"`
		CacheControl *anthCacheControl `json:"cache_control,omitempty"`
	}{block.Type, block.Thinking, block.Signature, block.CacheControl}
}

// anthToolChange is the tool of a tool_addition or tool_removal block: a
// tool_reference naming a declared tool, or a tool_definition carrying a tool by
// value (inline-tools-2026-09-15).
type anthToolChange struct {
	Type       string    `json:"type"` // "tool_reference" | "tool_definition"
	Name       string    `json:"name,omitempty"`
	Definition *anthTool `json:"definition,omitempty"`
}

// anthTool writes its members in the order convertTools creates them: name, description, eager_input_streaming, strict, input_schema,
// cache_control (anthropic-messages.ts:1602-1609); DEFERRED_TOOL_PLACEHOLDER has defer_loading after input_schema (:204-209).
type anthTool struct {
	Name             string            `json:"name"`
	Description      string            `json:"description"`
	EagerInputStream any               `json:"eager_input_streaming,omitempty"`
	Strict           *bool             `json:"strict,omitempty"`
	InputSchema      map[string]any    `json:"input_schema"`
	inputSchemaOrder schemaObjectOrder // the member order of InputSchema's objects; nil writes them sorted
	// DeferLoading declares a tool that stays inactive until a tool_addition
	// block surfaces it.
	DeferLoading bool              `json:"defer_loading,omitempty"`
	CacheControl *anthCacheControl `json:"cache_control,omitempty"`
}

// MarshalJSON writes InputSchema with its recorded member order.
func (t anthTool) MarshalJSON() ([]byte, error) {
	wire, err := t.wire()
	if err != nil {
		return nil, err
	}
	// The name and the description are written as JSON.stringify writes them: a lone UTF-16 surrogate as its escape (anthropic-messages.ts:1925-1936).
	return jsstring.MarshalKeepingSurrogates(wire)
}

// anthToolWire is the value anthTool's MarshalJSON writes.
type anthToolWire struct {
	Name             string            `json:"name"`
	Description      string            `json:"description"`
	EagerInputStream any               `json:"eager_input_streaming,omitempty"`
	Strict           *bool             `json:"strict,omitempty"`
	InputSchema      json.RawMessage   `json:"input_schema"`
	DeferLoading     bool              `json:"defer_loading,omitempty"`
	CacheControl     *anthCacheControl `json:"cache_control,omitempty"`
}

func (t anthTool) wire() (anthToolWire, error) {
	inputSchema, err := marshalToolParameters(t.InputSchema, t.inputSchemaOrder)
	if err != nil {
		return anthToolWire{}, err
	}
	return anthToolWire{t.Name, t.Description, t.EagerInputStream, t.Strict, inputSchema, t.DeferLoading, t.CacheControl}, nil
}

// anthLegacyInputSchemaOrder is the member order of the literal { type, properties, required } (anthropic-messages.ts:1589-1593, :207).
var anthLegacyInputSchemaOrder = []string{"type", "properties", "required"}

// anthLegacyOptionalRootKeys are the root members the legacy literal appends after required, in order, when present: additionalProperties, $schema, $defs and definitions (anthropic-messages.ts convertTools).
var anthLegacyOptionalRootKeys = []string{"additionalProperties", "$schema", "$defs", "definitions"}

// deferredToolPlaceholder mirrors upstream DEFERRED_TOOL_PLACEHOLDER: a stable
// deferred tool declared whenever native tool changes are in use. Anthropic adds
// hidden prompt scaffolding for mid-conversation tool changes; declaring the
// placeholder from the first request keeps that scaffolding in the cached
// prefix, so the first tool change does not invalidate the cache. It is never
// activated.
func deferredToolPlaceholder() anthTool {
	return anthTool{
		Name:             "__pi_deferred_placeholder__",
		Description:      "Reserved placeholder. Never available. Never call this.",
		InputSchema:      map[string]any{"type": "object", "properties": map[string]any{}, "required": []any{}},
		inputSchemaOrder: schemaObjectOrder{"": anthLegacyInputSchemaOrder},
		DeferLoading:     true,
	}
}

// ─── SSE response types ──────────────────────────────────────────────────────

type anthEventMessageStart struct {
	Message struct {
		ID                   string `json:"id"`
		Model                string `json:"model"`
		InputTransformations any    `json:"input_transformations"`
		Usage                struct {
			InputTokens              int `json:"input_tokens"`
			OutputTokens             int `json:"output_tokens"`
			CacheReadInputTokens     int `json:"cache_read_input_tokens"`
			CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
			CacheCreation            *struct {
				Ephemeral1H int `json:"ephemeral_1h_input_tokens"`
			} `json:"cache_creation,omitempty"`
			// message_start's usage has no reasoning count: Pi reads output_tokens_details only from message_delta (anthropic-messages.ts:678-688, :848-852).
		} `json:"usage"`
	} `json:"message"`
}

type anthEventContentBlockStart struct {
	Index        int `json:"index"`
	ContentBlock struct {
		Type      string         `json:"type"` // "text" | "thinking" | "redacted_thinking" | "tool_use"
		ID        string         `json:"id,omitempty"`
		Name      string         `json:"name,omitempty"`
		Text      string         `json:"text,omitempty"`
		Thinking  string         `json:"thinking,omitempty"`
		Signature string         `json:"signature,omitempty"`
		Input     anthStartInput `json:"input"`
		Data      string         `json:"data,omitempty"` // redacted_thinking
	} `json:"content_block"`
}

// anthBlockIndex is a content block index that records whether the member was a number.
type anthBlockIndex struct {
	value   int
	present bool
}

func (index *anthBlockIndex) UnmarshalJSON(raw []byte) error {
	//portlint:allow numbers `b.index === event.index` (anthropic-messages.ts content_block_delta): a content block index is a small integer; Atoi reads the plain spelling and the fallback below reads 1e0 and 1.0 as JS numbers, and a string, null, or fractional index matches no block
	value, err := strconv.Atoi(string(raw))
	if err != nil {
		// A spelling such as 1e0 is the number 1 in JS; a non-integer or a non-number matches no block.
		//portlint:allow numbers raw is valid JSON: ParseFloat reads a number token as JSON.parse does and rejects strings, null, booleans, objects and arrays, none of which equals a block's numeric index
		number, floatErr := strconv.ParseFloat(string(raw), 64)
		if floatErr != nil || number != math.Trunc(number) || math.Abs(number) > 1<<53 {
			return nil
		}
		//portlint:allow numbers number is finite, integral and within 2^53 by the check above
		value = int(number)
	}
	*index = anthBlockIndex{value: value, present: true}
	return nil
}

type anthEventContentBlockDelta struct {
	// Index has no value when the record has no numeric index, so `blocks.findIndex((b) => b.index === event.index)` finds no block.
	Index anthBlockIndex `json:"index"`
	Delta struct {
		Type        string `json:"type"` // "text_delta" | "thinking_delta" | "input_json_delta" | "signature_delta"
		Text        string `json:"text,omitempty"`
		Thinking    string `json:"thinking,omitempty"`
		PartialJSON string `json:"partial_json,omitempty"`
		Signature   string `json:"signature,omitempty"`
		// NoPartialJSON is "null" or "undefined" for an input_json_delta whose partial_json is null or absent: ToolCallArgumentsStream.append reads
		// its length, which throws, where `+=` would have appended the word.
		NoPartialJSON string `json:"-"`
	} `json:"delta"`
}

type anthEventContentBlockStop struct {
	Index int `json:"index"`
}

type anthEventMessageDelta struct {
	InputTransformations any `json:"input_transformations"`
	Delta                struct {
		StopReason  string `json:"stop_reason"`
		StopDetails *struct {
			Type        string `json:"type"`
			Explanation string `json:"explanation"`
		} `json:"stop_details"`
	} `json:"delta"`
	Usage struct {
		InputTokens              *int `json:"input_tokens"`
		OutputTokens             *int `json:"output_tokens"`
		CacheReadInputTokens     *int `json:"cache_read_input_tokens"`
		CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
		// CacheCreation is the TTL breakdown. Vercel AI Gateway sends it in deltas, though the SDK only types it on message_start.
		CacheCreation *struct {
			Ephemeral1H *int `json:"ephemeral_1h_input_tokens"`
		} `json:"cache_creation"`
		OutputTokensDetails *struct {
			ThinkingTokens *int `json:"thinking_tokens"`
		} `json:"output_tokens_details,omitempty"`
	} `json:"usage"`
}

type anthErrorResponse struct {
	Type  string `json:"type"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

// ─── Message conversion ──────────────────────────────────────────────────────

// normalizeAnthropicToolCallID replaces non-ASCII identifier characters per UTF-16 code unit, then truncates the ASCII result to Anthropic's 64-unit limit.
// upstream: packages/ai/src/api/anthropic-messages.ts:normalizeToolCallId
func normalizeAnthropicToolCallID(id string) string {
	var normalized [64]byte
	length := 0
	for _, r := range id {
		if length == len(normalized) {
			break
		}
		value := byte('_')
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-' {
			value = byte(r)
		}
		normalized[length] = value
		length++
		if compat.UTF16RuneLen(r) == 2 && length < len(normalized) {
			normalized[length] = '_'
			length++
		}
	}
	return string(normalized[:length])
}

// anthImageBlock is convertImageBlock: a base64 image block.
func anthImageBlock(image ImageContent) anthContentBlock {
	return anthContentBlock{
		Type:   "image",
		Source: &anthImageSource{Type: "base64", MediaType: image.MimeType, Data: image.Data},
	}
}

// anthToolResultContent joins every text-only element with a newline. Mixed text/image results preserve block order and explicit empty text; only an image-only result receives placeholder text. The caller passes the images of an errored result as text, split out by SplitErrorToolResultImages.
func anthToolResultContent(content []ToolResultMessageContent) any {
	hasImages := false
	for _, block := range content {
		if _, ok := block.(ImageContent); ok {
			hasImages = true
			break
		}
	}
	if !hasImages {
		var text strings.Builder
		for index, block := range content {
			if index > 0 {
				text.WriteByte('\n')
			}
			text.WriteString(block.(TextContent).Text)
		}
		return sanitizeSurrogates(text.String())
	}
	blocks := make([]anthContentBlock, 0, len(content))
	hasText := false
	for _, block := range content {
		switch block := block.(type) {
		case TextContent:
			hasText = true
			blocks = append(blocks, anthContentBlock{Type: "text", Text: sanitizeSurrogates(block.Text)})
		case ImageContent:
			blocks = append(blocks, anthImageBlock(block))
		}
	}
	if !hasText {
		blocks = append([]anthContentBlock{{Type: "text", Text: "(see attached image)"}}, blocks...)
	}
	return blocks
}

// applyConversationCacheControl places a cache breakpoint on the last block of
// the final user or system message so the conversation prefix is cached across
// turns. Mirrors the end of upstream anthropic-messages.ts convertMessages.
func applyConversationCacheControl(msgs []anthMessage, cc *anthCacheControl) {
	if cc == nil || len(msgs) == 0 {
		return
	}
	last := &msgs[len(msgs)-1]
	if last.Role != "user" && last.Role != "system" {
		return
	}
	switch content := last.Content.(type) {
	case []anthContentBlock:
		if n := len(content); n > 0 {
			switch content[n-1].Type {
			case "text", "image", "tool_result", "tool_addition", "tool_removal":
				content[n-1].CacheControl = cc
			}
		}
	case string:
		last.Content = []anthContentBlock{{Type: "text", Text: content, CacheControl: cc}}
	}
}

// anthToolDefinitions converts the tools of native tool_addition blocks. It is
// nil when tool changes are not native.
type anthToolDefinitions func([]ToolSchema) ([]anthTool, error)

// anthSystemUpdateBlocks mirrors the system branch of upstream convertMessages:
// the rendered update text, then, with native tool changes, a tool_removal
// block per removed tool that is not redefined in the same update and a
// tool_addition block carrying each added tool by value.
func anthSystemUpdateBlocks(message SystemMessage, isOAuthToken bool, convertToolDefinitions anthToolDefinitions) ([]anthContentBlock, error) {
	var blocks []anthContentBlock
	if update := RenderSystemMessageUpdate(message); update != "" {
		blocks = append(blocks, anthContentBlock{Type: "text", Text: sanitizeSurrogates(update)})
	}
	if convertToolDefinitions == nil {
		return blocks, nil
	}
	redefined := make(map[string]bool, len(message.ToolsAdded))
	for _, tool := range message.ToolsAdded {
		redefined[tool.Name] = true
	}
	for _, tool := range message.ToolsRemoved {
		// A new definition under the same name replaces the old one, so no removal is needed.
		if redefined[tool.Name] {
			continue
		}
		name := tool.Name
		if isOAuthToken {
			name = toClaudeCodeName(name)
		}
		blocks = append(blocks, anthContentBlock{Type: "tool_removal", Tool: &anthToolChange{Type: "tool_reference", Name: name}})
	}
	definitions, err := convertToolDefinitions(message.ToolsAdded)
	if err != nil {
		return nil, err
	}
	for i := range definitions {
		blocks = append(blocks, anthContentBlock{Type: "tool_addition", Tool: &anthToolChange{Type: "tool_definition", Definition: &definitions[i]}})
	}
	return blocks, nil
}

type anthConvertedMessages struct {
	messages        []anthMessage
	assistantLevels map[int]AnthropicEffort
}

// anthConvertMessages mirrors upstream convertMessages. Later system messages
// are held back and emitted directly before the next assistant message, or at
// the end: Anthropic requires tool_result blocks to follow their tool_use
// immediately, so an update between them would be rejected.
func anthConvertMessages(messages []Message, isOAuthToken, allowEmptySignature, nativeToolChanges bool) []anthMessage {
	var convertToolDefinitions anthToolDefinitions
	if nativeToolChanges {
		convertToolDefinitions = func(tools []ToolSchema) ([]anthTool, error) {
			return anthConvertTools(tools, isOAuthToken, false, false, nil, false)
		}
	}
	converted, err := anthConvertMessagesDetailed(messages, isOAuthToken, allowEmptySignature, "", convertToolDefinitions)
	if err != nil {
		return nil
	}
	return converted.messages
}

// anthConvertMessagesDetailed also records native effort for replayable assistant turns when the managed-effort provider identity matches. Empty text and signature checks use ECMAScript whitespace rules.
func anthConvertMessagesDetailed(messages []Message, isOAuthToken, allowEmptySignature bool, managedProvider string, convertToolDefinitions anthToolDefinitions) (anthConvertedMessages, error) {
	out := make([]anthMessage, 0, len(messages))
	assistantLevels := map[int]AnthropicEffort{}
	var pendingSystem []anthMessage
	for index := 0; index < len(messages); index++ {
		switch message := messages[index].(type) {
		case SystemMessage:
			blocks, err := anthSystemUpdateBlocks(message, isOAuthToken, convertToolDefinitions)
			if err != nil {
				return anthConvertedMessages{}, err
			}
			if len(blocks) > 0 {
				pendingSystem = append(pendingSystem, anthMessage{Role: "system", Content: blocks})
			}
		case UserMessage:
			switch content := message.Content.(type) {
			case UserText:
				if trimJSWhitespace(string(content)) != "" {
					out = append(out, anthMessage{Role: "user", Content: sanitizeSurrogates(string(content))})
				}
			case UserContentBlocks:
				var blocks []anthContentBlock
				for _, content := range content {
					switch content := content.(type) {
					case TextContent:
						// Pi sanitizes each user text block before its blank filter.
						if text := sanitizeSurrogates(content.Text); trimJSWhitespace(text) != "" {
							blocks = append(blocks, anthContentBlock{Type: "text", Text: text})
						}
					case ImageContent:
						blocks = append(blocks, anthImageBlock(content))
					}
				}
				if len(blocks) > 0 {
					out = append(out, anthMessage{Role: "user", Content: blocks})
				}
			}
		case AssistantMessage:
			var blocks []anthContentBlock
			for _, content := range message.Content {
				switch content := content.(type) {
				case TextContent:
					if trimJSWhitespace(content.Text) != "" {
						blocks = append(blocks, anthContentBlock{Type: "text", Text: sanitizeSurrogates(content.Text)})
					}
				case ThinkingContent:
					if content.Redacted {
						blocks = append(blocks, anthContentBlock{Type: "redacted_thinking", Data: content.ThinkingSignature})
						continue
					}
					signature := trimJSWhitespace(content.ThinkingSignature)
					if trimJSWhitespace(content.Thinking) == "" && signature == "" {
						continue
					}
					if signature != "" || allowEmptySignature {
						wireSignature := content.ThinkingSignature
						if signature == "" {
							wireSignature = ""
						}
						blocks = append(blocks, anthContentBlock{Type: "thinking", Thinking: sanitizeSurrogates(content.Thinking), Signature: wireSignature})
					} else {
						blocks = append(blocks, anthContentBlock{Type: "text", Text: sanitizeSurrogates(content.Thinking)})
					}
				case ToolCall:
					// Pi: input = block.arguments ?? {} (anthropic-messages.ts:1444), in the model's member order.
					arguments, _ := content.argumentsJSONDefaulting(false)
					name := content.Name
					if isOAuthToken {
						name = toClaudeCodeName(name)
					}
					blocks = append(blocks, anthContentBlock{Type: "tool_use", ID: content.ID, Name: name, Input: json.RawMessage(arguments)})
				}
			}
			if len(blocks) > 0 {
				// An assistant message that converts to no blocks is dropped, so the held updates wait for the next one that is sent (Pi #11091).
				out = append(out, pendingSystem...)
				pendingSystem = nil
				messageIndex := len(out)
				out = append(out, anthMessage{Role: "assistant", Content: blocks})
				if managedProvider != "" && message.API == APIAnthropicMessages && message.Provider == managedProvider && isAnthropicEffort(AnthropicEffort(message.ProviderThinkingLevel)) {
					assistantLevels[messageIndex] = AnthropicEffort(message.ProviderThinkingLevel)
				}
			}
		case ToolResultMessage:
			var results []anthContentBlock
			// Anthropic rejects error tool results that contain anything but text, so their images follow all tool results of
			// the turn, which must come first in the user message (Pi #10794, anthropic-messages.ts convertMessages).
			var errorImages []anthContentBlock
			for index < len(messages) {
				result, ok := messages[index].(ToolResultMessage)
				if !ok {
					break
				}
				isError := result.IsError
				content := result.Content
				if split := SplitErrorToolResultImages(result); split != nil {
					content = make([]ToolResultMessageContent, len(split.Content))
					for position, block := range split.Content {
						content[position] = block
					}
					errorImages = append(errorImages, anthContentBlock{Type: "text", Text: split.Caption})
					for _, image := range split.Images {
						errorImages = append(errorImages, anthImageBlock(image))
					}
				}
				results = append(results, anthContentBlock{
					Type: "tool_result", ToolUseID: result.ToolCallID,
					Content: anthToolResultContent(content), IsError: &isError,
				})
				index++
			}
			index--
			out = append(out, anthMessage{Role: "user", Content: append(results, errorImages...)})
		}
	}
	out = append(out, pendingSystem...)
	return anthConvertedMessages{messages: out, assistantLevels: assistantLevels}, nil
}

func isAnthropicEffort(value AnthropicEffort) bool {
	switch value {
	case AnthropicEffortLow, AnthropicEffortMedium, AnthropicEffortHigh, AnthropicEffortXHigh, AnthropicEffortMax:
		return true
	default:
		return false
	}
}

func insertAnthropicThinkingLevelMessages(converted anthConvertedMessages, activeEffort AnthropicEffort) []anthMessage {
	messages := make([]anthMessage, 0, len(converted.messages)+len(converted.assistantLevels)+1)
	for index, message := range converted.messages {
		if historicalEffort := converted.assistantLevels[index]; historicalEffort != "" {
			messages = append(messages, anthMessage{Role: "system", Content: []anthContentBlock{}, OutputConfig: &anthOutputConfig{Effort: historicalEffort}})
		}
		messages = append(messages, message)
	}
	return append(messages, anthMessage{Role: "system", Content: []anthContentBlock{}, OutputConfig: &anthOutputConfig{Effort: activeEffort}})
}

// stripThinkingSignatures returns a copy of msgs with every assistant thinking
// block downgraded so no thinking signature is sent to the provider: normal
// thinking becomes a text block (reasoning text preserved as context), and
// redacted thinking is dropped (it is opaque and carries only the signature).
// Used to retry a request the provider rejected with a stale thinking-block
// signature. See the D37 recovery in Stream.
func stripThinkingSignatures(messages []Message) []Message {
	out := cloneMessages(messages)
	for index, item := range out {
		message, ok := item.(AssistantMessage)
		if !ok {
			continue
		}
		content := make([]AssistantContentBlock, 0, len(message.Content))
		for _, block := range message.Content {
			thinking, ok := block.(ThinkingContent)
			if !ok {
				content = append(content, block)
				continue
			}
			if thinking.Redacted || strings.TrimSpace(thinking.Thinking) == "" {
				continue
			}
			content = append(content, TextContent{Text: thinking.Thinking})
		}
		message.Content = content
		out[index] = message
	}
	return out
}

// isThinkingSignatureError reports whether an Anthropic error body describes a
// rejected thinking-block signature (e.g. "Invalid `signature` in `thinking`
// block"). Matching on both tokens avoids firing on unrelated signature or
// thinking errors.
func isThinkingSignatureError(body []byte) bool {
	var errResp anthErrorResponse
	if json.Unmarshal(body, &errResp) != nil {
		return false
	}
	msg := strings.ToLower(errResp.Error.Message)
	return strings.Contains(msg, "signature") && strings.Contains(msg, "thinking")
}

// anthHTTPError reconstructs the Anthropic SDK's thrown status error: client.js reads the body as text, parses it with safeJSON, and
// APIError.makeMessage composes "<status> <message>" from the parsed body's message, the stringified body, or the text.
func anthHTTPError(status int, body []byte) error {
	// The stream reports the SDK error's own message, with no body appended.
	return &providerError{status: compat.Ptr(status), message: anthHTTPErrorMessage(status, body)}
}

// anthHTTPErrorMessage is the message of the SDK error anthHTTPError reconstructs.
func anthHTTPErrorMessage(status int, body []byte) string {
	var errJSON json.RawMessage
	if json.Valid(body) && jsonValueTruthy(body) {
		if canonical, err := jsonstringify.Canonicalize(body); err == nil {
			errJSON = canonical
		}
	}
	var message string
	switch errJSON {
	case nil:
		message = string(body)
	default:
		message = string(errJSON)
		var envelope map[string]json.RawMessage
		if json.Unmarshal(errJSON, &envelope) == nil {
			if inner, ok := envelope["message"]; ok && jsonValueTruthy(inner) {
				message = string(inner)
				var text string
				if json.Unmarshal(inner, &text) == nil {
					message = text
				}
			}
		}
	}
	if message == "" {
		return fmt.Sprintf("%d status code (no body)", status)
	}
	return fmt.Sprintf("%d %s", status, message)
}

// anthropicStrictUnsupportedKeywords are the keywords Anthropic strict tool use rejects with a 400 for the whole request.
// https://platform.claude.com/docs/en/build-with-claude/structured-outputs#json-schema-limitations
// upstream: packages/ai/src/api/anthropic-messages.ts:1548-1580 (ANTHROPIC_STRICT_UNSUPPORTED_KEYWORDS)
var anthropicStrictUnsupportedKeywords = []string{
	"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
	"maxItems", "uniqueItems", "minContains", "maxContains", "minProperties", "maxProperties",
}

// anthropicStrictStringFormats are the string formats strict mode accepts (ANTHROPIC_STRICT_STRING_FORMATS).
var anthropicStrictStringFormats = []string{"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"}

// anthropicStrictToolLimitsExceeded reports whether a rejected request is the APIError Pi downgrades: status 400, error type
// invalid_request_error, and an SDK message that carries one of the strict tool limit texts (isStrictToolLimitErrorMessage). It returns that message.
//
// upstream: packages/ai/src/api/anthropic-messages.ts:stream (the strict tool fallback's error test, :664-677)
func anthropicStrictToolLimitsExceeded(status int, body []byte) (string, bool) {
	if status != http.StatusBadRequest {
		return "", false
	}
	var errResp anthErrorResponse
	if json.Unmarshal(body, &errResp) != nil || errResp.Error.Type != "invalid_request_error" {
		return "", false
	}
	message := anthHTTPErrorMessage(status, body)
	return message, isStrictToolLimitErrorMessage(message)
}

// anthropicMarksPreferredStrict reports whether a converted tool is strict because its constrainedSampling prefers strict: the
// definitions that make hasPreferredStrictTools true (anthropic-messages.ts:1184-1191).
func anthropicMarksPreferredStrict(tools []ToolSchema, definitions []anthTool) bool {
	for i, definition := range definitions {
		if definition.Strict != nil && *definition.Strict && prefersJSONSchemaStrictSampling(tools[i]) {
			return true
		}
	}
	return false
}

// anthropicStrictUnsupportedKeyword reports the schema keywords Anthropic strict tool use rejects, so a "prefer" tool that uses one is sent non-strict.
// upstream: packages/ai/src/api/anthropic-messages.ts:1573-1577 (isAnthropicStrictUnsupportedKeyword)
func anthropicStrictUnsupportedKeyword(key string, value any) bool {
	if slices.Contains(anthropicStrictUnsupportedKeywords, key) {
		return true
	}
	switch key {
	case "minItems":
		// JavaScript compares the parsed JSON value: only the numbers 0 and 1 pass.
		number, ok := value.(float64)
		return !ok || (number != 0 && number != 1)
	case "format":
		format, ok := value.(string)
		return !ok || !slices.Contains(anthropicStrictStringFormats, format)
	}
	return false
}

// anthConvertTools is upstream convertTools. disablePreferredStrictTools sends every tool whose constrainedSampling prefers strict
// without strict, for the strict tool fallback (anthropic-messages.ts:1612-1627).
func anthConvertTools(tools []ToolSchema, isOAuthToken, supportsEagerToolInputStreaming, supportsStrictTools bool, cacheControl *anthCacheControl, disablePreferredStrictTools bool) ([]anthTool, error) {
	out := make([]anthTool, len(tools))
	for i, tool := range tools {
		var strict *bool
		if !disablePreferredStrictTools || !prefersJSONSchemaStrictSampling(tool) {
			var err error
			if strict, err = resolveJSONSchemaStrictSampling(tool, supportsStrictTools, anthropicStrictUnsupportedKeyword); err != nil {
				return nil, err
			}
		}
		toolParameters, err := getJSONSchemaToolParameters(tool, strict)
		if err != nil {
			return nil, err
		}
		parameters, parameterOrder := toolParameters.Schema, toolParameters.order
		schema, schemaOrder := anthInputSchema(parameters, parameterOrder, strict != nil && *strict)
		name := tool.Name
		if isOAuthToken {
			name = toClaudeCodeName(name)
		}
		out[i] = anthTool{
			Name:             name,
			Description:      tool.Description,
			Strict:           strict,
			InputSchema:      schema,
			inputSchemaOrder: schemaOrder,
		}
		if supportsEagerToolInputStreaming {
			out[i].EagerInputStream = true
		}
		if cacheControl != nil && i == len(tools)-1 {
			out[i].CacheControl = cacheControl
		}
	}
	return out, nil
}

// anthKeepsLegacySchemaOrder reports whether the object at path survives into the legacy input_schema: properties, additionalProperties and the root definitions.
func anthKeepsLegacySchemaOrder(path string) bool {
	if anthIsOrIsUnder(path, "properties") {
		return true
	}
	for _, key := range anthLegacyOptionalRootKeys {
		if anthIsOrIsUnder(path, key) {
			return true
		}
	}
	return false
}

// anthIsOrIsUnder reports whether path is the root member key or a path below it.
func anthIsOrIsUnder(path, key string) bool {
	rest, ok := strings.CutPrefix(path, "/")
	if !ok {
		return false
	}
	rest, ok = strings.CutPrefix(rest, key)
	return ok && (rest == "" || rest[0] == '/')
}

// anthInputSchema builds a tool's input_schema and its member order as convertTools does (anthropic-messages.ts:1588-1600): the legacy
// literal { type: "object", properties: schema.properties ?? {}, required: schema.required ?? [], ...$defs, ...definitions }, where
// $defs and definitions are present only when the parameters have them. A strict schema follows the literal in a spread, so the
// literal's members overwrite the parameters' in place and append the ones the parameters lack.
func anthInputSchema(parameters map[string]any, parameterOrder schemaObjectOrder, strict bool) (map[string]any, schemaObjectOrder) {
	properties, required := parameters["properties"], parameters["required"]
	if properties == nil {
		properties = map[string]any{}
	}
	if required == nil {
		required = []string{}
	}
	order := schemaObjectOrder{}
	var schema map[string]any
	if strict {
		schema = maps.Clone(parameters)
		root := orderedSchemaKeys(parameters, parameterOrder, "")
		for _, key := range anthLegacyInputSchemaOrder {
			if _, ok := parameters[key]; !ok {
				root = append(root, key)
			}
		}
		order[""] = root
	} else {
		// Shared definitions stay so property $refs resolve, and additionalProperties stays so the model knows whether extra arguments are allowed.
		// Other root keywords stay out because Anthropic rejects root
		// anyOf/oneOf/allOf with a 400 (Pi 4a6a58eb5, #9557; aa47cedce, #12100). A key the schema lacks is omitted, not written as null.
		schema = make(map[string]any, len(anthLegacyInputSchemaOrder)+len(anthLegacyOptionalRootKeys))
		root := slices.Clone(anthLegacyInputSchemaOrder)
		for _, key := range anthLegacyOptionalRootKeys {
			if definitions, ok := parameters[key]; ok {
				schema[key] = definitions
				root = append(root, key)
			}
		}
		order[""] = root
	}
	schema["type"], schema["properties"], schema["required"] = "object", properties, required
	for path, members := range parameterOrder {
		if path == "" || !strict && !anthKeepsLegacySchemaOrder(path) {
			continue
		}
		order[path] = members
	}
	return schema, order
}

// modelAllowsEmptySignature returns true when the model's compat marks empty
// thinking signatures as acceptable, so thinking blocks with an empty signature
// are preserved instead of converted to text.
// Mirrors upstream: model.compat?.allowEmptySignature === true.
func modelAllowsEmptySignature(model *Model) bool {
	return model != nil && model.ProviderMeta.Compat != nil &&
		model.ProviderMeta.Compat.AllowEmptySignature != nil && *model.ProviderMeta.Compat.AllowEmptySignature
}

// modelUsesAdaptiveThinking returns true when the model's metadata says
// it uses adaptive thinking (compat.forceAdaptiveThinking). Replaces the
// former string-based supportsAdaptiveThinking that matched model IDs.
// Mirrors upstream v0.75.5: model.compat?.forceAdaptiveThinking === true.
func modelUsesAdaptiveThinking(model *Model) bool {
	return model != nil && model.ProviderMeta.Compat != nil &&
		model.ProviderMeta.Compat.ForceAdaptiveThinking != nil && *model.ProviderMeta.Compat.ForceAdaptiveThinking
}

// mapThinkingLevelToEffort maps a ModelThinkingLevel to an Anthropic effort string
// for adaptive thinking models. Uses thinkingLevelMap when present.
// Mirrors upstream anthropic.ts mapThinkingLevelToEffort.
func mapThinkingLevelToEffort(model *Model, level ModelThinkingLevel) AnthropicEffort {
	if model.ThinkingLevelMap != nil {
		if mapped, ok := model.ThinkingLevelMap[ModelThinkingLevel(level)]; ok && mapped != nil {
			return AnthropicEffort(*mapped)
		}
	}
	switch level {
	case ThinkingMinimal, ThinkingLow:
		return AnthropicEffortLow
	case ThinkingMedium:
		return AnthropicEffortMedium
	case ThinkingHigh:
		return AnthropicEffortHigh
	default:
		return AnthropicEffortHigh
	}
}

// anthropicActiveEffort is the effort streamSimple hands buildParams for a reasoning level (mapThinkingLevelToEffort, unfiltered), and "high" when there is none, which is buildParams' default.
func anthropicActiveEffort(model *Model, level ModelThinkingLevel) AnthropicEffort {
	if level == "" || level == ThinkingOff {
		return AnthropicEffortHigh
	}
	return mapThinkingLevelToEffort(model, level)
}

// anthThinkingResult holds both the thinking config and optional output_config
// for the Anthropic request, plus an adjusted MaxTokens that accounts for
// the thinking budget. Mirrors upstream adjustMaxTokensForThinking.
type anthThinkingResult struct {
	Thinking     *anthThinking
	OutputConfig *anthOutputConfig
	MaxTokens    int  // adjusted max_tokens; 0 = no change
	floored      bool // the budget was zero and became 1024
}

// thinkingToAnthropicConfig builds the thinking field for the Anthropic request.
// Returns nil when thinking should be omitted.
// For adaptive-thinking models, returns type "adaptive"
// with effort via output_config. For older models, returns type "enabled" with
// budget_tokens. Mirrors upstream anthropic.ts buildParams thinking config.
func thinkingToAnthropicConfig(model *Model, maxTokens int, level ModelThinkingLevel, custom *ThinkingBudgets) *anthThinkingResult {
	// Explicit thinking-off (upstream thinkingEnabled === false): never clamp off
	// up to an enabled level. Reasoning models send {type:"disabled"} unless
	// thinkingLevelMap.off is explicitly null (Fable 5 rejects the disabled
	// payload); non-reasoning models and the unset level omit thinking entirely.
	// Mirrors upstream anthropic.ts:982 (#5567).
	if level == ThinkingOff {
		if model != nil && model.Capabilities.MaxThinking != "" && !anthThinkingOffIsNull(model) {
			return &anthThinkingResult{Thinking: &anthThinking{Type: "disabled"}}
		}
		return nil
	}
	if level == "" {
		return nil
	}
	// upstream: packages/ai/src/api/anthropic-messages.ts:streamSimple
	// Adaptive effort maps the requested level directly; only budget-based thinking is clamped.
	if modelUsesAdaptiveThinking(model) {
		result := &anthThinkingResult{
			Thinking: &anthThinking{Type: "adaptive", Display: "summarized"},
		}
		effort := mapThinkingLevelToEffort(model, level)
		if effort != "" {
			result.OutputConfig = &anthOutputConfig{Effort: effort}
		}
		return result
	}

	// Budget-based thinking for older models: thinkingBudgetForLevel(level, options.thinkingBudgets), where xhigh and max use the high budget.
	// upstream: packages/ai/src/api/simple-options.ts:thinkingBudgetForLevel
	// streamSimple passes options.reasoning to it as given; the caller's level is clamped to the model before it reaches the API module.
	budget := ThinkingBudgetForLevel(string(level), custom)

	// Upstream: maxTokens = min(baseMaxTokens + thinkingBudget, modelMaxTokens)
	// Then: if maxTokens <= thinkingBudget, thinkingBudget = clampThinkingBudgetToAnswerRoom(thinkingBudget, maxTokens)
	modelMax := maxTokens // fallback if no model cap
	if model != nil && model.Capabilities.MaxOutputTokens > 0 {
		modelMax = model.Capabilities.MaxOutputTokens
	}
	adjustedMax := compat.Min(maxTokens+budget, modelMax)
	if adjustedMax <= budget {
		budget = ClampThinkingBudgetToAnswerRoom(budget, adjustedMax)
	}
	// buildParams applies thinkingBudgetTokens || 1024 after simple-option lowering and the answer-room clamp: a zero budget (a configured zero included) becomes 1024 and is not lowered again by the context clamp.
	floored := budget == 0
	if floored {
		budget = 1024
	}
	return &anthThinkingResult{
		Thinking:  &anthThinking{Type: "enabled", BudgetTokens: budget, Display: "summarized"},
		MaxTokens: adjustedMax,
		floored:   floored,
	}
}

// anthThinkingOffIsNull reports whether the model's thinkingLevelMap explicitly
// maps "off" to null. Upstream uses `thinkingLevelMap?.off !== null` to gate the
// {type:"disabled"} payload; this is the inverted check (Fable 5 sets off=null
// because it rejects the disabled payload). Mirrors anthropic.ts:982.
func anthThinkingOffIsNull(model *Model) bool {
	if model == nil {
		return false
	}
	v, ok := model.ThinkingLevelMap[ThinkingOff]
	return ok && v == nil
}

// ─── Stream ──────────────────────────────────────────────────────────────────

// anthropicParams is a built request plus the inputs the D37 retry and the
// SSE parser reuse.
type anthropicParams struct {
	request             anthRequest
	conversation        []Message
	tools               []ToolSchema
	cacheControl        *anthCacheControl
	allowEmptySignature bool
	nativeToolChanges   bool
	// threadSession is the session whose requests use message threads; empty when threads don't apply.
	threadSession string
	// toolDefinitions converts tools for native tool_addition blocks; nil
	// unless nativeToolChanges.
	toolDefinitions anthToolDefinitions
	managedProvider string
	activeEffort    AnthropicEffort
	// providerThinkingLevel is the effort of the final effort marker, recorded on the reply so later requests can replay it: the active effort of a
	// managed-effort model unless thinking is disabled, and empty otherwise (buildParams' providerThinkingLevel).
	providerThinkingLevel AnthropicEffort
	// effortMarkers reports that the request sends the mid-conversation output_config markers of activeEffort.
	effortMarkers bool
	// disablePreferredStrictTools sends every "prefer" tool without strict: the request the strict tool fallback sends again.
	disablePreferredStrictTools bool
	// preferredStrict records that a tool conversion of this request, the request tools or a tool_addition block's, sent a "prefer" tool strict
	// (hasPreferredStrictTools). It is shared by the copies of params.
	preferredStrict *bool
}

// convertToolDefinitions is buildParams' convertToolDefinitions (anthropic-messages.ts:1175-1193): convertTools, recording a strict "prefer" tool.
func (params anthropicParams) convertToolDefinitions(tools []ToolSchema, isOAuthToken, supportsEager, supportsStrict bool, cacheControl *anthCacheControl) ([]anthTool, error) {
	definitions, err := anthConvertTools(tools, isOAuthToken, supportsEager, supportsStrict, cacheControl, params.disablePreferredStrictTools)
	if err != nil {
		return nil, err
	}
	if params.preferredStrict != nil && anthropicMarksPreferredStrict(tools, definitions) {
		*params.preferredStrict = true
	}
	return definitions, nil
}

func (params anthropicParams) convertMessages(messages []Message, isOAuthToken bool) ([]anthMessage, error) {
	converted, err := anthConvertMessagesDetailed(messages, isOAuthToken, params.allowEmptySignature, params.managedProvider, params.toolDefinitions)
	if err != nil {
		return nil, err
	}
	applyConversationCacheControl(converted.messages, params.cacheControl)
	if params.effortMarkers {
		return insertAnthropicThinkingLevelMessages(converted, params.activeEffort), nil
	}
	return converted.messages, nil
}

// Stream retains the assistant identity and active effort when request preparation fails, and terminates with an error event before generation starts. The request, its response and the body read run behind the returned stream, as upstream's async IIFE does; only the synchronous prefix of that IIFE runs before Stream returns.
func (p *anthropicProvider) Stream(ctx context.Context, transcript TranscriptContext, opts StreamOptions) (*AssistantMessageEventStream, error) {
	ctx = withProviderRequestOptions(ctx, opts)
	// pig divergence (D48): the agent loop asks for the tool-flow repair.
	if opts.RepairToolFlow {
		transcript = transcript.withRepairedToolFlow()
	}
	if err := validateProviderRequest(ctx, transcript); err != nil {
		return nil, fmt.Errorf("anthropic: invalid transcript: %w", err)
	}
	model := p.resolveModel()
	// upstream: packages/ai/src/api/anthropic-messages.ts:stream
	builder := newObservedProviderBuilder(ctx, outputAPI(p.cfg.ModelMetadata, APIAnthropicMessages), p.cfg.ProviderID, p.cfg.Model)
	builder.causeDetail = true
	builder.modelCost = opts.ModelCost
	builder.setProviderEventObserver(opts, model)
	// buildParams records the effort of the final effort marker on the reply once it has built the request (anthropic-messages.ts:647), so a failure
	// before that leaves no providerThinkingLevel.
	recordLevel := func(level AnthropicEffort) { builder.setResponseMetadata("", "", "", string(level), nil) }
	request, err := p.prepareStream(ctx, transcript, opts, model, recordLevel)
	if err != nil {
		reason := StopReasonError
		if ctx.Err() != nil {
			reason = StopReasonAborted
		}
		builder.fail(reason, err)
		return builder.stream, nil
	}
	requestContext, abort := context.WithCancel(ctx)
	builder.abort = abort
	//portlint:allow asyncorder Pi's stream() starts a detached async IIFE and returns the stream (anthropic-messages.ts:820, :1178); the stream owns this goroutine, which sends the request and runs the body pipeline as a turn of the stream's continuation executor (responseTurn in streamResponse), the ordering point with the consumer; TestAnthropicMicrotaskTrace holds each delivery's macrotask and microtask position to Pi's
	go builder.runResponse(func() error { return p.streamResponse(ctx, requestContext, request, opts, model, builder) })
	return builder.stream, nil
}

// anthropicStreamRequest is everything the request needs after upstream's synchronous prefix: it can be sent again after a rejected thinking signature.
type anthropicStreamRequest struct {
	baseURL string
	client  anthropicClient
	params  anthropicParams
	// first is the request prepared synchronously, including the caller's payload hook.
	first *anthropicOutgoing
	// withoutStrict prepares the request again with every "prefer" tool sent non-strict; nil when no "prefer" tool was sent strict.
	withoutStrict func() (*anthropicOutgoing, error)
}

// anthropicOutgoing is a prepared request: the HTTP form that the provider's own client sends, and the body and betas an injected AnthropicClient receives.
type anthropicOutgoing struct {
	http   *http.Request
	body   *requestBody
	betas  *string
	params anthropicParamHeaders
	// thread is the message-threads request this request is, nil when it is sent without a thread.
	thread *anthThreadRequest
}

func (p *anthropicProvider) prepareStream(ctx context.Context, transcript TranscriptContext, opts StreamOptions, model *Model, recordLevel func(AnthropicEffort)) (*anthropicStreamRequest, error) {
	// An injected client owns its endpoint and credentials (anthropic-messages.ts:607-609).
	var baseURL, apiKey string
	if opts.AnthropicClient == nil {
		var err error
		if baseURL, apiKey, err = p.resolveEndpoint(ctx); err != nil {
			return nil, err
		}
	}
	requestEnv := mergeProviderEnv(p.cfg.Env, opts.Env)
	modelHeaders := anthropicHeadersFromMap(p.cfg.ExtraHeaders)
	// Upstream Models.applyAuth passes resolved auth headers, then model
	// headers, then request headers as the request's options.headers. The
	// auth resolver owns ANTHROPIC_AUTH_TOKEN: the API implementation never reads it
	// (anthropic-messages.ts:331-341, 614-615), so a direct stream carries only what the caller passes.
	optionsHeaders := mergeAnthropicHeaders(modelHeaders, anthropicHeadersFromProviderHeaders(opts.Headers))
	var dynamicHeaders anthropicHeaders
	if p.cfg.UseBearerAuth && p.cfg.DynamicHeaders != nil {
		dynamicHeaders = anthropicHeadersFromMap(p.cfg.DynamicHeaders(transcript, opts))
	}
	// upstream: packages/ai/src/api/anthropic-messages.ts:607-609 (options.client skips client construction, federation and auth assertion; isOAuth is false) and :614-615 (getAnthropicFederation, assertRequestAuth)
	var lease *anthropicFederationLease
	var client anthropicClient
	if opts.AnthropicClient != nil {
		client = anthropicClient{injected: opts.AnthropicClient}
	} else {
		if federation := getAnthropicFederation(p.cfg.ProviderID, apiKey, optionsHeaders, requestEnv); federation != nil {
			lease = acquireAnthropicFederationClient(baseURL, *federation, opts.Fetch)
		} else if !anthropicHasRequestAuth(apiKey, optionsHeaders) {
			return nil, fmt.Errorf("No API key for provider: %s", p.cfg.ProviderID)
		}
		client = p.createClient(apiKey, opts.Identity, optionsHeaders, dynamicHeaders, p.sessionAffinityHeaders(opts.SessionID, resolveAnthropicCacheRetention(opts.CacheRetention, requestEnv)), lease)
	}
	// anthropic-messages.ts:647 options?.signal?.throwIfAborted() at the top of the request loop, after the client and auth checks: an
	// aborted request ends with the signal's reason ("This operation was aborted" for a plain abort()), not retryProviderRequest's.
	if ctx.Err() != nil {
		lease.release()
		return nil, AbortReason(ctx)
	}
	params, err := p.buildParams(model, transcript, client.isOAuthToken, modelHeaders, optionsHeaders, opts, requestEnv, hasExceededStrictToolLimits(opts.SessionID))
	if err != nil {
		lease.release()
		return nil, fmt.Errorf("anthropic: build params: %w", err)
	}
	recordLevel(params.providerThinkingLevel)
	prepared := &anthropicStreamRequest{baseURL: baseURL, client: client, params: params}
	prepared.first, err = p.prepareParams(ctx, baseURL, client, params, model, opts)
	if err != nil {
		lease.release()
		return nil, err
	}
	if *params.preferredStrict {
		// upstream: anthropic-messages.ts:stream (buildParams with disablePreferredStrictTools in the request loop, :644-689)
		prepared.withoutStrict = func() (*anthropicOutgoing, error) {
			retryParams, err := p.buildParams(model, transcript, client.isOAuthToken, modelHeaders, optionsHeaders, opts, requestEnv, true)
			if err != nil {
				return nil, err
			}
			recordLevel(retryParams.providerThinkingLevel)
			prepared.params = retryParams
			return p.prepareParams(ctx, baseURL, client, retryParams, model, opts)
		}
	}
	return prepared, nil
}

// send authorizes a prepared request with the federated token when the client has one, sends it, and invalidates the token on a 401.
func (p *anthropicProvider) send(ctx, requestContext context.Context, client anthropicClient, outgoing *anthropicOutgoing, opts StreamOptions) (*http.Response, error) {
	httpRequest := outgoing.http.WithContext(requestContext)
	if client.injected != nil {
		// upstream: anthropic-messages.ts:650-658 retryProviderRequest around client.beta.messages.create(params, requestOptions).asResponse()
		var onErrResp func(ProviderResponse) error
		if onResp := opts.OnResponse; onResp != nil {
			responseModel := providerEventModel(p.cfg.ModelMetadata, APIAnthropicMessages, p.cfg.ProviderID, p.cfg.Model)
			onErrResp = func(r ProviderResponse) error { return onResp(ctx, r, responseModel) }
		}
		return RetryProviderRequest(requestContext, func() (*http.Response, error) {
			return client.injected.CreateMessage(requestContext, AnthropicCreateParams{Body: outgoing.body.Bytes(), Betas: outgoing.betas, UserProfileID: outgoing.params.userProfileID, WorkspaceID: outgoing.params.workspaceID}, AnthropicRequestOptions{TimeoutMs: opts.TimeoutMs})
		}, ProviderRetryOptions{MaxRetries: opts.MaxRetries, MaxRetryDelayMs: opts.MaxRetryDelayMs, OnErrorResponse: onErrResp})
	}
	if client.federation != nil {
		if err := client.federation.authorize(requestContext, httpRequest); err != nil {
			return nil, err
		}
	}
	if onResp := opts.OnResponse; onResp != nil {
		responseModel := providerEventModel(p.cfg.ModelMetadata, APIAnthropicMessages, p.cfg.ProviderID, p.cfg.Model)
		httpRequest = httpRequest.WithContext(withRetryErrorResponse(httpRequest.Context(), func(r *http.Response) error {
			return onResp(ctx, ProviderResponse{Status: r.StatusCode, Headers: headersToRecord(r.Header)}, responseModel)
		}))
	}
	resp, err := p.do(ctx, httpRequest, opts)
	if err == nil {
		client.federation.invalidateAfter401(resp.StatusCode)
	}
	return resp, err
}

// streamResponse sends the request, handles a non-success status, and runs the body pipeline on the provider's executor turn. The request context is canceled with the caller's and when the pipeline ends.
func (p *anthropicProvider) streamResponse(ctx, requestContext context.Context, request *anthropicStreamRequest, opts StreamOptions, model *Model, builder *assistantStreamBuilder) error {
	defer request.client.federation.release()
	resp, thread, err := p.sendThreaded(ctx, requestContext, request, request.first, opts, builder.partial)
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		if obsErr := observeProviderResponse(ctx, opts, resp, model); obsErr != nil {
			_ = resp.Body.Close()
			return obsErr
		}
		b, _ := readWebText(resp.Body)
		_ = resp.Body.Close()
		// pig divergence (D37): retry once without rejected thinking signatures.
		var retry *anthropicOutgoing
		strictLimitMessage, strictLimitsExceeded := anthropicStrictToolLimitsExceeded(resp.StatusCode, b)
		switch {
		case request.withoutStrict != nil && strictLimitsExceeded && ctx.Err() == nil:
			// upstream: anthropic-messages.ts:stream (a rejected strict tool set is sent once more with "prefer" tools non-strict, :664-689)
			AppendAssistantMessageDiagnostic(builder.partial, AssistantMessageDiagnostic{
				Type:      "anthropic_strict_tools_fallback",
				Timestamp: time.Now().UnixMilli(), //portlint:allow clock anthropic-messages.ts:684 `timestamp: Date.now()`; the package's clock seams belong to OAuth and backoff structs, not to diagnostics
				Error:     &DiagnosticErrorInfo{Message: strictLimitMessage},
				Details:   map[string]any{"reason": "strict_tool_limits_exceeded"},
			})
			markStrictToolLimitsExceeded(opts.SessionID)
			retry, err = request.withoutStrict()
		case resp.StatusCode == http.StatusBadRequest && isThinkingSignatureError(b):
			request.params.request.Messages, err = request.params.convertMessages(stripThinkingSignatures(request.params.conversation), request.client.isOAuthToken)
			if err != nil {
				return err
			}
			retry, err = p.prepareParams(ctx, request.baseURL, request.client, request.params, model, opts)
		default:
			noteFailureResponse(ctx, resp)
			return anthHTTPError(resp.StatusCode, b)
		}
		if err != nil {
			return err
		}
		resp, thread, err = p.sendThreaded(ctx, requestContext, request, retry, opts, builder.partial)
		if err != nil {
			return err
		}
		if resp.StatusCode != http.StatusOK {
			if obsErr := observeProviderResponse(ctx, opts, resp, model); obsErr != nil {
				_ = resp.Body.Close()
				return obsErr
			}
			b2, _ := readWebText(resp.Body)
			_ = resp.Body.Close()
			noteFailureResponse(ctx, resp)
			return anthHTTPError(resp.StatusCode, b2)
		}
	}
	defer func() { _ = resp.Body.Close() }()
	// Go 1.20 port: the native body reader suspends on iter.Pull runtime
	// coroutines, which the goroutine-based Go 1.20 shim cannot reproduce
	// without deadlocking. Read and parse the body synchronously in the turn,
	// as the OpenAI completions path does.
	builder.managed = false
	builder.stream.executor = nil
	return builder.responseTurn(func() error {
		if err := observeProviderResponse(ctx, opts, resp, model); err != nil { // anthropic-messages.ts:595
			return err
		}
		body := io.Reader(resp.Body)
		p.parseAnthropicSSE(ctx, body, builder, anthropicStreamNames{isOAuthToken: request.client.isOAuthToken, currentTools: request.params.tools, replied: func(output *AssistantMessage) {
			if thread != nil {
				p.recordThreadReply(model, thread, request.params, request.client.isOAuthToken, output)
			}
		}})
		return nil
	})
}

// anthropicThinkingDisplay defaults to "summarized" like options?.thinkingDisplay ?? "summarized" (anthropic-messages.ts:1238,1246).
func anthropicThinkingDisplay(opts StreamOptions) AnthropicThinkingDisplay {
	if opts.ThinkingDisplay == "" {
		return AnthropicThinkingDisplaySummarized
	}
	return opts.ThinkingDisplay
}

func anthropicProviderEffort(model *Model, opts StreamOptions) AnthropicEffort {
	if !anthropicCompatFlag(model, func(c *ModelCompat) *bool { return c.SupportsMidConvoEffort }) {
		return ""
	}
	if opts.Effort != "" {
		return opts.Effort
	}
	// streamSimple derives the effort from its reasoning level only for a forceAdaptiveThinking model; any other request leaves it unset, so buildParams uses "high".
	if !modelUsesAdaptiveThinking(model) {
		return AnthropicEffortHigh
	}
	return anthropicActiveEffort(model, ModelThinkingLevel(opts.Thinking))
}

func (p *anthropicProvider) resolveModel() *Model {
	model := &Model{ID: p.cfg.Model}
	// upstream: packages/ai/src/api/anthropic-messages.ts:buildParams
	if p.cfg.ModelMetadata != nil {
		model = compat.Ptr(*p.cfg.ModelMetadata)
	} else if generated, ok := LookupModel(p.ID() + "/" + p.cfg.Model); ok {
		model = generated.ToModel()
	}
	// Configured model compat is already merged by the model runtime and takes precedence over the generated catalog.
	if p.cfg.Compat != nil {
		model.ProviderMeta.Compat = p.cfg.Compat
	}
	model.ProviderMeta.ProviderID = p.cfg.ProviderID
	model.ProviderMeta.API = APIAnthropicMessages
	return model
}

// fallbackUsageCost prices a response served by an allowed fallback model at
// that model's rates. Mirrors the usageModel choice in upstream
// anthropic-messages.ts message_start handling.
func (p *anthropicProvider) fallbackUsageCost(cost ModelCost, responseModel string) ModelCost {
	if responseModel == "" {
		return cost
	}
	compat := p.resolveModel().ProviderMeta.Compat
	if compat == nil {
		return cost
	}
	for _, fallback := range compat.AllowedFallbackModels {
		if fallback.Provider == p.cfg.ProviderID && fallback.Model == responseModel {
			return fallback.Cost
		}
	}
	return cost
}

// resolveEndpoint resolves the dynamic base URL and API key once per Stream;
// only the request body changes across the D37 retry.
func (p *anthropicProvider) resolveEndpoint(ctx context.Context) (string, string, error) {
	baseURL := p.cfg.BaseURL
	if p.cfg.GetBaseURL != nil {
		u, err := p.cfg.GetBaseURL(ctx)
		if err != nil {
			return "", "", fmt.Errorf(p.cfg.ProviderID+": GetBaseURL: %w", err)
		}
		if u != "" {
			baseURL = u
		}
	}
	apiKey := p.cfg.APIKey
	if p.cfg.GetAPIKey != nil {
		k, err := p.cfg.GetAPIKey(ctx)
		if err != nil {
			return "", "", fmt.Errorf(p.cfg.ProviderID+": GetAPIKey: %w", err)
		}
		apiKey = k
	}
	return baseURL, apiKey, nil
}

// sessionAffinityHeaders returns the session affinity header for providers that
// accept one while prompt caching is enabled.
func (p *anthropicProvider) sessionAffinityHeaders(sessionID string, retention CacheRetention) anthropicHeaders {
	var headers anthropicHeaders
	if sessionID == "" || retention == CacheRetentionNone {
		return headers
	}
	// upstream: packages/ai/src/api/anthropic-messages.ts:getAnthropicCompat
	isOpenRouter := p.cfg.ProviderID == "openrouter" || strings.Contains(p.cfg.BaseURL, "openrouter.ai")
	sendSessionAffinity := isOpenRouter
	format := SessionAffinityFormat("")
	if isOpenRouter {
		format = SessionAffinityOpenRouter
	}
	if compat := p.cfg.Compat; compat != nil {
		if compat.SendSessionAffinityHeaders != nil {
			sendSessionAffinity = *compat.SendSessionAffinityHeaders
		}
		if compat.SessionAffinityFormat != "" {
			format = compat.SessionAffinityFormat
		}
	}
	if sendSessionAffinity {
		header := "x-session-affinity"
		if format == SessionAffinityOpenRouter {
			header = "x-session-id"
		}
		headers.set(header, sessionID)
	}
	return headers
}

// resolveAnthropicCacheRetention gives explicit request choices precedence; only env=long changes the short default.
func resolveAnthropicCacheRetention(retention CacheRetention, env ProviderEnv) CacheRetention {
	if retention != "" {
		return retention
	}
	if getProviderEnvValue("PI_CACHE_RETENTION", env) == "long" {
		return CacheRetentionLong
	}
	return CacheRetentionShort
}

// cacheControl applies the resolved retention to system, tool, and conversation breakpoints.
func (p *anthropicProvider) cacheControl(retention CacheRetention) *anthCacheControl {
	if retention == CacheRetentionNone {
		return nil
	}
	cc := &anthCacheControl{Type: "ephemeral"}
	supportsLong := true
	if compat := p.cfg.Compat; compat != nil && compat.SupportsLongCacheRetention != nil {
		supportsLong = *compat.SupportsLongCacheRetention
	}
	if retention == CacheRetentionLong && supportsLong {
		cc.TTL = "1h"
	}
	return cc
}

func (p *anthropicProvider) supportsEagerToolInputStreaming() bool {
	if compat := p.cfg.Compat; compat != nil && compat.SupportsEagerToolInputStreaming != nil {
		return *compat.SupportsEagerToolInputStreaming
	}
	return true
}

// anthSystemBlocks mirrors upstream buildParams system: an OAuth-token request
// leads with the Claude Code identity block, and every block carries the cache
// breakpoint.
func anthSystemBlocks(systemPrompt string, isOAuthToken bool, cc *anthCacheControl) []anthSystemBlock {
	var blocks []anthSystemBlock
	if isOAuthToken {
		blocks = append(blocks, anthSystemBlock{Type: "text", Text: claudeCodeSystemPrompt, CacheControl: cc})
	}
	if systemPrompt != "" {
		blocks = append(blocks, anthSystemBlock{Type: "text", Text: sanitizeSurrogates(systemPrompt), CacheControl: cc})
	}
	return blocks
}

// supportsMessageThreads reports whether the endpoint supports message threads. Gateways that drop unknown request fields would silently turn a
// continue into a request without the earlier conversation, so the default is limited to Anthropic's own endpoint, whatever the provider id (anthropic-messages.ts
// getAnthropicCompat). Widen or remove this restriction once proxies generally forward the thread field.
func (p *anthropicProvider) supportsMessageThreads(model *Model) bool {
	if compat := model.ProviderMeta.Compat; compat != nil && compat.SupportsMessageThreads != nil {
		return *compat.SupportsMessageThreads
	}
	return strings.Contains(p.cfg.BaseURL, "api.anthropic.com")
}

// anthropicCompatFlag reads an opt-in model compat flag (default false).
func anthropicCompatFlag(model *Model, flag func(*ModelCompat) *bool) bool {
	if compat := model.ProviderMeta.Compat; compat != nil {
		if value := flag(compat); value != nil {
			return *value
		}
	}
	return false
}

// anthropicRequestTools mirrors the tools branch of upstream buildParams. With
// native tool changes, the initial tools stay active with the cache breakpoint
// on the last one, then the deferred placeholder, then every later declaration
// deferred; removed tools stay declared, so the list only grows. Otherwise the
// current tool list is sent.
func anthropicRequestTools(params anthropicParams, initialTools []ToolSchema, isOAuthToken, supportsEager, supportsStrict bool, cacheControl *anthCacheControl) ([]anthTool, error) {
	if !params.nativeToolChanges {
		if len(params.tools) == 0 {
			return nil, nil
		}
		return params.convertToolDefinitions(params.tools, isOAuthToken, supportsEager, supportsStrict, cacheControl)
	}
	// Initial tools stay active with the cache breakpoint on the last one,
	// followed by the placeholder. The list never changes afterwards: later
	// tools are defined by value in tool_addition blocks and withdrawn by
	// tool_removal, so the cached prefix survives every tool change.
	tools, err := params.convertToolDefinitions(initialTools, isOAuthToken, supportsEager, supportsStrict, cacheControl)
	if err != nil {
		return nil, err
	}
	return append(tools, deferredToolPlaceholder()), nil
}

// buildParams mirrors upstream buildParams for the request fields PiG sends. disablePreferredStrictTools is upstream's parameter of that name.
func (p *anthropicProvider) buildParams(model *Model, transcript TranscriptContext, isOAuthToken bool, modelHeaders, optionsHeaders anthropicHeaders, opts StreamOptions, env ProviderEnv, disablePreferredStrictTools bool) (anthropicParams, error) {
	supportsMidConversation := anthropicCompatFlag(model, func(c *ModelCompat) *bool { return c.SupportsMidConvoSystemMessages })
	// upstream: packages/ai/src/api/anthropic-messages.ts:buildParams
	resolved := resolvedMessages(transcript, supportsMidConversation)
	messages := TransformMessages(resolved, model, func(id string, _ *Model, _ AssistantMessage) string {
		return normalizeAnthropicToolCallID(id)
	})
	afterInitial := messages
	systemPrompt := ""
	var initialTools []ToolSchema
	// The initial system message is the transcript's first message as given, not as transformMessages leaves it (it drops an errored or aborted assistant turn ahead of a mid-conversation system message); one message is sliced off the transformed list when there is one.
	if initialSystem := borrowedInitialSystemMessage(resolved); initialSystem != nil {
		systemPrompt = GetCurrentSystemPrompt([]Message{*initialSystem})
		initialTools = initialSystem.ToolsAdded
		afterInitial = afterInitial[compat.Min(1, len(afterInitial)):]
	}
	// Native tool changes keep the request-level tool list fixed and define
	// every later tool by value in a tool_addition block, which also expresses
	// same-name redefinitions. Anthropic rejects a tool list where every tool is
	// deferred, so an initial active tool must anchor the placeholder.
	params := anthropicParams{
		conversation:        afterInitial,
		tools:               borrowedCurrentTools(messages),
		cacheControl:        p.cacheControl(resolveAnthropicCacheRetention(opts.CacheRetention, env)),
		allowEmptySignature: modelAllowsEmptySignature(model),
		nativeToolChanges: supportsMidConversation &&
			anthropicCompatFlag(model, func(c *ModelCompat) *bool { return c.SupportsMidConvoToolChanges }) &&
			len(initialTools) > 0,
	}
	params.disablePreferredStrictTools, params.preferredStrict = disablePreferredStrictTools, new(bool)
	if opts.SessionID != "" && resolveAnthropicCacheRetention(opts.CacheRetention, env) != CacheRetentionNone && p.supportsMessageThreads(model) {
		params.threadSession = opts.SessionID
	}
	params.activeEffort = anthropicProviderEffort(model, opts)
	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		if model.Capabilities.MaxOutputTokens > 0 {
			maxTokens = model.Capabilities.MaxOutputTokens
		} else {
			maxTokens = 8192
		}
	}
	supportsEager := p.supportsEagerToolInputStreaming()
	supportsStrictTools := anthropicCompatFlag(model, func(c *ModelCompat) *bool { return c.SupportsStrictTools })
	if params.nativeToolChanges {
		params.toolDefinitions = func(tools []ToolSchema) ([]anthTool, error) {
			return params.convertToolDefinitions(tools, isOAuthToken, supportsEager, supportsStrictTools, nil)
		}
	}
	thinkingEnabled := opts.Thinking != ""
	if opts.ThinkingEnabled != nil {
		thinkingEnabled = *opts.ThinkingEnabled
	}
	// Effort cannot change between messages while thinking is disabled, so "off" sends no effort markers (anthropic-messages.ts:1201-1203). Off is
	// explicit: `options?.thinkingEnabled === false`, or the "off" level of streamSimple; an unset level is neither.
	explicitOff := opts.ThinkingEnabled != nil && !*opts.ThinkingEnabled || opts.ThinkingEnabled == nil && ModelThinkingLevel(opts.Thinking) == ThinkingOff
	thinkingDisabled := model.ProviderMeta.Reasoning && explicitOff && !anthThinkingOffIsNull(model)
	effortMessages := params.activeEffort != "" && !thinkingDisabled
	if effortMessages {
		params.managedProvider = p.cfg.ProviderID
		params.providerThinkingLevel = params.activeEffort
	}
	var allowedFallbackModels []AnthropicAllowedFallbackModel
	if compat := model.ProviderMeta.Compat; compat != nil {
		allowedFallbackModels = compat.AllowedFallbackModels
	}
	betas := getBetaFeatures(modelHeaders, optionsHeaders, anthropicBetaInputs{
		isOAuthToken:                    isOAuthToken,
		hasTools:                        len(params.tools) > 0,
		supportsEagerToolInputStreaming: supportsEager,
		reasoning:                       model.ProviderMeta.Reasoning,
		thinkingEnabled:                 thinkingEnabled,
		interleavedThinking:             opts.InterleavedThinking == nil || *opts.InterleavedThinking,
		forceAdaptiveThinking:           modelUsesAdaptiveThinking(model),
		hasFallbacks:                    len(allowedFallbackModels) > 0,
		supportsMidConvoEffort:          params.activeEffort != "",
		nativeToolChanges:               params.nativeToolChanges,
		messageThreads:                  params.threadSession != "",
	})
	// pig divergence (D130): Pi #10759. An explicit anthropic-beta header can drop the managed-effort betas, so each managed body field is sent only with its beta: the mid-conversation output_config markers with mid-conversation-output-config-2026-07-01 and block_binding with thinking-binding-controls-2026-08-01 (applySampling). Pi sends both regardless and the API rejects the request with 400.
	params.effortMarkers = effortMessages && slices.Contains(betas, midConversationEffortBeta)
	conversation, err := params.convertMessages(params.conversation, isOAuthToken)
	if err != nil {
		return anthropicParams{}, err
	}
	req := anthRequest{
		Model:     p.cfg.Model,
		Messages:  conversation,
		MaxTokens: maxTokens,
		Stream:    true,
		Betas:     betas,
		System:    anthSystemBlocks(systemPrompt, isOAuthToken, params.cacheControl),
	}
	if len(allowedFallbackModels) > 0 {
		req.Fallbacks = make([]anthFallback, len(allowedFallbackModels))
		for i, fallback := range allowedFallbackModels {
			req.Fallbacks[i].Model = fallback.Model
		}
	}
	var toolCacheControl *anthCacheControl
	if compat := p.cfg.Compat; compat == nil || compat.SupportsCacheControlOnTools == nil || *compat.SupportsCacheControlOnTools {
		toolCacheControl = params.cacheControl
	}
	req.Tools, err = anthropicRequestTools(params, initialTools, isOAuthToken, supportsEager, supportsStrictTools, toolCacheControl)
	if err != nil {
		return anthropicParams{}, err
	}
	if toolChoice, ok := toolChoiceName(opts.ToolChoice); ok {
		// anthropic-messages.ts:1273 `if (options?.toolChoice)`: an empty string is falsy.
		if toolChoice != "" {
			req.ToolChoice = map[string]any{"type": toolChoice}
		}
	} else if opts.ToolChoice != nil {
		req.ToolChoice = opts.ToolChoice
	}
	if userID, ok := opts.Metadata["user_id"].(string); ok {
		req.Metadata = &anthMetadata{UserID: userID}
	}
	p.applySampling(&req, model, transcript, maxTokens, thinkingEnabled, ModelThinkingLevel(opts.Thinking), opts.ThinkingBudgets, opts.Temperature, opts.TemperatureSet || opts.Temperature != 0, params.activeEffort, params.effortMarkers, thinkingDisabled, anthropicThinkingDisplay(opts))
	if opts.ThinkingEnabled != nil && model.ProviderMeta.Reasoning && params.activeEffort == "" {
		req.Thinking, req.OutputConfig, req.MaxTokens = nil, nil, maxTokens
		if *opts.ThinkingEnabled {
			if modelUsesAdaptiveThinking(model) {
				req.Thinking = &anthThinking{Type: "adaptive", Display: string(anthropicThinkingDisplay(opts))}
				if opts.Effort != "" {
					req.OutputConfig = &anthOutputConfig{Effort: opts.Effort}
				}
			} else {
				budget := 1024
				if opts.ThinkingBudgetTokens != nil && *opts.ThinkingBudgetTokens != 0 {
					budget = *opts.ThinkingBudgetTokens
				}
				req.Thinking = &anthThinking{Type: "enabled", BudgetTokens: budget, Display: string(anthropicThinkingDisplay(opts))}
			}
		} else if !anthThinkingOffIsNull(model) {
			req.Thinking = &anthThinking{Type: "disabled"}
		}
	}
	params.request = req
	return params, nil
}

// applySampling sets thinking, output_config, the thinking-adjusted
// max_tokens, and temperature.
func (p *anthropicProvider) applySampling(req *anthRequest, model *Model, transcript TranscriptContext, maxTokens int, thinkingEnabled bool, level ModelThinkingLevel, budgets *ThinkingBudgets, temperature float64, temperatureSet bool, managedEffort AnthropicEffort, effortMarkers, thinkingDisabled bool, display AnthropicThinkingDisplay) {
	if managedEffort != "" {
		if thinkingDisabled {
			// No effort is sent, so the model default applies. Anthropic rejects block_binding with disabled thinking.
			req.Thinking = &anthThinking{Type: "disabled"}
		} else {
			req.Thinking = &anthThinking{Type: "adaptive", Display: string(display)}
			// pig divergence (D130): block_binding goes only with its beta, and without the mid-conversation markers the active effort is the top-level effort.
			if slices.Contains(req.Betas, thinkingBindingControlsBeta) {
				req.Thinking.BlockBinding = &anthBlockBinding{PrefixMismatchBehavior: "drop_block"}
			}
			// upstream: anthropic-messages.ts buildParams (Pi e3bc05e87). Effort markers set the level for every reply, and the top-level effort is part of the cached prompt, so it stays fixed. It is "low" because organizations can cap effort and reject requests containing any level above the cap.
			req.OutputConfig = &anthOutputConfig{Effort: "low"}
			if !effortMarkers {
				req.OutputConfig.Effort = managedEffort
			}
		}
		// streamSimple adjusts max_tokens for a budget-based level whatever buildParams then sends as thinking, and a managed request carries no temperature.
		if result := thinkingToAnthropicConfig(model, maxTokens, level, budgets); result != nil && result.MaxTokens > 0 {
			req.MaxTokens = ClampMaxTokensToContext(model, transcript, result.MaxTokens)
		}
		return
	}
	if thinkingResult := thinkingToAnthropicConfig(model, maxTokens, level, budgets); thinkingResult != nil {
		// buildParams adds thinking and output_config only for a reasoning model; streamSimple's max_tokens adjustment does not depend on it.
		if model.ProviderMeta.Reasoning {
			req.Thinking = thinkingResult.Thinking
			req.OutputConfig = thinkingResult.OutputConfig
		}
		// Budget-based thinking may adjust max_tokens upward to
		// accommodate the budget (upstream adjustMaxTokensForThinking).
		if thinkingResult.MaxTokens > 0 {
			// streamSimple: maxTokens = clampMaxTokensToContext(...); budget = min(adjusted.thinkingBudget, max(0, maxTokens - 1024)).
			adjusted := ClampMaxTokensToContext(model, transcript, thinkingResult.MaxTokens)
			req.MaxTokens = adjusted
			if req.Thinking != nil && req.Thinking.Type == "enabled" && !thinkingResult.floored {
				// buildParams: `options.thinkingBudgetTokens || 1024`
				budget := compat.Min(req.Thinking.BudgetTokens, compat.Max(0, adjusted-1024))
				if budget == 0 {
					budget = 1024
				}
				req.Thinking.BudgetTokens = budget
			}
		}
	}
	// Temperature: upstream sets it only when thinking is NOT enabled (off or
	// unset) and the model supports it: independent of the thinking field, so an
	// off request can carry both temperature and thinking:{type:"disabled"}.
	// Temperature is incompatible with extended thinking and unsupported on
	// some models (e.g. Claude Opus 4.7+).
	if thinkingEnabled || !temperatureSet {
		return
	}
	if compat := model.ProviderMeta.Compat; compat != nil && compat.SupportsTemperature != nil && !*compat.SupportsTemperature {
		return
	}
	req.Temperature = compat.Ptr(temperature)
}

// prepareRequest runs OnPayload with the selected model and current request, then builds the streaming POST. Upstream calls the payload hook synchronously, before its first await.
func (p *anthropicProvider) prepareRequest(ctx context.Context, baseURL string, client anthropicClient, req anthRequest, model *Model, opts StreamOptions) (*anthropicOutgoing, error) {
	payload, err := runAnthropicPayloadHook(req, model, opts)
	if err != nil {
		return nil, err
	}
	return p.outgoing(ctx, baseURL, client, payload, opts, false)
}

// prepareParams prepares the built request like prepareRequest, as a message-threads request when the session uses threads: the hook runs once
// on the full request, and the thread request is derived from what it left.
func (p *anthropicProvider) prepareParams(ctx context.Context, baseURL string, client anthropicClient, params anthropicParams, model *Model, opts StreamOptions) (*anthropicOutgoing, error) {
	payload, err := runAnthropicPayloadHook(params.request, model, opts)
	if err != nil {
		return nil, err
	}
	if params.threadSession == "" || opts.DisableContinuation {
		return p.outgoing(ctx, baseURL, client, payload, opts, false)
	}
	thread, err := p.prepareThread(params.threadSession, payload)
	if err != nil {
		return nil, err
	}
	if thread == nil {
		return p.outgoing(ctx, baseURL, client, payload, opts, false)
	}
	if thread.continues {
		checkAnthropicPayload(ctx, APIAnthropicMessages, payload)
	}
	outgoing, err := p.outgoing(ctx, baseURL, client, thread.body, opts, thread.continues)
	if err != nil {
		return nil, err
	}
	outgoing.thread = thread
	return outgoing, nil
}

// runAnthropicPayloadHook runs OnPayload with the selected model and current request; the request it returns replaces it unless nil.
func runAnthropicPayloadHook(req anthRequest, model *Model, opts StreamOptions) (any, error) {
	if opts.OnPayload == nil {
		return req, nil
	}
	next, err := opts.OnPayload(req, model)
	if err != nil {
		return nil, err
	}
	if next != nil {
		return next, nil
	}
	return req, nil
}

// outgoing builds the streaming POST of a payload. checked reports that the caller validated the full request this body continues: a continue sends only the new messages, which do not stand alone.
func (p *anthropicProvider) outgoing(ctx context.Context, baseURL string, client anthropicClient, payload any, opts StreamOptions, checked bool) (*anthropicOutgoing, error) {
	var betas *string
	var params anthropicParamHeaders
	var body *requestBody
	var err error
	if request, own := payload.(anthRequest); own {
		// The provider's own request is written as it is, so the encoder takes each large string's encoding from the cache as it meets the string. Its betas become the header and are not in the body, which is the request that is encoded.
		request, betas = request.wire()
		body, err = marshalSpliced(request, requestStrings, marshalRequestBody)
	} else {
		// A replacement payload is read by anthropicWireBody (its betas become the header), so it is not spliced.
		body, err = marshalSpliced(payload, nil, func(payload any) ([]byte, error) {
			wire, header, err := anthropicWireBody(payload)
			betas = header
			if err != nil {
				return wire, err
			}
			wire, params, err = anthropicSDKParams(wire)
			return wire, err
		})
	}
	if sdkError, ok := compat.AsType[*anthropicSDKError](err); ok {
		return nil, sdkError
	}
	if err != nil {
		return nil, fmt.Errorf(p.cfg.ProviderID+": marshal request: %w", err)
	}
	if !checked {
		checkRequestSegments(ctx, APIAnthropicMessages, body)
	}
	// Upstream calls client.beta.messages.create (anthropic-messages.ts:1065,
	// 588), which the Anthropic SDK's beta namespace routes to
	// /v1/messages?beta=true rather than /v1/messages. This is the single
	// send path for every Anthropic-flavored caller: direct API key, OAuth,
	// and the github-copilot Anthropic proxy (NewCopilotProvider's
	// APIAnthropicMessages branch), so all three inherit the fix here.
	if client.injected != nil {
		// An injected client owns its endpoint: the request only carries the body to it.
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/messages?beta=true", body.reader())
		if err != nil {
			return nil, err
		}
		body.prepare(httpReq)
		return &anthropicOutgoing{http: httpReq, body: body, betas: betas, params: params}, nil
	}
	endpoint, err := sdkBuildURL(baseURL, "/v1/messages?beta=true")
	if err != nil {
		return nil, err
	}
	httpReq, err := newSDKFetchRequest(ctx, http.MethodPost, endpoint, body.reader(), opts.Fetch != nil)
	if err != nil {
		return nil, err
	}
	body.prepare(httpReq)
	applyAnthropicRequestHeaders(httpReq, client, betas, params)
	return &anthropicOutgoing{http: httpReq, body: body, betas: betas, params: params}, nil
}

// do issues a prepared request. ctx is the caller's context: it classifies a failed send as an abort.
func (p *anthropicProvider) do(ctx context.Context, httpReq *http.Request, opts StreamOptions) (*http.Response, error) {
	response, err := providerHTTPClient(p.client, opts.Fetch).Do(httpReq)
	if err != nil {
		// Upstream retryProviderRequest preserves cancellation, while the Anthropic SDK classifies pre-header transport failures before stream's catch publishes them.
		switch {
		case ctx.Err() != nil:
			return nil, errors.New("Request aborted")
		case errors.Is(err, context.DeadlineExceeded):
			return nil, errors.New("Request timed out.")
		default:
			if cbErr, ok := compat.AsType[*retryCallbackError](err); ok {
				return nil, cbErr.err
			}
			// retryProviderRequest throws validateServerRetryDelayMs's error with the SDK status error's own message appended.
			if exceeded, ok := compat.AsType[*providerRetryDelayError](err); ok && exceeded.status != 0 {
				if sdkErr, ok := compat.AsType[*providerError](anthHTTPError(exceeded.status, exceeded.body)); ok {
					return nil, &nodeTransportError{message: exceeded.head + ". " + sdkErr.message, cause: err}
				}
			}
			if _, ok := compat.AsType[*nodeTransportError](err); ok {
				return nil, &nodeTransportError{message: "Connection error.", cause: err}
			}
		}
	}
	return response, err
}

// anthropicBodyReadHops are the promise reactions between undici's byte stream and the reader.read() promise of Node 24.19 and 26.7, measured by coding/testdata/rpc33-observation/providers/anthropic-messages/probe.mjs: a body already buffered with the headers settles after two reactions, data that arrives later after three, and the end of the body after one (two when the last bytes waited for the transport).
var anthropicBodyReadHops = bodyReadHops{buffered: 2, data: 3, end: 1, endAfterData: 2}

// ─── SSE parsing ─────────────────────────────────────────────────────────────

// anthropicStreamNames maps streamed tool names back from Claude Code casing
// for OAuth-token requests.
type anthropicStreamNames struct {
	isOAuthToken bool
	currentTools []ToolSchema
	// replied runs once the stream ended with a clean reply, before the diagnostics are attached (anthropic-messages.ts recordThreadReply); nil records nothing.
	replied func(output *AssistantMessage)
}

func (names anthropicStreamNames) toolName(name string) string {
	if names.isOAuthToken {
		return fromClaudeCodeName(name, names.currentTools)
	}
	return name
}

// anthropicEvent decodes the JSON of one SSE record after the generator chain has accepted it.
func decodeAnthropicEvent(sse anthropicStreamEvent, target any) error {
	if err := json.Unmarshal(jsjson.NormalizeIntegers([]byte(sse.JSON)), target); err != nil {
		return &anthropicSSEParseError{sse: sse.serverSentEvent, cause: err}
	}
	return nil
}

// decodeAnthropicDeltaEvent decodes a content_block_delta. A record with a member of an unexpected type takes a second pass that reads the members as
// anthropic-messages.ts:737-770 does: an index that is not a number matches no block, a delta type that is not a string matches no case, and the text, thinking,
// partial_json and signature members are appended with `+=`, so a value that is not a string appends its JS String() form, and a null or absent member appends
// "null" or "undefined". A null or absent delta decodes as an empty delta, for which the handler throws Pi's TypeError reading `event.delta.type`.
func decodeAnthropicDeltaEvent(sse anthropicStreamEvent, ev *anthEventContentBlockDelta) error {
	if fast, ok := decodeAnthropicDeltaFast(sse.JSON); ok {
		*ev = fast
		return nil
	}
	return decodeAnthropicDeltaEventReflect(sse, ev)
}

// decodeAnthropicDeltaEventReflect is the decode by reflection and the second look, for every record the fast decode leaves. JSON.parse keeps a lone
// UTF-16 surrogate of a string (the half of a character a server split over two deltas), so the decode does.
func decodeAnthropicDeltaEventReflect(sse anthropicStreamEvent, ev *anthEventContentBlockDelta) error {
	text := sse.JSON
	err := jsstring.UnmarshalKeepingSurrogates(jsonwire.Bytes(text), ev)
	if _, ok := compat.AsType[*json.UnmarshalTypeError](err); ok {
		if coerced, ok := coerceAnthropicDelta([]byte(text)); ok {
			*ev, err = coerced, nil
		}
	} else if err == nil {
		// The typed decode reads a null or absent member as "", where `+=` appends "null" or "undefined": only an empty member takes the second look.
		if member := anthropicDeltaMember(ev); member != nil && *member == "" {
			if coerced, ok := coerceAnthropicDelta([]byte(text)); ok {
				*ev = coerced
			}
		}
	}
	if err != nil {
		return &anthropicSSEParseError{sse: sse.serverSentEvent, cause: err}
	}
	return nil
}

func coerceAnthropicDelta(data []byte) (anthEventContentBlockDelta, bool) {
	var ev anthEventContentBlockDelta
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var value any
	if decoder.Decode(&value) != nil {
		return ev, false
	}
	record, isObject := value.(map[string]any)
	if !isObject {
		return ev, false
	}
	if index, isNumber := record["index"].(json.Number); isNumber {
		number, err := index.Int64()
		if err != nil {
			return ev, false
		}
		ev.Index = anthBlockIndex{value: int(number), present: true}
	}
	delta, present := record["delta"]
	if !present || delta == nil {
		// The handler throws Pi's TypeError for reading `event.delta.type`.
		return ev, true
	}
	fields, isObject := delta.(map[string]any)
	if !isObject {
		return ev, true
	}
	if kind, isString := fields["type"].(string); isString {
		ev.Delta.Type = kind
	}
	for key, target := range map[string]*string{"text": &ev.Delta.Text, "thinking": &ev.Delta.Thinking, "partial_json": &ev.Delta.PartialJSON, "signature": &ev.Delta.Signature} {
		if member, present := fields[key]; present && member != nil {
			*target = jsToString(member)
		}
	}
	// The member the delta type appends is read by `+=` even when it is null or absent: String(null) and String(undefined).
	if member := anthropicDeltaMember(&ev); member != nil {
		switch value, present := fields[anthropicDeltaMemberKey[ev.Delta.Type]]; {
		case !present:
			*member = "undefined"
		case value == nil:
			*member = "null"
		}
		if ev.Delta.Type == "input_json_delta" && (ev.Delta.PartialJSON == "undefined" || ev.Delta.PartialJSON == "null") {
			if _, present := fields["partial_json"]; !present || fields["partial_json"] == nil {
				ev.Delta.NoPartialJSON = ev.Delta.PartialJSON
			}
		}
	}
	return ev, true
}

// anthropicDeltaMemberKey names the member each content_block_delta type appends (anthropic-messages.ts:737-770).
var anthropicDeltaMemberKey = map[string]string{"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "partial_json", "signature_delta": "signature"}

// anthropicDeltaMember is the field that holds the member the delta's type appends, or nil for a type no case matches.
func anthropicDeltaMember(ev *anthEventContentBlockDelta) *string {
	switch ev.Delta.Type {
	case "text_delta":
		return &ev.Delta.Text
	case "thinking_delta":
		return &ev.Delta.Thinking
	case "input_json_delta":
		return &ev.Delta.PartialJSON
	case "signature_delta":
		return &ev.Delta.Signature
	}
	return nil
}

// anthropicOpenBlock is the stream state of an open Anthropic content block, kept off the content block: where it sits in the
// output and, for a tool call, the reader of its argument deltas.
type anthropicOpenBlock struct {
	contentIndex int
	args         *ToolCallArgumentsStream
}

// parseAnthropicSSE is the body of stream()'s try block from the start event on (packages/ai/src/api/anthropic-messages.ts:596-826): it pushes start, consumes the SSE iterator until it completes, and publishes exactly one terminal event. Error-event data is surfaced verbatim.
func (p *anthropicProvider) parseAnthropicSSE(ctx context.Context, r io.Reader, builder *assistantStreamBuilder, names anthropicStreamNames) {
	builder.start() // anthropic-messages.ts:596
	// Go 1.20 port: no continuation turns suspend the reader; parse records
	// synchronously as the body arrives.
	suspend := func() {}
	source, ok := r.(openAIStreamChunkReader)
	if !ok {
		source = &anthropicReaderSource{reader: r}
	}
	events := newAnthropicEventReader(ctx, anthropicPublishingSource{source, builder}, suspend)

	output := builder.partial
	usage := &output.Usage
	usageCost := builder.modelCost
	var inputTransformations []any
	// openBlocks is the stream state per Anthropic block index.
	openBlocks := map[int]*anthropicOpenBlock{}

	// fail is the catch block (anthropic-messages.ts:817-826).
	fail := func(err error) {
		reason := StopReasonError
		if ctx.Err() != nil {
			reason = StopReasonAborted
		}
		builder.failUnfinished(reason, err)
	}
	// throw is an exception in the loop body: the for-await closes the generator before the catch runs.
	throw := func(err error) {
		events.close()
		fail(err)
	}

	for {
		sse, ok, err := events.next()
		if err != nil {
			fail(err)
			return
		}
		if !ok {
			break
		}
		// The events reader already validated (and repaired) the payload; the parsed value's type selects the branch (anthropic-messages.ts:665-815).
		var observeErr error
		if sse.valid {
			observeErr = builder.observeValidProviderEvent(sse.JSON)
		} else {
			observeErr = builder.observeProviderEvent([]byte(sse.JSON))
		}
		if err := observeErr; err != nil {
			throw(err)
			return
		}
		switch sse.Type {
		case "message_start":
			var ev anthEventMessageStart
			js, err := decodeAnthropicEventJS(sse, &ev)
			if err != nil {
				throw(err)
				return
			}
			var usageReadErr error
			if ev.Message.ID == "" || ev.Message.Usage.InputTokens == 0 && ev.Message.Usage.OutputTokens == 0 {
				// A record with no id or no token counts may lack the message or its usage, which Pi reads as `event.message.id` and `event.message.usage.x`.
				var idReadErr error
				if idReadErr, usageReadErr = anthropicMessageStartReadErrors(sse.JSON); idReadErr != nil {
					throw(idReadErr)
					return
				}
			}
			output.ResponseID = ev.Message.ID
			if transformations, ok := ev.Message.InputTransformations.([]any); ok {
				inputTransformations = transformations
			}
			responseModel := ""
			if ev.Message.Model != p.cfg.Model {
				responseModel = ev.Message.Model
			}
			if responseModel != "" {
				output.ResponseModel = responseModel
			}
			if js.responseModel != "" {
				// A model that is not a string matches no fallback model, so the usage keeps the requested model's cost.
				output.ResponseModel = js.responseModel
			}
			if usageReadErr != nil {
				builder.touch()
				throw(usageReadErr)
				return
			}
			usageCost = p.fallbackUsageCost(builder.modelCost, responseModel)
			usage.Input = ev.Message.Usage.InputTokens
			usage.Output = ev.Message.Usage.OutputTokens
			usage.CacheRead = ev.Message.Usage.CacheReadInputTokens
			usage.CacheWrite = ev.Message.Usage.CacheCreationInputTokens
			cacheWrite1h := 0
			if ev.Message.Usage.CacheCreation != nil {
				cacheWrite1h = ev.Message.Usage.CacheCreation.Ephemeral1H
			}
			usage.CacheWrite1h = &cacheWrite1h
			usage.splitsAfterCost = true
			// anthropic-messages.ts:680-684 reads no output_tokens_details here; only message_delta sets reasoning.
			usage.TotalTokens = usage.Input + usage.Output + usage.CacheRead + usage.CacheWrite
			calculateUsageCost(usageCost, usage)
			builder.touch()

		case "content_block_start":
			var ev anthEventContentBlockStart
			if _, err := decodeAnthropicEventJS(sse, &ev); err != nil {
				throw(err)
				return
			}
			if ev.ContentBlock.Type == "" {
				if err := jsReadError(anthropicRecord(sse.JSON), "content_block", "type"); err != nil {
					throw(err)
					return
				}
			}
			if ev.ContentBlock.Type == "fallback" {
				if len(output.Content) > 0 {
					throw(errors.New("Anthropic performed an unsupported mid-output model fallback"))
					return
				}
				continue
			}
			switch ev.ContentBlock.Type {
			case "text":
				output.Content = append(output.Content, TextContent{Text: ev.ContentBlock.Text})
				openBlocks[ev.Index] = &anthropicOpenBlock{contentIndex: len(output.Content) - 1}
				builder.push(TextStartEvent{ContentIndex: len(output.Content) - 1, Partial: output})
			case "thinking":
				output.Content = append(output.Content, ThinkingContent{
					Thinking: ev.ContentBlock.Thinking, ThinkingSignature: ev.ContentBlock.Signature,
					thinkingSignatureEmpty: ev.ContentBlock.Signature == "",
				})
				openBlocks[ev.Index] = &anthropicOpenBlock{contentIndex: len(output.Content) - 1}
				builder.push(ThinkingStartEvent{ContentIndex: len(output.Content) - 1, Partial: output})
			case "redacted_thinking":
				output.Content = append(output.Content, ThinkingContent{
					Thinking: "[Reasoning redacted]", ThinkingSignature: ev.ContentBlock.Data, Redacted: true,
					thinkingSignatureEmpty: ev.ContentBlock.Data == "",
				})
				openBlocks[ev.Index] = &anthropicOpenBlock{contentIndex: len(output.Content) - 1}
				builder.push(ThinkingStartEvent{ContentIndex: len(output.Content) - 1, Partial: output})
			case "tool_use":
				arguments, _ := ev.ContentBlock.Input.value.(map[string]any)
				if arguments == nil {
					arguments = JsonObject{}
				}
				output.Content = append(output.Content, ToolCall{
					ID: ev.ContentBlock.ID, Name: names.toolName(ev.ContentBlock.Name), Arguments: arguments,
				})
				openBlocks[ev.Index] = &anthropicOpenBlock{contentIndex: len(output.Content) - 1, args: NewToolCallArgumentsStream()}
				builder.push(ToolCallStartEvent{ContentIndex: len(output.Content) - 1, Partial: output})
			}

		case "content_block_delta":
			var ev anthEventContentBlockDelta
			if err := decodeAnthropicDeltaEvent(sse, &ev); err != nil {
				throw(err)
				return
			}
			if ev.Delta.Type == "" {
				// `event.delta.type` is read before the block is looked up.
				if err := jsReadError(anthropicRecord(sse.JSON), "delta", "type"); err != nil {
					throw(err)
					return
				}
			}
			var open *anthropicOpenBlock
			if ev.Index.present {
				open = openBlocks[ev.Index.value]
			}
			if open == nil {
				continue
			}
			index := open.contentIndex
			switch ev.Delta.Type {
			case "text_delta":
				if block, ok := output.Content[index].(TextContent); ok {
					block.Text = builder.appendContent(index, block.Text, ev.Delta.Text)
					output.Content[index] = block
					builder.pushView(TextDeltaEvent{ContentIndex: index, Delta: ev.Delta.Text, Partial: builder.publishedView()})
				}
			case "thinking_delta":
				if block, ok := output.Content[index].(ThinkingContent); ok {
					block.Thinking = builder.appendContent(index, block.Thinking, ev.Delta.Thinking)
					output.Content[index] = block
					builder.pushView(ThinkingDeltaEvent{ContentIndex: index, Delta: ev.Delta.Thinking, Partial: builder.publishedView()})
				}
			case "input_json_delta":
				if block, ok := output.Content[index].(ToolCall); ok && open.args != nil {
					if ev.Delta.NoPartialJSON != "" {
						throw(fmt.Errorf("Cannot read properties of %s (reading 'length')", ev.Delta.NoPartialJSON))
						return
					}
					arguments, order := open.args.Append(ev.Delta.PartialJSON)
					builder.showStreamedArguments(index, &block, open.args, arguments, order)
					output.Content[index] = block
					builder.pushView(ToolCallDeltaEvent{ContentIndex: index, Delta: ev.Delta.PartialJSON, Partial: builder.publishedView()})
				}
			case "signature_delta":
				if block, ok := output.Content[index].(ThinkingContent); ok {
					block.ThinkingSignature = builder.appendSignature(index, block.ThinkingSignature, ev.Delta.Signature)
					block.thinkingSignatureEmpty = block.ThinkingSignature == ""
					output.Content[index] = block
					builder.touch()
				}
			}

		case "content_block_stop":
			var ev anthEventContentBlockStop
			if err := decodeAnthropicEvent(sse, &ev); err != nil {
				throw(err)
				return
			}
			open := openBlocks[ev.Index]
			delete(openBlocks, ev.Index)
			if open == nil {
				continue
			}
			index := open.contentIndex
			switch block := output.Content[index].(type) {
			case TextContent:
				output.Content[index] = block
				builder.release(index)
				builder.push(TextEndEvent{ContentIndex: index, Content: block.Text, Partial: output})
			case ThinkingContent:
				output.Content[index] = block
				builder.release(index)
				builder.push(ThinkingEndEvent{ContentIndex: index, Content: block.Thinking, Partial: output})
			case ToolCall:
				if open.args != nil {
					block.SetFinalArguments(open.args.Text())
				}
				output.Content[index] = block
				builder.release(index)
				builder.push(ToolCallEndEvent{ContentIndex: index, ToolCall: block, Partial: output})
			}

		case "message_delta":
			var ev anthEventMessageDelta
			js, err := decodeAnthropicEventJS(sse, &ev)
			if err != nil {
				throw(err)
				return
			}
			if transformations, ok := ev.InputTransformations.([]any); ok {
				inputTransformations = transformations
			}
			if ev.Delta.StopReason == "" && !js.unhandledStopReason {
				if err := jsReadError(anthropicRecord(sse.JSON), "delta", "stop_reason"); err != nil {
					throw(err)
					return
				}
			}
			if js.unhandledStopReason {
				output.RawStopReason = js.stopReasonText
				builder.touch()
				throw(fmt.Errorf("Unhandled stop reason: %s", js.stopReasonText))
				return
			}
			if ev.Delta.StopReason != "" {
				output.RawStopReason = ev.Delta.StopReason
				explanation := ""
				if ev.Delta.StopDetails != nil {
					explanation = ev.Delta.StopDetails.Explanation
				}
				mapped, message, err := mapAnthStopReason(ev.Delta.StopReason, explanation)
				if err != nil {
					builder.touch()
					throw(err)
					return
				}
				output.StopReason = mapped
				if message != "" {
					output.ErrorMessage = message
				}
			}
			// Only update usage fields that are present, so proxies that omit input_tokens keep message_start's.
			if ev.Usage.InputTokens != nil {
				usage.Input = *ev.Usage.InputTokens
			}
			if ev.Usage.OutputTokens != nil {
				usage.Output = *ev.Usage.OutputTokens
			}
			if ev.Usage.CacheReadInputTokens != nil {
				usage.CacheRead = *ev.Usage.CacheReadInputTokens
			}
			if ev.Usage.CacheCreationInputTokens != nil {
				usage.CacheWrite = *ev.Usage.CacheCreationInputTokens
			}
			if ev.Usage.CacheCreation != nil && ev.Usage.CacheCreation.Ephemeral1H != nil {
				usage.CacheWrite1h = compat.Ptr(*ev.Usage.CacheCreation.Ephemeral1H)
				usage.splitsAfterCost = true
			}
			if ev.Usage.OutputTokensDetails != nil && ev.Usage.OutputTokensDetails.ThinkingTokens != nil {
				usage.Reasoning = compat.Ptr(*ev.Usage.OutputTokensDetails.ThinkingTokens)
				usage.splitsAfterCost = true
			}
			usage.TotalTokens = usage.Input + usage.Output + usage.CacheRead + usage.CacheWrite
			calculateUsageCost(usageCost, usage)
			builder.touch()

		case "message_stop":
			var payload any
			if err := decodeAnthropicEvent(sse, &payload); err != nil {
				throw(err)
				return
			}
		}
	}

	if ctx.Err() != nil {
		fail(errAnthropicRequestAborted)
		return
	}
	if output.StopReason == StopReasonPending {
		fail(errors.New("Anthropic stream ended without a stop reason"))
		return
	}
	if output.StopReason == StopReasonAborted || output.StopReason == StopReasonError {
		message := output.ErrorMessage
		if message == "" {
			message = "An unknown error occurred"
		}
		fail(errors.New(message))
		return
	}
	if names.replied != nil {
		names.replied(output)
	}
	if len(inputTransformations) > 0 {
		transformations := make([]any, len(inputTransformations))
		order := make([]any, len(inputTransformations))
		for i, value := range inputTransformations {
			if value == nil {
				fail(errors.New("Cannot read properties of null (reading 'type')"))
				return
			}
			input, _ := value.(map[string]any)
			transformation := map[string]any{}
			members := orderedjson.New()
			for _, key := range []string{"type", "path", "reason"} {
				if value := input[key]; value != nil {
					transformation[key] = value
					_ = members.SetValue(key, value)
				}
			}
			transformations[i] = transformation
			order[i] = members
		}
		orderText, _ := json.Marshal(order)
		details := newDiagnosticDetails()
		details.set("transformations", transformations, orderText)
		output.Diagnostics = append(output.Diagnostics, details.attach(AssistantMessageDiagnostic{Type: "anthropic_input_transformations", Timestamp: time.Now().UnixMilli()}))
	}
	builder.push(DoneEvent{Reason: output.StopReason, Message: output})
}

// mapAnthStopReason maps Anthropic stop_reason values to canonical terminal
// state and provider error text. Unknown values are rejected so API additions
// do not silently become successful turns.
func mapAnthStopReason(reason, refusalExplanation string) (StopReason, string, error) {
	switch reason {
	case "end_turn", "pause_turn", "stop_sequence":
		return StopReasonStop, "", nil
	case "max_tokens":
		return StopReasonLength, "", nil
	case "tool_use":
		return StopReasonToolUse, "", nil
	case "refusal":
		if refusalExplanation == "" {
			refusalExplanation = "The model refused to complete the request"
		}
		return StopReasonError, refusalExplanation, nil
	case "sensitive":
		return StopReasonError, "Provider stopped with: sensitive", nil
	default:
		return "", "", fmt.Errorf("Unhandled stop reason: %s", reason)
	}
}

// claudeCodeVersion is the Claude Code release named in the user-agent of
// OAuth-token requests.
const claudeCodeVersion = "2.1.322"

// claudeCodeSystemPrompt is the first system block of every OAuth-token request.
const claudeCodeSystemPrompt = "You are Claude Code, Anthropic's official CLI for Claude."

const (
	claudeCodeBeta               = "claude-code-20250219"
	oauthBeta                    = "oauth-2025-04-20"
	fineGrainedToolStreamingBeta = "fine-grained-tool-streaming-2025-05-14"
	interleavedThinkingBeta      = "interleaved-thinking-2025-05-14"
	serverSideFallbackBeta       = "server-side-fallback-2026-07-01"
	midConversationEffortBeta    = "mid-conversation-output-config-2026-07-01"
	thinkingBindingControlsBeta  = "thinking-binding-controls-2026-08-01"
	// inlineToolsBeta enables tool_addition blocks with inline tool
	// definitions and tool_removal blocks in mid-conversation system messages.
	inlineToolsBeta = "inline-tools-2026-09-15"
)

// claudeCodeTools lists the Claude Code 2.x tool names in canonical casing.
var claudeCodeTools = []string{
	"Read",
	"Write",
	"Edit",
	"Bash",
	"Grep",
	"Glob",
	"AskUserQuestion",
	"EnterPlanMode",
	"ExitPlanMode",
	"KillShell",
	"NotebookEdit",
	"Skill",
	"Task",
	"TaskOutput",
	"TodoWrite",
	"WebFetch",
	"WebSearch",
}

var ccToolLookup = func() map[string]string {
	lookup := make(map[string]string, len(claudeCodeTools))
	for _, name := range claudeCodeTools {
		lookup[jsstring.ToLower(name)] = name
	}
	return lookup
}()

// toClaudeCodeName returns the Claude Code casing of a tool name that matches a
// Claude Code tool case-insensitively, and any other name unchanged.
func toClaudeCodeName(name string) string {
	if canonical, ok := ccToolLookup[jsstring.ToLower(name)]; ok {
		return canonical
	}
	return name
}

// fromClaudeCodeName maps a streamed tool name back to the casing of the
// matching current tool, and returns an unmatched name unchanged.
func fromClaudeCodeName(name string, tools []ToolSchema) string {
	lowerName := jsstring.ToLower(name)
	for _, tool := range tools {
		if jsstring.ToLower(tool.Name) == lowerName {
			return tool.Name
		}
	}
	return name
}

// isOAuthToken reports whether an API key is an Anthropic subscription token.
func isOAuthToken(apiKey string) bool {
	return strings.Contains(apiKey, "sk-ant-oat")
}

// anthropicHeaderEntry is one key of a JavaScript header record.
type anthropicHeaderEntry struct {
	name string
	// value nil is JavaScript null: it removes the header.
	value *string
	// defined false reserves the key's position without a value.
	defined bool
}

// anthropicHeaders is a JavaScript header record built with Object.assign:
// keys are case-sensitive, and a reassigned key keeps its first position. When
// the record reaches the request, keys apply in order and the last key wins
// case-insensitively.
type anthropicHeaders struct {
	entries []anthropicHeaderEntry
}

func (headers *anthropicHeaders) assign(name string, value *string) {
	for index := range headers.entries {
		if headers.entries[index].name == name {
			headers.entries[index].value = value
			headers.entries[index].defined = true
			return
		}
	}
	headers.entries = append(headers.entries, anthropicHeaderEntry{name: name, value: value, defined: true})
}

func (headers *anthropicHeaders) set(name, value string) {
	headers.assign(name, &value)
}

// mergeAnthropicHeaders mirrors upstream mergeHeaders (Object.assign over each
// source in order).
func mergeAnthropicHeaders(sources ...anthropicHeaders) anthropicHeaders {
	var merged anthropicHeaders
	for _, source := range sources {
		for _, entry := range source.entries {
			if entry.defined {
				merged.assign(entry.name, entry.value)
			}
		}
	}
	return merged
}

// anthropicIdentityHeaders are the client identity's default headers (utils/identity.ts getIdentityHeaders) as the lowest source of the client headers.
func anthropicIdentityHeaders(target ClientIdentityTarget, identity *ClientIdentity) anthropicHeaders {
	var headers anthropicHeaders
	for _, pair := range identityHeaderPairs(target, identity) {
		headers.set(pair[0], pair[1])
	}
	return headers
}

// anthropicHeadersFromMap converts configured headers in sorted key order,
// which fixes the order of keys that differ only by case.
func anthropicHeadersFromMap(values map[string]string) anthropicHeaders {
	var headers anthropicHeaders
	for _, name := range slices.Sorted(maps.Keys(values)) {
		headers.set(name, values[name])
	}
	return headers
}

// anthropicHeadersFromProviderHeaders converts request headers in sorted key
// order; a nil value stays JavaScript null.
func anthropicHeadersFromProviderHeaders(values ProviderHeaders) anthropicHeaders {
	var headers anthropicHeaders
	for _, name := range slices.Sorted(maps.Keys(values)) {
		headers.assign(name, values[name])
	}
	return headers
}

// anthropicClient is the upstream createClient result: the SDK auth options,
// the client default headers, and whether the request uses the Claude Code
// identity.
type anthropicClient struct {
	// injected is the caller's client (StreamOptions.AnthropicClient); when set, the fields below are unused and the request never reaches the provider's own HTTP path.
	injected AnthropicClient
	// apiKey is sent as X-Api-Key when non-empty.
	apiKey string
	// authToken is sent as Authorization: Bearer when non-empty.
	authToken      string
	defaultHeaders anthropicHeaders
	isOAuthToken   bool
	// federation is the request's hold on the shared workload identity federation client; its token authorizes the request just before it is sent.
	federation *anthropicFederationLease
}

// createClient mirrors upstream createClient. The Copilot branch (UseBearerAuth)
// and the OAuth-token branch send the key as a bearer token; the OAuth-token
// branch also presents the Claude Code identity. Every other request sends the
// key as X-Api-Key, or leaves auth to the headers.
func (p *anthropicProvider) createClient(apiKey string, identity *ClientIdentity, optionsHeaders, dynamicHeaders, sessionAffinityHeaders anthropicHeaders, federation *anthropicFederationLease) anthropicClient {
	modelHeaders := anthropicHeadersFromMap(p.cfg.ExtraHeaders)
	identityHeaders := anthropicIdentityHeaders(ClientIdentityTarget{Provider: p.cfg.ProviderID, BaseURL: p.cfg.BaseURL}, identity)
	var base anthropicHeaders
	base.set("accept", "application/json")
	base.set("anthropic-dangerous-direct-browser-access", "true")
	if p.cfg.UseBearerAuth {
		return anthropicClient{
			authToken:      apiKey,
			defaultHeaders: mergeAnthropicHeaders(identityHeaders, base, modelHeaders, dynamicHeaders, optionsHeaders),
		}
	}
	if apiKey != "" && isOAuthToken(apiKey) {
		base.set("user-agent", "claude-cli/"+claudeCodeVersion)
		base.set("x-app", "cli")
		return anthropicClient{
			authToken:      apiKey,
			defaultHeaders: mergeAnthropicHeaders(base, modelHeaders, optionsHeaders),
			isOAuthToken:   true,
		}
	}
	return anthropicClient{
		apiKey:         apiKey,
		defaultHeaders: mergeAnthropicHeaders(identityHeaders, base, sessionAffinityHeaders, modelHeaders, optionsHeaders),
		federation:     federation,
	}
}

// applyAnthropicRequestHeaders layers request headers the way the Anthropic SDK
// buildHeaders does: SDK defaults, auth, client default headers, the JSON body
// content type, then the anthropic-beta header derived from params.betas.
func applyAnthropicRequestHeaders(request *http.Request, client anthropicClient, betas *string, params anthropicParamHeaders) {
	request.Header.Set("Accept", "application/json")
	request.Header.Set("anthropic-dangerous-direct-browser-access", "true")
	request.Header.Set("anthropic-version", "2023-06-01")
	if client.apiKey != "" {
		request.Header.Set("X-Api-Key", client.apiKey)
	}
	if client.authToken != "" {
		request.Header.Set("Authorization", "Bearer "+client.authToken)
	}
	for _, entry := range client.defaultHeaders.entries {
		if !entry.defined {
			continue
		}
		if strings.EqualFold(entry.name, "host") {
			if entry.value == nil {
				request.Host = ""
			} else {
				request.Host = *entry.value
			}
			continue
		}
		if entry.value == nil {
			request.Header.Del(entry.name)
			continue
		}
		request.Header.Set(entry.name, *entry.value)
	}
	request.Header.Set("Content-Type", "application/json")
	if betas != nil {
		request.Header.Set("anthropic-beta", *betas)
	}
	if params.userProfileID != nil {
		request.Header.Set("anthropic-user-profile-id", *params.userProfileID)
	}
	if params.workspaceID != nil {
		request.Header.Set("anthropic-workspace-id", *params.workspaceID)
	}
}

// anthropicBetaInputs are the request facts upstream getBetaFeatures reads.
type anthropicBetaInputs struct {
	isOAuthToken                    bool
	hasTools                        bool
	supportsEagerToolInputStreaming bool
	reasoning                       bool
	thinkingEnabled                 bool
	interleavedThinking             bool // options.interleavedThinking ?? true
	forceAdaptiveThinking           bool
	hasFallbacks                    bool
	supportsMidConvoEffort          bool
	// nativeToolChanges reports that the request carries tool_addition or
	// tool_removal blocks and deferred tool declarations.
	nativeToolChanges bool
	// messageThreads reports that the session uses message threads.
	messageThreads bool
}

// getBetaFeatures mirrors upstream getBetaFeatures. A configured anthropic-beta
// header (the last case-insensitive match across model headers, then request
// headers) replaces the computed list: null suppresses every beta, and a value
// is split on commas, ECMAScript-trimmed, and deduplicated.
func getBetaFeatures(modelHeaders, optionsHeaders anthropicHeaders, inputs anthropicBetaInputs) []string {
	var configured *string
	found := false
	for _, headers := range []anthropicHeaders{modelHeaders, optionsHeaders} {
		for _, entry := range headers.entries {
			if entry.defined && jsstring.ToLower(entry.name) == "anthropic-beta" {
				configured, found = entry.value, true
			}
		}
	}
	if found {
		if configured == nil {
			return nil
		}
		var features []string
		for _, feature := range strings.Split(*configured, ",") {
			if feature = trimJSWhitespace(feature); feature != "" {
				features = append(features, feature)
			}
		}
		return uniqueStrings(features)
	}

	var features []string
	if inputs.isOAuthToken {
		features = append(features, claudeCodeBeta, oauthBeta)
	}
	if inputs.hasTools && !inputs.supportsEagerToolInputStreaming {
		features = append(features, fineGrainedToolStreamingBeta)
	}
	if inputs.reasoning && inputs.thinkingEnabled && inputs.interleavedThinking && !inputs.forceAdaptiveThinking {
		features = append(features, interleavedThinkingBeta)
	}
	if inputs.hasFallbacks {
		features = append(features, serverSideFallbackBeta)
	}
	if inputs.supportsMidConvoEffort {
		features = append(features, midConversationEffortBeta, thinkingBindingControlsBeta)
	}
	if inputs.nativeToolChanges {
		features = append(features, inlineToolsBeta)
	}
	if inputs.messageThreads {
		features = append(features, messageThreadsBeta)
	}
	return uniqueStrings(features)
}

func uniqueStrings(values []string) []string {
	var unique []string
	for _, value := range values {
		if !slices.Contains(unique, value) {
			unique = append(unique, value)
		}
	}
	return unique
}

// AnthropicClient is the part of an Anthropic SDK client that the Anthropic Messages provider uses: Pi's `client.beta.messages.create(params, requestOptions).asResponse()` (anthropic-messages.ts:650). Inject one through StreamOptions.AnthropicClient to send the request through an alternative client that shares the Messages API, such as Anthropic on Vertex.
//
// upstream: packages/ai/src/api/anthropic-messages.ts:286-290 (AnthropicOptions.client), 607-609
type AnthropicClient interface {
	// CreateMessage sends the streaming Messages request and returns its raw response. ctx carries the request's abort. The provider reads the streamed events from the response body and handles a non-success status itself. A retryable failure that implements ProviderRequestError is retried within StreamOptions.MaxRetries, as retryProviderRequest does for Pi's client.
	CreateMessage(ctx context.Context, params AnthropicCreateParams, options AnthropicRequestOptions) (*http.Response, error)
}

// AnthropicCreateParams are the Messages request an injected AnthropicClient sends: the params after the payload hook, with streaming enforced.
type AnthropicCreateParams struct {
	// Body is the JSON request body. The betas list is not in it.
	Body []byte
	// Betas is the comma-joined anthropic-beta header value the SDK derives from params.betas; nil sends no header.
	Betas *string
	// UserProfileID and WorkspaceID are the anthropic-user-profile-id and anthropic-workspace-id header values the SDK derives from params.user_profile_id
	// and params.workspace_id (beta/messages/messages.js:24-58); nil sends no header.
	UserProfileID, WorkspaceID *string
}

// AnthropicRequestOptions are the SDK request options of the call (anthropic-messages.ts:644-648; its `signal` is CreateMessage's ctx and its `maxRetries: 0` is the provider's own retry).
type AnthropicRequestOptions struct {
	// TimeoutMs is StreamOptions.TimeoutMs; nil sets none.
	TimeoutMs *int
}

// wire is the request the body is written from and the anthropic-beta header value: the SDK removes params.betas from the body and sends betas.toString(), and the stream is always on. Marshalling the result as marshalRequestBody does gives the body.
func (request anthRequest) wire() (anthRequest, *string) {
	request.Stream = true
	var betas *string
	if request.Betas != nil {
		joined := strings.Join(request.Betas, ",")
		betas = &joined
	}
	request.Betas = nil
	return request, betas
}

// anthropicWireBody enforces streaming on replacement payloads and splits request params into the HTTP body and anthropic-beta header. The SDK removes params.betas from the body and sends betas.toString(); absent betas send no header.
func anthropicWireBody(payload any) ([]byte, *string, error) {
	if request, ok := payload.(anthRequest); ok {
		request, betas := request.wire()
		body, err := marshalRequestBody(request)
		return body, betas, err
	}
	body, err := marshalRequestBody(payload)
	if err != nil {
		return nil, nil, err
	}
	// Pi sends `{ ...nextParams, stream: true }` for any value a hook returns (anthropic-messages.ts:640-642), and the SDK serializes that object in its own member order; only stream and betas are edited.
	members, err := jsonSpreadMembers(body)
	if err != nil {
		return body, nil, nil
	}
	var betas *string
	kept := members[:0]
	streamSet := false
	for _, member := range members {
		switch member.key {
		case "betas":
			var list []string
			var single string
			switch {
			case json.Unmarshal(member.value, &list) == nil && list != nil:
				joined := strings.Join(list, ",")
				betas = &joined
			// A string; null sends no header, as `betas?.toString()` is then undefined.
			case len(member.value) > 0 && member.value[0] == '"' && json.Unmarshal(member.value, &single) == nil:
				betas = &single
			}
			continue
		case "stream":
			member.value = json.RawMessage("true")
			streamSet = true
		}
		kept = append(kept, member)
	}
	if !streamSet {
		kept = append(kept, jsonMember{key: "stream", value: json.RawMessage("true")})
	}
	body, err = writeJSONObjectMembers(kept)
	return body, betas, err
}

// anthropicParamHeaders are the headers the SDK's beta messages.create derives from params members other than betas.
type anthropicParamHeaders struct{ userProfileID, workspaceID *string }

// anthropicSDKError is an error the Anthropic SDK throws from create() before any request; its message is the stream's error message.
type anthropicSDKError struct{ message string }

func (e *anthropicSDKError) Error() string { return e.message }

// anthropicSDKParams applies the rest of beta messages.create (beta/messages/messages.js:24-58, :140-156) to a replacement body: output_format becomes
// output_config.format (an error when output_config.format is also set), and user_profile_id and workspace_id leave the body as headers.
func anthropicSDKParams(body []byte) ([]byte, anthropicParamHeaders, error) {
	var headers anthropicParamHeaders
	members, err := readJSONObjectMembers(body)
	if err != nil {
		return body, headers, nil
	}
	truthy := func(raw json.RawMessage) bool {
		switch strings.TrimSpace(string(raw)) {
		case "null", "false", "0", `""`, "-0", "0.0":
			return false
		}
		return true
	}
	formatAt, configAt := -1, -1
	for i, member := range members {
		switch member.key {
		case "output_format":
			if truthy(member.value) {
				formatAt = i
			}
		case "output_config":
			configAt = i
		}
	}
	if formatAt >= 0 {
		var config []jsonMember
		if configAt >= 0 {
			if config, err = jsonSpreadMembers(members[configAt].value); err != nil {
				return body, headers, nil
			}
			for _, member := range config {
				if member.key == "format" && truthy(member.value) {
					return nil, headers, &anthropicSDKError{"Both output_format and output_config.format were provided. Please use only output_config.format (output_format is deprecated)."}
				}
			}
		}
		format := members[formatAt].value
		replaced := false
		for i := range config {
			if config[i].key == "format" {
				config[i].value, replaced = format, true
			}
		}
		if !replaced {
			config = append(config, jsonMember{key: "format", value: format})
		}
		merged, err := writeJSONObjectMembers(config)
		if err != nil {
			return nil, headers, err
		}
		members = slices.Delete(members, formatAt, formatAt+1)
		if configAt > formatAt {
			configAt--
		}
		if configAt >= 0 {
			members[configAt].value = merged
		} else {
			members = append(members, jsonMember{key: "output_config", value: merged})
		}
	}
	kept := members[:0]
	for _, member := range members {
		switch member.key {
		case "user_profile_id", "workspace_id":
			if value, ok := jsStringOf(member.value); ok {
				if member.key == "user_profile_id" {
					headers.userProfileID = &value
				} else {
					headers.workspaceID = &value
				}
			}
			continue
		}
		kept = append(kept, member)
	}
	out, err := writeJSONObjectMembers(kept)
	return out, headers, err
}

// jsStringOf is String(value) of a header value the SDK passes through: a JSON string, number or boolean. Null, an object and an array send no header here.
func jsStringOf(raw json.RawMessage) (string, bool) {
	trimmed := strings.TrimSpace(string(raw))
	switch {
	case trimmed == "" || trimmed == "null" || trimmed[0] == '{' || trimmed[0] == '[':
		return "", false
	case trimmed[0] == '"':
		var text string
		return text, json.Unmarshal(raw, &text) == nil
	}
	return trimmed, true
}

// decodeAnthropicDeltaFast decodes the common content_block_delta record, an object with a type, an integer index and a
// delta holding its type and one non-empty string member, without reflection. It answers false for anything else (an
// unknown or case-folded member name, a member of another type, an empty or absent text member that decodeAnthropicDeltaEvent
// reads a second time, a duplicate member, malformed JSON), and the caller then runs decodeAnthropicDeltaEventReflect, so the two agree wherever this answers true.
func decodeAnthropicDeltaFast(data string) (anthEventContentBlockDelta, bool) {
	var ev anthEventContentBlockDelta
	p := chunkScanner{s: data}
	p.ws()
	if !p.byte('{') {
		return ev, false
	}
	var seenIndex, seenDelta bool
	p.ws()
	if p.peek() == '}' {
		return ev, false
	}
	for {
		p.ws()
		key, ok := p.str()
		if !ok {
			return ev, false
		}
		p.ws()
		if !p.byte(':') {
			return ev, false
		}
		p.ws()
		switch key {
		case "index":
			if seenIndex {
				return ev, false
			}
			seenIndex = true
			value, ok := p.int()
			if !ok {
				return ev, false
			}
			ev.Index = anthBlockIndex{value: value, present: true}
		case "delta":
			if seenDelta {
				return ev, false
			}
			seenDelta = true
			if !p.anthropicDelta(&ev) {
				return ev, false
			}
		default:
			if namesAlike(key, "index") || namesAlike(key, "delta") || !p.scalar() {
				return ev, false
			}
		}
		p.ws()
		if p.byte(',') {
			continue
		}
		if !p.byte('}') {
			return ev, false
		}
		break
	}
	p.ws()
	if p.i != len(p.s) || !seenDelta {
		return ev, false
	}
	if member := anthropicDeltaMember(&ev); member != nil && *member == "" {
		return ev, false
	}
	return ev, true
}

func (p *chunkScanner) anthropicDelta(ev *anthEventContentBlockDelta) bool {
	if !p.byte('{') {
		return false
	}
	var seen [5]bool
	p.ws()
	if p.peek() == '}' {
		return false
	}
	for {
		p.ws()
		key, ok := p.str()
		if !ok {
			return false
		}
		p.ws()
		if !p.byte(':') {
			return false
		}
		p.ws()
		var target *string
		slot := -1
		switch key {
		case "type":
			slot, target = 0, &ev.Delta.Type
		case "text":
			slot, target = 1, &ev.Delta.Text
		case "thinking":
			slot, target = 2, &ev.Delta.Thinking
		case "partial_json":
			slot, target = 3, &ev.Delta.PartialJSON
		case "signature":
			slot, target = 4, &ev.Delta.Signature
		default:
			for _, field := range [...]string{"type", "text", "thinking", "partial_json", "signature"} {
				if namesAlike(key, field) {
					return false
				}
			}
		}
		if slot >= 0 {
			if seen[slot] {
				return false
			}
			seen[slot] = true
			text, ok := p.str()
			if !ok {
				return false
			}
			*target = strings.Clone(text)
		} else if !p.scalar() {
			return false
		}
		p.ws()
		if p.byte(',') {
			continue
		}
		return p.byte('}')
	}
}

// A message_start, content_block_start or message_delta record that is valid JSON but holds a member of an unexpected type is read by Pi's JavaScript member by
// member (anthropic-messages.ts:665-735, :815-857). normalizeAnthropicEventJS rewrites such a record into the shape the typed decoder expects for exactly the cases
// whose JS result it reproduces: a member the stream never reads, a member read through `?.` or `|| 0` that yields nothing, a non-object read as an empty object,
// `?? ""` on a text member, and a stop_reason that mapStopReason cannot match. A member Pi stores as the raw value (ids, names, a message_delta usage count, a
// non-numeric index) is not rewritten, so the typed decode fails again and the turn ends with the decode error.
// upstream: anthropic-messages.ts:665-857

// anthropicEventJS is what the JS read of a mistyped record yields beyond the rewritten record.
type anthropicEventJS struct {
	// unhandledStopReason is set for a truthy stop_reason that is not a string: mapStopReason's switch compares with ===, matches no case, and throws
	// `Unhandled stop reason: ${reason}` (:1617-1648). stopReasonText is String(reason).
	unhandledStopReason bool
	stopReasonText      string
	// responseModel is String(message.model) for a model that is not a string or null: it differs from model.id and matches no fallback model (:668-676).
	responseModel string
}

// decodeAnthropicEventJS decodes a message_start, content_block_start or message_delta record. A record the typed decode rejects for a member's type takes the JS
// read; a record whose mistyped member the JS read does not model ends the turn with the first decode error.
func decodeAnthropicEventJS(sse anthropicStreamEvent, target any) (anthropicEventJS, error) {
	var js anthropicEventJS
	text := jsjson.NormalizeIntegers([]byte(sse.JSON))
	// JSON.parse keeps a lone UTF-16 surrogate, which the name of a called tool can hold (the agent loop finds the tool by that name).
	err := jsstring.UnmarshalKeepingSurrogates(text, &target)
	if _, ok := compat.AsType[*json.UnmarshalTypeError](err); ok {
		if normalized, read, ok := normalizeAnthropicEventJS(sse.Type, text); ok && json.Unmarshal(normalized, target) == nil {
			js, err = read, nil
		}
	}
	if err != nil {
		return js, &anthropicSSEParseError{sse: sse.serverSentEvent, cause: err}
	}
	return js, nil
}

func normalizeAnthropicEventJS(kind string, data []byte) (normalized []byte, js anthropicEventJS, ok bool) {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var value any
	if decoder.Decode(&value) != nil {
		return nil, js, false
	}
	record, isObject := value.(map[string]any)
	if !isObject {
		return nil, js, false
	}
	switch kind {
	case "message_start":
		ok = normalizeAnthropicMessageStart(record, &js)
	case "content_block_start":
		ok = normalizeAnthropicContentBlockStart(record)
	case "message_delta":
		ok = normalizeAnthropicMessageDelta(record, &js)
	}
	if !ok {
		return nil, js, false
	}
	// JSON.parse keeps the record's member order; the rewritten record keeps it too.
	out, err := orderedjson.MarshalInSourceOrder(record, data)
	if err != nil {
		return nil, js, false
	}
	return out, js, true
}

func normalizeAnthropicMessageStart(record map[string]any, js *anthropicEventJS) bool {
	message, isObject := record["message"].(map[string]any)
	if !isObject {
		// A message that is not an object has no id, model or usage; anthropicMessageStartReadErrors reports the read of its usage.
		record["message"] = map[string]any{}
		return true
	}
	if model, present := message["model"]; present {
		if _, isString := model.(string); !isString && model != nil {
			js.responseModel = jsToString(model)
			delete(message, "model")
		}
	}
	usage, present := message["usage"]
	if !present || usage == nil {
		return true
	}
	usageObject, isObject := usage.(map[string]any)
	if !isObject {
		// Every `event.message.usage.x || 0` reads undefined on a value that is not an object.
		delete(message, "usage")
		return true
	}
	for _, key := range []string{"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"} {
		if !numberOrFalsy(usageObject, key) {
			return false
		}
	}
	if cacheCreation, present := usageObject["cache_creation"]; present {
		cacheObject, isObject := cacheCreation.(map[string]any)
		if !isObject {
			delete(usageObject, "cache_creation")
			return true
		}
		return numberOrFalsy(cacheObject, "ephemeral_1h_input_tokens")
	}
	return true
}

// anthropicContentBlockMembers names the members each content_block_start case reads (:689-734); a type no case matches reads none.
var anthropicContentBlockMembers = map[string][]string{
	"text":              {"text"},
	"thinking":          {"thinking", "signature"},
	"redacted_thinking": {"data"},
	"tool_use":          {"id", "name", "input"},
	"fallback":          {},
}

func normalizeAnthropicContentBlockStart(record map[string]any) bool {
	block, present := record["content_block"]
	if !present || block == nil {
		return true
	}
	blockObject, isObject := block.(map[string]any)
	if !isObject {
		// `event.content_block.type` is undefined on a value that is not an object, so no case adds a block.
		record["content_block"] = map[string]any{}
		return true
	}
	kind, _ := blockObject["type"].(string)
	read := map[string]any{}
	if kind != "" {
		read["type"] = kind
	}
	for _, key := range anthropicContentBlockMembers[kind] {
		member, present := blockObject[key]
		if !present {
			continue
		}
		switch key {
		case "text", "thinking", "signature":
			// `?? ""` keeps any value that is not null or undefined, and the deltas append to it with `+=`.
			if member != nil {
				member = jsToString(member)
			}
		}
		read[key] = member
	}
	record["content_block"] = read
	return true
}

func normalizeAnthropicMessageDelta(record map[string]any, js *anthropicEventJS) bool {
	if delta, present := record["delta"]; present && delta != nil {
		deltaObject, isObject := delta.(map[string]any)
		if !isObject {
			// `event.delta.stop_reason` is undefined on a value that is not an object.
			record["delta"] = map[string]any{}
		} else if !normalizeAnthropicStopDelta(deltaObject, js) {
			return false
		}
	}
	usage, present := record["usage"]
	if !present || usage == nil {
		return true
	}
	usageObject, isObject := usage.(map[string]any)
	if !isObject {
		// `if (event.usage)` reads every member below as undefined on a value that is not an object.
		delete(record, "usage")
		return true
	}
	if cacheCreation, present := usageObject["cache_creation"]; present {
		if _, isObject := cacheCreation.(map[string]any); !isObject {
			delete(usageObject, "cache_creation")
		}
	}
	if details, present := usageObject["output_tokens_details"]; present {
		if _, isObject := details.(map[string]any); !isObject {
			delete(usageObject, "output_tokens_details")
		}
	}
	return true
}

func normalizeAnthropicStopDelta(delta map[string]any, js *anthropicEventJS) bool {
	reason, present := delta["stop_reason"]
	if present && reason != nil {
		if _, isString := reason.(string); !isString {
			if jsTruthy(reason) {
				js.unhandledStopReason = true
				js.stopReasonText = jsToString(reason)
			}
			delete(delta, "stop_reason")
		}
	}
	// stop_details is read only for a "refusal", as `stopDetails?.explanation || ...`.
	details, present := delta["stop_details"]
	if !present || details == nil {
		return true
	}
	detailsObject, isObject := details.(map[string]any)
	if text, _ := delta["stop_reason"].(string); !isObject || text != "refusal" {
		delete(delta, "stop_details")
		return true
	}
	delete(detailsObject, "type")
	if explanation, present := detailsObject["explanation"]; present {
		if _, isString := explanation.(string); !isString && explanation != nil {
			if jsTruthy(explanation) {
				return false
			}
			delete(detailsObject, "explanation")
		}
	}
	return true
}

// numberOrFalsy keeps a number or null member, drops a falsy member that is not one (`x || 0` reads 0), and reports false for any other value.
func numberOrFalsy(object map[string]any, key string) bool {
	value, present := object[key]
	if !present || value == nil {
		return true
	}
	if _, isNumber := value.(json.Number); isNumber {
		return true
	}
	if jsTruthy(value) {
		return false
	}
	delete(object, key)
	return true
}

// anthropicRecord is a record's members as Pi's JSON.parse gives them, or nil for a record that is not an object.
func anthropicRecord(text string) map[string]any {
	decoder := json.NewDecoder(bytes.NewReader([]byte(text)))
	decoder.UseNumber()
	var record map[string]any
	if decoder.Decode(&record) != nil {
		return nil
	}
	return record
}

// jsReadError is the TypeError V8 throws for `object[key].property` when the member is null or absent, and nil when it holds a value. A value that is not an
// object reads property as undefined without throwing.
func jsReadError(object map[string]any, key, property string) error {
	value, present := object[key]
	switch {
	case !present:
		return fmt.Errorf("Cannot read properties of undefined (reading '%s')", property)
	case value == nil:
		return fmt.Errorf("Cannot read properties of null (reading '%s')", property)
	}
	return nil
}

// anthropicMessageStartReadErrors are the TypeErrors message_start throws (anthropic-messages.ts:666, :679): reading `event.message.id` before anything is
// recorded, and reading `event.message.usage.input_tokens` after the response id and model are.
func anthropicMessageStartReadErrors(text string) (atID, atUsage error) {
	record := anthropicRecord(text)
	if err := jsReadError(record, "message", "id"); err != nil {
		return err, nil
	}
	message, _ := record["message"].(map[string]any)
	return nil, jsReadError(message, "usage", "input_tokens")
}

// anthMessageKey records every value of m that its encoding reads (messageKey). It reports false for a message it cannot record whole, which is then encoded each time.
//
// A field added to anthMessage, anthContentBlock, anthToolChange, anthTool or what they hold must be written here: TestMessageKeysReadEveryField fails for a field the record does not read.
func anthMessageKey(k *messageKey, m *anthMessage) bool {
	k.text(m.Role)
	if !k.anthValue(m.Content) {
		return false
	}
	k.present(m.OutputConfig != nil)
	if m.OutputConfig != nil {
		k.text(string(m.OutputConfig.Effort))
	}
	return k.ok()
}

// anthValue writes a value of an any field of a message: a decoded JSON value, or the blocks a message or a tool result holds.
func (k *messageKey) anthValue(value any) bool {
	blocks, isBlocks := value.([]anthContentBlock)
	if !isBlocks {
		return k.json(value)
	}
	k.tag(keyBlocks)
	k.length(len(blocks), blocks == nil)
	for i := range blocks {
		if k.over {
			break
		}
		if !k.anthBlock(&blocks[i]) {
			return false
		}
	}
	return true
}

func (k *messageKey) anthBlock(b *anthContentBlock) bool {
	k.text(b.Type)
	k.text(b.Text)
	k.text(b.ID)
	k.text(b.Name)
	if !k.anthValue(b.Input) {
		return false
	}
	k.text(b.ToolUseID)
	if !k.anthValue(b.Content) {
		return false
	}
	k.optionalBool(b.IsError)
	k.present(b.Source != nil)
	if b.Source != nil {
		k.text(b.Source.Type)
		k.text(b.Source.MediaType)
		k.text(b.Source.Data)
	}
	k.text(b.Thinking)
	k.text(b.Signature)
	k.text(b.Data)
	k.present(b.Tool != nil)
	if b.Tool != nil {
		k.text(b.Tool.Type)
		k.text(b.Tool.Name)
		k.present(b.Tool.Definition != nil)
		if b.Tool.Definition != nil && !k.anthTool(b.Tool.Definition) {
			return false
		}
	}
	k.anthCacheControl(b.CacheControl)
	return k.ok()
}

func (k *messageKey) anthTool(t *anthTool) bool {
	k.text(t.Name)
	k.text(t.Description)
	if !k.json(t.EagerInputStream) {
		return false
	}
	k.optionalBool(t.Strict)
	if !k.object(t.InputSchema) {
		return false
	}
	k.order(t.inputSchemaOrder)
	k.boolean(t.DeferLoading)
	k.anthCacheControl(t.CacheControl)
	return k.ok()
}

func (k *messageKey) anthCacheControl(c *anthCacheControl) {
	k.present(c != nil)
	if c != nil {
		k.text(c.Type)
		k.text(c.TTL)
	}
}

// The chunk source is the body's ReadableStream reader: ReadChunk is `await reader.read()`, including the reactions Node spends before the read settles.

// anthropicReaderSource adapts an ordinary reader. It has no observable read readiness.
type anthropicReaderSource struct {
	reader io.Reader
	buffer []byte
}

func (source *anthropicReaderSource) ReadChunk() ([]byte, error) {
	if source.buffer == nil {
		source.buffer = make([]byte, 32*1024)
	}
	count, err := source.reader.Read(source.buffer)
	return source.buffer[:count], err
}

// anthropicPublishingSource publishes the producer's state before every read releases the executor, so a consumer that runs while the body is pending sees the mutations made since the last push.
type anthropicPublishingSource struct {
	openAIStreamChunkReader
	builder *assistantStreamBuilder
}

func (source anthropicPublishingSource) ReadChunk() ([]byte, error) {
	source.builder.publishPending()
	return source.openAIStreamChunkReader.ReadChunk()
}

var errAnthropicRequestAborted = errors.New("Request was aborted")

// anthropicSSEState is SseDecoderState.
type anthropicSSEState struct {
	event string
	data  []string
	// arena holds the lines of the records of one chunk; the lines of the record being read start at rawStart. A flushed record owns its lines as a slice of the arena that nothing appends to, and the arena is replaced, never reused, when it has no room (reserveLines).
	arena    []string
	rawStart int
}

// reserveLines makes room in the arena for n more lines, so the records of a chunk take one allocation of lines between them.
func (state *anthropicSSEState) reserveLines(n int) {
	if cap(state.arena)-len(state.arena) >= n {
		return
	}
	pending := len(state.arena) - state.rawStart
	arena := make([]string, pending, pending+n)
	copy(arena, state.arena[state.rawStart:])
	state.arena, state.rawStart = arena, 0
}

// flush is flushSseEvent.
func (state *anthropicSSEState) flush() (serverSentEvent, bool) {
	if state.event == "" && len(state.data) == 0 {
		state.rawStart = len(state.arena)
		return serverSentEvent{}, false
	}
	end := len(state.arena)
	event := serverSentEvent{Event: state.event, Data: strings.Join(state.data, "\n"), Raw: state.arena[state.rawStart:end:end]}
	state.rawStart = end
	state.event = ""
	compat.Clear(state.data)
	state.data = state.data[:0]
	return event, true
}

// decode is decodeSseLine.
func (state *anthropicSSEState) decode(line string) (serverSentEvent, bool) {
	if line == "" {
		return state.flush()
	}
	state.arena = append(state.arena, line)
	if strings.HasPrefix(line, ":") {
		return serverSentEvent{}, false
	}
	field, value, found := strings.Cut(line, ":")
	if !found {
		value = ""
	}
	value = strings.TrimPrefix(value, " ")
	switch field {
	case "event":
		state.event = value
	case "data":
		state.data = append(state.data, value)
	}
	return serverSentEvent{}, false
}

// webTextDecoder is a TextDecoder with the default UTF-8 label and ignoreBOM false, called with {stream: true} per chunk and once without options at the end.
type webTextDecoder struct {
	pending []byte
	started bool
}

func (decoder *webTextDecoder) decode(data []byte, stream bool) string {
	if text, ok := decoder.decodeValid(data, stream); ok {
		return string(text)
	}
	return string(decoder.decodeAppend(nil, data, stream))
}

// decodeTo appends the decoded text of data to dst.
func (decoder *webTextDecoder) decodeTo(dst, data []byte, stream bool) []byte {
	if text, ok := decoder.decodeValid(data, stream); ok {
		return append(dst, text...)
	}
	return decoder.decodeAppend(dst, data, stream)
}

// decodeValid decodes data when no sequence is pending and data is well-formed UTF-8, up to an incomplete sequence at its end that a streaming call keeps: the text is then data itself, without a leading byte order mark. ok is false for any other data, which decodeAppend decodes rune by rune.
func (decoder *webTextDecoder) decodeValid(data []byte, stream bool) (text []byte, ok bool) {
	if len(decoder.pending) > 0 {
		return nil, false
	}
	cut := len(data)
	if stream {
		cut -= incompleteUTF8Tail(data)
	}
	if !utf8.Valid(data[:cut]) {
		return nil, false
	}
	text = data[:cut]
	if cut < len(data) {
		decoder.pending = append([]byte(nil), data[cut:]...)
	}
	if cut > 0 && !decoder.started {
		decoder.started = true
		text = bytes.TrimPrefix(text, utf8BOM)
	}
	return text, true
}

// incompleteUTF8Tail is the length of the sequence at the end of data that is well-formed so far but incomplete.
func incompleteUTF8Tail(data []byte) int {
	for i := len(data) - 1; i >= 0 && i >= len(data)-utf8.UTFMax+1; i-- {
		if data[i]&0xc0 != 0x80 {
			if utf8.FullRune(data[i:]) {
				return 0
			}
			return len(data) - i
		}
	}
	return 0
}

func (decoder *webTextDecoder) decodeAppend(text, data []byte, stream bool) []byte {
	data = append(decoder.pending, data...)
	decoder.pending = nil
	for len(data) > 0 {
		r, size := utf8.DecodeRune(data)
		if r == utf8.RuneError && size == 1 {
			if stream && !utf8.FullRune(data) {
				decoder.pending = append([]byte(nil), data...)
				break
			}
			// A maximal subpart of an ill-formed sequence becomes one replacement character.
			text = utf8.AppendRune(text, utf8.RuneError)
			data = data[openAIInvalidUTF8Prefix(data):]
			decoder.started = true
			continue
		}
		wasStarted := decoder.started
		decoder.started = true
		data = data[size:]
		if !wasStarted && r == '\uFEFF' {
			continue
		}
		text = utf8.AppendRune(text, r)
	}
	return text
}

// anthropicSSEReader is iterateSseMessages. Its events are computed when a chunk arrives and yielded one per next(); the generator's internal state has no observable effect between yields.
type anthropicSSEReader struct {
	ctx     context.Context
	source  openAIStreamChunkReader
	suspend func()

	decoder webTextDecoder
	state   anthropicSSEState
	// buffer is the decoded text after the last line consumed; its first scanned bytes hold no line end that can be consumed yet.
	buffer  []byte
	scanned int
	queue   []serverSentEvent
	readErr error
	ended   bool
	closed  bool
	// delegating is true while iterateSseMessages is suspended inside `yield* sse.push(value)`
	// or `yield* sse.end()` (anthropic-messages.ts, Pi da7e26cc8). Resuming out of the sync
	// iterator adds one AsyncGeneratorYield await per element and one final done-step await
	// when the delegated array finishes.
	delegating bool
}

// anthropicLineBufferReuse is the largest line buffer the reader keeps once its lines are consumed.
const anthropicLineBufferReuse = 64 << 10

// anthropicConsumeLine is consumeLine. pig divergence (D121): a carriage return at the end of the buffer waits for the next chunk unless the stream has ended, because Pi ends the line there and the line feed that follows flushes the record without its data (pi-mono #10390).
func anthropicConsumeLine(text string, final bool) (line, rest string, ok bool) {
	index := strings.IndexAny(text, "\r\n")
	if index < 0 {
		return "", "", false
	}
	next := index + 1
	if !final && text[index] == '\r' && next == len(text) {
		return "", "", false
	}
	if text[index] == '\r' && next < len(text) && text[next] == '\n' {
		next++
	}
	return text[:index], text[next:], true
}

// drainLines applies consumeLine until it finds no line. The text up to the last line end that consumeLine would take becomes one string whose lines are substrings, so a line that spans many chunks is copied once and only the bytes of each new chunk are searched.
func (reader *anthropicSSEReader) drainLines(final bool) {
	buffer := reader.buffer
	search := buffer
	if !final && len(buffer) > 0 && buffer[len(buffer)-1] == '\r' {
		// anthropicConsumeLine does not take a carriage return that ends the buffer before the stream ends (D121).
		search = buffer[:len(buffer)-1]
	}
	if last := bytes.LastIndexAny(search[reader.scanned:], "\r\n"); last >= 0 {
		consumed := reader.scanned + last + 1
		segment := string(buffer[:consumed])
		// Every line of the segment, and the unterminated one of a final chunk, goes into the state's arena.
		reader.state.reserveLines(strings.Count(segment, "\n") + strings.Count(segment, "\r") + 2)
		if remainder := buffer[consumed:]; len(remainder) > 0 || cap(buffer) <= anthropicLineBufferReuse {
			reader.buffer = append(reader.buffer[:0], remainder...)
		} else {
			reader.buffer = nil
		}
		// Every line end in segment is decided: the byte after a carriage return inside it is known.
		for line, rest, ok := anthropicConsumeLine(segment, true); ok; line, rest, ok = anthropicConsumeLine(rest, true) {
			if event, ok := reader.state.decode(line); ok {
				reader.queue = append(reader.queue, event)
			}
		}
	}
	// What is left holds no line end, except a carriage return at its end that the next chunk decides.
	reader.scanned = len(reader.buffer)
	if reader.scanned > 0 && reader.buffer[reader.scanned-1] == '\r' {
		reader.scanned--
	}
	if !final {
		return
	}
	if len(reader.buffer) > 0 {
		if event, ok := reader.state.decode(string(reader.buffer)); ok {
			reader.queue = append(reader.queue, event)
		}
	}
	if event, ok := reader.state.flush(); ok {
		reader.queue = append(reader.queue, event)
	}
}

// next is one call of iterateSseMessages().next(): an event (its yield awaits the value), completion, or a thrown error.
//
//perf:hot
func (reader *anthropicSSEReader) next() (serverSentEvent, bool, error) {
	for {
		if len(reader.queue) > 0 {
			event := reader.queue[0]
			reader.queue[0] = serverSentEvent{}
			reader.queue = reader.queue[1:]
			// `yield* sse.push(value)` / `yield* sse.end()` wraps the sync array iterator via
			// AsyncFromSyncIterator: one await for the delegated step's promise adoption, plus
			// AsyncGeneratorYield's await of the yielded value (anthropic-messages.ts, Pi da7e26cc8).
			reader.suspend()
			reader.suspend()
			reader.delegating = true
			return event, true, nil
		}
		if reader.delegating {
			// Exhausting the delegated sync array iterator performs one final async-from-sync step
			// before iterateSseMessages resumes after `yield*`.
			reader.delegating = false
			reader.suspend()
		}
		if reader.ended || reader.closed {
			reader.closed = true
			return serverSentEvent{}, false, nil
		}
		if reader.ctx.Err() != nil {
			reader.closed = true
			return serverSentEvent{}, false, errAnthropicRequestAborted // anthropic-messages.ts:422-424
		}
		var data []byte
		var err error
		if reader.readErr != nil {
			err, reader.readErr = reader.readErr, nil
		} else {
			data, err = reader.source.ReadChunk() // anthropic-messages.ts:426 `await reader.read()`
		}
		if len(data) > 0 && err != nil {
			reader.readErr = err
			err = nil
		}
		switch {
		case err == nil:
			reader.buffer = reader.decoder.decodeTo(reader.buffer, data, true)
			reader.drainLines(false)
			if len(reader.queue) == 0 {
				// `yield* sse.push(value)` on an empty array still awaits the sync iterator's done step.
				reader.suspend()
			}
		case errors.Is(err, io.EOF):
			reader.buffer = reader.decoder.decodeTo(reader.buffer, nil, false)
			reader.drainLines(true)
			reader.ended = true
			if len(reader.queue) == 0 {
				// `yield* sse.end()` on an empty array creates the AsyncFromSyncIterator wrapper
				// and awaits its done step (two promise reactions in Node 24 V8).
				reader.suspend()
				reader.suspend()
			}
		default:
			reader.closed = true
			return serverSentEvent{}, false, err
		}
	}
}

// close is the return() the consumer's AsyncIteratorClose calls on a generator suspended at a yield: the return value is awaited before the finally block runs (anthropic-messages.ts:466 `reader.releaseLock()`).
func (reader *anthropicSSEReader) close() {
	if reader.closed {
		return
	}
	reader.closed = true
	if reader.delegating {
		// AsyncIteratorClose on `yield*` forwards return() to the sync iterator wrapper before
		// awaiting the outer generator's return value.
		reader.delegating = false
		reader.suspend()
	}
	reader.suspend()
}

// anthropicMessageEvents is ANTHROPIC_MESSAGE_EVENTS.
var anthropicMessageEvents = map[string]bool{
	"message_start": true, "message_delta": true, "message_stop": true,
	"content_block_start": true, "content_block_delta": true, "content_block_stop": true,
}

// anthropicEventReader is iterateAnthropicEvents over anthropicSSEReader, consumed by stream()'s for-await.
type anthropicEventReader struct {
	sse     *anthropicSSEReader
	suspend func()

	sawMessageStart bool
	sawMessageEnd   bool
	finished        bool
}

func newAnthropicEventReader(ctx context.Context, source openAIStreamChunkReader, suspend func()) *anthropicEventReader {
	return &anthropicEventReader{
		sse:     &anthropicSSEReader{ctx: ctx, source: source, suspend: suspend},
		suspend: suspend,
	}
}

// anthropicStreamEvent is a parsed record of iterateAnthropicEvents: its SSE record, the JSON text that parsed (repaired when the original did not), and the parsed value's type, which every consumer dispatches on. Type is empty when the value has no string type member.
type anthropicStreamEvent struct {
	serverSentEvent
	JSON string
	Type string
	// valid reports that encoding/json accepts JSON (json.Valid); see anthropicParseJSON.
	valid bool
}

// next is one iteration of stream()'s `for await (const event of iterateAnthropicEvents(...))`: it includes the reactions from the generator chain and the loop's own await of the result (anthropic-messages.ts:601).
//
//perf:hot
func (reader *anthropicEventReader) next() (anthropicStreamEvent, bool, error) {
	event, ok, err := reader.generate()
	reader.suspend() // The provider's for-await awaits iterateAnthropicEvents().next().
	if err != nil || !ok {
		reader.finished = true
	}
	return event, ok, err
}

func (reader *anthropicEventReader) generate() (anthropicStreamEvent, bool, error) {
	if reader.finished {
		return anthropicStreamEvent{}, false, nil
	}
	for {
		sse, ok, err := reader.sse.next()
		reader.suspend() // `for await (const sse of iterateSseMessages(...))` awaits next() (anthropic-messages.ts:481).
		if err != nil {
			return anthropicStreamEvent{}, false, err // A throwing iterator is not closed.
		}
		if !ok {
			break
		}
		if sse.Event == "error" {
			reader.closeSSE()
			return anthropicStreamEvent{}, false, errors.New(sse.Data)
		}
		if !anthropicMessageEvents[sse.Event] {
			continue
		}
		text, valid, err := anthropicParseJSON(sse.Data)
		var eventType string
		if err == nil {
			eventType, err = anthropicRecordType(text)
		}
		if err != nil {
			reader.closeSSE()
			return anthropicStreamEvent{}, false, &anthropicSSEParseError{sse: sse, cause: err}
		}
		// The SSE event name only admits the record; the parsed value's type decides what it is (anthropic-messages.ts:552-556).
		switch eventType {
		case "message_start":
			reader.sawMessageStart = true
		case "message_stop":
			reader.sawMessageEnd = true
		}
		reader.suspend() // `yield event` awaits its operand (anthropic-messages.ts:497).
		return anthropicStreamEvent{serverSentEvent: sse, JSON: text, Type: eventType, valid: valid}, true, nil
	}
	if reader.sawMessageStart && !reader.sawMessageEnd {
		return anthropicStreamEvent{}, false, errors.New("Anthropic stream ended before message_stop")
	}
	return anthropicStreamEvent{}, false, nil
}

// closeSSE is AsyncIteratorClose on the SSE generator: it awaits the generator's return() promise.
func (reader *anthropicEventReader) closeSSE() {
	reader.sse.close()
	reader.suspend()
}

// close is AsyncIteratorClose on this generator after the provider's loop body threw: return() resumes the suspended yield with an awaited return value, closes the inner iterator, and the loop awaits the returned promise.
func (reader *anthropicEventReader) close() {
	if reader.finished {
		return
	}
	reader.finished = true
	reader.suspend()
	reader.closeSSE()
	reader.suspend()
}

// anthropicRecordType is `event.type` for the provider's switch (anthropic-messages.ts:551-556): reading a member of null throws, and any other value gives anthropicEventType's answer.
func anthropicRecordType(text string) (string, error) {
	if strings.TrimSpace(text) == "null" {
		return "", errors.New("Cannot read properties of null (reading 'type')")
	}
	return anthropicEventType(text), nil
}

type anthropicSSEParseError struct {
	sse   serverSentEvent
	cause error
}

func (err *anthropicSSEParseError) Error() string {
	return "Could not parse Anthropic SSE event " + err.sse.Event + ": " + err.cause.Error() + "; data=" + err.sse.Data + "; raw=" + strings.Join(err.sse.Raw, `\n`)
}

func (err *anthropicSSEParseError) Unwrap() error { return err.cause }

// anthropicParseJSON is parseJsonWithRepair (packages/ai/src/utils/json-parse.ts:85-95): it returns the text that parses, repaired when the original does not, or V8's JSON.parse message for the text that was last tried. valid reports that encoding/json also accepts the returned text (json.Valid); JSON.parse accepts text it rejects, such as nesting deeper than its limit.
func anthropicParseJSON(data string) (text string, valid bool, err error) {
	if jsonwire.Valid(data) {
		return data, true, nil
	}
	err = jsonparse.Validate([]byte(data))
	if err == nil {
		return data, false, nil
	}
	repaired := repairJSON(data)
	if repaired == data {
		return "", false, err
	}
	if jsonwire.Valid(repaired) {
		return repaired, true, nil
	}
	if err := jsonparse.Validate([]byte(repaired)); err != nil {
		return "", false, err
	}
	return repaired, false, nil
}

// anthropicEventType is `event.type` of a parsed, non-null event when it is a string, and "" otherwise (anthropic-messages.ts:551-556). It walks the top-level members of the already validated JSON without allocating for an ordinary event: the member name is matched exactly and the last duplicate wins, as in JSON.parse (encoding/json would also match a case variant such as "TYPE").
func anthropicEventType(parsed string) string {
	i := anthropicSkipSpace(parsed, 0)
	if i >= len(parsed) || parsed[i] != '{' {
		return ""
	}
	value := ""
	for i = anthropicSkipSpace(parsed, i+1); i < len(parsed) && parsed[i] == '"'; {
		end, escaped := anthropicStringEnd(parsed, i)
		key := parsed[i+1 : end-1]
		if escaped {
			var decoded string
			if json.Unmarshal(jsonwire.Bytes(parsed[i:end]), &decoded) != nil {
				return ""
			}
			key = decoded
		}
		i = anthropicSkipSpace(parsed, end)
		if i >= len(parsed) || parsed[i] != ':' {
			return ""
		}
		start := anthropicSkipSpace(parsed, i+1)
		i = anthropicValueEnd(parsed, start)
		if key == "type" {
			value = parsed[start:i]
		}
		i = anthropicSkipSpace(parsed, i)
		if i >= len(parsed) || parsed[i] != ',' {
			break
		}
		i = anthropicSkipSpace(parsed, i+1)
	}
	//portlint:allow utf16units the byte length only checks that the raw JSON token holds two quote bytes
	if len(value) < 2 || value[0] != '"' {
		return ""
	}
	if !strings.ContainsRune(value, '\\') {
		return value[1 : len(value)-1]
	}
	var eventType string
	_ = json.Unmarshal(jsonwire.Bytes(value), &eventType)
	return eventType
}

func anthropicSkipSpace(data string, i int) int {
	for i < len(data) && (data[i] == ' ' || data[i] == '\t' || data[i] == '\n' || data[i] == '\r') {
		i++
	}
	return i
}

// anthropicStringEnd returns the index after the string that starts at data[start], and whether it holds an escape.
func anthropicStringEnd(data string, start int) (int, bool) {
	escaped := false
	for i := start + 1; i < len(data); i++ {
		switch data[i] {
		case '\\':
			escaped = true
			i++
		case '"':
			return i + 1, escaped
		}
	}
	return len(data), escaped
}

// anthropicValueEnd returns the index after the JSON value that starts at data[start].
func anthropicValueEnd(data string, start int) int {
	depth := 0
	for i := start; i < len(data); i++ {
		switch c := data[i]; c {
		case '"':
			i, _ = anthropicStringEnd(data, i)
			if depth == 0 {
				return i
			}
			i--
		case '{', '[':
			depth++
		case '}', ']':
			if depth == 0 {
				return i
			}
			depth--
			if depth == 0 {
				return i + 1
			}
		case ',', ' ', '\t', '\n', '\r':
			if depth == 0 {
				return i
			}
		}
	}
	return len(data)
}

// webTextBytes is `await response.text()` over the body bytes (fetchBodyText). Well-formed text without a leading byte order mark is returned as is.
func webTextBytes(body []byte) []byte {
	if utf8.Valid(body) && !bytes.HasPrefix(body, utf8BOM) {
		return body
	}
	return []byte(fetchBodyText(body))
}

// readWebText reads a response body to its end as `response.text()` decodes it.
func readWebText(body io.Reader) ([]byte, error) {
	data, err := io.ReadAll(body)
	return webTextBytes(data), err
}

// anthStartInput is the input member of a content_block_start record, read as JSON.parse reads it. encoding/json refuses a number out of float64 range
// where an interface is wanted and ends the turn; JSON.parse reads it as an infinity, which the stream keeps in the call's arguments until the streamed
// text replaces them at content_block_stop (anthropic-messages.ts:659-674, :743-747).
type anthStartInput struct{ value any }

func (input *anthStartInput) UnmarshalJSON(data []byte) error {
	value, ok := jsonParseValue(string(data))
	if !ok {
		return errors.New("invalid JSON in a tool_use input")
	}
	input.value = value
	return nil
}
