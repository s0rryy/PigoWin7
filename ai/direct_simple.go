package ai

import (
	"context"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"strings"
)

// Ports packages/ai/src/api/anthropic-messages.ts
// Ports packages/ai/src/api/azure-openai-responses.ts
// Ports packages/ai/src/api/bedrock-converse-stream.ts
// Ports packages/ai/src/api/google-generative-ai.ts
// Ports packages/ai/src/api/mistral-conversations.ts
// Ports packages/ai/src/api/openai-codex-responses.ts
// Ports packages/ai/src/api/openai-completions.ts
// Ports packages/ai/src/api/openai-responses.ts

// StreamSimple invokes a direct API implementation with model metadata and simple options. Omitted Anthropic reasoning explicitly disables thinking where the selected model permits it. Bedrock leaves authentication to the AWS credential chain or an optional bearer token, and Google Vertex to Application Default Credentials or an express-mode key. Other APIs reject missing request authentication before an event stream exists.
func StreamSimple(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	if model == nil {
		return nil, fmt.Errorf("model is nil")
	}
	return streamSimpleAs(ctx, model.ProviderMeta.API, model, transcript, options)
}

// streamSimpleAs is the simple stream of one API for a model: the API module's streamSimple builds its request from the model's
// fields whatever the model's own api says, so the legacy per-API aliases pass their API explicitly.
func streamSimpleAs(ctx context.Context, api API, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	meta := model.ProviderMeta
	meta.API = api
	// upstream: compat.ts:290-293 (streamSimple resolves the api before the provider asserts any key)
	if !directAPIKnown(api) {
		return nil, NoAPIProviderError(api)
	}
	if err := strippedDirectAPIError(api, model, options.Env); err != nil {
		return nil, err
	}
	key, err := directSimpleAPIKey(meta, options)
	if err != nil {
		// The module's streamSimple asserts the key before its stream exists (for example openai-completions.ts streamSimple), so lazyApi's setup rejects.
		return nil, &lazySetupError{err: err}
	}
	provider, err := directAPIProviderFor(api, model, key, options.Env)
	if err != nil {
		return nil, err
	}
	options.IsReasoning = model.ProviderMeta.Reasoning
	if api == APIMistralConversations {
		// upstream: mistral-conversations.ts:streamSimple builds its MistralOptions from the base options and the reasoning level only: the raw promptMode and reasoningEffort of MistralOptions are not read.
		options.PromptMode, options.ReasoningEffort = "", ""
	}
	applyOmittedReasoningFor(api, model, &options)
	if api == APIBedrockConverseStream {
		// upstream: packages/ai/src/api/bedrock-converse-stream.ts:streamSimple builds BedrockOptions from buildBaseOptions, the tool choice and the reasoning level and budgets only: region, profile, bearer token, thinking display, interleaved thinking and request metadata are dropped, and without a reasoning level so are the budgets.
		options.Region, options.Profile, options.BearerToken, options.ThinkingDisplay, options.InterleavedThinking, options.RequestMetadata, options.RequestMetadataOrder = "", "", "", "", nil, nil, nil
		if options.Thinking == "" {
			options.ThinkingBudgets = nil
		}
	}
	options.ModelCost = model.CostRates()
	return provider.Stream(ctx, transcript, BuildBaseOptions(model, transcript, options, ""))
}

func directSimpleAPIKey(meta ProviderMetadata, options StreamOptions) (string, error) {
	if options.APIKey != "" {
		return options.APIKey, nil
	}
	allowed := []string{}
	switch meta.API {
	case APIBedrockConverseStream:
		// upstream: packages/ai/src/api/bedrock-converse-stream.ts:streamSimple
		return "", nil
	case APIGoogleVertex:
		// upstream: packages/ai/src/api/google-vertex.ts:313-321 (streamSimple asserts no key) and :430-434 (resolveApiKey: no key selects Application Default Credentials)
		return "", nil
	case APIAnthropicMessages:
		allowed = []string{"authorization", "x-api-key", "cf-aig-authorization"}
	case APIOpenAICompletions, APIOpenAIResponses:
		allowed = []string{"authorization", "cf-aig-authorization"}
	}
	for name, value := range options.Headers {
		if value == nil || trimJSWhitespace(*value) == "" {
			continue
		}
		for _, accepted := range allowed {
			if strings.EqualFold(name, accepted) {
				if meta.API == APIAnthropicMessages {
					return "", nil
				}
				return "unused", nil
			}
		}
	}
	// upstream: packages/ai/src/api/anthropic-messages.ts:935-937 (streamSimple skips the assertion for federation)
	if meta.API == APIAnthropicMessages && getAnthropicFederation(meta.ProviderID, "", anthropicHeadersFromProviderHeaders(options.Headers), options.Env) != nil {
		return "", nil
	}
	return "", fmt.Errorf("No API key for provider: %s", meta.ProviderID)
}

func directAPIProvider(model *Model, key string, env ProviderEnv) (Provider, error) {
	return directAPIProviderFor(model.ProviderMeta.API, model, key, env)
}

// directAPIProviderFor builds the provider of api for the model's fields (base URL, headers, compat), whatever the model's own api says.
func directAPIProviderFor(api API, model *Model, key string, env ProviderEnv) (Provider, error) {
	meta := model.ProviderMeta
	switch api {
	case APIAnthropicMessages:
		return NewAnthropicProvider(AnthropicConfig{ModelMetadata: model, APIKey: key, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers, Compat: meta.Compat, Env: env}), nil
	case APIOpenAICompletions:
		return NewOpenAIProvider(OpenAIConfig{ModelMetadata: model, APIKey: key, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers, Compat: meta.Compat, Env: env, ThinkingLevelMap: model.ThinkingLevelMap, SamplingParams: model.SamplingParams, SamplingParamsByThinkingLevel: model.SamplingParamsByThinkingLevel, SamplingParamsOrder: model.SamplingParamsOrder, SamplingParamsByThinkingLevelOrder: model.SamplingParamsByThinkingLevelOrder}), nil
	case APIOpenAIResponses:
		return NewOpenAIResponsesProvider(OpenAIResponsesConfig{ModelMetadata: model, APIKey: key, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers, Compat: meta.Compat, Env: env, ThinkingLevelMap: model.ThinkingLevelMap, SamplingParams: model.SamplingParams, SamplingParamsByThinkingLevel: model.SamplingParamsByThinkingLevel, SamplingParamsOrder: model.SamplingParamsOrder, SamplingParamsByThinkingLevelOrder: model.SamplingParamsByThinkingLevelOrder, IsReasoning: meta.Reasoning}), nil
	default:
		return nil, NoAPIProviderError(api)
	}
}

// directAPIKnown reports whether directAPIProviderFor builds a provider for api: the cases of its switch.
func directAPIKnown(api API) bool {
	switch api {
	case APIAnthropicMessages, APIOpenAICompletions, APIOpenAIResponses:
		return true
	}
	return false
}

// ApplyOmittedReasoning sets the native thinking options a simple stream sends for its API: Anthropic disables thinking when `reasoning` is omitted, Google and Vertex send `thinking: { enabled: false }` unless the caller supplied native thinking, and OpenAI Codex computes `reasoningEffort` from `Thinking` alone (sending `"none"` on reasoning models when omitted/off so `configuration_update` keeps the prompt cache).
func ApplyOmittedReasoning(model *Model, options *StreamOptions) {
	applyOmittedReasoningFor(model.ProviderMeta.API, model, options)
}

func applyOmittedReasoningFor(api API, model *Model, options *StreamOptions) {
	if options.Thinking != "" {
		return
	}
	switch api {
	case APIAnthropicMessages:
		// upstream: packages/ai/src/api/anthropic-messages.ts:streamSimple
		options.ThinkingEnabled = compat.Ptr(false)
	}
}
