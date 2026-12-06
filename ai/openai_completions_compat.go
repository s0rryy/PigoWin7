package ai

import (
	"reflect"
	"strings"

	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
)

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
