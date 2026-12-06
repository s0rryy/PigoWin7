package ai

import (
	compat "github.com/MichaelKinsy/PiG/internal/compat"
)

// builtinProviderNames mirrors the `name` field of every built-in provider in
// upstream packages/ai/src/providers/*.ts. Upstream renders this name in the
// login selector (interactive-mode.ts:getLoginProviderOptions) and in login
// status labels, so the port must use the same strings.
var builtinProviderNames = compat.OnceValue(func() map[string]string {
	return map[string]string{
		"anthropic": "Anthropic",
		"openai":    "OpenAI",
	}
})

// ProviderDisplayName returns the upstream provider.name for a built-in
// provider, or providerID when the provider is not in the catalog.
func ProviderDisplayName(providerID string) string {
	if name, ok := builtinProviderNames()[providerID]; ok {
		return name
	}
	return providerID
}

// builtinProviderBaseURLs mirrors the `baseUrl` of each built-in provider in upstream packages/ai/src/providers/*.ts. It is the provider-level default that bug reports and provider composition read; model catalogs carry their own per-model base URLs. A provider with no entry declares none upstream.
var builtinProviderBaseURLs = compat.OnceValue(func() map[string]string {
	return map[string]string{
		"anthropic": "https://api.anthropic.com",
		"openai":    "https://api.openai.com/v1",
	}
})

// ProviderBaseURL returns the upstream provider.baseUrl of a built-in provider, or "" when the provider declares none.
func ProviderBaseURL(providerID string) string { return builtinProviderBaseURLs()[providerID] }
