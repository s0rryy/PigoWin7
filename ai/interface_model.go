package ai

import "strings"

// InterfaceModel builds a chat model for an OpenAI or Anthropic public API
// model id when no catalog entry or models.json model defines it. The id is
// passed to the API unchanged; the capabilities are conservative defaults.
func InterfaceModel(providerID, modelID string) *Model {
	api, _, ok := InterfaceAPI(providerID)
	if !ok {
		return nil
	}
	return InterfaceModelWithAPI(providerID, api, modelID)
}

// InterfaceModelWithAPI is InterfaceModel for an explicit API of the provider.
func InterfaceModelWithAPI(providerID string, api API, modelID string) *Model {
	if modelID == "" || !InterfaceAPIBelongsTo(providerID, api) {
		return nil
	}
	_, baseURL, _ := InterfaceAPI(providerID)
	return (&GeneratedModel{
		ID:              modelID,
		Provider:        providerID,
		DisplayName:     modelID,
		API:             api,
		BaseURL:         baseURL,
		ContextWindow:   128000,
		MaxOutputTokens: 16384,
		Capabilities:    []string{"text"},
	}).ToModel()
}

// InterfaceAPI returns the default API and base URL of a public interface
// provider. OpenAI defaults to the Chat Completions API; the
// openai-responses spec prefix selects the Responses API.
func InterfaceAPI(providerID string) (API, string, bool) {
	switch providerID {
	case "anthropic":
		return APIAnthropicMessages, "https://api.anthropic.com", true
	case "openai":
		return APIOpenAICompletions, "https://api.openai.com/v1", true
	}
	return "", "", false
}

// InterfaceAPIBelongsTo reports whether api is one of providerID's public
// interfaces.
func InterfaceAPIBelongsTo(providerID string, api API) bool {
	switch providerID {
	case "openai":
		return api == APIOpenAICompletions || api == APIOpenAIResponses
	case "anthropic":
		return api == APIAnthropicMessages
	}
	return false
}

// IsInterfaceProvider reports whether providerID is one of the public
// interfaces this build keeps.
func IsInterfaceProvider(providerID string) bool {
	_, _, ok := InterfaceAPI(providerID)
	return ok
}

// ParseInterfaceSpec maps a provider spec prefix to its provider and default
// API. This build has two generic interfaces: OpenAI (Chat Completions) and
// Anthropic (Messages). The model id is not part of the spec prefix.
func ParseInterfaceSpec(prefix string) (providerID string, api API, explicitAPI bool, ok bool) {
	switch strings.ToLower(strings.TrimSpace(prefix)) {
	case "openai":
		return "openai", APIOpenAICompletions, false, true
	case "anthropic":
		return "anthropic", APIAnthropicMessages, false, true
	}
	return "", "", false, false
}
