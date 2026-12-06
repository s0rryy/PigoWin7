package codingagent

import (
	"testing"

	"github.com/MichaelKinsy/PiG/ai"
)

type emptyResolverRuntime struct{}

func (emptyResolverRuntime) GetModels(string) []RuntimeModel { return nil }
func (emptyResolverRuntime) HasConfiguredAuth(string) bool   { return true }

// TestResolveCliModelAcceptsInterfaceModelIDs checks that --model accepts the
// model id an OpenAI or Anthropic API defines without a preset catalog.
func TestResolveCliModelAcceptsInterfaceModelIDs(t *testing.T) {
	cases := []struct {
		name      string
		provider  string
		model     string
		thinking  string
		wantID    string
		wantProv  string
		wantAPI   ai.API
		wantThink ai.ThinkingLevel
	}{
		{"openai prefix", "", "openai/gpt-4o", "", "gpt-4o", "openai", ai.APIOpenAICompletions, ""},
		{"anthropic prefix", "", "anthropic/claude-sonnet-4-5", "", "claude-sonnet-4-5", "anthropic", ai.APIAnthropicMessages, ""},
		{"explicit provider", "openai", "gpt-5", "", "gpt-5", "openai", ai.APIOpenAICompletions, ""},
		{"prefixed model with explicit provider", "openai", "openai/gpt-5", "", "gpt-5", "openai", ai.APIOpenAICompletions, ""},
		{"model id suffix", "", "openai/gpt-5:low", "", "gpt-5", "openai", ai.APIOpenAICompletions, ai.ThinkingLevel("low")},
		{"thinking flag", "anthropic", "claude-opus-5", "high", "claude-opus-5", "anthropic", ai.APIAnthropicMessages, ai.ThinkingLevel("high")},
		{"openai-completions alias", "", "openai-completions/gpt-4o", "", "gpt-4o", "openai", ai.APIOpenAICompletions, ""},
		{"openai-responses alias", "", "openai-responses/gpt-5", "", "gpt-5", "openai", ai.APIOpenAIResponses, ""},
		{"anthropic-messages alias", "", "anthropic-messages/claude-sonnet-4-5", "", "claude-sonnet-4-5", "anthropic", ai.APIAnthropicMessages, ""},
		{"explicit API provider", "openai-responses", "gpt-5", "", "gpt-5", "openai", ai.APIOpenAIResponses, ""},
	}
	for _, tc := range cases {
		result := ResolveCliModel(tc.provider, tc.model, tc.thinking, false, emptyResolverRuntime{})
		if result.Error != "" || result.Model == nil {
			t.Errorf("%s: error %q", tc.name, result.Error)
			continue
		}
		if result.Model.Provider != tc.wantProv || result.Model.ID != tc.wantID {
			t.Errorf("%s: model = %s/%s, want %s/%s", tc.name, result.Model.Provider, result.Model.ID, tc.wantProv, tc.wantID)
		}
		native := result.Model.NativeModel
		if native == nil {
			t.Errorf("%s: no native model", tc.name)
			continue
		}
		if native.ProviderMeta.API != tc.wantAPI {
			t.Errorf("%s: api = %s, want %s", tc.name, native.ProviderMeta.API, tc.wantAPI)
		}
		if tc.wantThink != "" && result.ThinkingLevel != tc.wantThink {
			t.Errorf("%s: thinking = %q, want %q", tc.name, result.ThinkingLevel, tc.wantThink)
		}
		if tc.wantThink != "" && tc.wantThink != ai.ThinkingLevel(ai.ThinkingOff) && !native.ProviderMeta.Reasoning {
			t.Errorf("%s: reasoning is off with thinking %q", tc.name, tc.wantThink)
		}
	}

	if result := ResolveCliModel("", "gpt-4o", "", false, emptyResolverRuntime{}); result.Error == "" {
		t.Fatal("a bare model id without a provider resolved, want an error")
	}
	if result := ResolveCliModel("google", "gemini-2.5-pro", "", false, emptyResolverRuntime{}); result.Error == "" {
		t.Fatal("a non-interface provider resolved, want an error")
	}
}
