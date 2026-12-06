package codingagent

import (
	"testing"

	"github.com/MichaelKinsy/PiG/ai"
)

type interfaceAuthRuntime struct {
	auth map[string]bool
}

func (r interfaceAuthRuntime) GetModels(string) []RuntimeModel { return nil }
func (r interfaceAuthRuntime) HasConfiguredAuth(provider string) bool {
	return r.auth[provider]
}

// TestResolveCliModelAcceptsRawInterfaceModelIDs checks the two generic
// interfaces: --provider selects OpenAI or Anthropic, and --model is the raw
// model id the API defines. Without --provider, a configured interface is
// selected, and OpenAI is the default.
func TestResolveCliModelAcceptsRawInterfaceModelIDs(t *testing.T) {
	both := interfaceAuthRuntime{auth: map[string]bool{"openai": true, "anthropic": true}}
	anthropicOnly := interfaceAuthRuntime{auth: map[string]bool{"anthropic": true}}
	none := interfaceAuthRuntime{}

	cases := []struct {
		name      string
		provider  string
		model     string
		thinking  string
		runtime   interfaceAuthRuntime
		wantID    string
		wantProv  string
		wantAPI   ai.API
		wantThink ai.ThinkingLevel
	}{
		{"raw id defaults to openai", "", "gpt-4o", "", both, "gpt-4o", "openai", ai.APIOpenAICompletions, ""},
		{"raw id picks the only configured interface", "", "claude-sonnet-4-5", "", anthropicOnly, "claude-sonnet-4-5", "anthropic", ai.APIAnthropicMessages, ""},
		{"raw id defaults to openai without auth", "", "gpt-4o", "", none, "gpt-4o", "openai", ai.APIOpenAICompletions, ""},
		{"explicit openai provider", "openai", "gpt-5", "", both, "gpt-5", "openai", ai.APIOpenAICompletions, ""},
		{"explicit anthropic provider", "anthropic", "claude-opus-5", "", none, "claude-opus-5", "anthropic", ai.APIAnthropicMessages, ""},
		{"optional openai prefix", "", "openai/gpt-4o", "", both, "gpt-4o", "openai", ai.APIOpenAICompletions, ""},
		{"optional anthropic prefix", "", "anthropic/claude-sonnet-4-5", "", both, "claude-sonnet-4-5", "anthropic", ai.APIAnthropicMessages, ""},
		{"thinking suffix on a raw id", "", "gpt-5:low", "", both, "gpt-5", "openai", ai.APIOpenAICompletions, ai.ThinkingLevel("low")},
		{"thinking flag on a raw id", "anthropic", "claude-opus-5", "high", none, "claude-opus-5", "anthropic", ai.APIAnthropicMessages, ai.ThinkingLevel("high")},
	}
	for _, tc := range cases {
		result := ResolveCliModel(tc.provider, tc.model, tc.thinking, false, tc.runtime)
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

	if result := ResolveCliModel("google", "gemini-2.5-pro", "", false, none); result.Error == "" {
		t.Fatal("a non-interface provider resolved, want an error")
	}
}
