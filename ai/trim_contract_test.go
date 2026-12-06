package ai

import (
	"encoding/json"
	"reflect"
	"sort"
	"testing"
)

// TestProviderSurface pins the provider layer of this build: no preset model
// catalog, no built-in OAuth flow, and only the OpenAI and Anthropic public API
// interfaces.
func TestProviderSurface(t *testing.T) {
	if got := ListProviders(); !reflect.DeepEqual(got, []string{"anthropic", "openai"}) {
		t.Fatalf("ListProviders() = %v, want [anthropic openai]", got)
	}
	if len(GeneratedModels) != 0 {
		t.Fatalf("built-in catalog has %d models, want none", len(GeneratedModels))
	}
	for _, provider := range []string{"anthropic", "openai"} {
		if models := ListModels(provider); len(models) != 0 {
			t.Fatalf("%s presets %d models", provider, len(models))
		}
	}

	apis := RegisteredAPIs()
	sort.Slice(apis, func(i, j int) bool { return apis[i] < apis[j] })
	wantAPIs := []API{APIAnthropicMessages, APIOpenAICompletions, APIOpenAIResponses}
	if !reflect.DeepEqual(apis, wantAPIs) {
		t.Fatalf("RegisteredAPIs() = %v, want %v", apis, wantAPIs)
	}

	var providers []string
	for _, provider := range APIKeyProviders() {
		providers = append(providers, provider.ID)
	}
	if !reflect.DeepEqual(providers, []string{"anthropic", "openai"}) {
		t.Fatalf("APIKeyProviders() = %v, want [anthropic openai]", providers)
	}

	if oauth := GetOAuthProviders(); len(oauth) != 0 {
		t.Fatalf("built-in OAuth providers = %d, want none", len(oauth))
	}
	for _, id := range []string{"anthropic", "openai"} {
		auth, err := BuiltinProviderAuth(id)
		if err != nil {
			t.Fatalf("BuiltinProviderAuth(%s): %v", id, err)
		}
		if auth.APIKey == nil {
			t.Fatalf("%s has no API-key auth", id)
		}
		if auth.OAuth != nil {
			t.Fatalf("%s still exposes OAuth", id)
		}
	}

	if builtins := BuiltinProviders(); len(builtins) != 2 {
		t.Fatalf("BuiltinProviders() built %d providers, want 2", len(builtins))
	}
}

// TestCatalogRecordIdentity checks the no-preset record path: a record is JSON
// and is returned unchanged, while a derived identity rewrites only id and name.
func TestCatalogRecordIdentity(t *testing.T) {
	record := `{"id":"base","name":"Base","extra":{"id":"keep"}}`
	if got := ResolveCatalogRecord(record); got != record {
		t.Fatalf("ResolveCatalogRecord changed %q to %q", record, got)
	}
	derived := deriveCatalogRecord(record, "variant", "Variant")
	var object map[string]any
	if err := json.Unmarshal([]byte(derived), &object); err != nil {
		t.Fatalf("derived record is not JSON: %v", err)
	}
	if object["id"] != "variant" || object["name"] != "Variant" {
		t.Fatalf("derived record = %s", derived)
	}
	extra, _ := object["extra"].(map[string]any)
	if extra["id"] != "keep" {
		t.Fatalf("derived record changed a nested member: %s", derived)
	}
}
