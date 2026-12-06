package ai

// Ports packages/ai/src/providers/all.ts (built-in model accessors and provider assembly), providers/typesafe.ts,
// providers/cloudflare-workers-ai.ts and the classifier registrations of providers/{opencode,openrouter,
// vercel-ai-gateway}.ts.
//
// Ports packages/ai/src/providers/github-copilot.ts (its classifier registration: builtinClassifiers, the typesafe-system-one entry).

import (
	"context"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
)

// GetBuiltinClassifierModels lists the built-in classifier models of one provider, in catalog order. The models are
// copies: changing one does not change the catalog.
func GetBuiltinClassifierModels(provider string) []*ClassifierModel {
	var models []*ClassifierModel
	for i := range GeneratedClassifierModels {
		if GeneratedClassifierModels[i].Provider == provider {
			models = append(models, cloneClassifierModel(&GeneratedClassifierModels[i]))
		}
	}
	return models
}

// GetBuiltinClassifierModel reads one built-in classifier model, or nil.
func GetBuiltinClassifierModel(provider, id string) *ClassifierModel {
	for i := range GeneratedClassifierModels {
		if model := &GeneratedClassifierModels[i]; model.Provider == provider && model.ID == id {
			return cloneClassifierModel(model)
		}
	}
	return nil
}

func cloneClassifierModel(model *ClassifierModel) *ClassifierModel {
	clone := *model
	clone.Headers = cloneStringMap(model.Headers)
	clone.Input = slices.Clone(model.Input)
	return &clone
}

// GetBuiltinModels lists the built-in chat models of one provider.
func GetBuiltinModels(provider string) []*Model {
	if provider == "" {
		return nil
	}
	var models []*Model
	for _, generated := range ListModels(provider) {
		models = append(models, generated.ToModel())
	}
	return models
}

// GetAllBuiltinModels lists the built-in chat, image and classifier models of one provider.
func GetAllBuiltinModels(provider string) []AnyModel {
	var models []AnyModel
	for _, model := range GetBuiltinModels(provider) {
		models = append(models, model)
	}
	for _, image := range GetImageModels(BuiltinImageProvider(provider)) {
		models = append(models, &image)
	}
	for _, classifier := range GetBuiltinClassifierModels(provider) {
		models = append(models, classifier)
	}
	return models
}

// builtinClassifiers are the classifier implementations of the providers that serve classifier models.
func builtinClassifiers(provider string) ProviderClassifierMap {
	if provider == "openai" {
		return ProviderClassifierMap{ClassifierAPIOpenAIDecisions: OpenAIDecisionsAPI()}
	}
	return nil
}

// builtinFilterAllModels are the availability policies of the providers that hide models for some credentials
// (providers/openai.ts filterAllModels).
var builtinFilterAllModels = map[string]func([]AnyModel, *Credential) []AnyModel{
	"openai": func(models []AnyModel, credential *Credential) []AnyModel {
		if credential == nil || credential.Type != CredentialOAuth {
			return models
		}
		return slices.DeleteFunc(slices.Clone(models), func(model AnyModel) bool { return IsModelType(model, ModelTypeClassifier) })
	},
}

// builtinStreamWrappers are the providers whose upstream constructor wraps its API streams (providers/opencode.ts, opencode-go.ts: withOpenCodeSessionHeader).
var builtinStreamWrappers = map[string]func(*ProviderStreams) *ProviderStreams{}

func withBuiltinStreamWrapper(id string, streams *ProviderStreams) *ProviderStreams {
	if wrap := builtinStreamWrappers[id]; wrap != nil {
		return wrap(streams)
	}
	return streams
}

// builtinModuleStream is a built-in provider's API module stream: StreamSimple with the module's own failures ending the stream (APIModuleStream).
func builtinModuleStream(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return APIModuleStream(ctx, model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
		return StreamSimple(ctx, model, transcript, options)
	})
}

// builtinProvider assembles one built-in provider: its chat models routed through the registered API implementations,
// its image models and its classifier models.
func builtinProvider(id string) *ModelsProvider {
	auth, err := BuiltinProviderAuth(id)
	if err != nil {
		panic(err)
	}
	options := CreateProviderOptions{ID: id, Name: compat.Ptr(ProviderDisplayName(id)), BaseURL: builtinProviderBaseURLs()[id], Auth: auth, Models: GetAllBuiltinModels(id), FilterAllModels: builtinFilterAllModels[id], Classifiers: builtinClassifiers(id)}
	// The provider interface exists even without preset models: a model the
	// user configures for this provider routes through the same API module.
	options.API = withBuiltinStreamWrapper(id, &ProviderStreams{Stream: builtinModuleStream, StreamSimple: builtinModuleStream})
	return CreateProvider(options)
}

// builtinProviderConstructors lists the per-provider constructors (providers/all.ts builtinModels): BuiltinProviders builds each provider through its own constructor.
var builtinProviderConstructors = map[string]func() *ModelsProvider{
	"all":       BuiltinProvider,
	"anthropic": AnthropicProvider,
	"openai":    OpenaiProvider,
}

// BuiltinProviders returns every built-in provider, freshly constructed.
// pig additive (D92): a provider whose catalog models are all on stripped APIs (ProviderStripped) is left out, so BuiltinModels and the collection the compat streams consult do not hold it. Stock PiG strips no API and returns every catalog provider.
func BuiltinProviders() []*ModelsProvider {
	ids := ListProviders()
	providers := make([]*ModelsProvider, 0, len(ids))
	for _, id := range ids {
		if ProviderStripped(id) {
			continue
		}
		if construct, ok := builtinProviderConstructors[id]; ok {
			providers = append(providers, construct())
			continue
		}
		providers = append(providers, builtinProvider(id))
	}
	return providers
}

// BuiltinModels returns a Models collection with every built-in provider registered.
func BuiltinModels(options ...CreateModelsOptions) *Models {
	models := CreateModels(options...)
	for _, provider := range BuiltinProviders() {
		models.SetProvider(provider)
	}
	return models
}
