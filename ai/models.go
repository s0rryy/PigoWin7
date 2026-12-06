package ai

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsjson"
	"github.com/MichaelKinsy/PiG/internal/jsonopts"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/orderedjson"
	"github.com/MichaelKinsy/PiG/internal/scalarjson"
	"github.com/MichaelKinsy/PiG/internal/stdlib/jsontext"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Ports packages/ai/src/model-catalog.ts: ChatModelCatalog, ImageModelCatalog and ClassifierModelCatalog (the record
// that flattenChatModelCatalog, flattenImageModelCatalog and flattenClassifierModelCatalog build from a provider's
// providers/data/<id>.json file).

// orderedCatalog is a record of models keyed by model id. It keeps insertion order because upstream reads it with
// Object.values and Object.keys.
type orderedCatalog[M any] struct {
	ids    []string
	models map[string]M
}

func newOrderedCatalog[M any](capacity int) orderedCatalog[M] {
	return orderedCatalog[M]{ids: make([]string, 0, capacity), models: make(map[string]M, capacity)}
}

// add sets a model. An id that is already present keeps its position and takes the new model, as a JavaScript object does.
func (c *orderedCatalog[M]) add(id string, model M) {
	if _, ok := c.models[id]; !ok {
		c.ids = append(c.ids, id)
	}
	c.models[id] = model
}

// Get returns the model with the given id (catalog[id]).
func (c orderedCatalog[M]) Get(id string) (M, bool) {
	model, ok := c.models[id]
	return model, ok
}

// IDs returns the model ids in catalog order (Object.keys).
func (c orderedCatalog[M]) IDs() []string { return append([]string(nil), c.ids...) }

// Values returns the models in catalog order (Object.values).
func (c orderedCatalog[M]) Values() []M {
	values := make([]M, 0, len(c.ids))
	for _, id := range c.ids {
		values = append(values, c.models[id])
	}
	return values
}

// Len returns the number of models.
func (c orderedCatalog[M]) Len() int { return len(c.ids) }

// ChatModelCatalog holds the chat models of one provider by model id.
type ChatModelCatalog struct{ orderedCatalog[*Model] }

// ImageModelCatalog holds the image models of one provider by model id.
type ImageModelCatalog struct{ orderedCatalog[*ImageModel] }

// ClassifierModelCatalog holds the classifier models of one provider by model id.
type ClassifierModelCatalog struct {
	orderedCatalog[*ClassifierModel]
}

func chatModelCatalog(provider string) ChatModelCatalog {
	models := ListModels(provider)
	catalog := ChatModelCatalog{newOrderedCatalog[*Model](len(models))}
	for i := range models {
		catalog.add(models[i].ID, models[i].ToModel())
	}
	return catalog
}

func imageModelCatalog(provider string) ImageModelCatalog {
	catalog := ImageModelCatalog{newOrderedCatalog[*ImageModel](0)}
	for i := range GeneratedImageModels {
		model := GeneratedImageModels[i]
		if model.Provider != provider {
			continue
		}
		model.Headers = cloneStringMap(model.Headers)
		model.Input = append([]string(nil), model.Input...)
		model.Output = append([]string(nil), model.Output...)
		catalog.add(model.ID, &model)
	}
	return catalog
}

func classifierModelCatalog(provider string) ClassifierModelCatalog {
	models := GetBuiltinClassifierModels(provider)
	catalog := ClassifierModelCatalog{newOrderedCatalog[*ClassifierModel](len(models))}
	for _, model := range models {
		catalog.add(model.ID, model)
	}
	return catalog
}

// cloneScalarCompat preserves the serialized copy's scalar values, empty-map omission, and explicit empty fallback list without a JSON round trip.
func cloneScalarCompat(in *ModelCompat) (*ModelCompat, bool) {
	out := *in
	if !scalarjson.CloneFields(reflect.ValueOf(&out).Elem()) {
		return nil, false
	}
	return &out, true
}

// openAICompatMembers are the compat members OpenAICompat models.
var openAICompatMembers = compat.OnceValue(func() map[string]struct{} {
	return orderedjson.JSONNames(reflect.TypeOf((*OpenAICompat)(nil)).Elem(

	// MarshalJSON writes a lone UTF-16 surrogate as its escape, so a compat copied through its JSON form keeps what its reader kept. It preserves an explicit empty fallback list, which disables server-side fallback rather than inheriting catalog defaults, and
	// writes the unmodeled members (Extra) after the modeled ones. openRouterRouting, chatTemplateKwargs and chatTemplateArgs are written in
	// the member order the compat records for them.
	))
})

func (compat OpenAICompat) MarshalJSON() ([]byte, error) {
	type fields OpenAICompat
	var fallbacks *[]AnthropicAllowedFallbackModel
	if compat.AllowedFallbackModels != nil {
		fallbacks = &compat.AllowedFallbackModels
	}
	data, err := jsstring.MarshalKeepingSurrogates(struct {
		fields
		AllowedFallbackModels *[]AnthropicAllowedFallbackModel `json:"allowedFallbackModels,omitempty"`
	}{fields: fields(compat), AllowedFallbackModels: fallbacks})
	if err != nil {
		return nil, err
	}
	if compat.objectOrder != nil {
		if data, err = compat.marshalObjectsInOrder(data); err != nil {
			return nil, err
		}
	}
	return orderedjson.AppendMembers(data, compat.Extra)
}

// UnmarshalJSON decodes the modeled members and keeps every other member of the object in Extra, as Pi's compat object keeps an
// additional property. A lone UTF-16 surrogate of a string or a member name is kept, as JSON.parse keeps it (models.json, an extension's compat). It records the member order of openRouterRouting, chatTemplateKwargs and chatTemplateArgs, which Pi sends or
// enumerates as the object lists them.
func (compat *OpenAICompat) UnmarshalJSON(data []byte) error {
	type fields OpenAICompat
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return nil
	}
	if err := jsstring.UnmarshalKeepingSurrogates(data, (*fields)(compat)); err != nil {
		return err
	}
	var members map[string]json.RawMessage
	if err := jsstring.UnmarshalKeepingSurrogates(data, &members); err != nil {
		return err
	}
	order, err := readCompatObjectOrder(members)
	if err != nil {
		return err
	}
	compat.objectOrder = order
	compat.Extra = nil
	known := openAICompatMembers()
	for name, value := range members {
		if _, ok := known[name]; ok {
			continue
		}
		if compat.Extra == nil {
			compat.Extra = make(map[string]json.RawMessage)
		}
		compat.Extra[name] = value
	}
	return nil
}

// Ports the exports of packages/ai/src/utils/model-operations.ts that packages/coding-agent/src/core/model-runtime.ts imports: assertChatModel and imageErrorResult.

// AssertChatModel rejects a model whose type is not chat (model-operations.ts assertChatModel).
func AssertChatModel(model AnyModel) error {
	if !IsModelType(model, ModelTypeChat) {
		return NewModelsError(ModelsErrorProvider, fmt.Sprintf("Model %s/%s is not a chat model", model.ProviderID(), model.ModelID()), nil)
	}
	return nil
}

// ImageErrorResult reports a failed image request as an error or aborted result instead of an error (model-operations.ts imageErrorResult).
func ImageErrorResult(model *ImageModel, err error, aborted bool) AssistantImages {
	return imageErrorResult(model, err, aborted)
}

// AssertClassifierModel rejects a model whose type is not classifier (model-operations.ts assertClassifierModel).
func AssertClassifierModel(model AnyModel) error {
	if !IsModelType(model, ModelTypeClassifier) {
		return NewModelsError(ModelsErrorProvider, fmt.Sprintf("Model %s/%s is not a classifier model", model.ProviderID(), model.ModelID()), nil)
	}
	return nil
}

// AssertClassifierInputSupported rejects classifier images for a model whose catalog entry does not accept image input (model-operations.ts assertClassifierInputSupported).
func AssertClassifierInputSupported(model *ClassifierModel, request ClassifierContext) error {
	if len(request.Images) > 0 && !slices.Contains(model.Input, ModelInputImage) {
		return NewModelsError(ModelsErrorProvider, fmt.Sprintf("Model %s/%s does not accept image input", model.Provider, model.ID), nil)
	}
	return nil
}

// ClassifierErrorResult reports a failed classification as an error or aborted result instead of an error (model-operations.ts classifierErrorResult).
func ClassifierErrorResult(model *ClassifierModel, err error, aborted bool) ClassifierResult {
	return classifierErrorResult(model, err, aborted)
}

// BuiltinClassifiers returns the classifier implementations of one built-in provider by classifier API (all.ts provider assembly).
func BuiltinClassifiers(provider string) ProviderClassifierMap { return builtinClassifiers(provider) }

// BuiltinFilterAllModels returns the credential-specific availability filter across every model type for a built-in provider, or nil if the provider has none.
func BuiltinFilterAllModels(provider string) func([]AnyModel, *Credential) []AnyModel {
	return builtinFilterAllModels[provider]
}

// BuiltinFilterModels returns the credential-specific chat availability filter for a built-in provider, or nil if the provider has none.
func BuiltinFilterModels(provider string) func([]*Model, *Credential) []*Model {
	return nil
}

// AssertImageModel rejects a model whose type is not image (model-operations.ts assertImageModel).
func AssertImageModel(model AnyModel) error {
	if !IsModelType(model, ModelTypeImage) {
		return NewModelsError(ModelsErrorProvider, fmt.Sprintf("Model %s/%s is not an image model", model.ProviderID(), model.ModelID()), nil)
	}
	return nil
}

// Ports packages/ai/src/utils/model-operations.ts and the model-type parts of packages/ai/src/types.ts.

// ModelType names what a catalog entry is for. It decides which Models operation accepts the entry.
type ModelType string

const (
	ModelTypeChat       ModelType = "chat"
	ModelTypeImage      ModelType = "image"
	ModelTypeClassifier ModelType = "classifier"
)

// ImageAPI identifies an image-generation provider API.
type ImageAPI string

// ClassifierAPI identifies a classifier provider API.
type ClassifierAPI string

// AnyModel is the closed union of everything a provider can list: *Model (chat), *ImageModel and *ClassifierModel.
type AnyModel interface {
	ModelType() ModelType
	ModelID() string
	ProviderID() string
	// CostRates returns the model's per-million-token prices (types.ts BaseModel.cost). A nil model has no price.
	CostRates() ModelCost
	anyModel()
}

// ImageModel is an image-generation model. It is usable with Models.GenerateImages only.
type ImageModel struct {
	ID       string
	Name     string
	API      ImageAPI
	Provider string
	BaseURL  string
	Headers  map[string]string
	Input    []string
	// InputLimits carries provider input limits and cache-safe preprocessing metadata.
	InputLimits *ModelInputLimits
	// Output always includes "image"; "text" means the model can also return text blocks.
	Output  []string
	Cost    ModelCost
	catalog *catalogShape
}

// ClassifierModel is a structured classifier model. It is usable with Models.Classify only.
type ClassifierModel struct {
	ID            string
	Name          string
	API           ClassifierAPI
	Provider      string
	BaseURL       string
	Headers       map[string]string
	Input         []string
	InputLimits   *ModelInputLimits
	Cost          ModelCost
	ContextWindow int
	// Compat holds the System One settings of typesafe-system-one and cloudflare-workers-ai-system-one models.
	Compat  *SystemOneCompat
	catalog *catalogShape
}

func (*Model) anyModel()           {}
func (*ImageModel) anyModel()      {}
func (*ClassifierModel) anyModel() {}

// ModelType returns the explicit Type, or chat for models without one.
func (m *Model) ModelType() ModelType {
	if m.Type == "" {
		return ModelTypeChat
	}
	return m.Type
}
func (*ImageModel) ModelType() ModelType      { return ModelTypeImage }
func (*ClassifierModel) ModelType() ModelType { return ModelTypeClassifier }

// CostRates returns the image model's per-million-token prices. A nil model has no price.
func (m *ImageModel) CostRates() ModelCost {
	if m == nil {
		return ModelCost{}
	}
	return m.Cost
}

// CostRates returns the classifier model's per-million-token prices. A nil model has no price.
func (m *ClassifierModel) CostRates() ModelCost {
	if m == nil {
		return ModelCost{}
	}
	return m.Cost
}

func (m *Model) ModelID() string           { return m.ID }
func (m *ImageModel) ModelID() string      { return m.ID }
func (m *ClassifierModel) ModelID() string { return m.ID }

func (m *Model) ProviderID() string           { return modelProviderID(m) }
func (m *ImageModel) ProviderID() string      { return m.Provider }
func (m *ClassifierModel) ProviderID() string { return m.Provider }

// anyModelHeaders returns the model's own request headers. Every model type has them (packages/ai/src/types.ts BaseModel.headers).
func anyModelHeaders(model AnyModel) map[string]string {
	switch typed := model.(type) {
	case *Model:
		return typed.ProviderMeta.Headers
	case *ImageModel:
		return typed.Headers
	case *ClassifierModel:
		return typed.Headers
	}
	return nil
}

// GetModelType returns the type of a model. Chat models without an explicit Type are chat models.
func GetModelType(model AnyModel) ModelType { return model.ModelType() }

// IsModelType reports whether model has the given type, including chat models without an explicit Type.
func IsModelType(model AnyModel, modelType ModelType) bool { return model.ModelType() == modelType }

// AnyModels widens a typed model list to the AnyModel union.
func AnyModels[T AnyModel](models []T) []AnyModel {
	out := make([]AnyModel, len(models))
	for i, model := range models {
		out[i] = model
	}
	return out
}

// hasKnownModelType reports whether this version knows the model's type. Models from stores and remote sources may
// have types that only newer versions know.
func hasKnownModelType(model AnyModel) bool { return knownModelType(GetModelType(model)) }

func knownModelType(modelType ModelType) bool {
	switch modelType {
	case ModelTypeChat, ModelTypeImage, ModelTypeClassifier:
		return true
	}
	return false
}

// imageErrorResult reports a failed image request as a result instead of an error.
func imageErrorResult(model *ImageModel, err error, aborted bool) AssistantImages {
	reason := ImagesStopReasonError
	if aborted {
		reason = ImagesStopReasonAborted
	}
	return AssistantImages{API: model.API, Provider: model.Provider, Model: model.ID, Output: []ContentBlock{}, StopReason: reason, ErrorMessage: err.Error(), Timestamp: time.Now().UnixMilli()}
}

// CostRates returns the model's per-million-token prices in upstream
// Model.cost shape. A nil model has no price.
func (m *Model) CostRates() ModelCost {
	if m == nil {
		return ModelCost{}
	}
	c := m.Capabilities
	return ModelCost{
		Input:       c.InputCostPer1M,
		Output:      c.OutputCostPer1M,
		CacheRead:   c.CacheReadCostPer1M,
		CacheWrite:  c.CacheWriteCostPer1M,
		ImageOutput: c.ImageOutputCostPer1M,
		Tiers:       c.CostTiers,
	}
}

// CalculateCost fills usage.Cost from the prices of a chat, image or classifier model and returns it.
// A nil model has no price. Mirrors upstream models.ts:calculateCost(model: AnyModel, usage).
func CalculateCost(m AnyModel, usage *Usage) UsageCost {
	if m == nil {
		return calculateUsageCost(ModelCost{}, usage)
	}
	return calculateUsageCost(m.CostRates(), usage)
}

// calculateUsageCost is models.ts:calculateCost over the model's cost rates:
// the highest tier whose threshold the whole prompt (input+cacheRead+
// cacheWrite) exceeds replaces every base rate, and 1h cache writes bill at
// twice the input rate. The explicit float64 conversions keep each product
// rounded before any later sum, as JavaScript evaluates it, instead of
// letting the compiler fuse a multiply-add across statements.
func calculateUsageCost(rates ModelCost, usage *Usage) UsageCost {
	if usage == nil {
		return UsageCost{}
	}
	inputTokens := usage.Input + usage.CacheRead + usage.CacheWrite
	input, output, cacheRead, cacheWrite := rates.Input, rates.Output, rates.CacheRead, rates.CacheWrite
	matchedThreshold := float64(-1)
	for _, tier := range rates.Tiers {
		if float64(inputTokens) > tier.InputTokensAbove && tier.InputTokensAbove > matchedThreshold {
			input, output = tier.InputCostPer1M, tier.OutputCostPer1M
			cacheRead, cacheWrite = tier.CacheReadCostPer1M, tier.CacheWriteCostPer1M
			matchedThreshold = tier.InputTokensAbove
		}
	}

	// Anthropic charges 2x base input for 1h cache writes.
	longWrite := 0
	if usage.CacheWrite1h != nil {
		longWrite = *usage.CacheWrite1h
	}
	shortWrite := usage.CacheWrite - longWrite
	// Image models price image tokens at imageOutput and the rest of output at output. Without the
	// provider's split, all output counts as image tokens: the image price never undercharges.
	imageTokens := 0
	imageRate := 0.0
	if rates.ImageOutput != nil {
		imageRate = *rates.ImageOutput
		imageTokens = usage.Output
		if usage.ImageOutput != nil && *usage.ImageOutput < imageTokens {
			imageTokens = *usage.ImageOutput
		}
	}
	usage.Cost.Input = float64((input / 1000000) * float64(usage.Input))
	usage.Cost.Output = (float64(output*float64(usage.Output-imageTokens)) + float64(imageRate*float64(imageTokens))) / 1000000
	usage.Cost.CacheRead = float64((cacheRead / 1000000) * float64(usage.CacheRead))
	usage.Cost.CacheWrite = (float64(cacheWrite*float64(shortWrite)) + float64(input*2*float64(longWrite))) / 1000000
	usage.Cost.Total = usage.Cost.Input + usage.Cost.Output + usage.Cost.CacheRead + usage.Cost.CacheWrite
	usage.Cost.TotalFromProvider = compat.Ptr(false)
	return usage.Cost
}

var extendedThinkingLevels = []ModelThinkingLevel{
	ThinkingOff,
	ThinkingMinimal,
	ThinkingLow,
	ThinkingMedium,
	ThinkingHigh,
	ThinkingXHigh,
	ThinkingMax,
}

// GetSupportedThinkingLevels returns the model's supported thinking levels. Selected model reasoning metadata or a native MaxThinking capability enables reasoning.
func GetSupportedThinkingLevels(m *Model) []ModelThinkingLevel {
	if m == nil || !m.ProviderMeta.Reasoning && m.Capabilities.MaxThinking == "" {
		return []ModelThinkingLevel{ThinkingOff}
	}
	return slices.DeleteFunc(slices.Clone(extendedThinkingLevels), func(level ModelThinkingLevel) bool {
		return thinkingLevelUnsupported(m.ThinkingLevelMap, level)
	})
}

// NextThinkingLevel is the level the thinking shortcut moves to from current, and false when the model does not reason (agent-session.ts
// cycleThinkingLevel: supportsThinking is model.reasoning, the next level is levels[(indexOf(current)+1) % levels.length]). A current level the model
// does not list (off on a model whose thinkingLevelMap has off: null) has index -1, so the next level is the model's lowest. The Session's cycle and the
// interactive shortcut both call it.
func NextThinkingLevel(m *Model, current ModelThinkingLevel) (ModelThinkingLevel, bool) {
	if m == nil || !m.ProviderMeta.Reasoning && m.Capabilities.MaxThinking == "" {
		return "", false
	}
	levels := GetSupportedThinkingLevels(m)
	return levels[(slices.Index(levels, current)+1)%len(levels)], true
}

// thinkingLevelUnsupported reports whether levelMap removes level from a reasoning model's supported levels.
func thinkingLevelUnsupported(levelMap ThinkingLevelMap, level ModelThinkingLevel) bool {
	mapped, ok := levelMap[level]
	if ok && mapped == nil {
		return true
	}
	if level == ThinkingXHigh || level == ThinkingMax {
		return !ok || mapped == nil
	}
	return false
}

// thinkingLevelSupported reports whether level is one of GetSupportedThinkingLevels(m), without building the list: it is asked for every agent run
// end of a coding Session, and the list is a fresh slice for each caller.
func thinkingLevelSupported(m *Model, level ModelThinkingLevel) bool {
	if m == nil || !m.ProviderMeta.Reasoning && m.Capabilities.MaxThinking == "" {
		return level == ThinkingOff
	}
	return slices.Contains(extendedThinkingLevels, level) && !thinkingLevelUnsupported(m.ThinkingLevelMap, level)
}

// ClampThinkingLevel clamps level to the nearest supported thinking level.
// Mirrors upstream models.ts:clampThinkingLevel.
func ClampThinkingLevel(m *Model, level ModelThinkingLevel) ModelThinkingLevel {
	if thinkingLevelSupported(m, level) {
		return level
	}
	available := GetSupportedThinkingLevels(m)
	requestedIndex := slices.Index(extendedThinkingLevels, level)
	if requestedIndex == -1 {
		if len(available) == 0 {
			return ThinkingOff
		}
		return available[0]
	}
	for i := requestedIndex; i < len(extendedThinkingLevels); i++ {
		candidate := extendedThinkingLevels[i]
		if slices.Contains(available, candidate) {
			return candidate
		}
	}
	for i := requestedIndex - 1; i >= 0; i-- {
		candidate := extendedThinkingLevels[i]
		if slices.Contains(available, candidate) {
			return candidate
		}
	}
	if len(available) == 0 {
		return ThinkingOff
	}
	return available[0]
}

// ModelsAreEqual compares model IDs and declared provider IDs independently of backend construction. Native models without provider metadata use their backend's provider ID.
// Mirrors upstream models.ts:modelsAreEqual.
func ModelsAreEqual(a, b AnyModel) bool {
	if isNilModel(a) || isNilModel(b) {
		return false
	}
	return GetModelType(a) == GetModelType(b) && a.ModelID() == b.ModelID() && a.ProviderID() == b.ProviderID()
}

func isNilModel(model AnyModel) bool {
	switch typed := model.(type) {
	case nil:
		return true
	case *Model:
		return typed == nil
	case *ImageModel:
		return typed == nil
	case *ClassifierModel:
		return typed == nil
	}
	return false
}

// modelsCatalogRecord is the data-only Model<Api> stored by provider publication; bound backend objects never enter the catalog file.
type modelsCatalogRecord struct {
	Type             ModelType         `json:"type,omitempty"`
	ID               string            `json:"id"`
	Name             string            `json:"name"`
	API              API               `json:"api"`
	Provider         string            `json:"provider"`
	BaseURL          string            `json:"baseUrl"`
	Reasoning        bool              `json:"reasoning"`
	ThinkingLevelMap ThinkingLevelMap  `json:"thinkingLevelMap,omitempty"`
	Input            []string          `json:"input"`
	InputLimits      *ModelInputLimits `json:"inputLimits,omitempty"`
	Cost             ModelCost         `json:"cost"`
	PromptCache      ModelPromptCache  `json:"promptCache,omitempty"`
	ContextWindow    int               `json:"contextWindow"`
	MaxTokens        int               `json:"maxTokens"`
	SamplingParams   map[string]any    `json:"samplingParams,omitempty"`
	// SamplingParamsByThinkingLevel is Model.samplingParamsByThinkingLevel.
	SamplingParamsByThinkingLevel SamplingParamsByThinkingLevel `json:"samplingParamsByThinkingLevel,omitempty"`
	Headers                       map[string]string             `json:"headers,omitempty"`
	Compat                        *ModelCompat                  `json:"compat,omitempty"`
}

// imageModelRecord is the data-only ImageModel stored by provider publication.
type imageModelRecord struct {
	Type        ModelType         `json:"type"`
	ID          string            `json:"id"`
	Name        string            `json:"name"`
	API         ImageAPI          `json:"api"`
	Provider    string            `json:"provider"`
	BaseURL     string            `json:"baseUrl"`
	Input       []string          `json:"input"`
	InputLimits *ModelInputLimits `json:"inputLimits,omitempty"`
	Cost        ModelCost         `json:"cost"`
	Headers     map[string]string `json:"headers,omitempty"`
	Output      []string          `json:"output"`
}

// classifierModelRecord is the data-only ClassifierModel stored by provider publication.
type classifierModelRecord struct {
	Type          ModelType         `json:"type"`
	ID            string            `json:"id"`
	Name          string            `json:"name"`
	API           ClassifierAPI     `json:"api"`
	Provider      string            `json:"provider"`
	BaseURL       string            `json:"baseUrl"`
	Input         []string          `json:"input"`
	InputLimits   *ModelInputLimits `json:"inputLimits,omitempty"`
	Cost          ModelCost         `json:"cost"`
	Headers       map[string]string `json:"headers,omitempty"`
	ContextWindow int               `json:"contextWindow"`
	Compat        *SystemOneCompat  `json:"compat,omitempty"`
}

// catalogShape remembers the persisted record a model was decoded from, so that re-encoding it is lossless: fields the typed model has no member for
// keep their raw bytes, every field keeps its position, and a field the typed model did not change keeps its original bytes (number formatting, an
// empty object or array an omitempty member would drop).
type catalogShape struct {
	order    []string
	original map[string]json.RawMessage
	// baseline is the record JSON of the typed model as decoded, field by field.
	baseline map[string]json.RawMessage
}

type catalogPair struct {
	key   string
	value json.RawMessage
}

// orderedCatalogPairs reads a JSON object's members in document order.
func orderedCatalogPairs(data []byte) ([]catalogPair, error) {
	decoder := jsontext.NewDecoder(bytes.NewReader(data), jsonopts.Parse)
	token, err := decoder.ReadToken()
	if err != nil {
		return nil, err
	}
	if token.Kind() != '{' {
		return nil, errors.New("not a JSON object")
	}
	var pairs []catalogPair
	for decoder.PeekKind() != '}' {
		keyToken, err := decoder.ReadToken()
		if err != nil {
			return nil, err
		}
		key := keyToken.String() // a Token and the bytes ReadValue returns are void after the next call on the decoder
		value, err := decoder.ReadValue()
		if err != nil {
			return nil, err
		}
		pairs = append(pairs, catalogPair{key: key, value: bytes.Clone(value)})
	}
	return pairs, nil
}

func catalogRecordJSON(record any) ([]catalogPair, error) {
	data, err := marshalStoreJSON(record)
	if err != nil {
		return nil, err
	}
	return orderedCatalogPairs(data)
}

// anyModelRecord is the data-only persisted record of a model, and the shape that records its extra fields.
func anyModelRecord(model AnyModel) (record any, shape **catalogShape, err error) {
	switch typed := model.(type) {
	case *Model:
		caps := typed.Capabilities
		return modelsCatalogRecord{Type: typed.Type, ID: typed.ID, Name: typed.DisplayName, API: typed.ProviderMeta.API, Provider: typed.ProviderMeta.ProviderID, BaseURL: typed.ProviderMeta.BaseURL, Reasoning: typed.ProviderMeta.Reasoning, ThinkingLevelMap: typed.ThinkingLevelMap, Input: typed.Input, InputLimits: typed.InputLimits, Cost: ModelCost{Input: caps.InputCostPer1M, Output: caps.OutputCostPer1M, CacheRead: caps.CacheReadCostPer1M, CacheWrite: caps.CacheWriteCostPer1M, Tiers: caps.CostTiers}, PromptCache: typed.PromptCache, ContextWindow: caps.ContextWindow, MaxTokens: caps.MaxOutputTokens, SamplingParams: typed.SamplingParams, SamplingParamsByThinkingLevel: typed.SamplingParamsByThinkingLevel, Headers: typed.ProviderMeta.Headers, Compat: typed.ProviderMeta.Compat}, &typed.catalog, nil
	case *ImageModel:
		return imageModelRecord{Type: ModelTypeImage, ID: typed.ID, Name: typed.Name, API: typed.API, Provider: typed.Provider, BaseURL: typed.BaseURL, Input: typed.Input, InputLimits: typed.InputLimits, Cost: typed.Cost, Headers: typed.Headers, Output: typed.Output}, &typed.catalog, nil
	case *ClassifierModel:
		return classifierModelRecord{Type: ModelTypeClassifier, ID: typed.ID, Name: typed.Name, API: typed.API, Provider: typed.Provider, BaseURL: typed.BaseURL, Input: typed.Input, InputLimits: typed.InputLimits, Cost: typed.Cost, Headers: typed.Headers, ContextWindow: typed.ContextWindow, Compat: typed.Compat}, &typed.catalog, nil
	}
	return nil, nil, fmt.Errorf("encode model: unsupported model %T", model)
}

// marshalCatalogModel is the persisted JSON of one model. A model decoded from a catalog re-encodes with its unknown fields and its field order.
func marshalCatalogModel(model AnyModel) (json.RawMessage, error) {
	if record, ok := unchangedBundledRecord(model); ok {
		return json.RawMessage(ResolveCatalogRecord(record)), nil
	}
	return marshalCatalogModelByEncoding(model)
}

// marshalCatalogModelByEncoding is marshalCatalogModel for any model: it decides what a built-in model changed by encoding it, and so also encodes
// a model that unchangedBundledRecord does not recognize.
func marshalCatalogModelByEncoding(model AnyModel) (json.RawMessage, error) {
	record, shape, err := anyModelRecord(model)
	if err != nil {
		return nil, err
	}
	var recordJSON []byte
	if typed, ok := model.(*Model); ok && *shape == nil && typed.catalogRecord != "" {
		// A built-in model nobody changed encodes as its record, and it is unchanged exactly when its typed record encodes as the typed record of the
		// decoded catalog entry: every member is then at its decoded value, which is what the member-by-member merge below tests. Comparing the two
		// encodings decides that without decoding the record into ordered members.
		baseline, err := catalogRecordBaseline(typed.catalogRecord)
		if err != nil {
			return nil, err
		}
		if recordJSON, err = marshalStoreJSON(record); err != nil {
			return nil, err
		}
		if sha256.Sum256(recordJSON) == baseline {
			return json.RawMessage(ResolveCatalogRecord(typed.catalogRecord)), nil
		}
	}
	built, err := modelCatalogShape(model, *shape)
	if err != nil {
		return nil, err
	}
	shape = &built
	var pairs []catalogPair
	if recordJSON != nil {
		pairs, err = orderedCatalogPairs(recordJSON)
	} else {
		pairs, err = catalogRecordJSON(record)
	}
	if err != nil {
		return nil, err
	}
	if *shape == nil {
		return encodeCatalogPairs(pairs)
	}
	current := make(map[string]json.RawMessage, len(pairs))
	for _, pair := range pairs {
		current[pair.key] = pair.value
	}
	var merged []catalogPair
	written := make(map[string]bool, len(pairs))
	// unchanged stays true while every member is the record's own: the encoding is then the record itself.
	unchanged := true
	for _, key := range (*shape).order {
		value, present := current[key]
		original := (*shape).original[key]
		baseline, hadBaseline := (*shape).baseline[key]
		switch {
		case present && hadBaseline && bytes.Equal(value, baseline), !present && !hadBaseline:
			// The typed model left this field as decoded (or has no member for it): keep its original bytes.
			merged = append(merged, catalogPair{key, original})
		case present:
			unchanged = false
			merged = append(merged, catalogPair{key, spreadMerged(original, value)})
		default:
			// The typed model cleared a field it decoded: it is no longer persisted.
			unchanged = false
		}
		written[key] = true
	}
	for _, pair := range pairs {
		if written[pair.key] {
			continue
		}
		// A field the record never persisted and the typed model still holds at its decoded value (a zero member) stays unpersisted.
		if baseline, hadBaseline := (*shape).baseline[pair.key]; hadBaseline && bytes.Equal(baseline, pair.value) {
			continue
		}
		unchanged = false
		merged = append(merged, pair)
	}
	if typed, ok := model.(*Model); ok && unchanged && typed.catalogRecord != "" {
		return json.RawMessage(ResolveCatalogRecord(typed.catalogRecord)), nil
	}
	return encodeCatalogPairs(merged)
}

// modelCatalogShape is the shape of the record model came from: the one it was decoded with, or, for a built-in model,
// the shape of its catalog entry, built here so the model itself is never written while it is encoded. A changed built-in
// model is rare (an unchanged one never reaches here), so the shape is decoded for each encoding and not retained.
func modelCatalogShape(model AnyModel, decoded *catalogShape) (*catalogShape, error) {
	typed, ok := model.(*Model)
	if decoded != nil || !ok || typed.catalogRecord == "" {
		return decoded, nil
	}
	entry, _, err := decodeCatalogModel([]byte(ResolveCatalogRecord(typed.catalogRecord)))
	if err != nil {
		return nil, err
	}
	return entry.(*Model).catalog, nil
}

// catalogRecordBaseline is the SHA-256 of the typed record encoding of the model decoded from record, a catalog record: what the model
// encodes as while every member is at its decoded value. A model is unchanged exactly when the digest of its own typed record encoding
// equals it, so the encoding itself is not kept. A built-in record's digest is kept in catalogRecordBaselines.
func catalogRecordBaseline(record string) ([sha256.Size]byte, error) {
	var slot *catalogBaseline
	if isCatalogRecordRef(record) {
		slot = &catalogRecordBaselines[int(record[1])<<8|int(record[2])] //portlint:allow utf16units a catalog reference is NUL and a row index in two bytes (isCatalogRecordRef); it never leaves Go
		if slot.ready.Load() {
			return slot.sum, nil
		}
	}
	content := ResolveCatalogRecord(record)
	entry, known, err := decodeCatalogTyped([]byte(content))
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	if !known {
		return [sha256.Size]byte{}, fmt.Errorf("decode stored model: unknown model type in %q", content)
	}
	typedRecord, _, err := anyModelRecord(entry)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	baseline, err := marshalStoreJSON(typedRecord)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	sum := sha256.Sum256(baseline)
	if slot != nil {
		catalogBaselineMu.Lock()
		if !slot.ready.Load() {
			slot.sum = sum
			slot.ready.Store(true)
		}
		catalogBaselineMu.Unlock()
	}
	return sum, nil
}

// CatalogRecordOf is the catalog record model was made from, its built-in catalog entry or the models store record it was
// decoded from, as a JSON object in the record's member order, or "" for a model of neither. A model built from it again
// (GeneratedModel.Record) encodes with CatalogModelJSON in that order. A built-in entry's record expands its chunk of the
// compressed catalog (ResolveCatalogRecord); CatalogRecordRefOf does not.
func CatalogRecordOf(model *Model) string {
	return ResolveCatalogRecord(CatalogRecordRefOf(model))
}

// CatalogRecordRefOf is CatalogRecordOf without the expansion: a built-in entry's record stays the reference it is stored as,
// which stands for the same record. Two models made from the same record have equal references, so a caller that compares
// records, tests them for "" or hands one to GeneratedModel.Record needs no JSON; one that reads the content calls
// ResolveCatalogRecord.
func CatalogRecordRefOf(model *Model) string {
	switch {
	case model == nil:
		return ""
	case model.catalogRecord != "":
		return model.catalogRecord
	case model.catalog == nil:
		return ""
	}
	pairs := make([]catalogPair, 0, len(model.catalog.order))
	for _, key := range model.catalog.order {
		if value, ok := model.catalog.original[key]; ok {
			pairs = append(pairs, catalogPair{key, value})
		}
	}
	data, err := encodeCatalogPairs(pairs)
	if err != nil {
		return ""
	}
	return string(data)
}

// ExtensionModelRecord is the catalog record of the chat model an extension registers from definition, a model definition as the
// extension wrote it: Pi's `{ ...definition, api, provider, baseUrl, headers: undefined }` (provider-composer.ts
// extensionModelFromDefinition). The definition's members keep the extension's order; api, provider and baseUrl take their
// place when the definition has them and follow in that order when it does not; headers is undefined, so it is no member of
// the object. A model built from the record (GeneratedModel.Record) encodes with CatalogModelJSON as Pi serializes it. A
// definition that is not a JSON object has no record ("").
func ExtensionModelRecord(definition json.RawMessage, api API, providerID, baseURL string) string {
	pairs, err := orderedCatalogPairs(definition)
	if err != nil {
		return ""
	}
	for _, member := range [...]struct{ key, value string }{{"api", string(api)}, {"provider", providerID}, {"baseUrl", baseURL}} {
		encoded, err := appendStoreString(nil, member.value)
		if err != nil {
			return ""
		}
		pairs = append(pairs, catalogPair{member.key, encoded})
	}
	// A JavaScript object keeps a key at its first position and takes its last value.
	merged := make([]catalogPair, 0, len(pairs))
	index := make(map[string]int, len(pairs))
	for _, pair := range pairs {
		if position, seen := index[pair.key]; seen {
			merged[position].value = pair.value
			continue
		}
		index[pair.key] = len(merged)
		merged = append(merged, pair)
	}
	if position, ok := index["headers"]; ok {
		merged = slices.Delete(merged, position, position+1)
	}
	encoded, err := encodeCatalogPairs(merged)
	if err != nil {
		return ""
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, encoded); err != nil {
		return ""
	}
	return compact.String()
}

// catalogBaseline is the digest of one built-in record's baseline (catalogRecordBaseline). sum is written once, under catalogBaselineMu,
// before ready is set, and is read-only after.
type catalogBaseline struct {
	sum   [sha256.Size]byte
	ready atomic.Bool
}

// catalogRecordBaselines holds the baseline digest of each built-in catalog record (GeneratedModel.Record) that has been encoded, by row. It is a fixed
// array in the binary's data, 32 bytes a row, not a map of encodings on the heap: only records compiled into the binary are cached, so it is bounded
// by the catalog, and a models store record (a Radius gateway's catalog, CatalogRecordOf) changes with each refresh and is decoded each time.
var (
	catalogRecordBaselines [generatedCatalogRowCount]catalogBaseline
	catalogBaselineMu      sync.Mutex
)

// catalogEntryView is the typed model of the built-in entry that record, a model's catalog record, stands for, as GeneratedModel.ToModel makes it
// without its copies: the row a reference names, or that row's routing variant (deriveCatalogRecord). It is nil for a record that is JSON (an
// extension's or a models store record) and for a reference no row holds.
func catalogEntryView(record string) *Model {
	//portlint:allow utf16units a catalog record is an internal byte string (a NUL tag, a two byte row, the id and name), never a JS string: bytes are the unit on both sides
	if len(record) < 3 || record[0] != 0 {
		return nil
	}
	//portlint:allow utf16units a catalog record is an internal byte string (a NUL tag, a two byte row, the id and name), never a JS string: bytes are the unit on both sides
	row := int(record[1])<<8 | int(record[2])
	index, ok := generatedCatalogRowIndex[uint16(row)]
	if !ok {
		return nil
	}
	view := generatedRows[index].catalogView()
	//portlint:allow utf16units a catalog record is an internal byte string (a NUL tag, a two byte row, the id and name), never a JS string: bytes are the unit on both sides
	if len(record) > 3 {
		//portlint:allow utf16units a catalog record is an internal byte string (a NUL tag, a two byte row, the id and name), never a JS string: bytes are the unit on both sides
		id, name, ok := strings.Cut(record[4:], "\x00")
		//portlint:allow utf16units a catalog record is an internal byte string (a NUL tag, a two byte row, the id and name), never a JS string: bytes are the unit on both sides
		if record[3] != 0 || !ok {
			return nil
		}
		view.ID, view.DisplayName = id, name
	}
	view.catalogRecord = record
	return view
}

// unchangedBundledRecord is the catalog record of a model that is exactly the model its catalog entry makes (GeneratedModel.ToModel): the record
// encodes it. Whether a built-in model is unchanged is decided by comparing it with its entry's typed model, not by encoding both and comparing the
// digests: that costs a JSON encoding of the model and, for a routing variant, which has no baseline of its own, a decoding and an encoding of its
// record, and the whole catalog is encoded at each start of an extension host. A model that differs in any member, or has no entry, reports false
// and takes the encoding path, which decides the same.
func unchangedBundledRecord(model AnyModel) (string, bool) {
	typed, ok := model.(*Model)
	if !ok || typed == nil || typed.catalogRecord == "" || typed.catalog != nil {
		return "", false
	}
	view := catalogEntryView(typed.catalogRecord)
	if view == nil || !reflect.DeepEqual(typed, view) {
		return "", false
	}
	return typed.catalogRecord, true
}

// CatalogModelJSON is the JSON object of a model that came from a catalog record, the built-in catalog or a models
// store, as Pi serializes that model object: the record's members in the record's order, with the record's own bytes for
// every member the model still holds at its catalog value. ok is false for a model without a record.
func CatalogModelJSON(model AnyModel) (data json.RawMessage, ok bool, err error) {
	if record, unchanged := unchangedBundledRecord(model); unchanged {
		return json.RawMessage(ResolveCatalogRecord(record)), true, nil
	}
	_, shape, err := anyModelRecord(model)
	if err != nil {
		return nil, false, err
	}
	if typed, isChat := model.(*Model); *shape == nil && (!isChat || typed.catalogRecord == "") {
		return nil, false, nil
	}
	data, err = marshalCatalogModel(model)
	return data, err == nil, err
}

// spreadMerged is value, a changed member, in the member order Pi's `{ ...original, ...override }` merges give it: the
// members original has keep their place, each with original's bytes when its value did not change, and the members
// value adds follow in value's order. A value that is not an object on both sides is value.
func spreadMerged(original, value json.RawMessage) json.RawMessage {
	originalPairs, errOriginal := orderedCatalogPairs(original)
	valuePairs, errValue := orderedCatalogPairs(value)
	if errOriginal != nil || errValue != nil {
		return value
	}
	current := make(map[string]json.RawMessage, len(valuePairs))
	for _, pair := range valuePairs {
		current[pair.key] = pair.value
	}
	merged := make([]catalogPair, 0, len(valuePairs))
	written := make(map[string]bool, len(valuePairs))
	for _, pair := range originalPairs {
		next, present := current[pair.key]
		if !present || written[pair.key] {
			continue
		}
		written[pair.key] = true
		if sameJSONValue(pair.value, next) {
			merged = append(merged, pair)
		} else {
			merged = append(merged, catalogPair{pair.key, spreadMerged(pair.value, next)})
		}
	}
	for _, pair := range valuePairs {
		if !written[pair.key] {
			written[pair.key] = true
			merged = append(merged, pair)
		}
	}
	encoded, err := encodeCatalogPairs(merged)
	if err != nil {
		return value
	}
	return encoded
}

// sameJSONValue reports whether two JSON texts hold the same value, whatever their member order or number spelling.
func sameJSONValue(a, b json.RawMessage) bool {
	if bytes.Equal(a, b) {
		return true
	}
	var left, right any
	if json.Unmarshal(a, &left) != nil || json.Unmarshal(b, &right) != nil {
		return false
	}
	return reflect.DeepEqual(left, right)
}

func encodeCatalogPairs(pairs []catalogPair) (json.RawMessage, error) {
	size := 2
	for _, pair := range pairs {
		size += len(pair.key) + len(pair.value) + 4
	}
	encoded := append(make([]byte, 0, size), '{')
	for index, pair := range pairs {
		if index > 0 {
			encoded = append(encoded, ',')
		}
		var err error
		if encoded, err = appendStoreString(encoded, pair.key); err != nil {
			return nil, err
		}
		encoded = append(encoded, ':')
		encoded = append(encoded, pair.value...)
	}
	return append(encoded, '}'), nil
}

// decodeCatalogTyped is the typed model of one persisted record, without its shape. known is false for a model type this version does not know; such a record has no typed form.
func decodeCatalogTyped(data []byte) (model AnyModel, known bool, err error) {
	// The typed fields read the record as JSON.parse does (128000.0 is the integer 128000); the stored record keeps its own bytes.
	typed := jsjson.NormalizeIntegers(data)
	var kind struct {
		Type ModelType `json:"type"`
	}
	if err := json.Unmarshal(typed, &kind); err != nil {
		return nil, false, fmt.Errorf("decode stored model: %w", err)
	}
	switch kind.Type {
	case "", ModelTypeChat:
		var record modelsCatalogRecord
		if err := json.Unmarshal(typed, &record); err != nil {
			return nil, false, fmt.Errorf("decode stored model: %w", err)
		}
		model = chatModelFromRecord(record)
	case ModelTypeImage:
		var record imageModelRecord
		if err := json.Unmarshal(typed, &record); err != nil {
			return nil, false, fmt.Errorf("decode stored model: %w", err)
		}
		model = &ImageModel{ID: record.ID, Name: record.Name, API: record.API, Provider: record.Provider, BaseURL: record.BaseURL, Headers: record.Headers, Input: record.Input, InputLimits: record.InputLimits, Output: record.Output, Cost: record.Cost}
	case ModelTypeClassifier:
		var record classifierModelRecord
		if err := json.Unmarshal(typed, &record); err != nil {
			return nil, false, fmt.Errorf("decode stored model: %w", err)
		}
		model = &ClassifierModel{ID: record.ID, Name: record.Name, API: record.API, Provider: record.Provider, BaseURL: record.BaseURL, Headers: record.Headers, Input: record.Input, InputLimits: record.InputLimits, Cost: record.Cost, ContextWindow: record.ContextWindow, Compat: record.Compat}
	default:
		return nil, false, nil
	}
	return model, true, nil
}

// decodeCatalogModel restores one persisted model. known is false for a model type this version does not know; such a record has no typed form.
func decodeCatalogModel(data []byte) (model AnyModel, known bool, err error) {
	model, known, err = decodeCatalogTyped(data)
	if err != nil || !known {
		return nil, false, err
	}
	original, err := orderedCatalogPairs(data)
	if err != nil {
		return nil, false, fmt.Errorf("decode stored model: %w", err)
	}
	record, shape, err := anyModelRecord(model)
	if err != nil {
		return nil, false, err
	}
	baseline, err := catalogRecordJSON(record)
	if err != nil {
		return nil, false, err
	}
	built := &catalogShape{original: map[string]json.RawMessage{}, baseline: map[string]json.RawMessage{}}
	for _, pair := range original {
		if _, seen := built.original[pair.key]; !seen {
			built.order = append(built.order, pair.key)
		}
		built.original[pair.key] = pair.value
	}
	for _, pair := range baseline {
		built.baseline[pair.key] = pair.value
	}
	*shape = built
	return model, true, nil
}

// decodeModelsCatalog keeps the models of providerID.
func decodeModelsCatalog(models []AnyModel, providerID string) ([]AnyModel, error) {
	kept := []AnyModel{}
	for _, model := range models {
		if model != nil && model.ProviderID() == providerID {
			kept = append(kept, model)
		}
	}
	return kept, nil
}

// DecodeModelsCatalog keeps the stored models of providerID. Records of types this version does not know never reach it: ModelsStoreEntry decoding sets them aside.
func DecodeModelsCatalog(models []AnyModel, providerID string) ([]AnyModel, error) {
	return decodeModelsCatalog(models, providerID)
}

func chatModelFromRecord(record modelsCatalogRecord) *Model {
	return &Model{Type: record.Type, ID: record.ID, DisplayName: record.Name, ProviderMeta: ProviderMetadata{ProviderID: record.Provider, API: record.API, BaseURL: record.BaseURL, Headers: record.Headers, Compat: record.Compat, Reasoning: record.Reasoning}, Capabilities: ModelCapabilities{MaxThinking: thinkingMaxLevel(record.Reasoning, record.ThinkingLevelMap), ContextWindow: record.ContextWindow, MaxOutputTokens: record.MaxTokens, InputCostPer1M: record.Cost.Input, OutputCostPer1M: record.Cost.Output, CacheReadCostPer1M: record.Cost.CacheRead, CacheWriteCostPer1M: record.Cost.CacheWrite, CostTiers: record.Cost.Tiers}, ThinkingLevelMap: record.ThinkingLevelMap, Input: record.Input, InputLimits: record.InputLimits, PromptCache: record.PromptCache, SamplingParams: record.SamplingParams, SamplingParamsByThinkingLevel: record.SamplingParamsByThinkingLevel}
}

// DecodeStoredModel restores one persisted catalog record as a typed model that keeps the fields it has no member for. known is false, with a nil
// model, for a model type this version does not know.
func DecodeStoredModel(data []byte) (model AnyModel, known bool, err error) {
	return decodeCatalogModel(data)
}

// EncodeStoredModel is the persisted catalog record of a model; a model that was decoded from a record re-encodes with its unknown fields and field order.
func EncodeStoredModel(model AnyModel) (json.RawMessage, error) {
	return marshalCatalogModel(model)
}

// DecodeStoredModels restores persisted catalog records in order; records of a model type this version does not know are dropped.
func DecodeStoredModels(records []json.RawMessage) ([]AnyModel, error) {
	models := make([]AnyModel, 0, len(records))
	for _, record := range records {
		model, known, err := decodeCatalogModel(record)
		if err != nil {
			return nil, err
		}
		if known {
			models = append(models, model)
		}
	}
	return models, nil
}

// EncodeModelsCatalog writes models as their persisted JSON records, the Pi model shapes a provider object receives and returns.
func EncodeModelsCatalog(models []AnyModel) ([]json.RawMessage, error) {
	out := make([]json.RawMessage, 0, len(models))
	for _, model := range models {
		data, err := marshalCatalogModel(model)
		if err != nil {
			return nil, err
		}
		out = append(out, data)
	}
	return out, nil
}

// GeneratedModel is a static catalog entry for one model. The type is kept so
// the runtime can represent catalog rows supplied by a models store or an
// extension; this build's built-in slice is empty.
type GeneratedModel struct {
	ID                   string
	Provider             string
	DisplayName          string
	API                  API
	BaseURL              string
	Headers              map[string]string
	Compat               *ModelCompat
	ThinkingLevelMap     map[ModelThinkingLevel]*string
	SamplingParams       map[string]any
	PromptCache          ModelPromptCache
	InputLimits          *ModelInputLimits
	ContextWindow        int
	MaxOutputTokens      int
	InputCostPerMTokens  float64
	OutputCostPerMTokens float64
	CacheReadCost        float64
	CacheWriteCost       float64
	Tiers                []CostTier
	Reasoning            bool
	Capabilities         []string
	Enabled              *bool
	Lab                  string
	Providers            []ModelCatalogProvider
	// Record is the entry's JSON as Pi's catalog data spells it. No built-in
	// row exists in this build, so a record is always JSON supplied by a models
	// store or an extension.
	Record string
}

// GeneratedModels is the built-in catalog. This build presets no models.
var GeneratedModels []GeneratedModel

// generatedRows is empty: no built-in catalog row exists to resolve a record
// reference against.
var generatedRows []GeneratedModel

// generatedCatalogRowIndex is empty for the same reason.
var generatedCatalogRowIndex = map[uint16]uint16{}

// generatedCatalogRowCount is the number of rows the upstream catalog had.
// This build embeds no records, so no reference can name a row.
const generatedCatalogRowCount = 0

// Ports packages/ai/src/models.ts (CreateModelsOptions).

// CreateModelsOptions supplies application-owned stores and auth context to model collections.
type CreateModelsOptions struct {
	Credentials CredentialStore
	ModelsStore ModelsStore
	AuthContext *AuthContext
	// Identity is the default identity of every request; a request's Identity overrides it field by field.
	Identity *ClientIdentity
}

// ProviderAPIs is the closed single-module or API-keyed implementation union.
type ProviderAPIs interface {
	implementationFor(API) *ProviderStreams
	implementations() []*ProviderStreams
}

type ProviderStreams struct {
	Stream         ModelsStreamFunction
	StreamSimple   ModelsStreamFunction
	FetchDeferred  func(context.Context, *Model, DeferredHandle, DeferredFetchOptions) (*AssistantMessageEventStream, error)
	CancelDeferred func(context.Context, *Model, DeferredHandle, DeferredCancelOptions) error
}

func (streams *ProviderStreams) implementationFor(API) *ProviderStreams { return streams }
func (streams *ProviderStreams) implementations() []*ProviderStreams {
	return []*ProviderStreams{streams}
}

type ProviderAPIMap map[API]*ProviderStreams

func (apis ProviderAPIMap) implementationFor(api API) *ProviderStreams { return apis[api] }
func (apis ProviderAPIMap) implementations() []*ProviderStreams {
	out := make([]*ProviderStreams, 0, len(apis))
	for _, streams := range apis {
		if streams != nil {
			out = append(out, streams)
		}
	}
	return out
}

// ProviderImages is an image API module. Rejections are returned as errors.
type ProviderImages struct {
	GenerateImages func(context.Context, *ImageModel, ImagesContext, ImagesOptions) (AssistantImages, error)
}

// ProviderImageAPIMap keys image implementations by ImageModel.API.
type ProviderImageAPIMap map[ImageAPI]*ProviderImages

type CreateProviderOptions struct {
	ID      string
	Name    *string
	BaseURL string
	Headers ProviderHeaders
	Auth    ProviderAuth
	// Models are the static baseline models of every type. Models without a type are chat models.
	Models []AnyModel
	// FetchModels returns a dynamic overlay of every type.
	FetchModels     func(RefreshModelsContext) ([]AnyModel, error)
	FilterModels    func([]*Model, *Credential) []*Model
	FilterAllModels func([]AnyModel, *Credential) []AnyModel
	// API is the chat implementation. It is optional when Images or Classifiers is given.
	API         ProviderAPIs
	Images      ProviderImageAPIMap
	Classifiers ProviderClassifierMap
}

// chatModels keeps the chat models of a mixed list.
func chatModels(models []AnyModel) []*Model {
	out := make([]*Model, 0, len(models))
	for _, model := range models {
		if chat, ok := model.(*Model); ok && IsModelType(chat, ModelTypeChat) {
			out = append(out, chat)
		}
	}
	return out
}

// providerCatalogSnapshot is an immutable published model catalog for a CreateProvider instance.
// Each publish builds fresh slices and swaps the pointer atomically; published slices are never mutated again.
type providerCatalogSnapshot struct {
	all  []AnyModel
	chat []*Model
}

type providerCatalogCache struct {
	snapshot   atomic.Pointer[providerCatalogSnapshot]
	getModels  uintptr
	getAll     uintptr
	mergeCount atomic.Int64
}

// providerModelKey identifies one model within a provider: ids are unique per model type.
type providerModelKey struct {
	modelType ModelType
	id        string
}

// mergeProviderCatalog merges dynamic models over baseline in baseline order, replacing matching (type, id)
// entries in place and appending new dynamic entries in their order (upstream: packages/ai/src/models.ts createProvider, Pi 073b0bae8).
func mergeProviderCatalog(baseline, dynamic []AnyModel) *providerCatalogSnapshot {
	merged := make([]AnyModel, len(baseline), len(baseline)+len(dynamic))
	copy(merged, baseline)
	if len(dynamic) > 0 {
		indexByKey := make(map[providerModelKey]int, len(merged)+len(dynamic))
		for i, model := range merged {
			key := providerModelKey{modelType: GetModelType(model), id: model.ModelID()}
			if _, exists := indexByKey[key]; !exists {
				indexByKey[key] = i
			}
		}
		for _, model := range dynamic {
			key := providerModelKey{modelType: GetModelType(model), id: model.ModelID()}
			if i, exists := indexByKey[key]; exists {
				merged[i] = model
			} else {
				indexByKey[key] = len(merged)
				merged = append(merged, model)
			}
		}
	}
	return &providerCatalogSnapshot{all: merged, chat: chatModels(merged)}
}

// cachedChatModels returns the immutable published chat slice without copying when p is an unmodified CreateProvider instance.
// Comparing the GetModels code pointer catches a provider value copied and given its own getter closure (such as the native provider composer and the virtual-model wrapper, which bypass the private read so lookups see the replaced getter), but cannot distinguish a getter closure taken from another CreateProvider instance (same function literal and code pointer; no caller does that).
func (p *ModelsProvider) cachedChatModels() ([]*Model, error) {
	if p.catalog != nil && p.GetModels != nil && reflect.ValueOf(p.GetModels).Pointer() == p.catalog.getModels {
		return p.catalog.snapshot.Load().chat, nil
	}
	return p.GetModels()
}

// cachedAllModels returns the immutable published full model slice without copying when p is an unmodified CreateProvider instance.
// Comparing the GetAllModels code pointer catches a provider value copied and given its own getter closure (such as the native provider composer and the virtual-model wrapper, which bypass the private read so lookups see the replaced getter), but cannot distinguish a getter closure taken from another CreateProvider instance (same function literal and code pointer; no caller does that).
func (p *ModelsProvider) cachedAllModels() ([]AnyModel, error) {
	if p.catalog != nil && p.GetAllModels != nil && reflect.ValueOf(p.GetAllModels).Pointer() == p.catalog.getAll {
		return p.catalog.snapshot.Load().all, nil
	}
	return providerAllModels(p)
}

// catalogMergeCount returns how many publish-time catalog merges p has performed (0 before any publish).
func (p *ModelsProvider) catalogMergeCount() int64 {
	if p == nil || p.catalog == nil {
		return 0
	}
	return p.catalog.mergeCount.Load()
}

// CreateProvider merges a dynamic overlay over its baseline and routes each request through the model's API implementation.
// It panics when no chat, image or classifier implementation is given.
func CreateProvider(input CreateProviderOptions) *ModelsProvider {
	imageImplementations := 0
	for _, implementation := range input.Images {
		if implementation != nil {
			imageImplementations++
		}
	}
	classifierImplementations := 0
	for _, implementation := range input.Classifiers {
		if implementation != nil {
			classifierImplementations++
		}
	}
	chatImplementations := 0
	if single, ok := input.API.(*ProviderStreams); ok {
		// Pi treats an api object without a stream function as an api map and counts its defined values.
		if single != nil && (single.Stream != nil || single.StreamSimple != nil || single.FetchDeferred != nil || single.CancelDeferred != nil) {
			chatImplementations = 1
		}
	} else if input.API != nil {
		chatImplementations = len(input.API.implementations())
	}
	if chatImplementations == 0 && imageImplementations == 0 && classifierImplementations == 0 {
		panic(fmt.Errorf("Provider %s: at least one of \"api\", \"images\", or \"classifiers\" is required.", input.ID))
	}
	name := input.ID
	if input.Name != nil {
		name = *input.Name
	}
	baseline := slices.Clone(input.Models)
	cache := &providerCatalogCache{}
	cache.snapshot.Store(mergeProviderCatalog(baseline, nil))
	setDynamicModels := func(dynamic []AnyModel) {
		// Merged once per publish, not per read: GetModels() is on hot paths such as Models.GetModel() (upstream: packages/ai/src/models.ts, Pi 073b0bae8 / #12311).
		cache.mergeCount.Add(1)
		cache.snapshot.Store(mergeProviderCatalog(baseline, dynamic))
	}
	provider := &ModelsProvider{ID: input.ID, Name: name, BaseURL: input.BaseURL, Headers: input.Headers, Auth: input.Auth, FilterModels: input.FilterModels, FilterAllModels: input.FilterAllModels, catalog: cache}
	provider.GetModels = func() ([]*Model, error) {
		chat := cache.snapshot.Load().chat
		out := make([]*Model, len(chat))
		copy(out, chat)
		return out, nil
	}
	provider.GetAllModels = func() ([]AnyModel, error) {
		all := cache.snapshot.Load().all
		out := make([]AnyModel, len(all))
		copy(out, all)
		return out, nil
	}
	cache.getModels = reflect.ValueOf(provider.GetModels).Pointer()
	cache.getAll = reflect.ValueOf(provider.GetAllModels).Pointer()
	if input.FetchModels != nil {
		provider.RefreshModels = func(refresh RefreshModelsContext) error {
			if refresh.Stored != nil {
				restored, err := decodeModelsCatalog(refresh.Stored.Models, input.ID)
				if err != nil {
					return err
				}
				published, err := refresh.Publish(ModelsPublication{Update: func() { setDynamicModels(restored) }})
				if err != nil || !published {
					return err
				}
			}
			if !refresh.AllowNetwork || refresh.Signal.Err() != nil {
				return nil
			}
			fetched, err := input.FetchModels(refresh)
			if err != nil {
				return err
			}
			models := slices.DeleteFunc(slices.Clone(fetched), func(model AnyModel) bool { return !hasKnownModelType(model) })
			if refresh.Signal.Err() != nil {
				return nil
			}
			_, err = refresh.Publish(ModelsPublication{Persist: &ModelsStoreEntry{Models: models, CheckedAt: compat.Ptr(float64(time.Now().UnixMilli()))}, Update: func() { setDynamicModels(models) }})
			return err
		}
	}
	if imageImplementations > 0 {
		provider.GenerateImages = func(ctx context.Context, model *ImageModel, request ImagesContext, options ImagesOptions) (AssistantImages, error) {
			implementation := input.Images[model.API]
			if implementation == nil || implementation.GenerateImages == nil {
				return imageErrorResult(model, NewModelsError(ModelsErrorProvider, fmt.Sprintf("Provider %s has no image generation implementation for %q", input.ID, model.API), nil), false), nil
			}
			return implementation.GenerateImages(ctx, model, request, options)
		}
	}
	if classifierImplementations > 0 {
		provider.Classify = func(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ClassifierOptions) (ClassifierResult, error) {
			implementation := input.Classifiers[model.API]
			if implementation == nil || implementation.Classify == nil {
				return classifierErrorResult(model, NewModelsError(ModelsErrorProvider, fmt.Sprintf("Provider %s has no classifier implementation for %q", input.ID, model.API), nil), false), nil
			}
			return implementation.Classify(ctx, model, request, options)
		}
	}
	apiFor := func(model *Model) *ProviderStreams {
		if input.API == nil {
			return nil
		}
		return input.API.implementationFor(model.ProviderMeta.API)
	}
	dispatch := func(ctx context.Context, model *Model, request TranscriptContext, options StreamOptions, simple bool) (*AssistantMessageEventStream, error) {
		streams := apiFor(model)
		if streams == nil {
			stream := NewAssistantMessageEventStream()
			pushModelsSetupError(ctx, stream, model, NewModelsError(ModelsErrorStream, fmt.Sprintf("Provider %s has no API implementation for %q", input.ID, model.ProviderMeta.API), nil))
			return stream, nil
		}
		implementation := streams.Stream
		if simple {
			implementation = streams.StreamSimple
		}
		if implementation == nil {
			return nil, NewModelsError(ModelsErrorStream, "Provider "+input.ID+" has no stream implementation", nil)
		}
		return implementation(ctx, model, request, options)
	}
	provider.Stream = func(ctx context.Context, model *Model, request TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
		return dispatch(ctx, model, request, options, false)
	}
	provider.StreamSimple = func(ctx context.Context, model *Model, request TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
		return dispatch(ctx, model, request, options, true)
	}
	var canFetch, canCancel bool
	if input.API != nil {
		for _, streams := range input.API.implementations() {
			if streams != nil {
				canFetch = canFetch || streams.FetchDeferred != nil
				canCancel = canCancel || streams.CancelDeferred != nil
			}
		}
	}
	if canFetch {
		provider.FetchDeferred = func(ctx context.Context, model *Model, handle DeferredHandle, options DeferredFetchOptions) (*AssistantMessageEventStream, error) {
			streams := apiFor(model)
			if streams == nil || streams.FetchDeferred == nil {
				stream := NewAssistantMessageEventStream()
				pushModelsSetupError(ctx, stream, model, NewModelsError(ModelsErrorProvider, fmt.Sprintf("Provider %s does not support deferred responses for %q", input.ID, model.ProviderMeta.API), nil))
				return stream, nil
			}
			return streams.FetchDeferred(ctx, model, handle, options)
		}
	}
	if canCancel {
		provider.CancelDeferred = func(ctx context.Context, model *Model, handle DeferredHandle, options DeferredCancelOptions) error {
			streams := apiFor(model)
			if streams == nil || streams.CancelDeferred == nil {
				return NewModelsError(ModelsErrorProvider, fmt.Sprintf("Provider %s cannot cancel deferred responses for %q", input.ID, model.ProviderMeta.API), nil)
			}
			return streams.CancelDeferred(ctx, model, handle, options)
		}
	}
	return provider
}

// GeneratedClassifierModels is the built-in classifier catalog. It is empty in
// this build; a models store or extension supplies classifier rows.
var GeneratedClassifierModels []ClassifierModel

// GeneratedImageModels is the built-in image catalog. It is empty in this
// build; a models store or extension supplies image rows.
var GeneratedImageModels []ImageModel
