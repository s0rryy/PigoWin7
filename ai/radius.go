package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsjson"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsonwire"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/nodeurl"
	"github.com/MichaelKinsy/PiG/internal/orderedjson"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/google/uuid"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// RadiusProviderID is the built-in Radius provider ID.
const RadiusProviderID = "radius"

// RadiusProviderOptions configures NewRadiusProvider. Empty fields default to
// the built-in "radius" provider on DefaultRadiusGateway.
type RadiusProviderOptions struct {
	ID      string
	Name    string
	Gateway string
}

// RadiusProvider is the Go handle of a Radius provider: the Pi provider object radiusProvider returns, with the gateway and the OAuth flow the object's auth was built from.
type RadiusProvider struct {
	provider *ModelsProvider
	gateway  string
	oauth    *RadiusOAuth
}

// NewRadiusProvider ports radius.ts radiusProvider(options = {}) (radius.ts:22): the Radius gateway Provider<"pi-messages"> with a persisted, dynamically refreshed catalog. options is optional, and no argument is the empty options. It serves the published static catalog for the default gateway until the account's gateway catalog is known, which then replaces it (organization owners can disable models, so the shipped baseline only covers the time before any catalog exists).
func NewRadiusProvider(radiusOptions ...RadiusProviderOptions) *ModelsProvider {
	var options RadiusProviderOptions
	if len(radiusOptions) > 0 {
		options = radiusOptions[0]
	}
	return newRadiusParts(options).provider
}

// NewRadiusGatewayProvider is NewRadiusProvider with the gateway and OAuth flow its auth was built from, for callers that configure Radius gateways from models.json.
func NewRadiusGatewayProvider(options RadiusProviderOptions) *RadiusProvider {
	return newRadiusParts(options)
}

func newRadiusParts(options RadiusProviderOptions) *RadiusProvider {
	id, name, gateway := options.ID, options.Name, options.Gateway
	if id == "" {
		id = RadiusProviderID
	}
	if name == "" {
		name = "Radius"
	}
	if gateway == "" {
		gateway = DefaultRadiusGateway
	}
	gateway = NormalizeRadiusGatewayURL(gateway)
	oauth := CreateRadiusOAuth(RadiusOAuthOptions{ID: id, Name: name, Gateway: gateway})
	// The published catalog is bound to id on the first GetModels/GetAllModels, not at registration: startup registers the provider without listing its models.
	var baseline []AnyModel
	var baselineOnce sync.Once
	publishedBaseline := func() []AnyModel {
		baselineOnce.Do(func() {
			if gateway == NormalizeRadiusGatewayURL(DefaultRadiusGateway) {
				for _, m := range publishedRadiusModels(id) {
					baseline = append(baseline, m)
				}
				for _, c := range publishedRadiusClassifierModels(id) {
					baseline = append(baseline, c)
				}
				for _, img := range publishedRadiusImageModels(id) {
					baseline = append(baseline, img)
				}
			}
		})
		return baseline
	}
	var mu sync.RWMutex
	// dynamic is the account's catalog; nil until one is known, and empty when the organization disabled every model.
	var dynamic []AnyModel
	setDynamic := func(models []AnyModel) func() {
		if models == nil {
			models = []AnyModel{} // an empty catalog is still a known one
		}
		return func() {
			mu.Lock()
			dynamic = models
			mu.Unlock()
		}
	}
	getAllModels := func() ([]AnyModel, error) {
		mu.RLock()
		defer mu.RUnlock()
		source := publishedBaseline()
		if dynamic != nil {
			source = dynamic
		}
		models := make([]AnyModel, 0, len(source))
		for _, model := range source {
			switch m := model.(type) {
			case *Model:
				models = append(models, cloneRadiusModel(m))
			case *ClassifierModel:
				models = append(models, cloneRadiusClassifierModel(m))
			case *ImageModel:
				models = append(models, cloneRadiusImageModel(m))
			}
		}
		return models, nil
	}
	streams := PiMessagesAPI()
	provider := &ModelsProvider{
		ID:   id,
		Name: name,
		Auth: ProviderAuth{
			APIKey: EnvAPIKeyAuth(builtinAPIKeyNames()[RadiusProviderID], getAPIKeyEnvVars(RadiusProviderID)...),
			OAuth: &OAuthAuth{
				Name:    name,
				Login:   oauthNativeLogin(oauth),
				Refresh: oauthRefresh(oauth),
				ToAuth:  oauthToAuth(id, oauth),
			},
		},
		GetAllModels: getAllModels,
		GetModels: func() ([]*Model, error) {
			all, err := getAllModels()
			if err != nil {
				return nil, err
			}
			models := make([]*Model, 0, len(all))
			for _, model := range all {
				if chat, ok := model.(*Model); ok {
					models = append(models, chat)
				}
			}
			return models, nil
		},
		Stream:         streams.Stream,
		StreamSimple:   streams.StreamSimple,
		Classify:       PiDecisionAPI().Classify,
		GenerateImages: PiImageAPI().GenerateImages,
	}
	provider.RefreshModels = func(refresh RefreshModelsContext) error {
		ctx := refresh.Signal
		if ctx == nil {
			ctx = context.Background()
		}
		if refresh.Stored != nil {
			if ok, err := refresh.Publish(ModelsPublication{Update: setDynamic(storedRadiusAllModels(id, *refresh.Stored))}); !ok || err != nil {
				return err
			}
		}
		// Import catalogs cached by the pre-ModelsStore Radius implementation.
		if refresh.Stored == nil && refresh.Credential != nil && refresh.Credential.Type == CredentialOAuth {
			if legacy := GetRadiusModels(id, refresh.Credential); len(legacy) > 0 {
				legacyAny := AnyModels(legacy)
				if ok, err := refresh.Publish(ModelsPublication{Persist: radiusAllStoreEntry(legacyAny), Update: setDynamic(legacyAny)}); !ok || err != nil {
					return err
				}
			}
		}
		if !refresh.AllowNetwork || ctx.Err() != nil {
			return nil
		}
		config, err := LoadRadiusGatewayConfig(ctx, gateway, radiusCredentialKey(refresh.Credential))
		if err != nil || ctx.Err() != nil {
			return err
		}
		refreshed := GetRadiusAllModelsFromConfig(id, config)
		_, err = refresh.Publish(ModelsPublication{Persist: radiusAllStoreEntry(refreshed), Update: setDynamic(refreshed)})
		return err
	}
	return &RadiusProvider{provider: provider, gateway: gateway, oauth: oauth}
}

// publishedRadiusModels is RADIUS_MODELS (the generated radius shard) bound to id, as views of the catalog entries: radius.ts builds the baseline once and getModels returns it (radius.ts:28, 42). The views share the catalog's collections, so they stay inside the provider's closure and are only read by GetModels, which gives every caller its own deep copy (cloneRadiusModel).
func publishedRadiusModels(id string) []*Model {
	var models []*Model
	for i := range GeneratedModels {
		generated := &GeneratedModels[i]
		if generated.Provider != RadiusProviderID {
			continue
		}
		model := generated.catalogView()
		model.ProviderMeta.ProviderID = id
		models = append(models, model)
	}
	return models
}

func (p *RadiusProvider) ID() string          { return p.provider.ID }
func (p *RadiusProvider) Name() string        { return p.provider.Name }
func (p *RadiusProvider) Gateway() string     { return p.gateway }
func (p *RadiusProvider) OAuth() *RadiusOAuth { return p.oauth }

// Auth is the provider's `auth` property (radius.ts:33-40, models.ts Provider.auth): the RADIUS_API_KEY api-key method and the provider's gateway OAuth, for the built-in provider and every models.json "oauth": "radius" gateway.
func (p *RadiusProvider) Auth() ProviderAuth { return p.provider.Auth }

// GetModels returns the account's catalog once it is known and the static baseline before (radius.ts getModels: dynamicModels ?? baselineModels). Each call returns new copies that the caller owns.
func (p *RadiusProvider) GetModels() []*Model {
	models, _ := p.provider.GetModels() // the Radius catalog read cannot fail
	return models
}

// GetAllModels returns the account's chat and classifier catalog once known, or the static baseline before. Each call returns new copies that the caller owns.
func (p *RadiusProvider) GetAllModels() []AnyModel {
	models, _ := p.provider.GetAllModels() // the Radius catalog read cannot fail
	return models
}

// Classify classifies structured state through the Radius provider's pi-decision API.
func (p *RadiusProvider) Classify(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ClassifierOptions) (ClassifierResult, error) {
	return p.provider.Classify(ctx, model, request, options)
}

// FindModel returns the effective model with id.
func (p *RadiusProvider) FindModel(id string) (*Model, bool) {
	for _, model := range p.GetModels() {
		if model.ID == id {
			return model, true
		}
	}
	return nil, false
}

// RefreshModels restores the stored catalog, imports a legacy credential
// catalog, and, when network access is allowed, loads the gateway's current
// catalog with the effective credential. ctx is the refresh's abort signal.
func (p *RadiusProvider) RefreshModels(ctx context.Context, refresh RefreshModelsContext) error {
	refresh.Signal = ctx
	return p.provider.RefreshModels(refresh)
}

func radiusCredentialKey(credential *Credential) string {
	if credential == nil {
		return ""
	}
	if credential.Type == CredentialOAuth {
		return credential.Access
	}
	return credential.Key
}

// storedRadiusAllModels keeps the stored chat and classifier models that belong to provider id.
func storedRadiusAllModels(id string, entry ModelsStoreEntry) []AnyModel {
	restored := []AnyModel{}
	for _, stored := range entry.Models {
		if stored != nil && stored.ProviderID() == id {
			switch stored.(type) {
			case *Model, *ClassifierModel, *ImageModel:
				restored = append(restored, stored)
			}
		}
	}
	return restored
}

func radiusAllStoreEntry(models []AnyModel) *ModelsStoreEntry {
	checkedAt := float64(time.Now().UnixMilli()) //portlint:allow clock matches Pi Date.now() radius auth check timestamp (radius.ts)
	entry := &ModelsStoreEntry{Models: make([]AnyModel, 0, len(models)), CheckedAt: &checkedAt}
	entry.Models = append(entry.Models, models...)
	return entry
}

func radiusStoreEntry(models []*Model) *ModelsStoreEntry {
	checkedAt := float64(time.Now().UnixMilli())
	entry := &ModelsStoreEntry{Models: make([]AnyModel, 0, len(models)), CheckedAt: &checkedAt}
	for _, model := range models {
		entry.Models = append(entry.Models, model)
	}
	return entry
}

// GenerateImages generates images through the Radius provider's pi-image API.
func (p *RadiusProvider) GenerateImages(ctx context.Context, model *ImageModel, request ImagesContext, options ImagesOptions) (AssistantImages, error) {
	return p.provider.GenerateImages(ctx, model, request, options)
}

func publishedRadiusClassifierModels(providerID string) []*ClassifierModel {
	var models []*ClassifierModel
	for i := range GeneratedClassifierModels {
		if GeneratedClassifierModels[i].Provider != RadiusProviderID {
			continue
		}
		copied := cloneRadiusClassifierModel(&GeneratedClassifierModels[i])
		copied.Provider = providerID
		models = append(models, copied)
	}
	return models
}

func publishedRadiusImageModels(providerID string) []*ImageModel {
	var models []*ImageModel
	for i := range GeneratedImageModels {
		if GeneratedImageModels[i].Provider != RadiusProviderID {
			continue
		}
		copied := cloneRadiusImageModel(&GeneratedImageModels[i])
		copied.Provider = providerID
		models = append(models, copied)
	}
	return models
}

func cloneRadiusClassifierModel(model *ClassifierModel) *ClassifierModel {
	if model == nil {
		return nil
	}
	copied := *model
	copied.Input = append([]string(nil), model.Input...)
	copied.InputLimits = model.InputLimits.Clone()
	if model.Cost.Tiers != nil {
		copied.Cost.Tiers = append([]CostTier(nil), model.Cost.Tiers...)
	}
	if model.Cost.ImageOutput != nil {
		v := *model.Cost.ImageOutput
		copied.Cost.ImageOutput = &v
	}
	if model.Headers != nil {
		copied.Headers = make(map[string]string, len(model.Headers))
		maps.Copy(copied.Headers, model.Headers)
	}
	copied.Compat = cloneRadiusSystemOneCompat(model.Compat)
	return &copied
}

func cloneRadiusImageModel(model *ImageModel) *ImageModel {
	if model == nil {
		return nil
	}
	copied := *model
	copied.Input = append([]string(nil), model.Input...)
	copied.Output = append([]string(nil), model.Output...)
	if model.Cost.Tiers != nil {
		copied.Cost.Tiers = append([]CostTier(nil), model.Cost.Tiers...)
	}
	if model.Cost.ImageOutput != nil {
		v := *model.Cost.ImageOutput
		copied.Cost.ImageOutput = &v
	}
	if model.Headers != nil {
		copied.Headers = make(map[string]string, len(model.Headers))
		maps.Copy(copied.Headers, model.Headers)
	}
	return &copied
}

// DefaultRadiusGateway is the Radius gateway origin Pi uses by default.
const DefaultRadiusGateway = "https://radius.pi.dev"

// RadiusGatewayModel is one model advertised by a Radius gateway's /v1/config.
type RadiusGatewayModel struct {
	// Type is Model.type, the optional "chat" a gateway may advertise (types.ts:1119); it travels through the spread of getRadiusModelsFromConfig.
	Type             ModelType         `json:"type,omitempty"`
	ID               string            `json:"id"`
	Name             string            `json:"name"`
	Reasoning        bool              `json:"reasoning"`
	ThinkingLevelMap ThinkingLevelMap  `json:"thinkingLevelMap,omitempty"`
	Input            []string          `json:"input"`
	InputLimits      *ModelInputLimits `json:"inputLimits,omitempty"`
	Cost             ModelCost         `json:"cost"`
	PromptCache      ModelPromptCache  `json:"promptCache,omitempty"`
	ContextWindow    int               `json:"contextWindow"`
	MaxTokens        int               `json:"maxTokens"`
	SamplingParams   map[string]any    `json:"samplingParams,omitempty"`
	// SamplingParamsByThinkingLevel is Model.samplingParamsByThinkingLevel: radius-config.ts sanitizeRadiusGatewayConfig and
	// getRadiusModelsFromConfig spread each gateway model, so the field a gateway advertises reaches the Model<"pi-messages">.
	//portlint:allow emptydrop a level missing from the map selects no sampling params, so an explicit empty map and an absent one resolve alike
	SamplingParamsByThinkingLevel SamplingParamsByThinkingLevel `json:"samplingParamsByThinkingLevel,omitempty"`
	Headers                       map[string]string             `json:"headers,omitempty"`
	Compat                        *ModelCompat                  `json:"compat,omitempty"`
}

// RadiusGatewayClassifierModel is one classifier model advertised by a Radius gateway's /v1/config.
type RadiusGatewayClassifierModel struct {
	ID            string            `json:"id"`
	Name          string            `json:"name"`
	Input         []string          `json:"input"`
	InputLimits   *ModelInputLimits `json:"inputLimits,omitempty"`
	Cost          ModelCost         `json:"cost"`
	ContextWindow int               `json:"contextWindow"`
	Headers       map[string]string `json:"headers,omitempty"` //portlint:allow emptydrop decoded from Radius /v1/config; absent and empty headers are identical in model requests
	Compat        *SystemOneCompat  `json:"compat,omitempty"`
}

// RadiusGatewayImageModel is one image model advertised by a Radius gateway's /v1/config.
type RadiusGatewayImageModel struct {
	ID      string            `json:"id"`
	Name    string            `json:"name"`
	Input   []string          `json:"input"`
	Output  []string          `json:"output"`
	Cost    ModelCost         `json:"cost"`
	Headers map[string]string `json:"headers,omitempty"` //portlint:allow emptydrop decoded from Radius /v1/config; absent and empty headers are identical in model requests
}

// RadiusGatewayConfig is the sanitized /v1/config document of a gateway.
type RadiusGatewayConfig struct {
	BaseURL  string                         `json:"baseUrl"`
	Models   []RadiusGatewayModel           `json:"models"`
	Decision []RadiusGatewayClassifierModel `json:"decision,omitempty"` //portlint:allow emptydrop decoded from Radius /v1/config; omitted when gateway advertises no decision models
	Images   []RadiusGatewayImageModel      `json:"images,omitempty"`   //portlint:allow emptydrop decoded from Radius /v1/config; omitted when gateway advertises no image models
}

var radiusClassifierModelFields = []struct {
	name string
	kind byte
}{
	{"id", '"'}, {"name", '"'}, {"input", '['}, {"cost", '{'}, {"contextWindow", 'n'},
}

func decodeRadiusGatewayClassifierModel(raw json.RawMessage) (RadiusGatewayClassifierModel, bool) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || fields == nil {
		return RadiusGatewayClassifierModel{}, false
	}
	for _, field := range radiusClassifierModelFields {
		if jsonKind(fields[field.name]) != field.kind {
			return RadiusGatewayClassifierModel{}, false
		}
	}
	var model RadiusGatewayClassifierModel
	_ = json.Unmarshal(fields["id"], &model.ID)
	_ = json.Unmarshal(fields["name"], &model.Name)
	var items []json.RawMessage
	if json.Unmarshal(fields["input"], &items) == nil {
		model.Input = make([]string, 0, len(items))
		for _, item := range items {
			if jsonKind(item) == '"' {
				var s string
				if json.Unmarshal(item, &s) == nil {
					model.Input = append(model.Input, s)
				}
			}
		}
	}
	_ = json.Unmarshal(fields["cost"], &model.Cost)
	if jsonKind(fields["contextWindow"]) == 'n' {
		model.ContextWindow = jsNumberToInt(jsnumber.FromJSON(fields["contextWindow"]))
	}
	if rawLimits, ok := fields["inputLimits"]; ok && jsonKind(rawLimits) == '{' {
		var limits ModelInputLimits
		if json.Unmarshal(rawLimits, &limits) == nil {
			model.InputLimits = &limits
		}
	}
	if rawHeaders, ok := fields["headers"]; ok && jsonKind(rawHeaders) == '{' {
		var headers map[string]string
		if json.Unmarshal(rawHeaders, &headers) == nil {
			model.Headers = headers
		}
	}
	if rawCompat, ok := fields["compat"]; ok && jsonKind(rawCompat) == '{' {
		var compat SystemOneCompat
		if json.Unmarshal(rawCompat, &compat) == nil {
			model.Compat = &compat
		}
	}
	return model, true
}

// radiusModelFields names the upstream isRadiusGatewayModel type checks. Each
// field must decode as the named JSON kind before a model is accepted.
var radiusModelFields = []struct {
	name string
	kind byte
}{
	{"id", '"'}, {"name", '"'}, {"reasoning", 'b'}, {"input", '['}, {"cost", '{'}, {"contextWindow", 'n'}, {"maxTokens", 'n'},
}

func jsonKind(raw json.RawMessage) byte {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return 0
	}
	switch trimmed[0] {
	case 't', 'f':
		return 'b'
	case 'n':
		return 'z'
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		return 'n'
	}
	return trimmed[0]
}

// decodeRadiusGatewayModel mirrors upstream isRadiusGatewayModel and the spread that copies an accepted model: a value
// qualifies only when every required field has the upstream JSON type, and every other member is carried through.
func decodeRadiusGatewayModel(raw json.RawMessage) (RadiusGatewayModel, bool) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || fields == nil {
		return RadiusGatewayModel{}, false
	}
	for _, field := range radiusModelFields {
		if jsonKind(fields[field.name]) != field.kind {
			return RadiusGatewayModel{}, false
		}
	}
	return radiusGatewayModelMembers(fields), true
}

// radiusGatewayModelMembers decodes a gateway model one member at a time, reading each member by its exact key as the JavaScript
// property access does (encoding/json would also match "ID" or "contextwindow" to a field). isRadiusGatewayModel checks only that id,
// name, reasoning, input, cost, contextWindow and maxTokens have the right JavaScript type; the spread then carries every other member
// through untyped. A number member keeps the integer part of Pi's number, clamped to the int range (Infinity is the largest int). An
// input entry that is not a string is skipped. Any other member the Go model cannot represent (a cost tier that is not an object,
// headers that are not a string map) keeps its zero value instead of rejecting a model Pi accepts.
func radiusGatewayModelMembers(fields map[string]json.RawMessage) RadiusGatewayModel {
	var model RadiusGatewayModel
	value := reflect.ValueOf(&model).Elem()
	{
		port120N1 := value.NumField()
		for port120I2 := port120N1; port120I2 > 0; port120I2-- {
			i := port120N1 - port120I2
			name, _, _ := strings.Cut(value.Type().Field(i).Tag.Get("json"), ",")
			raw, present := fields[name]
			if !present {
				continue
			}
			field := value.Field(i)
			switch field.Kind() {
			case reflect.Int:
				if jsonKind(raw) == 'n' {
					field.SetInt(int64(jsNumberToInt(jsnumber.FromJSON(raw))))
				}
			case reflect.Slice:
				if field.Type().Elem().Kind() == reflect.String {
					var items []any
					if json.Unmarshal(raw, &items) == nil {
						strs := []string{}
						for _, item := range items {
							if text, ok := item.(string); ok {
								strs = append(strs, text)
							}
						}
						field.Set(reflect.ValueOf(strs))
						continue
					}
				}
				fallthrough
			default:
				decoded := reflect.New(field.Type())
				if json.Unmarshal(raw, decoded.Interface()) == nil {
					field.Set(decoded.Elem())
				}
			}
		}
	}

	return model
}

// jsNumberToInt keeps the integer part of a JavaScript number, clamped to the int range. NaN is 0.
func jsNumberToInt(number float64) int {
	switch {
	case math.IsNaN(number):
		return 0
	case number >= math.MaxInt:
		return math.MaxInt
	case number <= math.MinInt:
		return math.MinInt
	}
	return int(number)
}

func sanitizeRadiusModalities(values []json.RawMessage) []string {
	out := make([]string, 0, len(values))
	for _, item := range values {
		if jsonKind(item) == '"' {
			var s string
			if json.Unmarshal(item, &s) == nil && (s == "text" || s == "image") {
				out = append(out, s)
			}
		}
	}
	return out
}

var radiusImageModelFields = []struct {
	name string
	kind byte
}{
	{"id", '"'}, {"name", '"'}, {"input", '['}, {"output", '['}, {"cost", '{'},
}

func decodeRadiusGatewayImageModel(raw json.RawMessage) (RadiusGatewayImageModel, bool) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || fields == nil {
		return RadiusGatewayImageModel{}, false
	}
	for _, field := range radiusImageModelFields {
		if jsonKind(fields[field.name]) != field.kind {
			return RadiusGatewayImageModel{}, false
		}
	}
	var rawOut []json.RawMessage
	if json.Unmarshal(fields["output"], &rawOut) != nil {
		return RadiusGatewayImageModel{}, false
	}
	output := sanitizeRadiusModalities(rawOut)
	if !slices.Contains(output, "image") {
		return RadiusGatewayImageModel{}, false
	}
	var rawIn []json.RawMessage
	if json.Unmarshal(fields["input"], &rawIn) != nil {
		return RadiusGatewayImageModel{}, false
	}
	var model RadiusGatewayImageModel
	_ = json.Unmarshal(fields["id"], &model.ID)
	_ = json.Unmarshal(fields["name"], &model.Name)
	model.Input = sanitizeRadiusModalities(rawIn)
	model.Output = output
	_ = json.Unmarshal(fields["cost"], &model.Cost)
	if jsonKind(fields["headers"]) == '{' {
		_ = json.Unmarshal(fields["headers"], &model.Headers)
	}
	return model, true
}

// sanitizeRadiusGatewayConfig mirrors upstream sanitizeRadiusGatewayConfig: it
// requires a string baseUrl and a models array, and drops invalid models. It reads
// baseUrl and models by their exact keys.
func sanitizeRadiusGatewayConfig(raw json.RawMessage) (RadiusGatewayConfig, bool) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || fields == nil || jsonKind(fields["models"]) != '[' || jsonKind(fields["baseUrl"]) != '"' {
		return RadiusGatewayConfig{}, false
	}
	var candidates []json.RawMessage
	if json.Unmarshal(fields["models"], &candidates) != nil {
		return RadiusGatewayConfig{}, false
	}
	config := RadiusGatewayConfig{Models: []RadiusGatewayModel{}}
	if json.Unmarshal(fields["baseUrl"], &config.BaseURL) != nil {
		return RadiusGatewayConfig{}, false
	}
	for _, candidate := range candidates {
		if model, ok := decodeRadiusGatewayModel(candidate); ok {
			config.Models = append(config.Models, model)
		}
	}
	if jsonKind(fields["decision"]) == '[' {
		var clsCandidates []json.RawMessage
		if json.Unmarshal(fields["decision"], &clsCandidates) == nil {
			config.Decision = make([]RadiusGatewayClassifierModel, 0, len(clsCandidates))
			for _, candidate := range clsCandidates {
				if cls, ok := decodeRadiusGatewayClassifierModel(candidate); ok {
					config.Decision = append(config.Decision, cls)
				}
			}
		}
	}
	if jsonKind(fields["images"]) == '[' {
		var imgCandidates []json.RawMessage
		if json.Unmarshal(fields["images"], &imgCandidates) == nil {
			config.Images = make([]RadiusGatewayImageModel, 0, len(imgCandidates))
			for _, candidate := range imgCandidates {
				if img, ok := decodeRadiusGatewayImageModel(candidate); ok {
					config.Images = append(config.Images, img)
				}
			}
		}
	}
	return config, true
}

// NormalizeRadiusGatewayURL adds an https scheme when absent and strips
// trailing slashes. Mirrors upstream normalizeRadiusGatewayUrl.
func NormalizeRadiusGatewayURL(value string) string {
	if !hasRadiusScheme(value) {
		value = "https://" + value
	}
	return strings.TrimRight(value, "/")
}

// hasRadiusScheme is radius-config.ts's /^https?:\/\//iu.test(value): each pattern character matches the characters in its simple case-folding orbit, so ſ matches s. It is not a regular expression because the OAuth registry normalizes the default gateway while the package initializes.
func hasRadiusScheme(value string) bool {
	rest, ok := cutFoldPrefix(value, "http")
	if !ok {
		return false
	}
	if after, ok := cutFoldPrefix(rest, "s"); ok {
		rest = after
	}
	return strings.HasPrefix(rest, "://")
}

// cutFoldPrefix removes from s a prefix that equals prefix under simple case folding, rune by rune.
func cutFoldPrefix(s, prefix string) (string, bool) {
	for _, want := range prefix {
		got, size := utf8.DecodeRuneInString(s)
		if size == 0 || !strings.EqualFold(string(got), string(want)) {
			return s, false
		}
		s = s[size:]
	}
	return s, true
}

// GetRadiusCredentialConfig returns the sanitized legacy gateway catalog that
// pre-ModelsStore Radius builds cached on the OAuth credential.
func GetRadiusCredentialConfig(credential *Credential) (RadiusGatewayConfig, bool) {
	if credential == nil || len(credential.GatewayConfig) == 0 {
		return RadiusGatewayConfig{}, false
	}
	return sanitizeRadiusGatewayConfig(credential.GatewayConfig)
}

// GetRadiusModelsFromConfig binds a gateway catalog to providerID: Model<"pi-messages">[] (radius-config.ts:61).
func GetRadiusModelsFromConfig(providerID string, config RadiusGatewayConfig) []*Model {
	models := make([]*Model, 0, len(config.Models))
	for _, model := range config.Models {
		models = append(models, piMessagesModel(providerID, config.BaseURL, model))
	}
	return models
}

// GetRadiusClassifierModelsFromConfig binds decision/classifier models from a gateway catalog to providerID.
func GetRadiusClassifierModelsFromConfig(providerID string, config RadiusGatewayConfig) []*ClassifierModel {
	models := make([]*ClassifierModel, 0, len(config.Decision))
	for _, c := range config.Decision {
		cost := c.Cost
		cost.Tiers = slices.Clone(c.Cost.Tiers)
		if c.Cost.ImageOutput != nil {
			v := *c.Cost.ImageOutput
			cost.ImageOutput = &v
		}
		models = append(models, &ClassifierModel{
			ID:            c.ID,
			Name:          c.Name,
			API:           ClassifierAPIPiDecision,
			Provider:      providerID,
			BaseURL:       config.BaseURL,
			Input:         slices.Clone(c.Input),
			InputLimits:   c.InputLimits.Clone(),
			Cost:          cost,
			ContextWindow: c.ContextWindow,
			Headers:       maps.Clone(c.Headers),
			Compat:        cloneRadiusSystemOneCompat(c.Compat),
		})
	}
	return models
}

// GetRadiusImageModelsFromConfig binds image models from a gateway catalog to providerID.
func GetRadiusImageModelsFromConfig(providerID string, config RadiusGatewayConfig) []*ImageModel {
	models := make([]*ImageModel, 0, len(config.Images))
	for _, img := range config.Images {
		cost := img.Cost
		cost.Tiers = slices.Clone(img.Cost.Tiers)
		if img.Cost.ImageOutput != nil {
			v := *img.Cost.ImageOutput
			cost.ImageOutput = &v
		}
		models = append(models, &ImageModel{
			ID:       img.ID,
			Name:     img.Name,
			API:      APIImagesPiImage,
			Provider: providerID,
			BaseURL:  config.BaseURL,
			Input:    slices.Clone(img.Input),
			Output:   slices.Clone(img.Output),
			Cost:     cost,
			Headers:  maps.Clone(img.Headers),
		})
	}
	return models
}

// GetRadiusAllModelsFromConfig binds chat, classifier, and image models from a gateway catalog to providerID.
func GetRadiusAllModelsFromConfig(providerID string, config RadiusGatewayConfig) []AnyModel {
	chat := GetRadiusModelsFromConfig(providerID, config)
	classifiers := GetRadiusClassifierModelsFromConfig(providerID, config)
	images := GetRadiusImageModelsFromConfig(providerID, config)
	all := make([]AnyModel, 0, len(chat)+len(classifiers)+len(images))
	for _, m := range chat {
		all = append(all, m)
	}
	for _, c := range classifiers {
		all = append(all, c)
	}
	for _, img := range images {
		all = append(all, img)
	}
	return all
}

func piMessagesModel(providerID, baseURL string, gateway RadiusGatewayModel) *Model {
	return ownedPiMessagesModel(providerID, baseURL, cloneRadiusGatewayModel(gateway))
}

// ownedPiMessagesModel is piMessagesModel for a gateway model the caller owns: its slices and maps move into the model uncopied.
func ownedPiMessagesModel(providerID, baseURL string, gateway RadiusGatewayModel) *Model {
	return chatModelFromRecord(modelsCatalogRecord{
		Type: gateway.Type, ID: gateway.ID, Name: gateway.Name, API: APIPiMessages, Provider: providerID, BaseURL: baseURL,
		Reasoning: gateway.Reasoning, ThinkingLevelMap: gateway.ThinkingLevelMap, Input: gateway.Input, InputLimits: gateway.InputLimits,
		Cost: gateway.Cost, PromptCache: gateway.PromptCache, ContextWindow: gateway.ContextWindow, MaxTokens: gateway.MaxTokens,
		SamplingParams: gateway.SamplingParams, SamplingParamsByThinkingLevel: gateway.SamplingParamsByThinkingLevel,
		Headers: gateway.Headers, Compat: gateway.Compat,
	})
}

// radiusGatewayModel is the gateway-model view of a Model<"pi-messages">: a deep copy, so no alias reaches the caller.
func radiusGatewayModel(model *Model) RadiusGatewayModel {
	capabilities := model.Capabilities
	return cloneRadiusGatewayModel(RadiusGatewayModel{
		Type: model.Type, ID: model.ID, Name: model.DisplayName, Reasoning: model.ProviderMeta.Reasoning,
		ThinkingLevelMap: model.ThinkingLevelMap, Input: model.Input, InputLimits: model.InputLimits,
		Cost:        ModelCost{Input: capabilities.InputCostPer1M, Output: capabilities.OutputCostPer1M, CacheRead: capabilities.CacheReadCostPer1M, CacheWrite: capabilities.CacheWriteCostPer1M, Tiers: capabilities.CostTiers},
		PromptCache: model.PromptCache, ContextWindow: capabilities.ContextWindow, MaxTokens: capabilities.MaxOutputTokens,
		SamplingParams: model.SamplingParams, SamplingParamsByThinkingLevel: model.SamplingParamsByThinkingLevel,
		Headers: model.ProviderMeta.Headers, Compat: model.ProviderMeta.Compat,
	})
}

// cloneRadiusModel deep-copies a Model<"pi-messages">.
func cloneRadiusModel(model *Model) *Model {
	clone := ownedPiMessagesModel(model.ProviderMeta.ProviderID, model.ProviderMeta.BaseURL, radiusGatewayModel(model))
	// The record the model came from stays with it, so its RPC object keeps the record's members and order (CatalogModelJSON).
	clone.catalogRecord, clone.catalog = model.catalogRecord, model.catalog
	return clone
}

func cloneRadiusGatewayModel(model RadiusGatewayModel) RadiusGatewayModel {
	model.Input = append([]string(nil), model.Input...)
	model.ThinkingLevelMap = cloneThinkingLevelMap(model.ThinkingLevelMap)
	model.InputLimits = model.InputLimits.Clone()
	model.Cost.Tiers = slices.Clone(model.Cost.Tiers)
	model.PromptCache = maps.Clone(model.PromptCache)
	model.SamplingParams = maps.Clone(model.SamplingParams)
	if model.SamplingParamsByThinkingLevel != nil {
		levels := make(SamplingParamsByThinkingLevel, len(model.SamplingParamsByThinkingLevel))
		for level, params := range model.SamplingParamsByThinkingLevel {
			levels[level] = maps.Clone(params)
		}
		model.SamplingParamsByThinkingLevel = levels
	}
	model.Headers = cloneStringMap(model.Headers)
	model.Compat = cloneCompat(model.Compat)
	return model
}

func truncateHTTPBody(body string) string {
	trimmed := trimJSWhitespace(body)
	if utf16Length(trimmed) <= 512 {
		return trimmed
	}
	return truncateUTF16(trimmed, 512) + "…"
}

// utf16Length is JavaScript's string.length: UTF-16 units, with a lone surrogate carried as WTF-8 counting as one unit.
func utf16Length(value string) int {
	return jsstring.Length(value)
}

// truncateUTF16 is value.slice(0, limit) in UTF-16 units. A cut inside a surrogate pair keeps the lone high surrogate as WTF-8, as every PiG string carries a JavaScript string's unpaired unit.
func truncateUTF16(value string, limit int) string {
	return jsstring.Slice(value, 0, limit)
}

func utf16Units(r rune) int {
	if r >= 0x10000 {
		return 2
	}
	return 1
}

// LoadRadiusGatewayConfig fetches and sanitizes <gateway>/v1/config.
// Mirrors upstream loadRadiusGatewayConfig. PiG sets no User-Agent here, so
// net/http sends its default (owner question Q4 tracks Pi's User-Agent).
func LoadRadiusGatewayConfig(ctx context.Context, gateway, apiKey string) (RadiusGatewayConfig, error) {
	endpoint, err := resolveGatewayPath(gateway, "/v1/config")
	if err != nil {
		return RadiusGatewayConfig{}, err
	}
	request, err := newRadiusRequest(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return RadiusGatewayConfig{}, err
	}
	request.Header.Set("accept", "application/json")
	if apiKey != "" {
		request.Header.Set("authorization", "Bearer "+apiKey)
	}
	response, err := radiusHTTPClient.Do(request)
	if err != nil {
		return RadiusGatewayConfig{}, err
	}
	defer func() { _ = response.Body.Close() }()
	body, err := io.ReadAll(response.Body)
	if err != nil {
		return RadiusGatewayConfig{}, err
	}
	// response.text() and response.json() read the body as fetchBodyText decodes it.
	body = webTextBytes(body)
	if response.StatusCode < 200 || response.StatusCode > 299 {
		return RadiusGatewayConfig{}, fmt.Errorf("Could not load Radius config from %s: %d: %s", gateway, response.StatusCode, truncateHTTPBody(string(body)))
	}
	config, ok := sanitizeRadiusGatewayConfig(body)
	if !ok {
		return RadiusGatewayConfig{}, fmt.Errorf("Invalid Radius config from %s", gateway)
	}
	return config, nil
}

// radiusHTTPClient serves Radius catalog and OAuth requests. Like upstream
// fetch, it has no client-level timeout; callers bound work with ctx.
var radiusHTTPClient = &http.Client{Transport: http.DefaultTransport}

// resolveGatewayPath mirrors `new URL(path, gateway).toString()` for an absolute path in serialized form. Its error is the constructor's TypeError message, "Invalid URL".
func resolveGatewayPath(gateway, path string) (string, error) {
	base, err := nodeurl.ParseURL(gateway)
	if err != nil {
		return "", err
	}
	return base.ResolveAbsolutePath(path)
}

// newRadiusRequest is the Request that `fetch(new URL(path, gateway), init)` constructs. Like fetch, it refuses a URL with a username or password instead of sending
// them: the serialized href has userinfo exactly when the URL includes credentials.
func newRadiusRequest(ctx context.Context, method, endpoint string, body io.Reader) (*http.Request, error) {
	request, err := http.NewRequestWithContext(ctx, method, endpoint, body)
	if err != nil {
		return nil, err
	}
	if request.URL.User != nil {
		return nil, fmt.Errorf("Request cannot be constructed from a URL that includes credentials: %s", endpoint)
	}
	return request, nil
}

// GetRadiusModels binds legacy cached OAuth gateway models to providerID.
func GetRadiusModels(providerID string, credential *Credential) []*Model {
	config, ok := GetRadiusCredentialConfig(credential)
	if !ok {
		return nil
	}
	return GetRadiusModelsFromConfig(providerID, config)
}

func cloneRadiusSystemOneCompat(compat *SystemOneCompat) *SystemOneCompat {
	if compat == nil {
		return nil
	}
	cp := *compat
	if compat.SendImageOptInHeader != nil {
		v := *compat.SendImageOptInHeader
		cp.SendImageOptInHeader = &v
	}
	return &cp
}

// PiMessagesConfig configures a pi-messages provider. The per-request options (debug, toolChoice, onResponse) are StreamOptions fields.
type PiMessagesConfig struct {
	BaseURL      string
	APIKey       string
	GetAPIKey    func(context.Context) (string, error)
	Model        string
	ProviderID   string
	ExtraHeaders map[string]string
	// ModelMetadata is the selected model, which an OnProviderStreamEvent observer receives. Nil hands the observer the configured identity only.
	ModelMetadata *Model
}

type piMessagesProvider struct {
	cfg    PiMessagesConfig
	client *http.Client
}

// NewPiMessagesProvider creates a pi-messages provider. Like upstream fetch,
// requests are not retried by the provider retry transport.
func NewPiMessagesProvider(cfg PiMessagesConfig) Provider {
	return &piMessagesProvider{cfg: cfg, client: streamingHTTPClientNoRetry()}
}

func (p *piMessagesProvider) ID() string   { return p.cfg.ProviderID }
func (p *piMessagesProvider) Close() error { return nil }

// PiMessagesResponseError is a non-2xx backend response with diagnostic details.
type PiMessagesResponseError struct {
	Message           string
	Code              string
	DiagnosticDetails map[string]any
	// diagnosticDetailsOrder is DiagnosticDetails' member order as createPiMessagesResponseError's object literal and the parsed body give it.
	diagnosticDetailsOrder []byte
}

func (e *PiMessagesResponseError) Error() string { return e.Message }

// NewPiMessagesResponseError ports pi-messages.ts PiMessagesResponseError constructor(message, code, diagnosticDetails); an empty code is upstream's undefined.
func NewPiMessagesResponseError(message, code string, diagnosticDetails map[string]any) *PiMessagesResponseError {
	e := &PiMessagesResponseError{Message: message, Code: code, DiagnosticDetails: diagnosticDetails}
	return e
}

// Name is the upstream `name` property.
func (*PiMessagesResponseError) Name() string { return "PiMessagesResponseError" }

// DiagnosticCode is the upstream `code` property; it is absent when the backend sent none.
func (e *PiMessagesResponseError) DiagnosticCode() any {
	if e.Code == "" {
		return nil
	}
	return e.Code
}

// Stream returns immediately; request and transport failures terminate the
// stream with an error event, as upstream's stream() does.
func (p *piMessagesProvider) Stream(ctx context.Context, transcript TranscriptContext, opts StreamOptions) (*AssistantMessageEventStream, error) {
	if err := validateProviderRequest(ctx, transcript); err != nil {
		return nil, fmt.Errorf("pi-messages: invalid transcript: %w", err)
	}
	stream := NewAssistantMessageEventStream()
	ctx = stream.ObservationContext(ctx)
	convert := newPiMessagesEventConverter(p.cfg.ProviderID, p.cfg.Model)
	// pi-messages.ts:184 and :328 build the partial and the error message with `api: model.api`.
	convert.partial.API = outputAPI(p.cfg.ModelMetadata, APIPiMessages)
	if opts.OnProviderStreamEvent != nil {
		model := providerEventModel(p.cfg.ModelMetadata, APIPiMessages, p.cfg.ProviderID, p.cfg.Model)
		convert.observe = func(data any) error { return opts.OnProviderStreamEvent(ctx, data, model) }
	}
	go p.run(ctx, transcript, opts, stream, convert)
	return stream, nil
}

// run is the async IIFE of upstream stream() (pi-messages.ts:377-448). Its catch pushes the error event.
func (p *piMessagesProvider) run(ctx context.Context, transcript TranscriptContext, opts StreamOptions, stream *AssistantMessageEventStream, convert *piMessagesEventConverter) {
	response, err := p.send(ctx, transcript, opts) // pi-messages.ts:383-413 payload, `await fetch`, `await onResponse`, status check.
	if err != nil {
		_ = stream.Push(p.errorEvent(ctx, err))
		return
	}
	defer func() { _ = response.Body.Close() }()
	body, ok := response.Body.(*observedResponseBody)
	if !ok {
		// A body from a client that is not PiG's transport cannot report whether bytes are buffered: every read awaits input (D82).
		body = &observedResponseBody{ReadCloser: response.Body, owner: &bodyReadOwner{}, alwaysPending: true}
	}
	// The IIFE resumes from `await fetch` as an executor turn. Everything up to the next external completion runs in it.
	_ = stream.responseContinuation(func(turn *continuationTurn) error {
		// readPiMessagesEvents reads with getReader().read(), not values().next().
		reader := newNativeBodyReader(ctx, body, turn, nil)
		defer func() { _ = reader.Close() }()
		p.consumeBody(ctx, stream, convert, reader, turn)
		return nil
	})
}

// consumeBody continues the IIFE after the response headers: `await onResponse`, then the for-await over the body.
func (p *piMessagesProvider) consumeBody(ctx context.Context, stream *AssistantMessageEventStream, convert *piMessagesEventConverter, reader interface{ ReadChunk() ([]byte, error) }, turn *continuationTurn) {
	_, _ = jsAwait(turn, jsValue(struct{}{})) // pi-messages.ts:415 `await options?.onResponse?.(...)`: an await of undefined still costs one microtask.
	p.consume(ctx, stream, convert, &piMessagesEventLoop{reader: reader, turn: turn})
}

// consume is the `for await` over readPiMessagesEvents with the try/catch around it (pi-messages.ts:432-448).
func (p *piMessagesProvider) consume(ctx context.Context, stream *AssistantMessageEventStream, convert *piMessagesEventConverter, loop *piMessagesEventLoop) {
	err := loop.run(func(raw json.RawMessage) (bool, error) {
		if err := convert.observeEvent(loop.turn, raw); err != nil { // pi-messages.ts:415
			return false, err
		}
		events, err := convert.convert(raw)
		replaced := convert.replaced
		convert.replaced = assistantMessageReplacements{}
		for _, event := range events {
			if pushErr := stream.push(event, replaced); pushErr != nil {
				return false, pushErr
			}
			if isTerminalEvent(event) {
				return true, nil
			}
		}
		return false, err
	})
	switch {
	case err == nil:
	case errors.Is(err, errPiMessagesEventsEnded):
		_ = stream.Push(p.errorEvent(ctx, fmt.Errorf("%s %w", p.cfg.ProviderID, err))) // pi-messages.ts:443
	default:
		_ = stream.Push(p.errorEvent(ctx, err))
	}
}

func isTerminalEvent(event AssistantMessageEvent) bool {
	switch event.(type) {
	case DoneEvent, ErrorEvent:
		return true
	}
	return false
}

func (p *piMessagesProvider) apiKey(ctx context.Context) (string, error) {
	if p.cfg.GetAPIKey == nil {
		return p.cfg.APIKey, nil
	}
	return p.cfg.GetAPIKey(ctx)
}

// piMessagesEndpoint is `new URL(\`${baseUrl.replace(/\/+$/u, "")}/messages\`)` with `debug=1` set when debug is on. Its error is the constructor's TypeError message, "Invalid URL".
func piMessagesEndpoint(baseURL string, debug bool) (string, error) {
	endpoint, err := nodeurl.ParseURL(strings.TrimRight(baseURL, "/") + "/messages")
	if err != nil {
		return "", err
	}
	if debug {
		return endpoint.WithSearchParam("debug", "1"), nil
	}
	return endpoint.Href(), nil
}

func (p *piMessagesProvider) send(ctx context.Context, transcript TranscriptContext, opts StreamOptions) (*http.Response, error) {
	apiKey, err := p.apiKey(ctx)
	if err != nil {
		return nil, err
	}
	if apiKey == "" {
		return nil, fmt.Errorf("No API key provided for provider %q", p.cfg.ProviderID)
	}
	endpoint, err := piMessagesEndpoint(p.cfg.BaseURL, opts.Debug)
	if err != nil {
		return nil, err
	}
	body, err := p.payload(transcript, opts)
	if err != nil {
		return nil, err
	}
	request, err := newFetchRequest(ctx, http.MethodPost, endpoint, bytes.NewReader(body), opts.Fetch != nil)
	if err != nil {
		return nil, err
	}
	// Identity headers are the lowest layer, below the fixed request headers (pi-messages.ts: providerHeadersToRecord(getIdentityHeaders(model, identity), {...}, options.headers)).
	applyIdentityHeaders(request.Header, ClientIdentityTarget{Provider: p.cfg.ProviderID, BaseURL: p.cfg.BaseURL}, opts.Identity)
	request.Header.Set("authorization", "Bearer "+apiKey)
	request.Header.Set("accept", "text/event-stream")
	request.Header.Set("content-type", "application/json")
	applyProviderHeaders(request, mergeProviderHeaders(ProviderHeadersFromStrings(p.cfg.ExtraHeaders), opts.Headers))
	response, err := providerHTTPClient(p.client, opts.Fetch).Do(request)
	if err != nil {
		// fetch rejects with its own error ("fetch failed", or the signal's reason); client.Do adds the method and URL.
		if requestError, ok := err.(*url.Error); ok { //nolint:errorlint // Only the direct client.Do decoration is stripped.
			return nil, requestError.Err
		}
		return nil, err
	}
	if err := observeProviderResponse(ctx, opts, response, &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: APIPiMessages}}); err != nil {
		_ = response.Body.Close()
		return nil, err
	}
	if err := p.checkResponse(endpoint, response); err != nil {
		_ = response.Body.Close()
		return nil, err
	}
	return response, nil
}

func mergeProviderHeaders(base, override ProviderHeaders) ProviderHeaders {
	merged := maps.Clone(base)
	if merged == nil {
		merged = ProviderHeaders{}
	}
	maps.Copy(merged, override)
	return merged
}

func (p *piMessagesProvider) checkResponse(endpoint string, response *http.Response) error {
	if response.StatusCode >= 200 && response.StatusCode <= 299 {
		return nil
	}
	body, err := readWebText(response.Body)
	if err != nil {
		return err
	}
	return newPiMessagesResponseError(p.cfg.ProviderID, p.cfg.Model, endpoint, response, string(body))
}

type piMessagesPayloadOptions struct {
	Temperature    *float64       `json:"temperature,omitempty"`
	MaxTokens      *int           `json:"maxTokens,omitempty"`
	Reasoning      string         `json:"reasoning,omitempty"`
	CacheRetention CacheRetention `json:"cacheRetention,omitempty"`
	SessionID      string         `json:"sessionId,omitempty"`
	ToolChoice     any            `json:"toolChoice,omitempty"`
}

func resolvePiMessagesCacheRetention(cacheRetention CacheRetention, env ProviderEnv) CacheRetention {
	if cacheRetention != "" {
		return cacheRetention
	}
	// Backend defaults apply when unset; only the legacy env opt-in is mapped.
	if getProviderEnvValue("PI_CACHE_RETENTION", env) == "long" {
		return CacheRetentionLong
	}
	return ""
}

// piMessagesPayloadOrder is the member order of the payload Pi's stream creates (pi-messages.ts:393-403): the model, the context, the options.
var piMessagesPayloadOrder = &HookObjectOrder{Keys: []string{"model", "context", "options"}}

func (p *piMessagesProvider) payload(transcript TranscriptContext, opts StreamOptions) ([]byte, error) {
	options := piMessagesPayloadOptions{
		CacheRetention: resolvePiMessagesCacheRetention(opts.CacheRetention, opts.Env),
		SessionID:      opts.SessionID,
		ToolChoice:     opts.ToolChoice,
	}
	if opts.TemperatureSet || opts.Temperature != 0 {
		options.Temperature = compat.Ptr(opts.Temperature)
	}
	if opts.MaxTokens > 0 {
		options.MaxTokens = &opts.MaxTokens
	}
	if opts.Thinking != "" {
		options.Reasoning = string(ModelThinkingLevel(opts.Thinking))
	}
	parameters := map[string]any{
		"model":   p.cfg.Model,
		"context": map[string]any{"messages": transcript.borrowed()},
		"options": options,
	}
	var payload any = parameters
	if opts.OnPayload != nil {
		model := p.cfg.ModelMetadata
		if model == nil {
			model = &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: APIPiMessages, BaseURL: p.cfg.BaseURL}}
		}
		next, err := callPayloadHook(opts.OnPayload, parameters, piMessagesPayloadOrder, model)
		if err != nil {
			return nil, err
		}
		if next != nil {
			payload = payloadReplacement(next)
		}
	}
	return marshalRequestBody(payload)
}

type piMessagesErrorBody struct {
	Error map[string]any `json:"error"`
}

func parsePiMessagesErrorBody(body string) (map[string]any, bool) {
	var parsed map[string]json.RawMessage
	if json.Unmarshal([]byte(body), &parsed) != nil || jsonKind(parsed["error"]) != '{' {
		return nil, false
	}
	var decoded piMessagesErrorBody
	if json.Unmarshal([]byte(body), &decoded) != nil {
		return nil, false
	}
	return decoded.Error, true
}

func newPiMessagesResponseError(providerID, modelID, endpoint string, response *http.Response, body string) *PiMessagesResponseError {
	errorBody, structured := parsePiMessagesErrorBody(body)
	message, hasMessage := errorBody["message"].(string)
	code, _ := errorBody["code"].(string)
	statusText := strings.TrimPrefix(response.Status, strconv.Itoa(response.StatusCode)+" ")
	suffix := body
	if hasMessage {
		suffix = message
	}
	text := fmt.Sprintf("%d %s: %s", response.StatusCode, statusText, suffix)
	if code != "" {
		text += " (" + code + ")"
	}
	details := newDiagnosticDetails()
	details.set("version", 1, nil)
	details.set("provider", providerID, nil)
	details.set("model", modelID, nil)
	details.set("url", endpoint, nil)
	details.set("status", response.StatusCode, nil)
	details.set("statusText", statusText, nil)
	if structured {
		var order json.RawMessage
		if parsed, err := orderedjson.Parse([]byte(body)); err == nil {
			order, _ = parsed.Get("error")
		}
		details.set("error", errorBody, order)
	} else {
		details.set("body", truncateDiagnosticString(body), nil)
	}
	details.set("timestampMs", time.Now().UnixMilli(), nil)
	responseError := NewPiMessagesResponseError(text, code, details.values)
	responseError.diagnosticDetailsOrder, _ = details.order.MarshalJSON()
	return responseError
}

func truncateDiagnosticString(value string) string {
	if utf16Length(value) <= 8192 {
		return value
	}
	return truncateUTF16(value, 8192) + "…"
}

// errorEvent is createErrorEvent (pi-messages.ts:325-346). aborted is options.signal.aborted at the time of the catch, and an abort
// that surfaced as a cancellation reports the signal's reason the way fetch rejects with it.
func (p *piMessagesProvider) errorEvent(ctx context.Context, err error) ErrorEvent {
	aborted := ctx.Err() != nil
	reason := StopReasonError
	if aborted {
		reason = StopReasonAborted
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			err = abortSignalReason(context.Cause(ctx))
		}
	}
	message := &AssistantMessage{
		Content: []AssistantContentBlock{}, API: outputAPI(p.cfg.ModelMetadata, APIPiMessages), Provider: p.cfg.ProviderID, Model: p.cfg.Model,
		// createErrorEvent's object literal lists errorMessage before timestamp (pi-messages.ts:323-335).
		StopReason: reason, ErrorMessage: err.Error(), Timestamp: time.Now().UnixMilli(), ErrorBeforeTimestamp: true,
	}
	var responseError *PiMessagesResponseError
	if !aborted && errors.As(err, &responseError) {
		diagnostic := CreateAssistantMessageDiagnostic("pi_messages_response_failure", responseError, responseError.DiagnosticDetails)
		diagnostic.detailsOrder = responseError.diagnosticDetailsOrder
		AppendAssistantMessageDiagnostic(message, diagnostic)
	}
	return ErrorEvent{Reason: reason, Error: message}
}

// abortSignalReason is the error fetch rejects with when its signal aborts: the signal's reason. A plain abort() has DOMException
// AbortError's message, and AbortSignal.timeout() has TimeoutError's.
func abortSignalReason(cause error) error {
	switch {
	case cause == nil || errors.Is(cause, context.Canceled):
		return errors.New("This operation was aborted")
	case errors.Is(cause, context.DeadlineExceeded):
		return errors.New("The operation was aborted due to timeout")
	}
	return cause
}

// observeEvent is `await options?.onProviderStreamEvent?.(piEvent, model)`: the callback sees the parsed wire event, and the await of an absent callback still costs one microtask.
func (convert *piMessagesEventConverter) observeEvent(turn *continuationTurn, raw json.RawMessage) error {
	if convert.observe != nil {
		var data any
		if err := json.Unmarshal(raw, &data); err != nil {
			return err
		}
		if err := convert.observe(data); err != nil {
			return err
		}
	}
	_, _ = jsAwait(turn, jsValue(struct{}{}))
	return nil
}

// PiMessagesRewriteImpact summarizes a server-side message rewrite (for
// example a gateway policy). It is recorded as a pi_messages_rewrite diagnostic.
type PiMessagesRewriteImpact struct {
	PolicyID            string  `json:"policyId"`
	PolicyVersion       float64 `json:"policyVersion"`
	Changed             bool    `json:"changed"`
	TokenCountChange    float64 `json:"tokenCountChange"`
	MessageCountChange  float64 `json:"messageCountChange"`
	SystemPromptChanged bool    `json:"systemPromptChanged"`
}

// PiMessagesEventType is the discriminator of the PiMessagesEvent union.
type PiMessagesEventType string

// The event types a pi-messages backend sends (pi-messages.ts PiMessagesEvent).
const (
	PiMessagesEventStart         PiMessagesEventType = "start"
	PiMessagesEventTextStart     PiMessagesEventType = "text_start"
	PiMessagesEventTextDelta     PiMessagesEventType = "text_delta"
	PiMessagesEventTextEnd       PiMessagesEventType = "text_end"
	PiMessagesEventThinkingStart PiMessagesEventType = "thinking_start"
	PiMessagesEventThinkingDelta PiMessagesEventType = "thinking_delta"
	PiMessagesEventThinkingEnd   PiMessagesEventType = "thinking_end"
	PiMessagesEventToolcallStart PiMessagesEventType = "toolcall_start"
	PiMessagesEventToolcallDelta PiMessagesEventType = "toolcall_delta"
	PiMessagesEventToolcallEnd   PiMessagesEventType = "toolcall_end"
	PiMessagesEventDone          PiMessagesEventType = "done"
	PiMessagesEventError         PiMessagesEventType = "error"
)

// PiMessagesEvent is one serialized assistant-message event sent by a
// pi-messages backend. Type selects which fields apply.
type PiMessagesEvent struct {
	Type                  PiMessagesEventType `json:"type"`
	ContentIndex          int                 `json:"contentIndex"`
	Delta                 string              `json:"delta"`
	Content               string              `json:"content"`
	ContentSignature      string              `json:"contentSignature"`
	Redacted              bool                `json:"redacted"`
	ID                    string              `json:"id"`
	ToolName              string              `json:"toolName"`
	ToolCall              *ToolCall           `json:"toolCall"`
	Reason                StopReason          `json:"reason"`
	Usage                 Usage               `json:"usage"`
	ErrorMessage          string              `json:"errorMessage"`
	ResponseID            string              `json:"responseId"`
	ResponseModel         *string             `json:"responseModel"`
	ProviderThinkingLevel *string             `json:"providerThinkingLevel"`
	Rewrite               map[string]any      `json:"rewrite"`
	// rewriteOrder is the rewrite object's wire text, whose member order the diagnostic keeps (`{ ...rewrite }`).
	rewriteOrder json.RawMessage
}

type piMessagesEventConverter struct {
	partial *AssistantMessage
	// toolArguments reads the argument deltas of each open tool call, off the content block.
	toolArguments map[int]*ToolCallArgumentsStream
	// streamed appends deltas to the open blocks without copying their earlier bytes again.
	streamed streamedBlocks
	// observe is the bound OnProviderStreamEvent callback, or nil.
	observe func(data any) error
	// replaced records the nested objects the last converted event assigned to partial. Shallow copies taken earlier keep the objects they retained.
	replaced assistantMessageReplacements
}

func newPiMessagesEventConverter(providerID, modelID string) *piMessagesEventConverter {
	return &piMessagesEventConverter{
		partial: &AssistantMessage{
			Content: []AssistantContentBlock{}, API: APIPiMessages, Provider: providerID, Model: modelID,
			StopReason: StopReasonPending, Timestamp: time.Now().UnixMilli(),
		},
		toolArguments: map[int]*ToolCallArgumentsStream{},
	}
}

// convert returns the event to push for one backend event: createEventConverter's returned function (pi-messages.ts:190-284).
func (c *piMessagesEventConverter) convert(raw json.RawMessage) ([]AssistantMessageEvent, error) {
	// readPiMessagesEvents drops a falsy event (pi-messages.ts:290-292), and a truthy number, string, boolean or array has no `type` member, so
	// createEventConverter returns `{ ...event, partial }` for it like any other unknown event (:193-272).
	if len(raw) > 0 && raw[0] != '{' {
		return nil, nil
	}
	var wire piMessagesWireEvent
	if err := jsstring.UnmarshalKeepingSurrogates(jsjson.NormalizeIntegers(raw), &wire); err != nil {
		return nil, err
	}
	event := wire.PiMessagesEvent
	if wire.ContentIndex.present {
		if err := c.checkContentIndex(raw, event.Type, wire.ContentIndex); err != nil {
			return nil, err
		}
		event.ContentIndex = wire.ContentIndex.index
	}
	if event.Rewrite != nil {
		if parsed, err := orderedjson.Parse(raw); err == nil {
			event.rewriteOrder, _ = parsed.Get("rewrite")
		}
	}
	if event.Type == PiMessagesEventStart {
		return []AssistantMessageEvent{StartEvent{Partial: c.partial}}, nil
	}
	converted, err := c.apply(event)
	if err != nil || converted == nil {
		return nil, err
	}
	switch end := converted.(type) {
	case TextEndEvent:
		forwarded, err := forwardedEndFields(raw)
		if err != nil {
			return nil, err
		}
		end.contentSignature = forwarded.ContentSignature
		converted = end
	case ThinkingEndEvent:
		forwarded, err := forwardedEndFields(raw)
		if err != nil {
			return nil, err
		}
		end.contentSignature, end.redacted = forwarded.ContentSignature, forwarded.Redacted
		converted = end
	}
	return []AssistantMessageEvent{converted}, nil
}

// piMessagesEndFields are the members of a text or thinking end event that are forwarded when present, as opposed to defaulted when absent.
type piMessagesEndFields struct {
	ContentSignature *string `json:"contentSignature"`
	Redacted         *bool   `json:"redacted"`
}

// forwardedEndFields reads them from the event's JSON. Only an end event needs them: the event decode above already rejects a member of the wrong type for any event.
func forwardedEndFields(raw json.RawMessage) (piMessagesEndFields, error) {
	var forwarded piMessagesEndFields
	err := json.Unmarshal(raw, &forwarded)
	return forwarded, err
}

func (c *piMessagesEventConverter) apply(event PiMessagesEvent) (AssistantMessageEvent, error) {
	switch event.Type {
	case PiMessagesEventDone:
		c.finish(event)
		return DoneEvent{Reason: event.Reason, Message: c.partial}, nil
	case PiMessagesEventError:
		c.finish(event)
		c.partial.ErrorMessage = event.ErrorMessage
		return ErrorEvent{Reason: event.Reason, Error: c.partial}, nil
	case PiMessagesEventTextStart, PiMessagesEventThinkingStart, PiMessagesEventToolcallStart:
		return c.startBlock(event)
	case PiMessagesEventTextDelta, PiMessagesEventThinkingDelta, PiMessagesEventToolcallDelta:
		return c.deltaBlock(event)
	case PiMessagesEventTextEnd, PiMessagesEventThinkingEnd, PiMessagesEventToolcallEnd:
		return c.endBlock(event)
	}
	// upstream: pi-messages.ts createEventConverter returns `{ ...event, partial }` for any other type; the stream carries it and every consumer's switch ignores it, so it changes nothing here.
	return nil, nil
}

// piMessagesWireEvent is a backend event as it arrives: the contentIndex is read for what it is, not as the integer the event struct holds.
type piMessagesWireEvent struct {
	PiMessagesEvent
	ContentIndex piMessagesContentIndex `json:"contentIndex"`
}

// piMessagesContentIndex is an event's contentIndex member: present when the member is there, and index with valid set only when it is an integer.
type piMessagesContentIndex struct {
	present bool
	valid   bool
	index   int
}

func (field *piMessagesContentIndex) UnmarshalJSON(data []byte) error {
	field.present = true
	if index, err := strconv.ParseInt(string(data), 10, strconv.IntSize); err == nil {
		field.index, field.valid = int(index), true
	}
	return nil
}

// checkContentIndex is the check at the top of createEventConverter's returned function (pi-messages.ts:198-205): the index comes from the wire and keys the
// content array, so an event that carries one must name the next block (a start, which adds it) or an existing one (any other event).
func (c *piMessagesEventConverter) checkContentIndex(raw json.RawMessage, eventType PiMessagesEventType, field piMessagesContentIndex) error {
	limit := len(c.partial.Content) - 1
	if strings.HasSuffix(string(eventType), "_start") {
		limit++
	}
	if field.valid && field.index >= 0 && field.index <= limit {
		return nil
	}
	var member struct {
		ContentIndex json.RawMessage `json:"contentIndex"`
	}
	_ = json.Unmarshal(raw, &member)
	text, err := jsonstringify.Canonicalize(member.ContentIndex)
	if err != nil {
		text = member.ContentIndex
	}
	return fmt.Errorf("Invalid contentIndex %s in pi-messages %s event", text, eventType)
}

func (c *piMessagesEventConverter) finish(event PiMessagesEvent) {
	c.partial.StopReason = event.Reason
	// upstream: packages/ai/src/api/pi-messages.ts:195-217 `Object.assign(partial, { usage: event.usage })` assigns a new usage object.
	c.partial.Usage = event.Usage
	c.replaced.Usage = true
	c.partial.ResponseID = event.ResponseID
	// upstream: pi-messages.ts createEventConverter assigns responseModel on done and error only when the event carries it (Pi 14c811841).
	if event.ResponseModel != nil {
		c.partial.ResponseModel = *event.ResponseModel
	}
	if event.ProviderThinkingLevel != nil {
		c.partial.ProviderThinkingLevel = *event.ProviderThinkingLevel
	}
	if event.Rewrite != nil {
		AppendAssistantMessageDiagnostic(c.partial, AssistantMessageDiagnostic{
			Type: "pi_messages_rewrite", Timestamp: time.Now().UnixMilli(), Details: event.Rewrite, detailsOrder: event.rewriteOrder,
		})
		c.replaced.Diagnostics = true
	}
}

func (c *piMessagesEventConverter) startBlock(event PiMessagesEvent) (AssistantMessageEvent, error) {
	index := event.ContentIndex
	if index < 0 || index > len(c.partial.Content) {
		return nil, fmt.Errorf("pi-messages %s has invalid contentIndex %d", event.Type, index)
	}
	var block AssistantContentBlock
	var result AssistantMessageEvent
	switch event.Type {
	case PiMessagesEventTextStart:
		block, result = TextContent{}, TextStartEvent{ContentIndex: index, Partial: c.partial}
	case PiMessagesEventThinkingStart:
		block, result = ThinkingContent{}, ThinkingStartEvent{ContentIndex: index, Partial: c.partial}
	default:
		block, result = ToolCall{ID: event.ID, Name: event.ToolName, Arguments: JsonObject{}}, ToolCallStartEvent{ContentIndex: index, Partial: c.partial}
		c.toolArguments[index] = NewToolCallArgumentsStream()
		c.streamed.release(index)
	}
	if index == len(c.partial.Content) {
		c.partial.Content = append(c.partial.Content, block)
	} else {
		c.partial.Content[index] = block
	}
	return result, nil
}

func (c *piMessagesEventConverter) block(event PiMessagesEvent) (AssistantContentBlock, error) {
	if event.ContentIndex < 0 || event.ContentIndex >= len(c.partial.Content) {
		return nil, fmt.Errorf("pi-messages %s has invalid contentIndex %d", event.Type, event.ContentIndex)
	}
	return c.partial.Content[event.ContentIndex], nil
}

func (c *piMessagesEventConverter) deltaBlock(event PiMessagesEvent) (AssistantMessageEvent, error) {
	current, err := c.block(event)
	if err != nil {
		return nil, err
	}
	index := event.ContentIndex
	switch block := current.(type) {
	case TextContent:
		block.Text = c.streamed.appendContent(index, block.Text, event.Delta)
		c.partial.Content[index] = block
		return TextDeltaEvent{ContentIndex: index, Delta: event.Delta, Partial: c.partial}, nil
	case ThinkingContent:
		block.Thinking = c.streamed.appendContent(index, block.Thinking, event.Delta)
		c.partial.Content[index] = block
		return ThinkingDeltaEvent{ContentIndex: index, Delta: event.Delta, Partial: c.partial}, nil
	case ToolCall:
		if arguments := c.toolArguments[index]; arguments != nil {
			parsed, order := arguments.Append(event.Delta)
			block.setParsedArguments(parsed, order, nil)
			c.partial.Content[index] = block
		}
		return ToolCallDeltaEvent{ContentIndex: index, Delta: event.Delta, Partial: c.partial}, nil
	}
	return nil, fmt.Errorf("pi-messages %s does not match content block %d", event.Type, index)
}

func (c *piMessagesEventConverter) endBlock(event PiMessagesEvent) (AssistantMessageEvent, error) {
	current, err := c.block(event)
	if err != nil {
		return nil, err
	}
	index := event.ContentIndex
	switch block := current.(type) {
	case TextContent:
		c.partial.Content[index] = TextContent{Text: event.Content, TextSignature: event.ContentSignature}
		c.streamed.release(index)
		return TextEndEvent{ContentIndex: index, Content: event.Content, Partial: c.partial}, nil
	case ThinkingContent:
		c.partial.Content[index] = ThinkingContent{Thinking: event.Content, ThinkingSignature: event.ContentSignature, Redacted: event.Redacted}
		c.streamed.release(index)
		return ThinkingEndEvent{ContentIndex: index, Content: event.Content, Partial: c.partial}, nil
	case ToolCall:
		if event.ToolCall != nil {
			block = mergeToolCall(block, *event.ToolCall)
		}
		c.partial.Content[index] = block
		delete(c.toolArguments, index)
		c.streamed.release(index)
		return ToolCallEndEvent{ContentIndex: index, ToolCall: block, Partial: c.partial}, nil
	}
	return nil, fmt.Errorf("pi-messages %s does not match content block %d", event.Type, index)
}

// mergeToolCall mirrors Object.assign(existing, incoming) for the fields a
// serialized tool call carries.
func mergeToolCall(existing, incoming ToolCall) ToolCall {
	if incoming.ID != "" {
		existing.ID = incoming.ID
	}
	if incoming.Name != "" {
		existing.Name = incoming.Name
	}
	if incoming.Arguments != nil || incoming.nonObjectArguments != nil {
		existing.setParsedArguments(incoming.Arguments, incoming.argumentOrder, incoming.nonObjectArguments)
	}
	if incoming.ThoughtSignature != "" {
		existing.ThoughtSignature = incoming.ThoughtSignature
	}
	if incoming.Namespace != "" {
		existing.Namespace = incoming.Namespace
	}
	if incoming.ArgumentsError != "" {
		existing.ArgumentsError = incoming.ArgumentsError
	}
	return existing
}

// piMessagesEventLoop is `for await (const piEvent of readPiMessagesEvents(response.body))` (pi-messages.ts:432-441) on the executor
// turn that runs the provider's async function.
//
// readPiMessagesEvents is a native async generator, so its yield, return and rejection reactions come from JsAsyncGenerator
// (ECMA-262 27.6.3) and the loop's awaits from jsAwait; nothing here counts microtasks. The body's reads are the one await the
// generator makes on a settled or pending Web Stream read, and ReadChunk models it.
type piMessagesEventLoop struct {
	// reader is `reader.read()` on the response body's ReadableStreamDefaultReader (pi-messages.ts:286), including the await of its
	// promise. A chunk is one value the stream delivers; io.EOF with no data is `{ done: true }`.
	reader interface{ ReadChunk() ([]byte, error) }
	turn   *continuationTurn
}

// errPiMessagesEventsEnded is the generator finishing without the consumer returning (pi-messages.ts:443, its message is added by the caller).
var errPiMessagesEventsEnded = errors.New("stream ended without a terminal event")

// events is `readPiMessagesEvents(stream)` (pi-messages.ts:279-312), created suspended at its start.
func (loop *piMessagesEventLoop) events() *JsAsyncGenerator[json.RawMessage] {
	return newJSAsyncGenerator(loop.turn.executor, func(body *jsGeneratorBody[json.RawMessage]) (json.RawMessage, error) {
		var decoder piMessagesTextDecoder // pi-messages.ts:280 new TextDecoder()
		var frames codexSSEFrames         // shared linear SseDecoder framing (Pi da7e26cc8)
		// pi-messages.ts:283 stream.getReader(); the finally at :309 only releases the lock, which needs no action.
		for { // pi-messages.ts:285 while (true)
			chunk, err := loop.reader.ReadChunk() // pi-messages.ts:286 await reader.read(); ReadChunk models its microtasks.
			done := errors.Is(err, io.EOF)
			if err != nil && !done {
				return nil, err // The rejection throws out of the generator, which rejects the pending next().
			}
			var text string
			if done {
				text = decoder.flush() // pi-messages.ts:287 decoder.decode()
			} else {
				text = decoder.decode(chunk) // pi-messages.ts:287 decoder.decode(value, { stream: true })
			}
			frames.feedText([]byte(text), done)
			for {
				data, ok := frames.next()
				if !ok {
					break
				}
				if err := emitPiMessagesEventData(body, data); err != nil {
					return nil, err
				}
			}
			if done { // pi-messages.ts:300
				break
			}
		}
		return nil, nil
	})
}

func emitPiMessagesEventData(body *jsGeneratorBody[json.RawMessage], data string) error {
	event, ok, err := parsePiMessagesData(data)
	if err != nil || !ok {
		return err
	}
	return body.yield(jsValue(event)) // pi-messages.ts:294 `yield event`
}

// run drives the generator and hands each event to consume, which reports whether it was terminal. It is the `for await` at
// pi-messages.ts:432-441: each iteration awaits next(); a terminal event or a consumer error leaves the loop, and
// AsyncIteratorClose (ECMA-262 7.4.13) calls return() and awaits it before the original completion continues.
// It returns nil after a terminal event, errPiMessagesEventsEnded when the generator finishes first, and the rejection or consumer error otherwise.
func (loop *piMessagesEventLoop) run(consume func(raw json.RawMessage) (terminal bool, err error)) error {
	generator := loop.events()
	defer generator.dispose()
	for {
		next, err := jsAwait(loop.turn, jsPromiseOperand(generator.next()))
		if err != nil {
			return err
		}
		if next.done {
			return errPiMessagesEventsEnded
		}
		terminal, err := consume(next.value)
		if err == nil && !terminal {
			continue
		}
		_, closeErr := jsAwait(loop.turn, jsPromiseOperand(generator.returnWith(jsValue(json.RawMessage(nil)))))
		if err == nil {
			err = closeErr
		}
		return err
	}
}

func parsePiMessagesData(rawData string) (json.RawMessage, bool, error) {
	data := trimJSWhitespace(rawData)
	if data == "" || data == "[DONE]" {
		return nil, false, nil
	}
	if !jsonwire.Valid(data) {
		if err := jsonparse.Validate([]byte(data)); err != nil {
			return nil, false, err
		}
		return nil, false, fmt.Errorf("invalid pi-messages event JSON: %s", data)
	}
	if strings.HasPrefix(data, "n") {
		return nil, false, nil // null
	}
	truthy, err := jsonTruthy([]byte(data))
	if err != nil {
		return nil, false, err
	}
	return json.RawMessage(data), truthy, nil
}

// jsonTruthy is whether JSON.parse(text) is truthy in JavaScript: false for null, false, 0, -0 and "", true for every other value. text is valid JSON with no leading blank. It reads only the top-level value, so an object or array is not built.
func jsonTruthy(text []byte) (bool, error) {
	// data is trimmed of JavaScript whitespace, and valid JSON starts with a value.
	switch text[0] {
	case 'n':
		return false, nil
	case 't':
		return true, nil
	case 'f':
		return false, nil
	case '"':
		var value string
		if err := json.Unmarshal(text, &value); err != nil {
			return false, err
		}
		return value != "", nil
	case '{', '[':
		return true, nil
	}
	var value float64
	if err := json.Unmarshal(text, &value); err != nil {
		return false, err
	}
	return value != 0, nil
}

// piMessagesTextDecoder is `new TextDecoder()` used with decode(chunk, { stream: true }) and a final decode(): a multi-byte
// sequence split across chunks is held back, each maximal malformed subsequence becomes one U+FFFD, and one leading BOM is dropped.
type piMessagesTextDecoder struct {
	pending []byte
	started bool
}

func (decoder *piMessagesTextDecoder) decode(chunk []byte) string {
	data := slices.Concat(decoder.pending, chunk)
	decoder.pending = nil
	if hold := incompleteUTF8Suffix(data); hold > 0 {
		decoder.pending = append([]byte(nil), data[len(data)-hold:]...)
		data = data[:len(data)-hold]
	}
	return decoder.finish(data)
}

func (decoder *piMessagesTextDecoder) flush() string {
	data := decoder.pending
	decoder.pending = nil
	return decoder.finish(data)
}

func (decoder *piMessagesTextDecoder) finish(data []byte) string {
	var text strings.Builder
	for len(data) > 0 {
		r, size := utf8.DecodeRune(data)
		if r == utf8.RuneError && size == 1 {
			size = openAIInvalidUTF8Prefix(data)
		}
		if !decoder.started {
			decoder.started = true
			if r == '\uFEFF' {
				data = data[size:]
				continue
			}
		}
		text.WriteRune(r)
		data = data[size:]
	}
	return text.String()
}

// incompleteUTF8Suffix returns the length of a trailing byte run that is a proper prefix of a well-formed sequence.
func incompleteUTF8Suffix(data []byte) int {
	for hold := 1; hold < utf8.UTFMax && hold <= len(data); hold++ {
		lead := data[len(data)-hold]
		if !utf8.RuneStart(lead) {
			continue
		}
		if !utf8.FullRune(data[len(data)-hold:]) && openAIInvalidUTF8Prefix(data[len(data)-hold:]) == hold {
			return hold
		}
		return 0
	}
	return 0
}

const (
	radiusCallbackHost          = "127.0.0.1"
	radiusCallbackPort          = 1456
	radiusCallbackPath          = "/oauth/callback"
	radiusTokenExpirySkew       = 60 * time.Second
	RadiusLoginMethodBrowser    = "browser"
	RadiusLoginMethodDeviceCode = "device-code"
	radiusOAuthClientID         = "pi-gateway"
	radiusOAuthScope            = "gateway offline_access"
	radiusDeviceCodeGrantType   = "urn:ietf:params:oauth:grant-type:device_code"
	radiusLoginCancelled        = "Login cancelled"
)

// RadiusOAuthOptions configures CreateRadiusOAuth. ID is the provider ID the
// flow is registered under; Pi derives it from the owning provider.
type RadiusOAuthOptions struct {
	ID      string
	Name    string
	Gateway string
}

// RadiusOAuth is the Radius gateway OAuth flow (browser PKCE or device code).
type RadiusOAuth struct {
	id      string
	name    string
	gateway string
	// callbackAddress is the loopback listen address; the redirect URI names it.
	callbackAddress string
	now             func() time.Time
}

// CreateRadiusOAuth mirrors upstream createRadiusOAuth.
func CreateRadiusOAuth(options RadiusOAuthOptions) *RadiusOAuth {
	id := options.ID
	if id == "" {
		id = "radius"
	}
	return &RadiusOAuth{
		id:              id,
		name:            options.Name,
		gateway:         NormalizeRadiusGatewayURL(options.Gateway),
		callbackAddress: fmt.Sprintf("%s:%d", radiusCallbackHost, radiusCallbackPort),
		now:             time.Now,
	}
}

func (o *RadiusOAuth) ID() string                                    { return o.id }
func (o *RadiusOAuth) Name() string                                  { return o.name }
func (o *RadiusOAuth) UsesCallbackServer() bool                      { return true }
func (o *RadiusOAuth) GetAPIKey(credentials OAuthCredentials) string { return credentials.Access }

// Gateway returns the normalized gateway origin used for every OAuth request.
func (o *RadiusOAuth) Gateway() string { return o.gateway }

// LoginMethodPrompt is the sign-in method selection Pi presents before login.
func (o *RadiusOAuth) LoginMethodPrompt() OAuthSelectPrompt {
	return OAuthSelectPrompt{
		Message: fmt.Sprintf("Sign in to %s:", o.name),
		Options: []OAuthSelectOption{
			{ID: RadiusLoginMethodBrowser, Label: "Sign in with browser (recommended)"},
			{ID: RadiusLoginMethodDeviceCode, Label: "Sign in with device code (when signing in from another device)"},
		},
	}
}

// Login runs the flow without cancellation. Prefer LoginContext.
func (o *RadiusOAuth) Login(callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	return o.LoginContext(context.Background(), callbacks)
}

// LoginContext asks for a sign-in method, then runs the browser or device flow.
// Cancelling ctx mirrors aborting upstream's interaction.signal.
func (o *RadiusOAuth) LoginContext(ctx context.Context, callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	method := ""
	if callbacks.OnSelect != nil {
		selected, err := callbacks.OnSelect(o.LoginMethodPrompt())
		if err != nil {
			return OAuthCredentials{}, err
		}
		method = selected
	}
	switch method {
	case RadiusLoginMethodDeviceCode:
		return o.loginWithDeviceCode(ctx, callbacks)
	case RadiusLoginMethodBrowser:
		discovery, err := o.loadOAuthDiscovery(ctx)
		if err != nil {
			return OAuthCredentials{}, err
		}
		return o.loginWithBrowser(ctx, discovery, callbacks)
	}
	return OAuthCredentials{}, fmt.Errorf("Unknown %s sign-in method: %s", o.name, method)
}

// RefreshToken exchanges the refresh token directly at the gateway.
func (o *RadiusOAuth) RefreshToken(credentials OAuthCredentials) (OAuthCredentials, error) {
	return o.RefreshTokenContext(context.Background(), credentials)
}

// RefreshTokenContext exchanges the token with the owning operation's cancellation.
func (o *RadiusOAuth) RefreshTokenContext(ctx context.Context, credentials OAuthCredentials) (OAuthCredentials, error) {
	return o.requestOAuthToken(ctx, formFields{
		{"grant_type", "refresh_token"},
		{"client_id", radiusOAuthClientID},
		{"refresh_token", credentials.Refresh},
	})
}

func (o *RadiusOAuth) redirectURI() string {
	return "http://" + o.callbackAddress + radiusCallbackPath
}

// radiusReply is one gateway response. readErr is the failure to read its body: Node's fetch rejects text() and json() then.
type radiusReply struct {
	status  int
	body    []byte
	readErr error
}

func (r radiusReply) ok() bool { return r.status >= 200 && r.status <= 299 }

// json is `await response.json()` of a successful response, which radius.ts does not catch: a body that failed to read rejects with fetch's error and one that is not JSON with V8's SyntaxError. A null body has no members, so reading one throws a TypeError (member names the property the caller reads).
func (r radiusReply) json(ctx context.Context, member string) (map[string]any, error) {
	if r.readErr != nil {
		return nil, fetchBodyReadError(ctx)
	}
	value, _, ok := oauthJSONValue(r.body)
	if !ok {
		return nil, oauthJSONRejection(r.body)
	}
	if value == nil {
		return nil, fmt.Errorf("Cannot read properties of null (reading '%s')", member)
	}
	members, _ := value.(map[string]any)
	return members, nil
}

func (o *RadiusOAuth) loadOAuthDiscovery(ctx context.Context) (string, error) {
	reply, err := o.send(ctx, http.MethodGet, "/v1/oauth", nil)
	if err != nil {
		return "", err
	}
	if !reply.ok() {
		// `${await response.text()}` is not caught either.
		if reply.readErr != nil {
			return "", fetchBodyReadError(ctx)
		}
		return "", fmt.Errorf("Could not load Radius OAuth config from %s: %d %s", o.gateway, reply.status, fetchBodyText(reply.body))
	}
	discovery, err := reply.json(ctx, "authorizationEndpoint")
	if err != nil {
		return "", err
	}
	endpoint := trustedHTTPURL(discovery["authorizationEndpoint"])
	if endpoint == "" {
		return "", fmt.Errorf("Invalid Radius OAuth config from %s", o.gateway)
	}
	return endpoint, nil
}

// send issues one gateway request and reads the whole body.
func (o *RadiusOAuth) send(ctx context.Context, method, path string, form formFields) (radiusReply, error) {
	endpoint, err := resolveGatewayPath(o.gateway, path)
	if err != nil {
		return radiusReply{}, err
	}
	var body io.Reader
	if form != nil {
		body = strings.NewReader(form.Encode())
	}
	request, err := newRadiusRequest(ctx, method, endpoint, body)
	if err != nil {
		return radiusReply{}, err
	}
	request.Header.Set("accept", "application/json")
	if form != nil {
		request.Header.Set("content-type", "application/x-www-form-urlencoded")
	}
	response, err := radiusHTTPClient.Do(request)
	if err != nil {
		return radiusReply{}, err
	}
	defer func() { _ = response.Body.Close() }()
	data, readErr := io.ReadAll(response.Body)
	return radiusReply{status: response.StatusCode, body: data, readErr: readErr}, nil
}

// sendForm posts form data, mapping a cancelled request to "Login cancelled".
func (o *RadiusOAuth) sendForm(ctx context.Context, path string, form formFields) (radiusReply, error) {
	reply, err := o.send(ctx, http.MethodPost, path, form)
	if err != nil && ctx.Err() != nil {
		return radiusReply{}, errors.New(radiusLoginCancelled)
	}
	return reply, err
}

// RadiusOAuthResponseError is a non-2xx OAuth response. Mirrors upstream
// OAuthResponseError.
type RadiusOAuthResponseError struct {
	Status     int
	OAuthError string
	message    string
}

func (e *RadiusOAuthResponseError) Error() string { return e.message }

// readRadiusOAuthResponseError is readOAuthResponseError: the text of the body (empty when it failed to read), whose JSON object members error and error_description name the failure. Text that is not JSON, or is null, is the description itself; any other JSON value names nothing.
func readRadiusOAuthResponseError(reply radiusReply, message string) *RadiusOAuthResponseError {
	var oauthError, description string
	if reply.readErr == nil {
		if text := fetchBodyText(reply.body); text != "" {
			if value, _, ok := oauthJSONValue(reply.body); !ok || value == nil {
				description = text
			} else if data, isObject := value.(map[string]any); isObject {
				oauthError, _ = data["error"].(string)
				description, _ = data["error_description"].(string)
			}
		}
	}
	detail := description
	switch {
	case oauthError != "" && description != "":
		detail = oauthError + ": " + description
	case oauthError != "":
		detail = oauthError
	case description == "":
		detail = fmt.Sprint(reply.status)
	}
	return &RadiusOAuthResponseError{Status: reply.status, OAuthError: oauthError, message: message + ": " + detail}
}

func (o *RadiusOAuth) requestOAuthToken(ctx context.Context, form formFields) (OAuthCredentials, error) {
	reply, err := o.sendForm(ctx, "/v1/oauth/token", form)
	if err != nil {
		return OAuthCredentials{}, err
	}
	if !reply.ok() {
		return OAuthCredentials{}, readRadiusOAuthResponseError(reply, "Radius OAuth token request failed")
	}
	data, err := reply.json(ctx, "access_token")
	if err != nil {
		return OAuthCredentials{}, err
	}
	// Pi builds the credentials from whatever members the body has. An absent or null token is the empty string here, so a gateway that issues no refresh token still signs in; a token of another JSON type cannot be represented, so such a body is an error.
	access, accessOK := radiusTokenMember(data, "access_token")
	refresh, refreshOK := radiusTokenMember(data, "refresh_token")
	if !accessOK || !refreshOK {
		return OAuthCredentials{}, errors.New("Radius OAuth token response has a token that is not a string")
	}
	scope, _ := data["scope"].(string)
	// `Date.now() + data.expires_in * 1000`: a missing member is undefined, so NaN, and null multiplies as 0.
	expiresIn := math.NaN()
	if raw, present := data["expires_in"]; present {
		switch number := raw.(type) {
		case json.Number:
			expiresIn = jsnumber.FromJSON([]byte(number))
		case nil:
			expiresIn = 0
		}
	}
	creds := OAuthCredentials{Access: access, Refresh: refresh, Scope: scope, order: credentialKeyOrder{keys: radiusCredentialMembers}}
	creds.SetExpiresMillis(float64(o.now().UnixMilli()) + float64(expiresIn*1000) - float64(radiusTokenExpirySkew.Milliseconds()))
	return creds, nil
}

func (o *RadiusOAuth) loginWithBrowser(ctx context.Context, authorizationEndpoint string, callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	pkce, err := GeneratePKCE()
	if err != nil {
		return OAuthCredentials{}, err
	}
	state := uuid.NewString()
	authorizeURL, err := radiusAuthorizeURL(authorizationEndpoint, orderedQuery(
		"response_type", "code", "client_id", radiusOAuthClientID, "redirect_uri", o.redirectURI(),
		"scope", radiusOAuthScope, "code_challenge", pkce.Challenge, "code_challenge_method", "S256",
		"handoff", "url", "state", state,
	))
	if err != nil {
		return OAuthCredentials{}, err
	}
	host, port, err := net.SplitHostPort(o.callbackAddress)
	if err != nil {
		return OAuthCredentials{}, err
	}
	portNumber, err := strconv.Atoi(port)
	if err != nil {
		return OAuthCredentials{}, err
	}
	callback, err := StartOAuthCallbackServer(ctx, OAuthCallbackServerOptions[OAuthCredentials]{
		ProviderName: "Radius",
		Host:         host,
		Port:         portNumber,
		Path:         radiusCallbackPath,
		State:        &state,
		Complete: func(ctx context.Context, code string) (OAuthCredentials, error) {
			return o.requestOAuthToken(ctx, formFields{
				{"grant_type", "authorization_code"},
				{"client_id", radiusOAuthClientID},
				{"redirect_uri", o.redirectURI()},
				{"code", code},
				{"code_verifier", pkce.Verifier},
			})
		},
	})
	if err != nil {
		return OAuthCredentials{}, err
	}
	defer callback.Close()
	if callbacks.OnProgress != nil {
		callbacks.OnProgress("Listening for OAuth callback on " + o.redirectURI())
	}
	if callbacks.OnAuth != nil {
		callbacks.OnAuth(OAuthAuthInfo{URL: authorizeURL, Instructions: "Continue in your browser."})
	}
	credentials, ok, err := callback.Wait()
	if err != nil {
		return OAuthCredentials{}, err
	}
	if !ok {
		return OAuthCredentials{}, errors.New("OAuth callback did not complete.")
	}
	return credentials, nil
}

// radiusAuthorizeURL is `const url = new URL(endpoint); url.search = query; url.toString()` (radius.ts loginWithBrowser).
func radiusAuthorizeURL(endpoint, query string) (string, error) {
	authorizeURL, err := nodeurl.ParseURL(endpoint)
	if err != nil {
		return "", err
	}
	return authorizeURL.WithSearch(query), nil
}

// orderedQuery is URLSearchParams.toString for a flat name, value, name, value list; see formFields.
func orderedQuery(pairs ...string) string {
	fields := make(formFields, 0, len(pairs)/2)
	for i := 0; i+1 < len(pairs); i += 2 {
		fields = append(fields, [2]string{pairs[i], pairs[i+1]})
	}
	return fields.Encode()
}

func (o *RadiusOAuth) requestDeviceAuthorization(ctx context.Context) (radiusDeviceAuthorization, error) {
	reply, err := o.sendForm(ctx, "/v1/oauth/device", formFields{{"client_id", radiusOAuthClientID}, {"scope", radiusOAuthScope}})
	if err != nil {
		return radiusDeviceAuthorization{}, err
	}
	if !reply.ok() {
		return radiusDeviceAuthorization{}, readRadiusOAuthResponseError(reply, "Radius OAuth device authorization failed")
	}
	data, err := reply.json(ctx, "device_code")
	if err != nil {
		return radiusDeviceAuthorization{}, err
	}
	// Pi accepts any truthy member; a string field holds only a string, and expires_in only a number.
	device := radiusDeviceAuthorization{}
	device.DeviceCode, _ = data["device_code"].(string)
	device.UserCode, _ = data["user_code"].(string)
	device.VerificationURI, _ = data["verification_uri"].(string)
	if number, ok := data["expires_in"].(json.Number); ok {
		device.ExpiresIn = jsnumber.FromJSON([]byte(number))
	}
	if number, ok := data["interval"].(json.Number); ok {
		interval := jsnumber.FromJSON([]byte(number))
		device.Interval = &interval
	}
	if device.DeviceCode == "" || device.UserCode == "" || device.VerificationURI == "" || device.ExpiresIn == 0 {
		return radiusDeviceAuthorization{}, errors.New("Radius OAuth device authorization response is missing required fields")
	}
	device.VerificationURI = trustedHTTPURL(device.VerificationURI)
	if device.VerificationURI == "" {
		return radiusDeviceAuthorization{}, errors.New("Untrusted verification_uri in Radius OAuth device authorization response")
	}
	return device, nil
}

type radiusDeviceAuthorization struct {
	DeviceCode      string   `json:"device_code"`
	UserCode        string   `json:"user_code"`
	VerificationURI string   `json:"verification_uri"`
	ExpiresIn       float64  `json:"expires_in"`
	Interval        *float64 `json:"interval"`
}

func (o *RadiusOAuth) loginWithDeviceCode(ctx context.Context, callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	device, err := o.requestDeviceAuthorization(ctx)
	if err != nil {
		return OAuthCredentials{}, err
	}
	if callbacks.OnDeviceCode != nil {
		info := OAuthDeviceCodeInfo{UserCode: device.UserCode, VerificationURI: device.VerificationURI, ExpiresInSeconds: device.ExpiresIn}
		if device.Interval != nil {
			info.IntervalSeconds = *device.Interval
		}
		callbacks.OnDeviceCode(info)
	}
	form := formFields{{"grant_type", radiusDeviceCodeGrantType}, {"client_id", radiusOAuthClientID}, {"device_code", device.DeviceCode}}
	return PollOAuthDeviceCodeFlow(ctx, DeviceCodePollOptions[OAuthCredentials]{
		IntervalSeconds:  device.Interval,
		ExpiresInSeconds: &device.ExpiresIn,
		Poll:             func() (DeviceCodePollResult[OAuthCredentials], error) { return o.pollDeviceToken(ctx, form) },
	})
}

// radiusTokenMember is a token member of a token response: its string, or "" when it is absent or null. ok is false for any other JSON type.
func radiusTokenMember(data map[string]any, key string) (token string, ok bool) {
	switch value := data[key].(type) {
	case string:
		return value, true
	case nil:
		return "", true
	}
	return "", false
}

// pollDeviceToken is one poll of the token endpoint (the poll callback of loginWithDeviceCode).
func (o *RadiusOAuth) pollDeviceToken(ctx context.Context, form formFields) (DeviceCodePollResult[OAuthCredentials], error) {
	credentials, err := o.requestOAuthToken(ctx, form)
	if err == nil {
		return DeviceCodePollResult[OAuthCredentials]{Status: DevicePollComplete, Value: credentials}, nil
	}
	return radiusDevicePollResult(err)
}

func radiusDevicePollResult(err error) (DeviceCodePollResult[OAuthCredentials], error) {
	var responseError *RadiusOAuthResponseError
	if !errors.As(err, &responseError) {
		return DeviceCodePollResult[OAuthCredentials]{}, err
	}
	switch responseError.OAuthError {
	case "authorization_pending":
		return DeviceCodePollResult[OAuthCredentials]{Status: DevicePollPending}, nil
	case "slow_down":
		return DeviceCodePollResult[OAuthCredentials]{Status: DevicePollSlowDown}, nil
	case "expired_token":
		return DeviceCodePollResult[OAuthCredentials]{Status: DevicePollFailed, Message: "Device authorization expired."}, nil
	case "access_denied":
		return DeviceCodePollResult[OAuthCredentials]{Status: DevicePollFailed, Message: "Device authorization was denied."}, nil
	}
	return DeviceCodePollResult[OAuthCredentials]{}, err
}
