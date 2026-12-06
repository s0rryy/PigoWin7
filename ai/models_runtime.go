package ai

import (
	"context"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/internal/stdlib/weak"
	"sync"
	"time"
)

// RefreshModelsAuthMode mirrors upstream Provider.refreshModelsAuth ("credential" | "configured"); the zero value is the default, "credential".
type RefreshModelsAuthMode string

const (
	RefreshModelsAuthCredential RefreshModelsAuthMode = "credential"
	RefreshModelsAuthConfigured RefreshModelsAuthMode = "configured"
)

// ModelsProvider is the provider-owned runtime unit from models.ts; Provider remains the existing bound-backend streaming contract.
type ModelsProvider struct {
	ID            string
	Name          string
	BaseURL       string
	Headers       ProviderHeaders
	Auth          ProviderAuth
	GetModels     func() ([]*Model, error)
	RefreshModels func(RefreshModelsContext) error
	// RefreshModelsAuth is what the network phase of RefreshModels needs. The default, RefreshModelsAuthCredential, receives the effective
	// credential, so an expired OAuth token is refreshed first. RefreshModelsAuthConfigured is for catalogs served by a source other than the
	// provider, such as pi.dev: the phase still runs only when the provider is configured, but OAuth is never refreshed for it and
	// RefreshModelsContext.Credential is nil.
	RefreshModelsAuth RefreshModelsAuthMode
	FilterModels      func([]*Model, *Credential) []*Model
	// GetAllModels lists models of every type. Providers with only chat models may leave it nil.
	GetAllModels func() ([]AnyModel, error)
	// FilterAllModels is the credential-specific availability policy across every model type.
	FilterAllModels func([]AnyModel, *Credential) []AnyModel
	// GenerateImages is present when the provider supports image models.
	GenerateImages func(context.Context, *ImageModel, ImagesContext, ImagesOptions) (AssistantImages, error)
	// Classify is present when the provider supports classifier models.
	Classify       func(context.Context, *ClassifierModel, ClassifierContext, ClassifierOptions) (ClassifierResult, error)
	Stream         ModelsStreamFunction
	StreamSimple   ModelsStreamFunction
	FetchDeferred  func(context.Context, *Model, DeferredHandle, DeferredFetchOptions) (*AssistantMessageEventStream, error)
	CancelDeferred func(context.Context, *Model, DeferredHandle, DeferredCancelOptions) error
	// catalog holds the immutable published snapshot cache when built by CreateProvider; package-private lookups read it without copying.
	catalog *providerCatalogCache
}

type ModelsStreamFunction func(context.Context, *Model, TranscriptContext, StreamOptions) (*AssistantMessageEventStream, error)

type DeferredFetchOptions struct {
	StreamOptions
	Wait *float64
}

type DeferredCancelOptions = StreamOptions

type ModelsPublication struct {
	Persist *ModelsStoreEntry
	// PersistSet with a nil Persist is an explicit null publication, which deletes storage.
	PersistSet bool
	Update     func()
}

type RefreshModelsContext struct {
	Credential   *Credential
	Stored       *ModelsStoreEntry
	Publish      func(ModelsPublication) (bool, error)
	AllowNetwork bool
	Force        *bool
	Signal       context.Context
	// BaseURL is the base URL of the registered provider, including configuration overrides that wrappers apply outside the provider receiving this context (models.ts RefreshModelsContext.baseUrl).
	BaseURL string
}

type ModelsRefreshOptions struct {
	AllowNetwork *bool
	Providers    []string
	Force        *bool
}

type ModelsRefreshResult struct {
	Aborted    bool
	Errors     map[string]error
	ErrorOrder []string
}

// Models owns provider selection, request auth and refresh publication. Callers own operation contexts; callbacks must settle before their owners are discarded.
type Models struct {
	mu                 sync.RWMutex
	providers          map[string]*ModelsProvider
	order              []string
	credentials        CredentialStore
	modelsStore        ModelsStore
	authContext        AuthContext
	identity           *ClientIdentity
	modelAuth          func(context.Context, *Model, AuthResolutionOverrides) (*AuthResult, error)
	refreshGenerations map[string]uint64
	refreshControllers map[string]*modelsRefreshSignal
	publicationChains  map[string]chan struct{}
	// operations joins every operation the collection runs, including a caller's login and a stream's auth callbacks; owned is the subset the collection runs for its own queries (refresh, auth resolution and check, availability) and for the credential writes of any auth resolution, which Drain joins.
	operations sync.WaitGroup
	owned      sync.WaitGroup
	// draining is set, under mu, by the Drain that stops the collection admitting owned work. It never clears: a drained collection belongs to a registry that is shutting down.
	draining bool
}

type MutableModels = Models

func CreateModels(options ...CreateModelsOptions) *Models {
	return createModels(nil, options...)
}

// CreateModelsWithModelAuth supplies model-level authentication for GetModelAuth and every request. The callback must resolve provider auth with GetAuth, not GetModelAuth, to avoid recursion.
func CreateModelsWithModelAuth(modelAuth func(ctx context.Context, model *Model, overrides AuthResolutionOverrides) (*AuthResult, error), options ...CreateModelsOptions) *Models {
	return createModels(modelAuth, options...)
}

func createModels(modelAuth func(context.Context, *Model, AuthResolutionOverrides) (*AuthResult, error), options ...CreateModelsOptions) *Models {
	var opts CreateModelsOptions
	if len(options) > 0 {
		opts = options[0]
	}
	if opts.Credentials == nil {
		opts.Credentials = NewInMemoryCredentialStore()
	}
	if opts.ModelsStore == nil {
		opts.ModelsStore = NewInMemoryModelsStore()
	}
	authContext := DefaultProviderAuthContext()
	if opts.AuthContext != nil {
		authContext = *opts.AuthContext
	}
	return &Models{providers: map[string]*ModelsProvider{}, credentials: opts.Credentials, modelsStore: opts.ModelsStore, authContext: authContext, identity: opts.Identity, modelAuth: modelAuth, refreshGenerations: map[string]uint64{}, refreshControllers: map[string]*modelsRefreshSignal{}, publicationChains: map[string]chan struct{}{}}
}

type modelsOperationResult[T any] struct {
	value T
	err   error
}

// errModelsDraining is the failure of work the collection refuses to start because Drain has begun.
var errModelsDraining = fmt.Errorf("the model collection is shutting down: %w", context.Canceled)

// goOwned runs work the collection performs for its own queries. Drain waits for it. It reports false without running the work once Drain has begun: the
// admission is decided under the lock that Drain takes to begin, so no owned work is added after Drain starts waiting, and Drain joins exactly the work admitted before it.
func (m *Models) goOwned(run func()) bool {
	m.mu.Lock()
	if m.draining {
		m.mu.Unlock()
		return false
	}
	m.owned.Add(1)
	m.mu.Unlock()
	compat.Go(&m.operations, func() {
		defer m.owned.Done()
		run()
	})
	return true
}

// goOperation runs work Close joins but Drain does not: a caller's login and the callbacks of a stream's auth, which end with their callers' contexts.
func (m *Models) goOperation(run func()) bool {
	compat.Go(&m.operations, run)
	return true
}

func awaitModelsOperation[T any](ctx context.Context, spawn func(func()) bool, run func() (T, error)) (T, error) {
	var zero T
	if ctx.Err() != nil {
		return zero, context.Cause(ctx)
	}
	result := make(chan modelsOperationResult[T], 1)
	if !spawn(func() { value, err := run(); result <- modelsOperationResult[T]{value, err} }) {
		return zero, errModelsDraining
	}
	select {
	case outcome := <-result:
		if ctx.Err() != nil {
			return zero, context.Cause(ctx)
		}
		return outcome.value, outcome.err
	case <-ctx.Done():
		return zero, context.Cause(ctx)
	}
}

func (m *Models) supersedeProviderRefreshLocked(id string) uint64 {
	m.refreshGenerations[id]++
	if previous := m.refreshControllers[id]; previous != nil {
		delete(m.refreshControllers, id)
		previous.cancel(context.Canceled)
	}
	return m.refreshGenerations[id]
}

func (m *Models) SetProvider(provider *ModelsProvider) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.supersedeProviderRefreshLocked(provider.ID)
	if _, exists := m.providers[provider.ID]; !exists {
		m.order = append(m.order, provider.ID)
	}
	m.providers[provider.ID] = provider
}

func (m *Models) DeleteProvider(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.supersedeProviderRefreshLocked(id)
	delete(m.providers, id)
	m.order = slices.DeleteFunc(m.order, func(value string) bool { return value == id })
}

func (m *Models) ClearProviders() {
	m.mu.Lock()
	defer m.mu.Unlock()
	ids := map[string]bool{}
	for id := range m.providers {
		ids[id] = true
	}
	for id := range m.refreshControllers {
		ids[id] = true
	}
	for id := range ids {
		m.supersedeProviderRefreshLocked(id)
	}
	compat.Clear(m.providers)
	m.order = nil
}

func (m *Models) GetProviders() []*ModelsProvider {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]*ModelsProvider, 0, len(m.order))
	for _, id := range m.order {
		out = append(out, m.providers[id])
	}
	return out
}

func (m *Models) GetProvider(id string) *ModelsProvider {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.providers[id]
}

func (m *Models) GetModels(provider ...string) []*Model {
	var providers []*ModelsProvider
	if len(provider) > 0 {
		providers = []*ModelsProvider{m.GetProvider(provider[0])}
	} else {
		providers = m.GetProviders()
	}
	out := []*Model{}
	for _, provider := range providers {
		if provider == nil || provider.GetModels == nil {
			continue
		}
		models, err := provider.cachedChatModels()
		if err == nil {
			out = append(out, OfferedModels(models)...)
		}
	}
	return out
}

func (m *Models) GetModel(provider, id string) *Model {
	entry := m.GetProvider(provider)
	if entry == nil || entry.GetModels == nil {
		return nil
	}
	models, err := entry.cachedChatModels()
	if err != nil {
		return nil
	}
	for _, model := range models {
		if model != nil && model.ID == id && modelOffered(model) {
			return model
		}
	}
	return nil
}

// HasApi reports whether model is a chat model on api. Non-chat models never match, even on an equal api string.
func HasApi(model AnyModel, api API) bool {
	chat, ok := model.(*Model)
	return ok && chat != nil && IsModelType(chat, ModelTypeChat) && chat.ProviderMeta.API == api
}

func (m *Models) GetAuth(ctx context.Context, providerID string, overrides ...AuthResolutionOverrides) (*AuthResult, error) {
	return m.getAuth(ctx, m.goOwned, providerID, overrides...)
}

// getAuth resolves auth on spawn, which runs the provider's auth callbacks: the collection's owned work for a query, its operations for a stream's request
// setup, whose callbacks end with the stream's context. The stored-credential refresh and its write are owned work either way.
func (m *Models) getAuth(ctx context.Context, spawn func(func()) bool, providerID string, overrides ...AuthResolutionOverrides) (*AuthResult, error) {
	provider := m.GetProvider(providerID)
	if provider == nil {
		return nil, nil
	}
	var opts AuthResolutionOverrides
	if len(overrides) > 0 {
		opts = overrides[0]
	}
	return awaitModelsOperation(ctx, spawn, func() (*AuthResult, error) {
		return resolveProviderAuth(ctx, provider.ID, provider.Auth, m.credentials, m.authContext, opts, m.goOwned)
	})
}

func (m *Models) GetModelAuth(ctx context.Context, anyModel AnyModel, overrides ...AuthResolutionOverrides) (*AuthResult, error) {
	return m.getModelAuth(ctx, m.goOwned, anyModel, overrides...)
}

func (m *Models) getModelAuth(ctx context.Context, spawn func(func()) bool, anyModel AnyModel, overrides ...AuthResolutionOverrides) (*AuthResult, error) {
	model, isChat := anyModel.(*Model)
	if m.modelAuth != nil && isChat {
		var opts AuthResolutionOverrides
		if len(overrides) > 0 {
			opts = overrides[0]
		}
		return m.modelAuth(ctx, model, opts)
	}
	result, err := m.getAuth(ctx, spawn, anyModel.ProviderID(), overrides...)
	modelHeaders := anyModelHeaders(anyModel)
	if err != nil || result == nil || modelHeaders == nil {
		return result, err
	}
	result = compat.Ptr(*result)
	headers := make(ProviderHeaders, len(modelHeaders))
	for key, value := range modelHeaders {
		headers[key] = compat.Ptr(value)
	}
	result.Auth.Headers = MergeProviderHeaders(result.Auth.Headers, headers)
	return result, nil
}

func (m *Models) CheckAuth(ctx context.Context, providerID string) (*AuthCheck, error) {
	return awaitModelsOperation(ctx, m.goOwned, func() (*AuthCheck, error) {
		if ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		provider := m.GetProvider(providerID)
		if provider == nil {
			return nil, nil
		}
		return CheckProviderAuth(ctx, provider.ID, provider.Auth, m.credentials, m.authContext)
	})
}

// authenticatedProvider is a provider whose auth is complete, with the credential that satisfied the check.
type authenticatedProvider struct {
	provider   *ModelsProvider
	credential *Credential
}

// authenticatedProviders checks provider auth in parallel and returns the configured providers in collection order.
func (m *Models) authenticatedProviders(ctx context.Context, providerID []string) ([]authenticatedProvider, error) {
	providers := m.GetProviders()
	if len(providerID) > 0 && providerID[0] != "" {
		providers = nil
		if provider := m.GetProvider(providerID[0]); provider != nil {
			providers = []*ModelsProvider{provider}
		}
	}
	type checked struct {
		index      int
		credential *Credential
		auth       *AuthCheck
		err        error
	}
	checks := make([]checked, len(providers))
	completed := make(chan checked, len(providers))
	for i, provider := range providers {
		provider := provider
		i := i
		if !m.goOwned(func() {
			credential, err := readProviderCredential(ctx, m.credentials, provider.ID)
			if err != nil {
				completed <- checked{index: i, err: err}
				return
			}
			check, err := m.checkProviderAuth(ctx, provider, credential)
			completed <- checked{i, credential, check, err}
		}) {
			completed <- checked{index: i, err: errModelsDraining}
		}
	}
	for range providers {
		check := <-completed
		if check.err != nil {
			return nil, check.err
		}
		checks[check.index] = check
	}
	out := []authenticatedProvider{}
	for i, provider := range providers {
		if checks[i].auth != nil {
			out = append(out, authenticatedProvider{provider, checks[i].credential})
		}
	}
	return out, nil
}

func (m *Models) GetAvailable(ctx context.Context, providerID ...string) ([]*Model, error) {
	return awaitModelsOperation(ctx, m.goOwned, func() ([]*Model, error) {
		authenticated, err := m.authenticatedProviders(ctx, providerID)
		if err != nil {
			return nil, err
		}
		out := []*Model{}
		for _, entry := range authenticated {
			models, err := entry.provider.GetModels()
			if err != nil {
				return nil, err
			}
			if entry.provider.FilterModels != nil {
				models = entry.provider.FilterModels(models, entry.credential)
			}
			out = append(out, OfferedModels(models)...)
		}
		return out, nil
	})
}

// GetAvailableOfType returns models of one type whose providers have complete auth configuration.
func (m *Models) GetAvailableOfType(ctx context.Context, modelType ModelType, providerID ...string) ([]AnyModel, error) {
	all, err := m.GetAllAvailable(ctx, providerID...)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(all, func(model AnyModel) bool { return !IsModelType(model, modelType) }), nil
}

// GetAllAvailable returns models of every type whose providers have complete auth configuration.
// Without FilterAllModels, FilterModels applies to chat models and every other model is kept.
func (m *Models) GetAllAvailable(ctx context.Context, providerID ...string) ([]AnyModel, error) {
	return awaitModelsOperation(ctx, m.goOwned, func() ([]AnyModel, error) {
		authenticated, err := m.authenticatedProviders(ctx, providerID)
		if err != nil {
			return nil, err
		}
		out := []AnyModel{}
		for _, entry := range authenticated {
			models, err := providerAllModels(entry.provider)
			if err != nil {
				return nil, err
			}
			switch {
			case entry.provider.FilterAllModels != nil:
				models = entry.provider.FilterAllModels(models, entry.credential)
			case entry.provider.FilterModels != nil:
				chat, err := entry.provider.GetModels()
				if err != nil {
					return nil, err
				}
				availableChat := map[string]bool{}
				for _, model := range entry.provider.FilterModels(chat, entry.credential) {
					availableChat[model.ID] = true
				}
				models = slices.DeleteFunc(slices.Clone(models), func(model AnyModel) bool {
					return IsModelType(model, ModelTypeChat) && !availableChat[model.ModelID()]
				})
			}
			out = append(out, OfferedModels(models)...)
		}
		return out, nil
	})
}

// providerAllModels lists a provider's models of every type, falling back to its chat models.
func providerAllModels(provider *ModelsProvider) ([]AnyModel, error) {
	if provider.GetAllModels != nil {
		return provider.GetAllModels()
	}
	chat, err := provider.GetModels()
	return AnyModels(chat), err
}

func (m *Models) checkProviderAuth(ctx context.Context, provider *ModelsProvider, credential *Credential) (*AuthCheck, error) {
	if credential != nil && credential.Type == CredentialOAuth {
		if provider.Auth.OAuth == nil {
			return nil, nil
		}
		return &AuthCheck{Source: "OAuth", Type: CredentialOAuth}, nil
	}
	if provider.Auth.APIKey == nil {
		return nil, nil
	}
	if provider.Auth.APIKey.Check != nil {
		input := APIKeyAuthInput{Ctx: m.authContext}
		if credential != nil && credential.Type == CredentialAPIKey {
			input.Credential = credential
		}
		check, err := provider.Auth.APIKey.Check(ctx, input)
		if err != nil {
			return nil, NewModelsError(ModelsErrorAuth, "API key auth check failed for provider "+provider.ID, err)
		}
		return check, nil
	}
	resolution, err := resolveProviderAuth(ctx, provider.ID, provider.Auth, m.credentials, m.authContext, AuthResolutionOverrides{}, m.goOwned)
	if err != nil || resolution == nil {
		return nil, err
	}
	return &AuthCheck{Source: resolution.Source, Type: CredentialAPIKey}, nil
}

// Login runs a provider-owned login flow of a provider registered with this collection and persists its returned credential.
func (m *Models) Login(ctx context.Context, providerID string, authType AuthType, interaction AuthInteraction, options ...LoginOptions) (Credential, error) {
	if ctx.Err() != nil {
		return Credential{}, context.Cause(ctx)
	}
	provider := m.GetProvider(providerID)
	if provider == nil {
		return Credential{}, NewModelsError(ModelsErrorProvider, "Unknown provider: "+providerID, nil)
	}
	return m.LoginProvider(ctx, provider, authType, interaction, options...)
}

// LoginProvider runs the provider's own login flow and persists the returned credential in this collection's credential store under the provider's ID. The provider need not be registered here, so a caller can log in a provider it composed itself.
func (m *Models) LoginProvider(ctx context.Context, provider *ModelsProvider, authType AuthType, interaction AuthInteraction, options ...LoginOptions) (Credential, error) {
	var loginOptions LoginOptions
	if len(options) > 0 {
		loginOptions = options[0]
	}
	providerID := provider.ID
	if ctx.Err() != nil {
		return Credential{}, context.Cause(ctx)
	}
	var login func(context.Context, AuthInteraction, LoginOptions) (Credential, error)
	if authType == CredentialOAuth && provider.Auth.OAuth != nil {
		login = provider.Auth.OAuth.Login
	} else if authType != CredentialOAuth && provider.Auth.APIKey != nil && provider.Auth.APIKey.Login != nil {
		apiKeyLogin := provider.Auth.APIKey.Login
		login = func(ctx context.Context, interaction AuthInteraction, _ LoginOptions) (Credential, error) {
			return apiKeyLogin(ctx, interaction)
		}
	}
	if login == nil {
		return Credential{}, NewModelsError(ModelsErrorAuth, fmt.Sprintf("%s does not support %s login", provider.Name, authType), nil)
	}
	credential, err := awaitModelsOperation(ctx, m.goOperation, func() (Credential, error) { return login(ctx, interaction, loginOptions) })
	if err != nil {
		return Credential{}, err
	}
	if authType == CredentialOAuth && provider.Auth.OAuth.store != nil {
		// pig additive (D40): an extension OAuth provider with its own credential store saves there, never in the core store, as /login and pig login do.
		store := provider.Auth.OAuth.store
		if _, err := awaitModelsOperation(ctx, m.goOperation, func() (string, error) { return store.StoreOAuthCredentials(credential.OAuthCredentials()) }); err != nil {
			if ctx.Err() != nil {
				return Credential{}, context.Cause(ctx)
			}
			return Credential{}, NewModelsError(ModelsErrorAuth, "Credential store modify failed for "+providerID, err)
		}
		return credential, nil
	}
	started := make(chan struct{})
	mutation := make(chan error, 1)
	compat.Go(&m.operations, func() {
		_, err := m.credentials.Modify(ctx, providerID, func(*Credential) (*Credential, error) { close(started); return compat.Ptr(credential), nil })
		mutation <- err
	})
	select {
	case <-started:
		err = <-mutation
	case err = <-mutation:
	case <-ctx.Done():
		select {
		case <-started:
			err = <-mutation
		default:
			return Credential{}, context.Cause(ctx)
		}
	}
	if err != nil {
		if ctx.Err() != nil {
			return Credential{}, context.Cause(ctx)
		}
		return Credential{}, NewModelsError(ModelsErrorAuth, "Credential store modify failed for "+providerID, err)
	}
	return credential, nil
}

func (m *Models) Logout(ctx context.Context, providerID string) error {
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	err := m.credentials.Delete(ctx, providerID)
	if err != nil {
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		return NewModelsError(ModelsErrorAuth, "Credential store delete failed for "+providerID, err)
	}
	return nil
}

// Close cancels active refreshes and joins every operation the collection runs, including a caller's login and stream. Completed refresh signals keep their existing lifetime semantics.
func (m *Models) Close() {
	m.cancelRefreshes()
	m.operations.Wait()
}

// Drain stops the collection admitting owned work, cancels active refreshes and joins the work admitted before it: provider refreshes with their store and
// credential writes, auth resolution and checks, availability, and the credential writes of any auth resolution. It does not wait for a login or the callbacks
// of a stream's auth, which end with their callers' contexts. Pi lets such work run on after its signal aborts (raceWithAbortSignal) because its process
// exits; an owner that removes the directory the work writes to cannot.
func (m *Models) Drain() {
	m.mu.Lock()
	m.draining = true
	for _, signal := range m.refreshControllers {
		signal.cancel(context.Canceled)
	}
	m.mu.Unlock()
	m.owned.Wait()
}

func (m *Models) cancelRefreshes() {
	m.mu.Lock()
	for _, signal := range m.refreshControllers {
		signal.cancel(context.Canceled)
	}
	m.mu.Unlock()
}

// beginProviderRefresh rejects a stale provider snapshot before allocating a new generation.
func (m *Models) beginProviderRefresh(ctx, values context.Context, snapshot *fileReadSnapshot, provider *ModelsProvider) (uint64, *modelsRefreshSignal) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.draining || m.providers[provider.ID] != provider {
		return 0, nil
	}
	generation := m.supersedeProviderRefreshLocked(provider.ID)
	signal := newModelsRefreshSignal(ctx, values, snapshot)
	m.refreshControllers[provider.ID] = signal
	return generation, signal
}

func (m *Models) Refresh(ctx context.Context, options ...ModelsRefreshOptions) ModelsRefreshResult {
	var opts ModelsRefreshOptions
	if len(options) > 0 {
		opts = options[0]
	}
	refresh := &modelsRefresh{models: m, opts: opts, pending: 1, done: make(chan struct{}), result: ModelsRefreshResult{Errors: map[string]error{}}}
	if ctx.Err() != nil {
		refresh.result.Aborted = true
		return refresh.result
	}
	refresh.allowNetwork = opts.AllowNetwork == nil || *opts.AllowNetwork
	// The snapshot and the value-only parent are looked up once: each signal reads them through its own chain otherwise.
	snapshot := fileReadSnapshotOf(ctx)
	values := compat.WithoutCancel(ctx)
	// An offline refresh inside an operation that runs no extension code and reads only this package's own stores (ProvidersRunOnCaller) does no
	// I/O but its file reads, so its providers restore one after another on the caller and settle in provider order, as Pi's settle at one await
	// depth.
	inline := !refresh.allowNetwork && snapshot != nil && snapshot.onCaller
	for _, provider := range m.GetProviders() {
		if provider.RefreshModels == nil || (opts.Providers != nil && !slices.Contains(opts.Providers, provider.ID)) {
			continue
		}
		generation, signal := m.beginProviderRefresh(ctx, values, snapshot, provider)
		if signal == nil {
			continue
		}
		job := &providerRefresh{refresh: refresh, provider: provider, signal: signal, generation: generation}
		refresh.mu.Lock()
		refresh.pending++
		refresh.mu.Unlock()
		if signal.Err() != nil {
			job.settle(context.Cause(signal))
			continue
		}
		if inline {
			err := job.run()
			if signal.Err() != nil {
				err = context.Cause(signal)
			}
			job.settle(err)
			continue
		}
		// The operation runs on the collection's operations, and the refresh settles when it returns or when its signal is cancelled (Pi's
		// raceWithAbortSignal), whichever is first: the signal's AfterFunc settles a cancelled wait without a waiting goroutine.
		job.stop = compat.AfterFunc(signal, job.settleCancelled)
		if !m.goOwned(job.execute) {
			// Drain began between this refresh's admission and its start; it has cancelled the signal, which settles the provider.
			job.stop()
			job.settle(errModelsDraining)
		}
	}
	refresh.release()
	if !inline {
		select {
		case <-refresh.done:
		case <-ctx.Done():
		}
	}
	refresh.mu.Lock()
	defer refresh.mu.Unlock()
	return ModelsRefreshResult{Aborted: ctx.Err() != nil, Errors: maps.Clone(refresh.result.Errors), ErrorOrder: slices.Clone(refresh.result.ErrorOrder)}
}

// modelsRefresh is one Refresh call: the options it runs with and the errors its providers settle with.
type modelsRefresh struct {
	models       *Models
	opts         ModelsRefreshOptions
	allowNetwork bool
	// pending counts the providers whose refresh has not settled, and one for the loop that starts them until it has started them all; done closes when it reaches zero.
	pending int
	done    chan struct{}
	mu      sync.Mutex // guards result and pending
	result  ModelsRefreshResult
}

func (refresh *modelsRefresh) release() {
	refresh.mu.Lock()
	refresh.pending--
	last := refresh.pending == 0
	refresh.mu.Unlock()
	if last {
		close(refresh.done)
	}
}

// providerRefresh is one provider's refresh inside a Refresh call, settled once, either by its operation or by its cancelled signal.
type providerRefresh struct {
	refresh    *modelsRefresh
	provider   *ModelsProvider
	signal     *modelsRefreshSignal
	generation uint64
	stop       func() bool
	once       sync.Once
}

func (job *providerRefresh) settle(err error) {
	job.once.Do(func() {
		refresh, provider, signal := job.refresh, job.provider, job.signal
		if err != nil && signal.Err() == nil {
			refresh.mu.Lock()
			refresh.result.Errors[provider.ID] = err
			refresh.result.ErrorOrder = append(refresh.result.ErrorOrder, provider.ID)
			refresh.mu.Unlock()
		}
		m := refresh.models
		m.mu.Lock()
		if m.refreshControllers[provider.ID] == signal {
			delete(m.refreshControllers, provider.ID)
		}
		m.mu.Unlock()
		refresh.release()
	})
}

func (job *providerRefresh) settleCancelled() { job.settle(context.Cause(job.signal)) }

func (job *providerRefresh) execute() {
	err := job.run()
	job.stop()
	if job.signal.Err() != nil {
		err = context.Cause(job.signal)
	}
	job.settle(err)
}

func (job *providerRefresh) run() error {
	m, provider, signal := job.refresh.models, job.provider, job.signal
	stored, credentialErr := readProviderCredential(signal, m.credentials, provider.ID)
	if err := m.runProviderRefreshPhase(provider, stored, false, nil, job.generation, signal); err != nil {
		return err
	}
	if credentialErr != nil {
		return credentialErr
	}
	if !job.refresh.allowNetwork || signal.Err() != nil {
		return nil
	}
	network, err := m.resolveNetworkRefresh(signal, provider, stored)
	if err != nil || network == nil {
		return err
	}
	return m.runProviderRefreshPhase(provider, network.credential, true, job.refresh.opts.Force, job.generation, signal)
}

func (m *Models) runProviderRefreshPhase(provider *ModelsProvider, credential *Credential, allowNetwork bool, force *bool, generation uint64, signal context.Context) error {
	stored, err := m.modelsStore.Read(signal, provider.ID)
	if err != nil {
		return err
	}
	if stored != nil {
		// Records of model types this version does not know stay aside in the entry and never reach the provider.
		stored = compat.Ptr(stored.Clone())
	}
	return provider.RefreshModels(RefreshModelsContext{Credential: credential, Stored: stored, AllowNetwork: allowNetwork, Force: force, Signal: signal, BaseURL: provider.BaseURL, Publish: func(publication ModelsPublication) (bool, error) {
		return m.publishProviderModels(provider.ID, generation, signal, publication)
	}})
}

func (m *Models) publishProviderModels(providerID string, generation uint64, signal context.Context, publication ModelsPublication) (bool, error) {
	m.mu.Lock()
	previous := m.publicationChains[providerID]
	done := make(chan struct{})
	m.publicationChains[providerID] = done
	m.mu.Unlock()
	if previous == nil && publication.Persist == nil && !publication.PersistSet {
		// No earlier publication to wait for and nothing to write: Pi's queued publication runs on an already-settled chain without I/O
		// (models.ts publishProviderModels), so it runs here rather than on a goroutine the caller would wait for.
		next := m.publishChained(providerID, generation, signal, publication, previous, done)
		if signal.Err() != nil {
			return false, context.Cause(signal)
		}
		return next.value, next.err
	}
	result := make(chan modelsOperationResult[bool], 1)
	if !m.goOwned(func() { result <- m.publishChained(providerID, generation, signal, publication, previous, done) }) {
		// Drain has begun, so the write is not started. Later publications queue behind this one, which never runs, so it settles its place in the chain.
		m.releasePublication(providerID, done)
		if signal.Err() != nil {
			return false, context.Cause(signal)
		}
		return false, errModelsDraining
	}
	if signal.Err() != nil {
		return false, context.Cause(signal)
	}
	select {
	case next := <-result:
		return next.value, next.err
	case <-signal.Done():
		return false, context.Cause(signal)
	}
}

// publishChained runs one publication on its provider's chain after previous, closing done when it is over.
func (m *Models) publishChained(providerID string, generation uint64, signal context.Context, publication ModelsPublication, previous, done chan struct{}) modelsOperationResult[bool] {
	defer m.releasePublication(providerID, done)
	if previous != nil {
		<-previous
	}
	current := func() bool {
		m.mu.RLock()
		defer m.mu.RUnlock()
		return signal.Err() == nil && m.refreshGenerations[providerID] == generation
	}
	if !current() {
		return modelsOperationResult[bool]{}
	}
	var err error
	if publication.Persist != nil {
		err = m.modelsStore.Write(signal, providerID, publication.Persist.Clone())
	} else if publication.PersistSet {
		err = m.modelsStore.Delete(signal, providerID)
	}
	if err != nil {
		return modelsOperationResult[bool]{err: err}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if signal.Err() != nil || m.refreshGenerations[providerID] != generation {
		return modelsOperationResult[bool]{}
	}
	if publication.Update != nil {
		publication.Update()
	}
	return modelsOperationResult[bool]{value: true}
}

// networkRefresh is the credential for the network refresh phase: nil for a provider that needs only to be configured.
type networkRefresh struct{ credential *Credential }

// resolveNetworkRefresh returns nil when the provider is not configured.
// upstream: packages/ai/src/models.ts:resolveNetworkRefresh
func (m *Models) resolveNetworkRefresh(ctx context.Context, provider *ModelsProvider, stored *Credential) (*networkRefresh, error) {
	if provider.RefreshModelsAuth == RefreshModelsAuthConfigured {
		check, err := m.checkProviderAuth(ctx, provider, stored)
		if err != nil || check == nil {
			return nil, err
		}
		return &networkRefresh{}, nil
	}
	credential, err := m.resolveRefreshCredential(ctx, provider, stored)
	if err != nil || credential == nil {
		return nil, err
	}
	return &networkRefresh{credential: credential}, nil
}

// releasePublication settles a publication's place in its provider's chain: later publications wait on done. It is a method, not a closure over the
// publication, because every publication would allocate that closure, and a startup refresh publishes once per provider.
func (m *Models) releasePublication(providerID string, done chan struct{}) {
	m.mu.Lock()
	if m.publicationChains[providerID] == done {
		delete(m.publicationChains, providerID)
	}
	close(done)
	m.mu.Unlock()
}

func (m *Models) resolveRefreshCredential(ctx context.Context, provider *ModelsProvider, stored *Credential) (*Credential, error) {
	if stored != nil && stored.Type == CredentialOAuth {
		oauth := provider.Auth.OAuth
		if oauth == nil {
			return nil, nil
		}
		if float64(nowMillis()) < stored.ExpiresMillis() {
			return stored, nil
		}
		if ctx.Err() != nil {
			return nil, nil
		}
		// A refresh that has started survives cancellation or a superseding model refresh, so a rotated refresh token is always persisted. A newer refresh then sees the fresh credential.
		// upstream: packages/ai/src/models.ts:resolveRefreshCredential
		return refreshStoredOAuthCredential(ctx, m.credentials, provider.ID, oauth, func(current Credential) bool { return float64(nowMillis()) >= current.ExpiresMillis() }, m.goOwned)
	}
	apiKey := provider.Auth.APIKey
	if apiKey == nil {
		return nil, nil
	}
	var credential *Credential
	if stored != nil && stored.Type == CredentialAPIKey {
		credential = stored
	}
	result, err := apiKey.Resolve(ctx, APIKeyAuthInput{Ctx: m.authContext, Credential: credential})
	if err != nil || result == nil {
		return nil, err
	}
	return &Credential{Type: CredentialAPIKey, Key: result.Auth.APIKey, Env: result.Env}, nil
}

// A completed refresh signal remains live, like AbortSignal.any: completion does not abort it. Weak parent forwarding releases unused signals without changing retained signals' cancellation behavior.
type modelsRefreshSignal struct {
	context.Context
	cancel context.CancelCauseFunc
	parent context.Context
	// snapshot is the file-read snapshot parent carries, looked up once per Refresh: a Value call down the chain of WithoutCancel wrappers
	// a signal sits on allocates one wrapper copy per layer, and every credential and models-store read of the refresh asks for it.
	snapshot *fileReadSnapshot
}

func (signal *modelsRefreshSignal) syncParent() {
	if signal.parent.Err() != nil {
		signal.cancel(context.Cause(signal.parent))
	}
}
func (signal *modelsRefreshSignal) Err() error { signal.syncParent(); return signal.Context.Err() }
func (signal *modelsRefreshSignal) Done() <-chan struct{} {
	signal.syncParent()
	return signal.Context.Done()
}
func (signal *modelsRefreshSignal) Value(key any) any {
	signal.syncParent()
	if key == (fileReadSnapshotKey{}) {
		if signal.snapshot == nil {
			return nil
		}
		return signal.snapshot
	}
	return signal.Context.Value(key)
}

func (signal *modelsRefreshSignal) Deadline() (time.Time, bool) { return signal.parent.Deadline() }

// newModelsRefreshSignal derives a signal from parent. values is context.WithoutCancel(parent), shared by every signal of one Refresh, and
// snapshot is parent's file-read snapshot (nil when it carries none).
func newModelsRefreshSignal(parent, values context.Context, snapshot *fileReadSnapshot) *modelsRefreshSignal {
	ctx, cancel := context.WithCancelCause(values)
	signal := &modelsRefreshSignal{Context: ctx, cancel: cancel, parent: parent, snapshot: snapshot}
	if parent.Err() != nil {
		cancel(context.Cause(parent))
		return signal
	}
	done := parent.Done()
	if done == nil {
		return signal
	}
	refreshForwarders.Lock()
	forwarder := refreshForwarders.byDone[done]
	if forwarder == nil {
		forwarder = &refreshForwarder{done: done, signals: map[uint64]weak.Pointer[modelsRefreshSignal]{}}
		refreshForwarders.byDone[done] = forwarder
		forwarder.stop = compat.AfterFunc(parent, forwarder.fire)
		forwarder.releaseFn = forwarder.release // one method value per forwarder, not one per signal
	}
	forwarder.next++
	id := forwarder.next
	forwarder.signals[id] = weak.Make(signal)
	refreshForwarders.Unlock()
	compat.
		AddCleanup(signal, forwarder.releaseFn, id)
	return signal
}

// refreshForwarders forwards a caller's cancellation to the refresh signals derived from it that are still reachable, through one context.AfterFunc per caller Done channel (as modelTaskOwner binds one context per caller). An AfterFunc per signal started one goroutine per signal the collector had not freed yet when the caller was cancelled: 82 at the exit of a print run with no GC cycle.
var refreshForwarders = struct {
	sync.Mutex
	byDone map[<-chan struct{}]*refreshForwarder
}{byDone: map[<-chan struct{}]*refreshForwarder{}}

// refreshForwarder lives while its caller is not cancelled and a signal it forwards to is reachable. Its fields are guarded by refreshForwarders.
type refreshForwarder struct {
	done      <-chan struct{}
	stop      func() bool
	releaseFn func(uint64)
	next      uint64
	signals   map[uint64]weak.Pointer[modelsRefreshSignal] // nil once fired
}

func (forwarder *refreshForwarder) fire() {
	refreshForwarders.Lock()
	if refreshForwarders.byDone[forwarder.done] == forwarder {
		delete(refreshForwarders.byDone, forwarder.done)
	}
	signals := forwarder.signals
	forwarder.signals = nil
	refreshForwarders.Unlock()
	for _, reference := range signals {
		if signal := reference.Value(); signal != nil {
			signal.cancel(context.Cause(signal.parent))
		}
	}
}

// release drops a signal the collector freed, and the forwarder with its registration on the caller after the last one.
func (forwarder *refreshForwarder) release(id uint64) {
	refreshForwarders.Lock()
	if forwarder.signals == nil {
		refreshForwarders.Unlock()
		return
	}
	delete(forwarder.signals, id)
	last := len(forwarder.signals) == 0
	if last {
		delete(refreshForwarders.byDone, forwarder.done)
		forwarder.signals = nil
	}
	refreshForwarders.Unlock()
	if last {
		forwarder.stop()
	}
}

func (m *Models) requireProvider(model AnyModel) (*ModelsProvider, error) {
	providerID := model.ProviderID()
	provider := m.GetProvider(providerID)
	if provider == nil {
		return nil, NewModelsError(ModelsErrorProvider, "Unknown provider: "+providerID, nil)
	}
	return provider, nil
}

// requireChatProvider rejects models whose type is not chat before looking up their provider.
func (m *Models) requireChatProvider(model *Model) (*ModelsProvider, error) {
	if err := AssertChatModel(model); err != nil {
		return nil, err
	}
	return m.requireProvider(model)
}

// requestAuth is the result of resolving provider auth for one request: request values win over provider-resolved ones.
type requestAuth struct {
	baseURL string
	apiKey  string
	headers ProviderHeaders
	env     ProviderEnv
	// identity is the request identity merged over the Models default.
	identity *ClientIdentity
}

// requestIdentityTarget is the provider and endpoint a request to model goes to; authBaseURL, when set, replaces the model's base URL as it does for the request.
func requestIdentityTarget(model AnyModel, authBaseURL string) ClientIdentityTarget {
	target := ClientIdentityTarget{Provider: model.ProviderID(), BaseURL: authBaseURL}
	if authBaseURL != "" {
		return target
	}
	switch typed := model.(type) {
	case *Model:
		target.BaseURL = typed.ProviderMeta.BaseURL
	case *ImageModel:
		target.BaseURL = typed.BaseURL
	case *ClassifierModel:
		target.BaseURL = typed.BaseURL
	}
	return target
}

// resolveRequestAuth resolves provider auth for model and merges it under the request's own key, headers and env.
// apiKeySet marks an explicit empty request key, which suppresses the resolved key.
func (m *Models) resolveRequestAuth(ctx context.Context, model AnyModel, apiKey string, apiKeySet bool, headers ProviderHeaders, env ProviderEnv, sessionID string, identity *ClientIdentity, transform func(context.Context, ProviderHeaders) (ProviderHeaders, error)) (requestAuth, error) {
	if _, err := m.requireProvider(model); err != nil {
		return requestAuth{}, err
	}
	overrides := AuthResolutionOverrides{Env: env}
	if apiKey != "" || apiKeySet {
		overrides.APIKey = compat.Ptr(apiKey)
	}
	resolution, err := m.getModelAuth(ctx, m.goOperation, model, overrides)
	if err != nil {
		return requestAuth{}, err
	}
	if resolution == nil {
		return requestAuth{}, NewModelsError(ModelsErrorAuth, "Provider is not configured: "+model.ProviderID(), nil)
	}
	// The OpenCode session header is the lowest layer, so configured, auth and request headers override it (models.ts applyAuth).
	opencode := GetOpenCodeSessionHeaders(requestIdentityTarget(model, resolution.Auth.BaseURL), sessionID)
	out := requestAuth{baseURL: resolution.Auth.BaseURL, apiKey: apiKey, headers: MergeProviderHeaders(MergeProviderHeaders(opencode, resolution.Auth.Headers), headers), env: env, identity: MergeClientIdentity(m.identity, identity)}
	if apiKey == "" && !apiKeySet {
		out.apiKey = resolution.Auth.APIKey
	}
	if transform != nil {
		transformed := out.headers
		if transformed == nil {
			transformed = ProviderHeaders{}
		}
		out.headers, err = transform(ctx, transformed)
		if err != nil {
			return requestAuth{}, err
		}
	}
	if resolution.Env != nil || env != nil {
		merged := make(ProviderEnv, len(resolution.Env)+len(env))
		maps.Copy(merged, resolution.Env)
		maps.Copy(merged, env)
		out.env = merged
	}
	return out, nil
}

func (m *Models) applyAuth(ctx context.Context, model *Model, options StreamOptions) (*Model, StreamOptions, error) {
	auth, err := m.resolveRequestAuth(ctx, model, options.APIKey, false, options.Headers, options.Env, options.SessionID, options.Identity, options.TransformHeaders)
	if err != nil {
		return nil, StreamOptions{}, err
	}
	options.APIKey, options.Headers, options.Env, options.Identity, options.TransformHeaders = auth.apiKey, auth.headers, auth.env, auth.identity, nil
	requestModel := model
	if auth.baseURL != "" {
		requestModel = compat.Ptr(*model)
		requestModel.ProviderMeta.BaseURL = auth.baseURL
	}
	return requestModel, options, nil
}

// lazyStream returns immediately and forwards an owned setup/stream operation. It drains terminal events even after the caller cancels iteration.
func (m *Models) lazyStream(ctx context.Context, model *Model, setup func() (*AssistantMessageEventStream, error), observer *LazyStreamObserver) *AssistantMessageEventStream {
	var observation *lazyObservation
	if observer != nil {
		observation = &lazyObservation{observer: *observer}
	}
	return startLazyStream(ctx, model, func(context.Context) (*AssistantMessageEventStream, error) {
		inner, err := setup()
		if err == nil && inner == nil {
			err = fmt.Errorf("provider returned no stream")
		}
		return inner, err
	}, compat.GoFunc(&m.operations), observation)
}

// pushModelsSetupError ends stream with lazy.ts createSetupErrorMessage's message, errorMessage before timestamp; ctx is the request signal (lazy.ts:83).
func pushModelsSetupError(ctx context.Context, stream *AssistantMessageEventStream, model *Model, err error) {
	reason := lazySetupStopReason(ctx)
	message := &AssistantMessage{API: model.ProviderMeta.API, Provider: modelProviderID(model), Model: model.ID, Content: []AssistantContentBlock{}, StopReason: reason, ErrorMessage: err.Error(), ErrorBeforeTimestamp: true, Timestamp: time.Now().UnixMilli()}
	_ = stream.Push(ErrorEvent{Reason: reason, Error: message})
}

func (m *Models) Stream(ctx context.Context, model *Model, request Context, options ...StreamOptions) *AssistantMessageEventStream {
	return m.stream(ctx, model, request, false, options...)
}

func (m *Models) StreamSimple(ctx context.Context, model *Model, request Context, options ...StreamOptions) *AssistantMessageEventStream {
	return m.stream(ctx, model, request, true, options...)
}

func (m *Models) stream(ctx context.Context, model *Model, request Context, simple bool, options ...StreamOptions) *AssistantMessageEventStream {
	ctx, _ = withContinuationExecutor(ctx)
	transcript := NormalizeContext(request)
	var opts StreamOptions
	if len(options) > 0 {
		opts = options[0]
	}
	return m.lazyStream(ctx, model, func() (*AssistantMessageEventStream, error) {
		if transcript.err != nil {
			return nil, transcript.err
		}
		provider, err := m.requireChatProvider(model)
		if err != nil {
			return nil, err
		}
		prepared, params, err := m.applyAuth(ctx, model, opts)
		if err != nil {
			return nil, err
		}
		stream := provider.Stream
		if simple {
			stream = provider.StreamSimple
		}
		if stream == nil {
			return nil, NewModelsError(ModelsErrorStream, "Provider "+provider.ID+" has no stream implementation", nil)
		}
		return stream(ctx, prepared, transcript, params)
	}, observeModelRequest(model, &opts, false, compat.GoFunc(&m.operations)))
}

func (m *Models) Complete(ctx context.Context, model *Model, request Context, options ...StreamOptions) *AssistantMessage {
	return m.Stream(ctx, model, request, options...).Result()
}

func (m *Models) CompleteSimple(ctx context.Context, model *Model, request Context, options ...StreamOptions) *AssistantMessage {
	return m.StreamSimple(ctx, model, request, options...).Result()
}

func (m *Models) StreamDeferred(ctx context.Context, model *Model, handle DeferredHandle, options ...DeferredFetchOptions) *AssistantMessageEventStream {
	ctx, _ = withContinuationExecutor(ctx)
	var opts DeferredFetchOptions
	if len(options) > 0 {
		opts = options[0]
	}
	return m.lazyStream(ctx, model, func() (*AssistantMessageEventStream, error) {
		provider, err := m.requireChatProvider(model)
		if err != nil {
			return nil, err
		}
		if provider.FetchDeferred == nil {
			return nil, NewModelsError(ModelsErrorProvider, "Provider "+provider.ID+" does not support deferred responses", nil)
		}
		prepared, params, err := m.applyAuth(ctx, model, opts.StreamOptions)
		if err != nil {
			return nil, err
		}
		opts.StreamOptions = params
		return provider.FetchDeferred(ctx, prepared, handle, opts)
	}, observeModelRequest(model, &opts.StreamOptions, true, compat.GoFunc(&m.operations)))
}

func (m *Models) FetchDeferred(ctx context.Context, model *Model, handle DeferredHandle, options ...DeferredFetchOptions) *AssistantMessage {
	return m.StreamDeferred(ctx, model, handle, options...).Result()
}

func (m *Models) CancelDeferred(ctx context.Context, model *Model, handle DeferredHandle, options ...DeferredCancelOptions) error {
	provider, err := m.requireChatProvider(model)
	if err != nil {
		return err
	}
	if provider.CancelDeferred == nil {
		return NewModelsError(ModelsErrorProvider, "Provider "+provider.ID+" does not support deferred responses", nil)
	}
	var opts StreamOptions
	if len(options) > 0 {
		opts = options[0]
	}
	prepared, params, err := m.applyAuth(ctx, model, opts)
	if err != nil {
		return err
	}
	return provider.CancelDeferred(ctx, prepared, handle, params)
}

// ModelsImagesOptions is ImagesOptions plus the per-request header transform Models applies.
type ModelsImagesOptions struct {
	ImagesOptions
	// TransformHeaders runs once after configured, auth, and request headers are merged.
	TransformHeaders func(context.Context, ProviderHeaders) (ProviderHeaders, error)
}

// GetAllModels reads the last-known models of every type from one provider or all providers. A provider whose
// listing fails contributes no models.
func (m *Models) GetAllModels(provider ...string) []AnyModel {
	var providers []*ModelsProvider
	if len(provider) > 0 {
		providers = []*ModelsProvider{m.GetProvider(provider[0])}
	} else {
		providers = m.GetProviders()
	}
	out := []AnyModel{}
	for _, entry := range providers {
		if entry == nil {
			continue
		}
		models, err := entry.cachedAllModels()
		if err == nil {
			out = append(out, OfferedModels(models)...)
		}
	}
	return out
}

// GetModelsOfType reads the last-known models of one type from one provider or all providers.
func (m *Models) GetModelsOfType(modelType ModelType, provider ...string) []AnyModel {
	return slices.DeleteFunc(m.GetAllModels(provider...), func(model AnyModel) bool { return !IsModelType(model, modelType) })
}

// GetModelOfType looks up one model of the given type in the last-known lists, or returns nil.
func (m *Models) GetModelOfType(modelType ModelType, provider, id string) AnyModel {
	entry := m.GetProvider(provider)
	if entry == nil {
		return nil
	}
	models, err := entry.cachedAllModels()
	if err != nil {
		return nil
	}
	for _, model := range models {
		if model != nil && IsModelType(model, modelType) && model.ModelID() == id && modelOffered(model) {
			return model
		}
	}
	return nil
}

// GenerateImages generates images through the owning provider with auth resolved like Stream. It never returns an error:
// unknown providers, unconfigured auth, cancellation and providers without image generation become an error or
// aborted AssistantImages.
func (m *Models) GenerateImages(ctx context.Context, model *ImageModel, request ImagesContext, options ...ModelsImagesOptions) AssistantImages {
	var opts ModelsImagesOptions
	if len(options) > 0 {
		opts = options[0]
	}
	result, err := m.generateImages(ctx, model, request, opts)
	if err != nil {
		return imageErrorResult(model, err, ctx.Err() != nil)
	}
	return result
}

func (m *Models) generateImages(ctx context.Context, model *ImageModel, request ImagesContext, options ModelsImagesOptions) (AssistantImages, error) {
	provider, err := m.requireProvider(model)
	if err != nil {
		return AssistantImages{}, err
	}
	if provider.GenerateImages == nil {
		return AssistantImages{}, NewModelsError(ModelsErrorProvider, "Provider "+model.Provider+" does not support image generation", nil)
	}
	auth, err := m.resolveRequestAuth(ctx, model, options.APIKey, options.APIKeySet, options.Headers, options.Env, "", options.Identity, options.TransformHeaders)
	if err != nil {
		return AssistantImages{}, err
	}
	requestModel := model
	if auth.baseURL != "" {
		requestModel = compat.Ptr(*model)
		requestModel.BaseURL = auth.baseURL
	}
	requestOptions := options.ImagesOptions
	requestOptions.APIKey, requestOptions.Headers, requestOptions.Env, requestOptions.Identity = auth.apiKey, auth.headers, auth.env, auth.identity
	return catchImagesMismatch(func() (AssistantImages, error) {
		return provider.GenerateImages(ctx, requestModel, request, requestOptions)
	})
}
