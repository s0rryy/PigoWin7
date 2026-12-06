package ai

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

// builtInOAuthProviders mirrors upstream utils/oauth/index.ts provider registry,
// limited to the providers pig has actually ported in Go.
var builtInOAuthProviders = map[string]OAuthProviderInterface{}

// customOAuthProviders holds dynamically registered OAuth providers.
// Mirrors upstream registerOAuthProvider (oauth/index.ts:64).
//
// customOAuthProvidersMu guards the map: unlike upstream's single-threaded JS,
// pig registers/unregisters providers from the extension-host lifecycle
// (goroutines on load/shutdown) while model resolution and the /login selector
// read concurrently.
var (
	customOAuthProviders   = map[string]OAuthProviderInterface{}
	customOAuthProvidersMu sync.RWMutex
)

// GetOAuthProvider returns an OAuth provider by id (custom first, then built-in).
func GetOAuthProvider(id string) (OAuthProviderInterface, bool) {
	customOAuthProvidersMu.RLock()
	p, ok := customOAuthProviders[id]
	customOAuthProvidersMu.RUnlock()
	if ok {
		return p, true
	}
	p, ok = builtInOAuthProviders[id]
	return p, ok
}

// GetOAuthProviders returns all OAuth providers (built-in + custom).
func GetOAuthProviders() []OAuthProviderInterface {
	customOAuthProvidersMu.RLock()
	defer customOAuthProvidersMu.RUnlock()
	providers := make([]OAuthProviderInterface, 0, len(builtInOAuthProviders)+len(customOAuthProviders))
	for _, p := range builtInOAuthProviders {
		providers = append(providers, p)
	}
	for _, p := range customOAuthProviders {
		providers = append(providers, p)
	}
	return providers
}

// RegisterOAuthProvider adds a custom OAuth provider. Mirrors upstream
// registerOAuthProvider (oauth/index.ts:64).
func RegisterOAuthProvider(id string, provider OAuthProviderInterface) {
	customOAuthProvidersMu.Lock()
	customOAuthProviders[id] = provider
	customOAuthProvidersMu.Unlock()
}

// UnregisterOAuthProvider removes a custom OAuth provider. Mirrors upstream
// unregisterOAuthProvider (oauth/index.ts:74).
func UnregisterOAuthProvider(id string) {
	customOAuthProvidersMu.Lock()
	delete(customOAuthProviders, id)
	customOAuthProvidersMu.Unlock()
}

// ResetOAuthProviders removes all custom providers, restoring built-ins only.
// Mirrors upstream resetOAuthProviders (oauth/index.ts:86).
func ResetOAuthProviders() {
	customOAuthProvidersMu.Lock()
	customOAuthProviders = map[string]OAuthProviderInterface{}
	customOAuthProvidersMu.Unlock()
}

type oauthContextRefresh interface {
	RefreshTokenContext(context.Context, OAuthCredentials) (OAuthCredentials, error)
}

// oauthContextAPIKey is implemented by providers whose key resolution can fail,
// such as an extension's getApiKey across a process boundary. Upstream lets
// that exception reach the model call.
type oauthContextAPIKey interface {
	GetAPIKeyContext(context.Context, OAuthCredentials) (string, error)
}

// GetOAuthAPIKey mirrors upstream getOAuthApiKey(): resolve an OAuth-backed API
// key, refreshing the credential if expired.
func GetOAuthAPIKey(providerID string, credentials map[string]OAuthCredentials) (*OAuthCredentials, string, error) {
	return GetOAuthAPIKeyContext(context.Background(), providerID, credentials)
}

// GetOAuthAPIKeyContext resolves an OAuth-backed API key with the owning operation's cancellation.
func GetOAuthAPIKeyContext(ctx context.Context, providerID string, credentials map[string]OAuthCredentials) (*OAuthCredentials, string, error) {
	provider, ok := GetOAuthProvider(providerID)
	if !ok {
		return nil, "", fmt.Errorf("unknown OAuth provider: %s", providerID)
	}

	creds, ok := credentials[providerID]
	if !ok {
		return nil, "", nil
	}

	if float64(nowMillis()) >= creds.ExpiresMillis() {
		var refreshed OAuthCredentials
		var err error
		if contextual, ok := provider.(oauthContextRefresh); ok {
			refreshed, err = contextual.RefreshTokenContext(ctx, creds)
		} else {
			refreshed, err = provider.RefreshToken(creds)
		}
		if err != nil {
			return nil, "", fmt.Errorf("failed to refresh OAuth token for %s: %w", providerID, err)
		}
		creds = refreshed
	}
	key, err := oauthAPIKey(ctx, provider, creds)
	if err != nil {
		return nil, "", err
	}
	return &creds, key, nil
}

func oauthAPIKey(ctx context.Context, provider OAuthProviderInterface, creds OAuthCredentials) (string, error) {
	if contextual, ok := provider.(oauthContextAPIKey); ok {
		return contextual.GetAPIKeyContext(ctx, creds)
	}
	return provider.GetAPIKey(creds), nil
}

// ResolveOAuthAPIKeyFromStorage loads a provider credential from auth.json,
// refreshes it if needed, persists any refresh, and returns the provider's
// runtime API key string.
func ResolveOAuthAPIKeyFromStorage(storage *AuthStorage, providerID string) (string, error) {
	return ResolveOAuthAPIKeyFromStorageContext(context.Background(), storage, providerID)
}

// ResolveOAuthAPIKeyFromStorageContext loads, refreshes, and persists a provider credential with the owning operation's cancellation.
func ResolveOAuthAPIKeyFromStorageContext(ctx context.Context, storage *AuthStorage, providerID string) (string, error) {
	if storage == nil {
		return "", errors.New("nil auth storage")
	}
	credential, ok, err := storage.GetRaw(providerID)
	if err != nil || !ok || credential.Type != CredentialOAuth {
		return "", err
	}
	return resolveStoredOAuthAPIKey(ctx, storage, providerID, credential)
}

// resolveStoredOAuthAPIKey is upstream resolveStoredOAuth for a registry OAuth provider (resolve.ts:127-178), through the same refresh step as resolveProviderAuth: a credential within the five-minute window is refreshed under the store's cancellable lock, only when it still expires once the lock is held, because another process may have refreshed it and rotated its refresh token meanwhile, with the refresh signal Pi composes. The provider is read once, as Models.getAuth reads it (models.ts:564-566), so the refresh and the key come from the same registration. The key comes from the provider's own getApiKey with the request's context.
func resolveStoredOAuthAPIKey(ctx context.Context, storage *AuthStorage, providerID string, credential Credential) (string, error) {
	provider, ok := GetOAuthProvider(providerID)
	if !ok {
		return "", fmt.Errorf("unknown OAuth provider: %s", providerID)
	}
	current, err := refreshStoredOAuth(ctx, storage, providerID, oauthProviderAuth(providerID, provider), credential, nil, startOAuthRefreshWork)
	if err != nil || current == nil {
		return "", err
	}
	key, err := oauthAPIKey(ctx, provider, credentialToOAuth(*current))
	if err != nil {
		return "", NewModelsError(ModelsErrorOAuth, fmt.Sprintf("OAuth auth derivation failed for %s", providerID), err)
	}
	return key, nil
}

// ResolveStoredAPIKeyFromStorage returns the request key a stored auth.json
// credential supplies for providerID. Prefer ResolveStoredAPIKeyFromStorageContext
// when an operation context is available.
func ResolveStoredAPIKeyFromStorage(storage *AuthStorage, providerID string) (key string, ok bool, err error) {
	return ResolveStoredAPIKeyFromStorageContext(context.Background(), storage, providerID)
}

// ResolveStoredAPIKeyFromStorageContext returns a refreshed OAuth key or a
// resolved api_key credential. A stored credential is checked before caller
// fallbacks, and OAuth refresh follows ctx.
func ResolveStoredAPIKeyFromStorageContext(ctx context.Context, storage *AuthStorage, providerID string) (key string, ok bool, err error) {
	if storage == nil {
		return "", false, errors.New("nil auth storage")
	}
	credential, found, err := storage.GetRaw(providerID)
	if err != nil || !found {
		return "", false, err
	}
	switch credential.Type {
	case CredentialOAuth:
		key, err = resolveStoredOAuthAPIKey(ctx, storage, providerID, credential)
	case CredentialAPIKey:
		key = resolveStoredCredential(credential).Key
	}
	return key, key != "", err
}
