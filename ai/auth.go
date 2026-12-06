package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	sdkjson "github.com/MichaelKinsy/PiG/extensions/sdk/json"
	"github.com/MichaelKinsy/PiG/internal/atomicfile"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/configvalue"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/nodeerrno"
	"github.com/MichaelKinsy/PiG/internal/nodepath"
	"github.com/MichaelKinsy/PiG/internal/ownerfile"
	"github.com/MichaelKinsy/PiG/internal/pilock"
	"github.com/MichaelKinsy/PiG/internal/resolvepath"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/internal/text"
	"io/fs"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// AuthSource reports where auth would be sourced from.
// Mirrors upstream AuthStatus.source union.
type AuthSource string

const (
	AuthSourceStored            AuthSource = "stored"
	AuthSourceRuntime           AuthSource = "runtime"
	AuthSourceEnvironment       AuthSource = "environment"
	AuthSourceFallback          AuthSource = "fallback"
	AuthSourceModelsJSONKey     AuthSource = "models_json_key"
	AuthSourceModelsJSONCommand AuthSource = "models_json_command"
)

// AuthStatus reports whether auth is configured and where pig would source
// it from, without exposing secret values. Configured: false with Source:
// AuthSourceStored indicates a stored credential that does not resolve.
type AuthStatus struct {
	Configured bool
	Source     AuthSource
	Label      string
}

// CredentialType is the discriminator stored as `"type"` in auth.sdkjson.
//
// Values match upstream pi `dist/core/auth-storage.d.ts`:
//   - "api_key" for raw API keys (field: "key")
//   - "oauth"   for OAuth refresh/access tokens
//
// Files written by pig must round-trip through upstream pi and vice versa.
// Earlier PiG builds wrote "type":"api" / "apiKey", which broke parity. The
// Load() path migrates the old shape forward in place on first read.
type CredentialType string

const (
	CredentialAPIKey CredentialType = "api_key"
	CredentialOAuth  CredentialType = "oauth"

	// legacyCredentialAPIKey is the pre-parity-fix discriminator. Detected
	// during Load() and rewritten to CredentialAPIKey on next write.
	legacyCredentialAPIKey CredentialType = "api"
)

// Credential is the on-disk shape for one provider's credentials.
// We use a flat struct that covers both the api-key and oauth variants -
// fields not relevant to the type are simply zero-valued.
//
// JSON field names match upstream's typed surface so files are
// interchangeable with `pi`'s auth.sdkjson.
type Credential struct {
	Extra map[string]sdkjson.RawMessage `json:"-"`
	Type  CredentialType                `json:"type"`

	// API-key variant. Field is "key" (matches upstream); we keep an
	// alias "apiKey" on read for backwards compatibility with auth.json
	// files written by older pig builds.
	Key string `json:"key,omitempty"`

	// Env holds provider-scoped environment overrides for an API-key
	// credential. Values take precedence over the process environment when
	// resolving this credential's own `$VAR` references and when the provider
	// reads configuration env. Mirrors upstream auth-storage.ts
	// ApiKeyCredential.env.
	Env map[string]string `json:"env,omitempty"`

	// OAuth variant (used by github-copilot, anthropic, etc.)
	Refresh string `json:"refresh,omitempty"`
	Access  string `json:"access,omitempty"`
	// Expires is the truncated integer projection of expires in milliseconds since the epoch. ExpiresMillis returns Pi's exact value, including a fraction or an absent property.
	// Expiry decisions must use ExpiresMillis. SetExpiresMillis stores a fraction; assigning Expires replaces any retained exact value.
	Expires          int64  `json:"expires,omitempty"`
	ProjectID        string `json:"projectId,omitempty"`
	AccountID        string `json:"accountId,omitempty"`
	EnterpriseDomain string `json:"enterpriseUrl,omitempty"`
	// Scope is the granted OAuth scope some flows (Radius) return and persist.
	Scope string `json:"scope,omitempty"`
	// AvailableModelIDs retains the account's optional picker filter, including an explicit empty list or malformed external value.
	AvailableModelIDs sdkjson.RawMessage `json:"availableModelIds,omitempty"`
	// AvailableClassifierModelIDs retains the account's optional classifier filter from the Copilot /models catalog.
	AvailableClassifierModelIDs sdkjson.RawMessage `json:"availableClassifierModelIds,omitempty"`
	// GatewayConfig is the Radius gateway catalog that pre-ModelsStore Radius
	// builds cached on the credential. It is read once to import that catalog.
	GatewayConfig sdkjson.RawMessage `json:"gatewayConfig,omitempty"`

	expiry credentialExpiry
	order  credentialKeyOrder
	// opaque is a stored entry no typed credential can hold (a wrong-typed field, a value that is not an object). Pi keeps it as written and lists it; so does the store.
	opaque sdkjson.RawMessage
}

// rawCredential mirrors Credential but also accepts the legacy `apiKey`
// JSON field. Used only during Load() to migrate old files in place.
type rawCredential struct {
	Extra                       map[string]sdkjson.RawMessage `json:"-"`
	Type                        CredentialType                `json:"type"`
	Key                         string                        `json:"key,omitempty"`
	LegacyAPIKey                string                        `json:"apiKey,omitempty"`
	Env                         map[string]string             `json:"env,omitempty"` //portlint:allow emptydrop legacy rawCredential migration struct only decoded during Load()
	Refresh                     string                        `json:"refresh,omitempty"`
	Access                      string                        `json:"access,omitempty"`
	Expires                     int64                         `json:"expires,omitempty"`
	ProjectID                   string                        `json:"projectId,omitempty"`
	AccountID                   string                        `json:"accountId,omitempty"`
	EnterpriseDomain            string                        `json:"enterpriseUrl,omitempty"`
	Scope                       string                        `json:"scope,omitempty"`
	GatewayConfig               sdkjson.RawMessage            `json:"gatewayConfig,omitempty"`
	AvailableModelIDs           sdkjson.RawMessage            `json:"availableModelIds,omitempty"`
	AvailableClassifierModelIDs sdkjson.RawMessage            `json:"availableClassifierModelIds,omitempty"`

	expiry credentialExpiry
	order  credentialKeyOrder
}

func (r rawCredential) normalize() Credential {
	c := Credential{
		Extra:                       cloneCredentialExtra(r.Extra),
		Type:                        r.Type,
		Key:                         r.Key,
		Env:                         r.Env,
		Refresh:                     r.Refresh,
		Access:                      r.Access,
		Expires:                     r.Expires,
		ProjectID:                   r.ProjectID,
		AccountID:                   r.AccountID,
		EnterpriseDomain:            r.EnterpriseDomain,
		Scope:                       r.Scope,
		GatewayConfig:               r.GatewayConfig,
		AvailableModelIDs:           r.AvailableModelIDs,
		AvailableClassifierModelIDs: r.AvailableClassifierModelIDs,
		expiry:                      r.expiry,
	}
	if c.Type == legacyCredentialAPIKey {
		c.Type = CredentialAPIKey
	}
	if c.Key == "" && r.LegacyAPIKey != "" {
		c.Key = r.LegacyAPIKey
	}
	c.order = r.order.renamed("apiKey", "key").retainedFor(c.marshalFields)
	return c
}

// decodeStoredCredential reads one entry of auth.sdkjson. An entry the typed credential cannot hold exactly (a wrong-typed field, a value that is not an object, a member the typed form would add or drop) keeps its source: Pi holds any JSON value per provider and rewrites the entry only when it changes, so an unrelated write leaves it as it was.
func decodeStoredCredential(entry sdkjson.RawMessage) Credential {
	var r rawCredential
	if err := sdkjson.Unmarshal(entry, &r); err != nil {
		var object struct {
			Type string `json:"type"`
		}
		_ = sdkjson.Unmarshal(entry, &object)
		return Credential{Type: CredentialType(object.Type), opaque: bytes.Clone(entry)}
	}
	credential := r.normalize()
	if r.LegacyAPIKey != "" || r.Type == legacyCredentialAPIKey {
		// An entry an older PiG wrote is migrated by the next write, as the migration documents.
		return credential
	}
	written, err := credential.marshalTyped()
	canonical, canonicalErr := jsonstringify.Canonicalize(entry)
	if err != nil || canonicalErr != nil || !bytes.Equal(written, canonical) {
		credential.opaque = bytes.Clone(entry)
	}
	return credential
}

// sourceUnchanged reports whether a credential that kept its source still equals what that source decodes to; a caller that changed it gets the typed form written.
func (c Credential) sourceUnchanged() bool {
	var r rawCredential
	var baseline Credential
	if err := sdkjson.Unmarshal(c.opaque, &r); err != nil {
		baseline = Credential{Type: c.Type}
	} else {
		baseline = r.normalize()
	}
	// The typed form is what a change would write: equal bytes mean no field changed.
	current, currentErr := c.marshalTyped()
	original, originalErr := baseline.marshalTyped()
	return currentErr == nil && originalErr == nil && bytes.Equal(current, original)
}

// AuthStorage is the persistent credential store at <agentDir>/auth.sdkjson.
type AuthStorage struct {
	path string
	mu   authMutex // cancellable process-local guard around mutations
	read *authReadState
}

// NewAuthStorage opens the credential store and materializes a missing auth.json as {} with mode 0600. The parent directory uses mode 0700. Existing bytes and permissions remain unchanged; a failed initial load preserves the last valid snapshot. Instances of the first auth path share that snapshot. A directory that cannot be made is not an error here: AuthStorage.create's constructor ends in reload(), which keeps the last snapshot for every error of the lock that makes the directory (auth-storage.ts:68,99,379-392), so the store opens empty and the first write, which makes the directory again, returns Node's mkdir error.
func NewAuthStorage(path string) (*AuthStorage, error) {
	if path == "" {
		return nil, errors.New("auth: empty path")
	}
	// AuthStorage.create (auth-storage.ts:348) opens normalizePath(authPath): `~` and `~/x` expand to the home directory and a file:// URL becomes its path.
	path, err := resolvepath.Normalize(path)
	if err != nil {
		return nil, err
	}
	store := &AuthStorage{path: path, read: authReadStateForPath(path)}
	store.reloadInitialSnapshot()
	return store, nil
}

// Path returns the auth.json file path.
func (a *AuthStorage) Path() string { return a.path }

// Load reads all credentials, creating an empty file if it no longer exists.
func (a *AuthStorage) Load() (map[string]Credential, error) {
	return a.load(context.Background())
}

func (a *AuthStorage) load(ctx context.Context) (map[string]Credential, error) {
	creds, err := a.readLatest(ctx)
	if err != nil {
		return nil, err
	}
	return cloneAuthCredentials(creds.values), nil
}

func cloneAuthCredentials(creds map[string]Credential) map[string]Credential {
	out := make(map[string]Credential, len(creds))
	for provider, cred := range creds {
		out[provider] = cloneCredential(cred)
	}
	return out
}

// credential returns one provider's stored credential from the latest snapshot.
func (a *AuthStorage) credential(provider string) (Credential, bool, error) {
	return a.credentialIn(context.Background(), provider)
}

// credentialIn is credential with its read made in ctx's operation. It does not end with ctx.
func (a *AuthStorage) credentialIn(ctx context.Context, provider string) (Credential, bool, error) {
	// A context with Done() == nil can never end, so the wrapper changes nothing for it: only one that can end needs it (an allocation, and a second on every Value lookup). A custom context with Done() == nil and a non-nil Err or a Deadline is not one the product makes.
	if ctx.Done() != nil {
		ctx = compat.WithoutCancel(ctx)
	}
	creds, err := a.readLatest(ctx)
	if err != nil {
		return Credential{}, false, err
	}
	cred, ok := creds.values[provider]
	return cloneCredential(cred), ok, nil
}

// readAuthFile reads auth.sdkjson. Tests replace it to count file reads.
var readAuthFile = os.ReadFile

func (a *AuthStorage) loadLocked() (*authStorageData, error) {
	data, err := readAuthFile(a.path)
	if errors.Is(err, fs.ErrNotExist) {
		return newAuthStorageData(nil), nil
	}
	if err != nil {
		return nil, nodeerrno.FromPathError(err)
	}
	if len(data) == 0 {
		return newAuthStorageData(nil), nil
	}
	// Preserve UTF-16 provider-key identity before building the map; JSON.parse keeps lone surrogates distinct from U+FFFD.
	data = text.StripBomBytes(data)
	// JSON.parse's SyntaxError is what the caller reports, with V8's message.
	if err := jsonparse.Validate(data); err != nil {
		return nil, err
	}
	// JSON.parse returns any JSON value; auth-storage.ts keeps it as it is.
	switch root := bytes.TrimSpace(data)[0]; {
	case root == 'n':
		return &authStorageData{values: map[string]Credential{}, root: authRootNull}, nil
	case root == '[':
		var items []sdkjson.RawMessage
		if err := sdkjson.Unmarshal(data, &items); err != nil {
			return nil, fmt.Errorf("auth: parse: %w", err)
		}
		array := &authStorageData{values: make(map[string]Credential, len(items)), root: authRootArray, arrayLen: len(items)}
		for i, item := range items {
			key := strconv.Itoa(i)
			array.values[key] = decodeStoredCredential(item)
			array.order = append(array.order, key)
		}
		return array, nil
	case root != '{':
		canonical, err := jsonstringify.Canonicalize(data)
		if err != nil {
			return nil, err
		}
		return &authStorageData{values: map[string]Credential{}, root: authRootScalar, scalar: canonical}, nil
	}
	raw := map[string]sdkjson.RawMessage{}
	if err := sdkjson.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("auth: parse: %w", err)
	}
	// Legacy shapes are normalized in memory only: upstream never writes on
	// read, and the next write stores the current shape.
	// An entry that does not decode into a credential stays as written: Pi holds any JSON value per provider and the other providers keep working.
	creds := make(map[string]Credential, len(raw))
	for k, entry := range raw {
		creds[k] = decodeStoredCredential(entry)
	}
	order, err := authStorageObjectKeys(data)
	if err != nil {
		return nil, fmt.Errorf("auth: parse: %w", err)
	}
	return &authStorageData{values: creds, order: order}, nil
}

// Get returns the credential for a provider, if present.
//
// For API-key credentials the Key field is passed through
// configvalue.Resolve so that auth.json values like "$OPENAI_API_KEY"
// (explicit env reference) or "!op read op://Personal/openai/key" (shell
// command) become the runtime value. Bare names are literals (v0.78.1).
// Mirrors upstream auth-storage.ts which calls resolveConfigValue on the
// API key on the read path. The on-disk value is left untouched.
func (a *AuthStorage) Get(provider string) (Credential, bool, error) {
	c, ok, err := a.credential(provider)
	if err != nil {
		return Credential{}, false, err
	}
	if ok && c.Type == CredentialAPIKey && c.Key != "" {
		c.Key = configvalue.Resolve(c.Key, c.Env)
	}
	return c, ok, nil
}

// GetProviderEnv returns a copy of the provider-scoped environment overrides
// for an API-key credential, or nil when none are set. Mirrors upstream
// auth-storage.ts getProviderEnv.
func (a *AuthStorage) GetProviderEnv(provider string) (map[string]string, error) {
	c, ok, err := a.credential(provider)
	if err != nil {
		return nil, err
	}
	if !ok || c.Type != CredentialAPIKey || len(c.Env) == 0 {
		return nil, nil
	}
	return c.Env, nil
}

// GetRaw returns the credential without applying configvalue.Resolve to
// the Key field. Use this when you need the on-disk value (e.g. for
// rewriting auth.json or for OAuth flows where Refresh/Access tokens
// must round-trip verbatim).
func (a *AuthStorage) GetRaw(provider string) (Credential, bool, error) {
	return a.credential(provider)
}

// GetAuthStatus reports whether auth is configured for provider without
// exposing credential values or refreshing OAuth tokens.
func (a *AuthStorage) GetAuthStatus(provider string) AuthStatus {
	cred, ok, err := a.GetRaw(provider)
	if err == nil && ok {
		_ = cred
		return AuthStatus{Configured: true, Source: AuthSourceStored}
	}
	if key := firstAuthEnvKey(provider); key != "" {
		return AuthStatus{Configured: false, Source: AuthSourceEnvironment, Label: key}
	}
	return AuthStatus{Configured: false}
}

// Set writes (or replaces) the credential for a provider.
// Acquires an exclusive file lock during the read-modify-write cycle so
// concurrent pi instances refreshing the same OAuth token don't clobber
// each other.
func (a *AuthStorage) Set(provider string, cred Credential) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.withFileLock(context.Background(), false, func(lock *pilock.Lock) error {
		creds, err := a.loadLocked()
		if err != nil {
			return err
		}
		creds.set(provider, cred)
		return a.writeLocked(creds, lock)
	})
}

// Update mutates the credential for a provider under the lock. The mutator
// receives the current credential (zero value if absent) and the boolean
// indicates whether it existed. Returning an error aborts the write.
func (a *AuthStorage) Update(provider string, mutate func(cur Credential, exists bool) (Credential, error)) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.withFileLock(context.Background(), false, func(lock *pilock.Lock) error {
		creds, err := a.loadLocked()
		if err != nil {
			return err
		}
		cur, ok := creds.values[provider]
		next, err := mutate(cur, ok)
		if err != nil {
			return err
		}
		creds.set(provider, next)
		return a.writeLocked(creds, lock)
	})
}

// Delete removes the credential for a provider (no-op if absent). Cancellation aborts process-local or file-lock acquisition and prevents a pending write without releasing another operation's ownership.
func (a *AuthStorage) Delete(ctx context.Context, provider string) error {
	if err := ctx.Err(); err != nil {
		return context.Cause(ctx)
	}
	if err := a.mu.LockContext(ctx); err != nil {
		return err
	}
	defer a.mu.Unlock()
	return a.withFileLock(ctx, true, func(lock *pilock.Lock) error {
		creds, err := a.loadLocked()
		if err != nil {
			return err
		}
		if creds.root == authRootNull {
			return errAuthNullEntries
		}
		creds.delete(provider)
		return a.writeLocked(creds, lock)
	})
}

// stringifyAuthStorage is JSON.stringify(data, null, 2) (auth-storage.ts:358,467,479): two-space indentation, no HTML escaping, and JS number and key order.
func stringifyAuthStorage(creds *authStorageData) ([]byte, error) {
	compact, err := creds.MarshalJSON()
	if err != nil {
		return nil, err
	}
	canonical, err := jsonstringify.Canonicalize(compact)
	if err != nil {
		return nil, err
	}
	var out bytes.Buffer
	if err := sdkjson.Indent(&out, canonical, "", "  "); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

func (a *AuthStorage) writeLocked(creds *authStorageData, lock *pilock.Lock) error {
	a.read.mu.Lock()
	a.read.revision = fileRevision{}
	a.read.mu.Unlock()
	data, err := stringifyAuthStorage(creds)
	if err != nil {
		return fmt.Errorf("auth: marshal: %w", err)
	}
	if err := lock.Check(); err != nil {
		return err
	}
	// Pi applies the mode only at creation and rewrites in place: the replacement keeps the mode, a symlink and, on Windows, the DACL, and never leaves a truncated file behind.
	// pig divergence (D651): replaced through a private temporary file and a rename, in place where that is refused; Pi writes the file in place.
	if err := writeAuthFile(a.path, data, 0o600); err != nil {
		return nodeerrno.FromPathError(err)
	}
	// After the write Pi checks only for a compromise, not the caller's abort (auth-storage.ts:189).
	if err := lock.Compromised(); err != nil {
		return err
	}
	a.read.mu.Lock()
	a.read.creds = &authStorageData{values: cloneAuthCredentials(creds.values), order: slices.Clone(creds.order)}
	a.read.mu.Unlock()
	return nil
}

// ensureFileExists is FileAuthStorageBackend's ensureParentDir and ensureFileExists (auth-storage.ts:55-68): it creates the directory and then the store as "{}" when existsSync finds neither, and returns Node's fs errors.
func (a *AuthStorage) ensureFileExists() error {
	if dir := nodepath.Dirname(a.path); !pathExists(dir) {
		if err := nodeerrno.MkdirAll(dir, 0o700); err != nil {
			return err
		}
	}
	if pathExists(a.path) {
		return nil
	}
	// Exclusive creation preserves existing bytes, modes, ACLs and symlinks, including when another process creates the file concurrently. A symlink whose target is missing gets its target created, as Pi's writeFileSync does, because the lock follows the link to the real file.
	file, err := createNewFollowingLinks(a.path, ownerfile.CreateNew)
	if errors.Is(err, fs.ErrExist) {
		return nil
	}
	if err != nil {
		return nodeerrno.FromPathError(err)
	}
	_, writeErr := file.WriteString("{}")
	if err := errors.Join(writeErr, file.Close()); err != nil {
		return nodeerrno.FromPathError(err)
	}
	return nil
}

// pathExists is Node's fs.existsSync: whether the path, followed through links, can be read at all.
func pathExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// File operations share acquisition, write and release boundaries; one coalesced reload owns one lease.
var (
	acquireAuthFileLock = pilock.Acquire
	releaseAuthFileLock = (*pilock.Lock).Release
	// pig divergence (D651): replaced through a private temporary file and a rename, in place where that is refused; Pi writes the file in place.
	writeAuthFile = atomicfile.WriteFile
)

// withFileLock serializes reads and writes with Pi's synchronous or cancellable auth lock contract. A failure to release the lock is ignored on the cancellable path, as withLockAsync ignores unlock errors (auth-storage.ts:191-198); on the synchronous path it replaces the result, as withLock's finally block rethrows it (auth-storage.ts:109-113).
func (a *AuthStorage) withFileLock(ctx context.Context, asynchronous bool, fn func(*pilock.Lock) error) (err error) {
	if err := context.Cause(ctx); err != nil {
		return err
	}
	// Pi's FileAuthStorageBackend ensures the file before acquiring either lock.
	if err := a.ensureFileExists(); err != nil {
		return err
	}
	var lock *pilock.Lock
	if asynchronous {
		lock, err = acquireAuthFileLock(ctx, a.path)
	} else {
		lock, err = pilock.AcquireAuthSync(a.path)
	}
	if err != nil {
		// FileAuthStorageBackend rethrows proper-lockfile's error unchanged (auth-storage.ts:82,141).
		return err
	}
	defer func() {
		if releaseErr := releaseAuthFileLock(lock); releaseErr != nil && !asynchronous {
			err = releaseErr
		}
	}()
	if err := lock.Check(); err != nil {
		return err
	}
	return fn(lock)
}

func firstAuthEnvKey(provider string) string {
	if keys := FindEnvKeys(provider, nil); len(keys) > 0 {
		return keys[0]
	}
	return ""
}

// Anthropic credential variables. Mirrors upstream ANTHROPIC_AUTH_TOKEN_ENV,
// ANTHROPIC_OAUTH_TOKEN_ENV, ANTHROPIC_API_KEY_ENV and the workload identity
// federation variables of packages/ai/src/env-api-keys.ts.
const (
	AnthropicAuthTokenEnv         = "ANTHROPIC_AUTH_TOKEN"
	AnthropicOAuthTokenEnv        = "ANTHROPIC_OAUTH_TOKEN"
	AnthropicAPIKeyEnv            = "ANTHROPIC_API_KEY"
	AnthropicFederationRuleIDEnv  = "ANTHROPIC_FEDERATION_RULE_ID"
	AnthropicOrganizationIDEnv    = "ANTHROPIC_ORGANIZATION_ID"
	AnthropicServiceAccountIDEnv  = "ANTHROPIC_SERVICE_ACCOUNT_ID"
	AnthropicIdentityTokenFileEnv = "ANTHROPIC_IDENTITY_TOKEN_FILE"
	AnthropicWorkspaceIDEnv       = "ANTHROPIC_WORKSPACE_ID"
)

// envAPIKeyVars mirrors the envMap of upstream getApiKeyEnvVars: each provider's
// variables in lookup order. github-copilot and anthropic are in getAPIKeyEnvVars, as upstream.
var envAPIKeyVars = compat.OnceValue(func() map[string][]string {
	return map[string][]string{
		"ant-ling": {"ANT_LING_API_KEY"},
		// Qwen Token Plan: the per-plan variable first, then the region variable both plans used to share.
		"qwen-token-plan":               {"QWEN_TOKEN_PLAN_TEAM_API_KEY", "QWEN_TOKEN_PLAN_API_KEY"},
		"qwen-token-plan-cn":            {"QWEN_TOKEN_PLAN_TEAM_CN_API_KEY", "QWEN_TOKEN_PLAN_CN_API_KEY"},
		"qwen-token-plan-individual":    {"QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY", "QWEN_TOKEN_PLAN_API_KEY"},
		"qwen-token-plan-individual-cn": {"QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY", "QWEN_TOKEN_PLAN_CN_API_KEY"},
		"openai":                        {"OPENAI_API_KEY"},
		"azure":                         {"AZURE_OPENAI_API_KEY"},
		"nvidia":                        {"NVIDIA_API_KEY"},
		"deepseek":                      {"DEEPSEEK_API_KEY"},
		"google":                        {"GEMINI_API_KEY"},
		"google-vertex":                 {"GOOGLE_CLOUD_API_KEY"},
		"groq":                          {"GROQ_API_KEY"},
		"cerebras":                      {"CEREBRAS_API_KEY"},
		"xai":                           {"XAI_API_KEY"},
		"typesafe":                      {"TYPESAFE_API_KEY"},
		"radius":                        {"RADIUS_API_KEY"},
		"openrouter":                    {"OPENROUTER_API_KEY"},
		"vercel-ai-gateway":             {"AI_GATEWAY_API_KEY"},
		"zai":                           {"ZAI_API_KEY"},
		"zai-coding-cn":                 {"ZAI_CODING_CN_API_KEY"},
		"mistral":                       {"MISTRAL_API_KEY"},
		"minimax":                       {"MINIMAX_API_KEY"},
		"minimax-cn":                    {"MINIMAX_CN_API_KEY"},
		"moonshotai":                    {"MOONSHOT_API_KEY"},
		"moonshotai-cn":                 {"MOONSHOT_API_KEY"},
		"huggingface":                   {"HF_TOKEN"},
		"fireworks":                     {"FIREWORKS_API_KEY"},
		"together":                      {"TOGETHER_API_KEY"},
		"baseten":                       {"BASETEN_API_KEY"},
		"opencode":                      {"OPENCODE_API_KEY"},
		"opencode-go":                   {"OPENCODE_API_KEY"},
		"kimi-coding":                   {"KIMI_API_KEY"},
		"meta":                          {"META_API_KEY"},
		"cloudflare-workers-ai":         {"CLOUDFLARE_API_KEY"},
		"cloudflare-ai-gateway":         {"CLOUDFLARE_API_KEY"},
		"xiaomi":                        {"XIAOMI_API_KEY"},
		"xiaomi-token-plan-cn":          {"XIAOMI_TOKEN_PLAN_CN_API_KEY"},
		"xiaomi-token-plan-ams":         {"XIAOMI_TOKEN_PLAN_AMS_API_KEY"},
		"xiaomi-token-plan-sgp":         {"XIAOMI_TOKEN_PLAN_SGP_API_KEY"},
	}
})

// envAuthenticated is upstream's marker for ambient credentials that are not
// an API key (Vertex ADC, the AWS credential chain).
const envAuthenticated = "<authenticated>"

func getAPIKeyEnvVars(provider string) []string {
	switch provider {
	case "github-copilot":
		// Generic GitHub tokens are not Copilot credentials.
		return []string{"COPILOT_GITHUB_TOKEN"}
	case "anthropic":
		// ANTHROPIC_AUTH_TOKEN participates in discovery and status, but
		// GetEnvAPIKey skips it: requests send it as Authorization: Bearer.
		return []string{AnthropicAuthTokenEnv, AnthropicOAuthTokenEnv, AnthropicAPIKeyEnv}
	}
	// pig divergence (D645): the table holds own entries, so a provider named like an Object.prototype member (constructor, toString, __proto__) has no environment key; Pi's `envMap[provider]` on a plain object finds the inherited member and findEnvKeys throws "TypeError: envVars.filter is not a function".
	return envAPIKeyVars()[provider]
}

// FindEnvKeys returns the configured environment variables that can provide
// an API key for provider, in lookup order, or nil. Ambient credential
// sources (AWS profiles and IAM, Google ADC) are not API keys and are not
// reported.
func FindEnvKeys(provider string, env map[string]string) []string {
	var found []string
	for _, envVar := range getAPIKeyEnvVars(provider) {
		if getProviderEnvValue(envVar, env) != "" {
			found = append(found, envVar)
		}
	}
	return found
}

// GetEnvAPIKey returns a provider's API key from its environment variables,
// or "<authenticated>" for Vertex ADC and AWS ambient credentials, or "".
func GetEnvAPIKey(provider string, env map[string]string) string {
	if envKeys := FindEnvKeys(provider, env); len(envKeys) > 0 {
		apiKeyEnv := envKeys[0]
		if provider == "anthropic" {
			index := slices.IndexFunc(envKeys, func(key string) bool { return key != AnthropicAuthTokenEnv })
			apiKeyEnv = ""
			if index >= 0 {
				apiKeyEnv = envKeys[index]
			}
		}
		if apiKeyEnv != "" {
			return getProviderEnvValue(apiKeyEnv, env)
		}
	}
	switch provider {
	case "google-vertex":
		hasProject := getProviderEnvValue("GOOGLE_CLOUD_PROJECT", env) != "" || getProviderEnvValue("GCLOUD_PROJECT", env) != ""
		if hasVertexADCCredentials(env) && hasProject && getProviderEnvValue("GOOGLE_CLOUD_LOCATION", env) != "" {
			return envAuthenticated
		}
	case "amazon-bedrock":
		value := func(name string) bool { return getProviderEnvValue(name, env) != "" }
		if value("AWS_PROFILE") ||
			(value("AWS_ACCESS_KEY_ID") && value("AWS_SECRET_ACCESS_KEY")) ||
			value("AWS_BEARER_TOKEN_BEDROCK") ||
			value("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") ||
			value("AWS_CONTAINER_CREDENTIALS_FULL_URI") ||
			value("AWS_WEB_IDENTITY_TOKEN_FILE") {
			return envAuthenticated
		}
	}
	return ""
}

// Process-wide ADC discovery is cached; explicit scoped paths bypass it.
var vertexADCCache struct {
	sync.Mutex
	exists *bool
}

func hasVertexADCCredentials(env map[string]string) bool {
	if path := env["GOOGLE_APPLICATION_CREDENTIALS"]; path != "" {
		_, err := os.Stat(path)
		return err == nil
	}
	vertexADCCache.Lock()
	defer vertexADCCache.Unlock()
	if vertexADCCache.exists != nil {
		return *vertexADCCache.exists
	}
	exists := discoverVertexADCCredentials(env)
	vertexADCCache.exists = &exists
	return exists
}

func discoverVertexADCCredentials(env map[string]string) bool {
	path := getProviderEnvValue("GOOGLE_APPLICATION_CREDENTIALS", env)
	if path == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return false
		}
		path = filepath.Join(home, ".config", "gcloud", "application_default_credentials.json")
	}
	_, err := os.Stat(path)
	return err == nil
}

type AuthType = CredentialType

// AuthPrompt is a closed login-prompt union. The callback context carries the per-prompt signal.
type AuthPrompt interface {
	authPrompt()
	Type() string
}
type AuthTextPrompt struct {
	Message     string `json:"message"`
	Placeholder string `json:"placeholder,omitempty"`
}
type AuthSecretPrompt struct {
	Message     string `json:"message"`
	Placeholder string `json:"placeholder,omitempty"`
}
type AuthManualCodePrompt struct {
	Message     string `json:"message"`
	Placeholder string `json:"placeholder,omitempty"`
}
type AuthSelectOption struct {
	ID          string `json:"id"`
	Label       string `json:"label"`
	Description string `json:"description,omitempty"`
}
type AuthSelectPrompt struct {
	Message string             `json:"message"`
	Options []AuthSelectOption `json:"options"`
}

func (AuthTextPrompt) authPrompt()        {}
func (AuthSecretPrompt) authPrompt()      {}
func (AuthManualCodePrompt) authPrompt()  {}
func (AuthSelectPrompt) authPrompt()      {}
func (AuthTextPrompt) Type() string       { return "text" }
func (AuthSecretPrompt) Type() string     { return "secret" }
func (AuthManualCodePrompt) Type() string { return "manual_code" }
func (AuthSelectPrompt) Type() string     { return "select" }

type AuthInfoLink struct {
	URL   string `json:"url"`
	Label string `json:"label,omitempty"`
}
type AuthEvent interface {
	authEvent()
	Type() string
}
type AuthInfoEvent struct {
	Message string         `json:"message"`
	Links   []AuthInfoLink `json:"links,omitempty"`
}
type AuthURLEvent struct {
	URL          string `json:"url"`
	Instructions string `json:"instructions,omitempty"`
}
type AuthDeviceCodeEvent struct {
	UserCode        string `json:"userCode"`
	VerificationURI string `json:"verificationUri"`
	// OpenBrowserOnConfirm offers best-effort browser opening on user confirmation; nil (Pi's undefined) means true, and clients may ignore it.
	OpenBrowserOnConfirm *bool `json:"openBrowserOnConfirm,omitempty"`
	// CopyCodeOnConfirm offers copying UserCode on user confirmation, replacing the clipboard; nil (Pi's undefined) means true.
	CopyCodeOnConfirm *bool    `json:"copyCodeOnConfirm,omitempty"`
	IntervalSeconds   *float64 `json:"intervalSeconds,omitempty"`
	ExpiresInSeconds  *float64 `json:"expiresInSeconds,omitempty"`
}
type AuthProgressEvent struct {
	Message string `json:"message"`
}

func (AuthInfoEvent) authEvent()         {}
func (AuthURLEvent) authEvent()          {}
func (AuthDeviceCodeEvent) authEvent()   {}
func (AuthProgressEvent) authEvent()     {}
func (AuthInfoEvent) Type() string       { return "info" }
func (AuthURLEvent) Type() string        { return "auth_url" }
func (AuthDeviceCodeEvent) Type() string { return "device_code" }
func (AuthProgressEvent) Type() string   { return "progress" }

// AuthInteraction supplies awaited prompts and synchronous notifications. Login receives its owning context separately.
type AuthInteraction struct {
	Prompt func(context.Context, AuthPrompt) (string, error)
	Notify func(AuthEvent)
}

func marshalAuthVariant(kind string, value any) ([]byte, error) {
	body, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	tag, err := json.Marshal(kind)
	if err != nil {
		return nil, err
	}
	out := append([]byte(`{"type":`), tag...)
	if len(body) > 2 {
		out = append(out, ',')
		out = append(out, body[1:]...)
	} else {
		out = append(out, '}')
	}
	return out, nil
}
func (value AuthTextPrompt) MarshalJSON() ([]byte, error) {
	type fields AuthTextPrompt
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthSecretPrompt) MarshalJSON() ([]byte, error) {
	type fields AuthSecretPrompt
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthManualCodePrompt) MarshalJSON() ([]byte, error) {
	type fields AuthManualCodePrompt
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthSelectPrompt) MarshalJSON() ([]byte, error) {
	type fields AuthSelectPrompt
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthInfoEvent) MarshalJSON() ([]byte, error) {
	type fields AuthInfoEvent
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthURLEvent) MarshalJSON() ([]byte, error) {
	type fields AuthURLEvent
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthDeviceCodeEvent) MarshalJSON() ([]byte, error) {
	type fields AuthDeviceCodeEvent
	return marshalAuthVariant(value.Type(), fields(value))
}
func (value AuthProgressEvent) MarshalJSON() ([]byte, error) {
	type fields AuthProgressEvent
	return marshalAuthVariant(value.Type(), fields(value))
}

// LazyOAuthInput describes an OAuth method whose flow is loaded on first use.
//
// upstream: packages/ai/src/auth/helpers.ts:40 (lazyOAuth input)
type LazyOAuthInput struct {
	Name           string
	IsSubscription bool
	LoginLabel     string
	// Load returns the flow. It runs at most once, at the first Login, Refresh or ToAuth; its error is returned by every one of those calls, as a rejected promise stays rejected.
	Load func() (*OAuthAuth, error)
}

// LazyOAuth wraps an OAuth flow so a provider definition can advertise OAuth without loading the implementation.
//
// upstream: packages/ai/src/auth/helpers.ts:40 (lazyOAuth)
func LazyOAuth(input LazyOAuthInput) *OAuthAuth {
	lazy := &lazyOAuth{
		auth: OAuthAuth{Name: input.Name, IsSubscription: input.IsSubscription, LoginLabel: input.LoginLabel},
		load: input.Load,
	}
	lazy.auth.Login, lazy.auth.Refresh, lazy.auth.ToAuth = lazy.login, lazy.refresh, lazy.toAuth
	return &lazy.auth
}

// lazyOAuth is one LazyOAuth method and its load state in a single allocation: provider lookups build an OAuth method per call.
type lazyOAuth struct {
	auth   OAuthAuth
	load   func() (*OAuthAuth, error)
	once   sync.Once
	loaded *OAuthAuth
	err    error
}

func (l *lazyOAuth) flow() (*OAuthAuth, error) {
	l.once.Do(func() { l.loaded, l.err = l.load() })
	return l.loaded, l.err
}

func (l *lazyOAuth) login(ctx context.Context, interaction AuthInteraction, options LoginOptions) (Credential, error) {
	auth, err := l.flow()
	if err != nil {
		return Credential{}, err
	}
	return auth.Login(ctx, interaction, options)
}

func (l *lazyOAuth) refresh(ctx context.Context, credential Credential) (Credential, error) {
	auth, err := l.flow()
	if err != nil {
		return Credential{}, err
	}
	return auth.Refresh(ctx, credential)
}

func (l *lazyOAuth) toAuth(credential Credential) (ModelAuth, error) {
	auth, err := l.flow()
	if err != nil {
		return ModelAuth{}, err
	}
	return auth.ToAuth(credential)
}

func envAPIKeyLogin(name string) func(context.Context, AuthInteraction) (Credential, error) {
	return func(ctx context.Context, interaction AuthInteraction) (Credential, error) {
		if ctx.Err() != nil {
			return Credential{}, context.Cause(ctx)
		}
		credential, err := promptAPIKey(ctx, interaction, "Enter "+name)
		if err != nil {
			return Credential{}, err
		}
		if ctx.Err() != nil {
			return Credential{}, context.Cause(ctx)
		}
		return credential, nil
	}
}

// authMutex retains process-local snapshot ownership while allowing queued file operations to cancel before acquiring it. The active operation keeps ownership until its callback settles.
type authMutex struct {
	once  sync.Once
	token chan struct{}
}

func (m *authMutex) init() {
	m.once.Do(func() {
		m.token = make(chan struct{}, 1)
		m.token <- struct{}{}
	})
}

func (m *authMutex) Lock() {
	m.init()
	<-m.token
}

func (m *authMutex) LockContext(ctx context.Context) error {
	if err := context.Cause(ctx); err != nil {
		return err
	}
	m.init()
	select {
	case <-ctx.Done():
		return context.Cause(ctx)
	case <-m.token:
		if err := context.Cause(ctx); err != nil {
			m.Unlock()
			return err
		}
		return nil
	}
}

func (m *authMutex) Unlock() {
	m.token <- struct{}{}
}

func oauthNativeLogin(provider OAuthProviderInterface) func(context.Context, AuthInteraction, LoginOptions) (Credential, error) {
	return func(ctx context.Context, interaction AuthInteraction, options LoginOptions) (Credential, error) {
		if ctx.Err() != nil {
			return Credential{}, context.Cause(ctx)
		}
		notify := func(event AuthEvent) {
			if interaction.Notify != nil {
				interaction.Notify(event)
			}
		}
		prompt := func(promptCtx context.Context, prompt OAuthPrompt) (string, error) {
			return interaction.Prompt(promptCtx, AuthTextPrompt{Message: prompt.Message, Placeholder: prompt.Placeholder})
		}
		selectPrompt := func(promptCtx context.Context, prompt OAuthSelectPrompt) (string, error) {
			options := make([]AuthSelectOption, 0, len(prompt.Options))
			for _, option := range prompt.Options {
				options = append(options, AuthSelectOption{ID: option.ID, Label: option.Label})
			}
			return interaction.Prompt(promptCtx, AuthSelectPrompt{Message: prompt.Message, Options: options})
		}
		var promptMu sync.Mutex
		placeholder := ""
		manualMessage := "Complete login in your browser, or paste the authorization code / redirect URL here:"
		if provider.ID() == "openrouter" {
			manualMessage = "Complete sign-in in your browser, or paste the authorization code / redirect URL here:"
		}
		manual := func(promptCtx context.Context) (string, error) {
			promptMu.Lock()
			hint := placeholder
			promptMu.Unlock()
			return interaction.Prompt(promptCtx, AuthManualCodePrompt{Message: manualMessage, Placeholder: hint})
		}
		callbacks := OAuthLoginCallbacks{
			OnAuth: func(info OAuthAuthInfo) {
				if parsed, err := url.Parse(info.URL); err == nil {
					hint := parsed.Query().Get("redirect_uri")
					if provider.ID() == "openrouter" {
						hint = parsed.Query().Get("callback_url")
					}
					promptMu.Lock()
					placeholder = hint
					promptMu.Unlock()
				}
				notify(AuthURLEvent(info))
			},
			OnDeviceCode: func(info OAuthDeviceCodeInfo) {
				notify(AuthDeviceCodeEvent{UserCode: info.UserCode, VerificationURI: info.VerificationURI, IntervalSeconds: compat.Ptr(info.IntervalSeconds), ExpiresInSeconds: compat.Ptr(info.ExpiresInSeconds)})
			},
			OnProgress: func(message string) { notify(AuthProgressEvent{Message: message}) },
			OnPrompt:   func(value OAuthPrompt) (string, error) { return prompt(ctx, value) }, OnPromptContext: prompt,
			OnSelect: func(value OAuthSelectPrompt) (string, error) { return selectPrompt(ctx, value) }, OnSelectContext: selectPrompt,
			OnManualCodeInput: func() (string, error) { return manual(ctx) }, OnManualCodeInputContext: manual,
			OnManualCodePromptContext: func(promptCtx context.Context, prompt AuthManualCodePrompt) (string, error) {
				return interaction.Prompt(promptCtx, prompt)
			},
			GetDeviceID: options.GetDeviceID,
			AgentName:   options.AgentName,
		}
		var credential OAuthCredentials
		var err error
		if login, ok := provider.(interface {
			LoginContext(context.Context, OAuthLoginCallbacks) (OAuthCredentials, error)
		}); ok {
			credential, err = login.LoginContext(ctx, callbacks)
		} else {
			credential, err = provider.Login(callbacks)
		}
		if err != nil {
			return Credential{}, err
		}
		if ctx.Err() != nil {
			return Credential{}, context.Cause(ctx)
		}
		return credentialFromOAuth(credential)
	}
}

// EnvAPIKeyAuth is standard API-key auth: a stored credential key wins,
// otherwise the first set environment variable resolves. Mirrors upstream
// envApiKeyAuth.
func EnvAPIKeyAuth(name string, envVars ...string) *APIKeyAuth {
	return &APIKeyAuth{
		Name:  name,
		Login: envAPIKeyLogin(name),
		Resolve: func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if input.Credential != nil && input.Credential.Key != "" {
				return &AuthResult{Auth: ModelAuth{APIKey: input.Credential.Key}, Env: input.Credential.Env, Source: "stored credential"}, nil
			}
			for _, envVar := range envVars {
				value, ok := input.Ctx.Env(envVar)
				if ctx.Err() != nil {
					return nil, context.Cause(ctx)
				}
				if ok && value != "" {
					return &AuthResult{Auth: ModelAuth{APIKey: value}, Source: envVar}, nil
				}
			}
			return nil, nil
		},
	}
}

// Ports packages/ai/src/providers/anthropic.ts anthropicApiKeyAuth: the stored credential, ANTHROPIC_AUTH_TOKEN, ANTHROPIC_OAUTH_TOKEN and ANTHROPIC_API_KEY, then workload identity federation.
func anthropicAPIKeyAuth() *APIKeyAuth {
	return &APIKeyAuth{
		Name: "Anthropic API key",
		Login: func(ctx context.Context, interaction AuthInteraction) (Credential, error) {
			if ctx.Err() != nil {
				return Credential{}, context.Cause(ctx)
			}
			return promptAPIKey(ctx, interaction, "Enter Anthropic API key")
		},
		Resolve: func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if input.Credential != nil && input.Credential.Key != "" {
				return &AuthResult{Auth: ModelAuth{APIKey: input.Credential.Key}, Env: input.Credential.Env, Source: "stored credential"}, nil
			}
			token, tokenSet := input.Ctx.Env(AnthropicAuthTokenEnv)
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			// upstream tests each value for truthiness, so a variable set to "" is absent.
			if tokenSet && token != "" {
				return &AuthResult{Auth: ModelAuth{Headers: ProviderHeaders{"Authorization": compat.Ptr("Bearer " + token)}}, Source: AnthropicAuthTokenEnv}, nil
			}
			for _, envVar := range []string{AnthropicOAuthTokenEnv, AnthropicAPIKeyEnv} {
				value, ok := input.Ctx.Env(envVar)
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				if ok && value != "" {
					return &AuthResult{Auth: ModelAuth{APIKey: value}, Source: envVar}, nil
				}
			}
			// Workload identity federation has no request credential: the rule, organization and identity token
			// file are provider config, so they travel in Env and the provider exchanges the token.
			// upstream: packages/ai/src/providers/anthropic.ts:47-69
			var envErr error
			federation := anthropicFederationEnvFrom(func(name string) string {
				if envErr != nil {
					return ""
				}
				value, _ := input.Ctx.Env(name)
				envErr = ctx.Err()
				if envErr != nil {
					return ""
				}
				return value
			})
			if envErr != nil {
				return nil, envErr
			}
			if federation == nil {
				return nil, nil
			}
			return &AuthResult{Env: federation, Source: AnthropicFederationAuthSource}, nil
		},
	}
}

// bedrockAuth accepts a bearer token or the AWS default credential chain.
//
// Ports packages/ai/src/providers/amazon-bedrock.ts (the bedrockAuth login and resolve).
func bedrockAuth() *APIKeyAuth {
	return &APIKeyAuth{
		Name:  "AWS credentials or bearer token",
		Login: bedrockLogin,
		Resolve: func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error) {
			env := func(name string) (string, bool) {
				if ctx.Err() != nil {
					return "", false
				}
				return input.Ctx.Env(name)
			}
			credential := input.Credential
			if credential != nil && credential.Key != "" {
				return &AuthResult{Auth: ModelAuth{APIKey: credential.Key}, Env: credential.Env, Source: "stored credential"}, ctx.Err()
			}
			if _, ok := env("AWS_BEARER_TOKEN_BEDROCK"); ok {
				return &AuthResult{Source: "AWS_BEARER_TOKEN_BEDROCK"}, ctx.Err()
			}
			if profile, stored := credentialEnvValue(credential, "AWS_PROFILE"); stored {
				if profile != "" {
					return &AuthResult{Env: credential.Env, Source: "stored credential"}, ctx.Err()
				}
			} else if _, ok := env("AWS_PROFILE"); ok {
				return &AuthResult{Env: credentialEnv(credential), Source: "AWS_PROFILE"}, ctx.Err()
			}
			_, accessKey := env("AWS_ACCESS_KEY_ID")
			_, secretKey := env("AWS_SECRET_ACCESS_KEY")
			switch {
			case accessKey && secretKey:
				return &AuthResult{Source: "AWS access keys"}, ctx.Err()
			case envSet(env, "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"), envSet(env, "AWS_CONTAINER_CREDENTIALS_FULL_URI"):
				return &AuthResult{Source: "ECS task role"}, ctx.Err()
			case envSet(env, "AWS_WEB_IDENTITY_TOKEN_FILE"):
				return &AuthResult{Source: "web identity token"}, ctx.Err()
			}
			return nil, ctx.Err()
		},
	}
}

const vertexADCPath = "~/.config/gcloud/application_default_credentials.json"

// vertexAuth accepts an explicit API key or Application Default Credentials
// with a project and location.
//
// Ports packages/ai/src/providers/google-vertex.ts (the vertexAuth login and resolve).
func vertexAuth() *APIKeyAuth {
	return &APIKeyAuth{
		Name:  "Google Cloud credentials",
		Login: vertexLogin,
		Resolve: func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			credential := input.Credential
			if credential != nil && credential.Key != "" {
				return &AuthResult{Auth: ModelAuth{APIKey: credential.Key}, Source: "stored credential"}, nil
			}
			if !credentialHasKey(credential) || bytes.Equal(bytes.TrimSpace(credential.Extra["key"]), []byte("null")) {
				key, ok, err := authEnv(ctx, input.Ctx.Env, "GOOGLE_CLOUD_API_KEY")
				if err != nil {
					return nil, err
				}
				if ok {
					return &AuthResult{Auth: ModelAuth{APIKey: key}, Source: "GOOGLE_CLOUD_API_KEY"}, nil
				}
			}
			adcPath, stored := credentialEnvValue(credential, "GOOGLE_APPLICATION_CREDENTIALS")
			if !stored {
				var err error
				if adcPath, _, err = authEnv(ctx, input.Ctx.Env, "GOOGLE_APPLICATION_CREDENTIALS"); err != nil {
					return nil, err
				}
			}
			if adcPath == "" && !stored {
				adcPath = vertexADCPath
			}
			hasCredentials := input.Ctx.FileExists(adcPath)
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			project, stored := credentialEnvValue(credential, "GOOGLE_CLOUD_PROJECT")
			if !stored {
				var err error
				if project, stored, err = authEnv(ctx, input.Ctx.Env, "GOOGLE_CLOUD_PROJECT"); err != nil {
					return nil, err
				}
				if !stored {
					if project, _, err = authEnv(ctx, input.Ctx.Env, "GCLOUD_PROJECT"); err != nil {
						return nil, err
					}
				}
			}
			location, stored := credentialEnvValue(credential, "GOOGLE_CLOUD_LOCATION")
			if !stored {
				var err error
				if location, _, err = authEnv(ctx, input.Ctx.Env, "GOOGLE_CLOUD_LOCATION"); err != nil {
					return nil, err
				}
			}
			if hasCredentials && project != "" && location != "" {
				source := "gcloud application default credentials"
				if credential != nil {
					source = "stored credential"
				}
				return &AuthResult{Env: credentialEnv(credential), Source: source}, nil
			}
			return nil, nil
		},
	}
}

const (
	cloudflareAPIKey    = "CLOUDFLARE_API_KEY"
	cloudflareAccountID = "CLOUDFLARE_ACCOUNT_ID"
	cloudflareGatewayID = "CLOUDFLARE_GATEWAY_ID"
)

type cloudflareResolution struct {
	apiKey string
	env    map[string]string
	source string
}

// resolveCloudflareValue merges per field: the credential value wins, then
// the ambient environment.
func resolveCloudflareValue(ctx context.Context, name string, input APIKeyAuthInput) (string, error) {
	if input.Credential != nil {
		if name == cloudflareAPIKey {
			if credentialHasKey(input.Credential) {
				return input.Credential.Key, nil
			}
		} else if value, ok := input.Credential.Env[name]; ok {
			return value, nil
		}
	}
	value, _, err := authEnv(ctx, input.Ctx.Env, name)
	return value, err
}

// authEnv is the `env` lookup of Pi's resolve functions: the signal is checked after the awaited lookup (the check before it is the one after the lookup
// before, or the resolver's entry check), so a cancellation that arrives while the lookup runs rejects the resolution even when the lookup found a value.
func authEnv(ctx context.Context, env func(string) (string, bool), name string) (string, bool, error) {
	value, ok := env(name)
	if err := ctx.Err(); err != nil {
		return "", false, err
	}
	return value, ok, nil
}

func resolveCloudflareEnv(ctx context.Context, gateway bool, input APIKeyAuthInput) (*cloudflareResolution, error) {
	apiKey, err := resolveCloudflareValue(ctx, cloudflareAPIKey, input)
	if err != nil {
		return nil, err
	}
	accountID, err := resolveCloudflareValue(ctx, cloudflareAccountID, input)
	if err != nil {
		return nil, err
	}
	gatewayID := ""
	if gateway {
		if gatewayID, err = resolveCloudflareValue(ctx, cloudflareGatewayID, input); err != nil {
			return nil, err
		}
	}
	if apiKey == "" || accountID == "" || (gateway && gatewayID == "") {
		return nil, nil
	}
	env := map[string]string{cloudflareAccountID: accountID}
	if gatewayID != "" {
		env[cloudflareGatewayID] = gatewayID
	}
	source := cloudflareAPIKey
	if input.Credential != nil {
		source = "stored credential"
	}
	return &cloudflareResolution{apiKey: apiKey, env: env, source: source}, nil
}

func cloudflareWorkersAIAuth() *APIKeyAuth {
	return &APIKeyAuth{
		Name:  "Cloudflare API key",
		Login: cloudflareLogin(false),
		Resolve: func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			resolved, err := resolveCloudflareEnv(ctx, false, input)
			if err != nil || resolved == nil {
				return nil, err
			}
			return &AuthResult{Auth: ModelAuth{APIKey: resolved.apiKey}, Env: resolved.env, Source: resolved.source}, nil
		},
	}
}

func cloudflareAIGatewayAuth() *APIKeyAuth {
	return &APIKeyAuth{
		Name:  "Cloudflare API key",
		Login: cloudflareLogin(true),
		Resolve: func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			resolved, err := resolveCloudflareEnv(ctx, true, input)
			if err != nil || resolved == nil {
				return nil, err
			}
			headers := ProviderHeaders{
				"cf-aig-authorization": compat.Ptr("Bearer " + resolved.apiKey),
				"Authorization":        nil,
				"x-api-key":            nil,
			}
			return &AuthResult{Auth: ModelAuth{Headers: headers}, Env: resolved.env, Source: resolved.source}, nil
		},
	}
}

// Empty and null JSON keys live in Extra because the string field alone cannot distinguish them from omission.
func credentialHasKey(credential *Credential) bool {
	if credential == nil {
		return false
	}
	_, present := credential.Extra["key"]
	return credential.Key != "" || present
}

func credentialEnvValue(credential *Credential, name string) (string, bool) {
	if credential == nil {
		return "", false
	}
	value, ok := credential.Env[name]
	return value, ok
}

func credentialEnv(credential *Credential) map[string]string {
	if credential == nil {
		return nil
	}
	return credential.Env
}

func envSet(env func(string) (string, bool), name string) bool {
	_, ok := env(name)
	return ok
}

// oauthToAuth mirrors each built-in upstream OAuth toAuth. Providers without a
// built-in mapping use their registered API-key extraction, as upstream's
// extension OAuth adapter does.
func oauthToAuth(providerID string, provider OAuthProviderInterface) func(Credential) (ModelAuth, error) {
	return func(credential Credential) (ModelAuth, error) {
		if providerID == "anthropic" {
			return ModelAuth{APIKey: credential.Access}, nil
		}
		return ModelAuth{APIKey: provider.GetAPIKey(credentialToOAuth(credential))}, nil
	}
}

func credentialToOAuth(credential Credential) OAuthCredentials {
	extra := cloneCredentialExtra(credential.Extra)
	for key, value := range map[string]json.RawMessage{"availableModelIds": credential.AvailableModelIDs, "availableClassifierModelIds": credential.AvailableClassifierModelIDs, "gatewayConfig": credential.GatewayConfig} {
		if len(value) > 0 {
			if extra == nil {
				extra = map[string]json.RawMessage{}
			}
			extra[key] = slices.Clone(value)
		}
	}
	if credential.EnterpriseDomain != "" {
		if extra == nil {
			extra = map[string]json.RawMessage{}
		}
		extra["enterpriseUrl"], _ = json.Marshal(credential.EnterpriseDomain)
	}
	return OAuthCredentials{Extra: extra, Refresh: credential.Refresh, Access: credential.Access, Expires: credential.Expires, ProjectID: credential.ProjectID, AccountID: credential.AccountID, Scope: credential.Scope, expiry: credential.expiry}
}

type oauthRefreshResult struct {
	credentials OAuthCredentials
	err         error
}

// oauthRefresh adapts a registered provider's refresh. A refresh without a
// context races the context the way upstream races the refresh promise with
// its abort signal; an abandoned refresh finishes into a buffered channel and
// its result is discarded.
func oauthRefresh(provider OAuthProviderInterface) func(context.Context, Credential) (Credential, error) {
	return func(ctx context.Context, credential Credential) (Credential, error) {
		if err := ctx.Err(); err != nil {
			return Credential{}, err
		}
		done := make(chan oauthRefreshResult, 1)
		go func() {
			var refreshed OAuthCredentials
			var err error
			if refresher, ok := provider.(oauthContextRefresh); ok {
				refreshed, err = refresher.RefreshTokenContext(ctx, credentialToOAuth(credential))
			} else {
				refreshed, err = provider.RefreshToken(credentialToOAuth(credential))
			}
			done <- oauthRefreshResult{credentials: refreshed, err: err}
		}()
		select {
		case <-ctx.Done():
			return Credential{}, ctx.Err()
		case result := <-done:
			if result.err != nil {
				return Credential{}, result.err
			}
			refreshed, err := credentialFromOAuth(result.credentials)
			if err != nil {
				return Credential{}, err
			}
			return refreshed, nil
		}
	}
}

// builtinOAuthNames mirrors each built-in upstream lazyOAuth name and
// subscription flag.
var builtinOAuthNames = map[string]struct {
	name         string
	subscription bool
}{}

// Provider-owned labels from the matching packages/ai/src/providers/*.ts lazyOAuth metadata.
var builtinOAuthLoginLabels = map[string]string{}

// OAuthProviderAuth returns the OAuth auth method for a provider registered
// in the OAuth provider registry.
func OAuthProviderAuth(providerID string) (*OAuthAuth, bool) {
	provider, ok := GetOAuthProvider(providerID)
	if !ok {
		return nil, false
	}
	return oauthProviderAuth(providerID, provider), true
}

// oauthProviderAuth is the OAuth auth method of one registered provider. A caller that has looked the provider up uses this, so a concurrent unregister or replacement cannot hand it a different or missing provider.
func oauthProviderAuth(providerID string, provider OAuthProviderInterface) *OAuthAuth {
	name, subscription := provider.Name(), false
	loginLabel := ""
	if label, ok := builtinOAuthLoginLabels[providerID]; ok {
		loginLabel = label
	}
	if builtin, ok := builtinOAuthNames[providerID]; ok {
		name, subscription = builtin.name, builtin.subscription
	} else if flagged, ok := provider.(OAuthSubscriptionProvider); ok {
		// A registered flow outside the catalog carries its own isSubscription, as Pi's adaptOAuth does (provider-composer.ts:356).
		subscription = flagged.IsSubscription()
	}
	// providers/openai.ts:14 and its siblings advertise OAuth through lazyOAuth: the flow is built on the first login, refresh or toAuth call.
	auth := LazyOAuth(LazyOAuthInput{Name: name, IsSubscription: subscription, LoginLabel: loginLabel, Load: func() (*OAuthAuth, error) {
		return &OAuthAuth{
			Name:           name,
			LoginLabel:     loginLabel,
			IsSubscription: subscription,
			Login:          oauthNativeLogin(provider),
			Refresh:        oauthRefresh(provider),
			ToAuth:         oauthToAuth(providerID, provider),
		}, nil
	}})
	auth.store = oauthCredentialStore(provider)
	return auth
}

// oauthCredentialStore returns the extension-owned credential store an OAuth provider contributes (pig additive (D40)), or nil when its credentials belong in the core store.
func oauthCredentialStore(provider OAuthProviderInterface) OAuthCredentialStore {
	store, _ := provider.(OAuthCredentialStore)
	return store
}

// builtinAPIKeyAuth mirrors each built-in upstream provider's api-key auth.
// openai-codex is OAuth-only. Like Pi's provider modules, which each construct their auth once, every built-in provider has one API-key method that all callers share; the methods are stateless and nothing modifies them.
func builtinAPIKeyAuth(providerID string) (*APIKeyAuth, bool) {
	auth, ok := builtinAPIKeyAuths()[providerID]
	return auth, ok
}

var builtinAPIKeyAuths = compat.OnceValue(func() map[string]*APIKeyAuth {
	auths := make(map[string]*APIKeyAuth, len(builtinAPIKeyNames())+len(builtinAPIKeyAuthMethods))
	for providerID := range builtinAPIKeyNames() {
		auths[providerID], _ = newBuiltinAPIKeyAuth(providerID)
	}
	for providerID := range builtinAPIKeyAuthMethods {
		auths[providerID], _ = newBuiltinAPIKeyAuth(providerID)
	}
	return auths
})

// builtinAPIKeyAuthMethods are the providers whose API-key auth is not the environment-variable method of builtinAPIKeyNames.
var builtinAPIKeyAuthMethods = map[string]func() *APIKeyAuth{
	"anthropic": anthropicAPIKeyAuth,
}

func newBuiltinAPIKeyAuth(providerID string) (*APIKeyAuth, bool) {
	if method, ok := builtinAPIKeyAuthMethods[providerID]; ok {
		return method(), true
	}
	name, ok := builtinAPIKeyNames()[providerID]
	if !ok {
		return nil, false
	}
	return EnvAPIKeyAuth(name, getAPIKeyEnvVars(providerID)...), true
}

// builtinAPIKeyNames mirrors each envApiKeyAuth display name; the variables
// come from the env-api-keys table.
var builtinAPIKeyNames = compat.OnceValue(func() map[string]string {
	return map[string]string{
		"openai": "OpenAI API key",
	}
})

// BuiltinProviderAuth returns a built-in provider's auth methods. The OAuth
// method is present when the provider's OAuth flow is ported.
func BuiltinProviderAuth(providerID string) (ProviderAuth, error) {
	apiKey, ok := builtinAPIKeyAuth(providerID)
	if !ok {
		return ProviderAuth{}, fmt.Errorf("no built-in auth for provider %q", providerID)
	}
	auth := ProviderAuth{APIKey: apiKey}
	if _, ok := builtinOAuthNames[providerID]; ok {
		auth.OAuth, _ = OAuthProviderAuth(providerID)
	}
	return auth, nil
}

type authFileReload struct {
	cancel   context.CancelFunc
	done     chan struct{}
	readers  int
	creds    *authStorageData
	revision fileRevision
	err      error
}

type authReadState struct {
	mu       sync.Mutex
	revision fileRevision
	creds    *authStorageData
	reload   *authFileReload
}

// Pi retains only the first auth path's read state for the process. Stores for other paths own independent states; they do not replace or expand this cache.
var sharedAuthFileReadState struct {
	sync.Mutex
	path  string
	state *authReadState
}

func authReadStateForPath(path string) *authReadState {
	sharedAuthFileReadState.Lock()
	defer sharedAuthFileReadState.Unlock()
	if sharedAuthFileReadState.state != nil && sharedAuthFileReadState.path == path {
		return sharedAuthFileReadState.state
	}
	state := &authReadState{creds: newAuthStorageData(nil)}
	if sharedAuthFileReadState.state == nil {
		sharedAuthFileReadState.path = path
		sharedAuthFileReadState.state = state
	}
	return state
}

// fileRevisionOf is authFileRevision. Tests wrap it to observe where reads stat.
var fileRevisionOf = authFileRevision

func (a *AuthStorage) reloadInitialSnapshot() {
	state := a.read
	state.mu.Lock()
	defer state.mu.Unlock()
	if revision, ok := authFileRevision(a.path); ok && revision == state.revision {
		return
	}
	// Pi's constructor calls reload, which preserves the previous snapshot on lock/read/parse failure.
	var creds *authStorageData
	var revision fileRevision
	if err := a.withFileLock(context.Background(), false, func(_ *pilock.Lock) error {
		var err error
		creds, err = a.loadLocked()
		revision, _ = authFileRevision(a.path)
		return err
	}); err == nil {
		state.creds, state.revision = creds, revision
	}
}

// readCredentialData mirrors readLatestData's unsignalled failure fallback. Legacy synchronous Load/Get callers retain their error-returning contract.
func (a *AuthStorage) readCredentialData(ctx context.Context) (*authStorageData, error) {
	creds, err := a.readLatest(ctx)
	if err != nil && ctx.Done() == nil {
		a.read.mu.Lock()
		creds = a.read.creds
		a.read.mu.Unlock()
		return creds, nil
	}
	return creds, err
}

// readLatest shares a reload without lending any one reader's cancellation to the other readers. The state owns the worker until it releases its file lock and publishes completion. Its last departing reader cancels unneeded work.
// Within an operation that carries a file-read snapshot (WithFileReadSnapshot), a read answers from the published credentials without a stat while they are still the version the operation last statted.
func (a *AuthStorage) readLatest(ctx context.Context) (*authStorageData, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	state := a.read
	if snapshot := fileReadSnapshotOf(ctx); snapshot != nil {
		published := func() (fileRevision, *authStorageData) { return state.revision, state.creds }
		return readHeld(ctx, &snapshot.auth, state, &state.mu, published, a.readLatestFile, (*authStorageData).runsNoCommands, context.Cause)
	}
	creds, _, err := a.readLatestFile(ctx)
	return creds, err
}

// readLatestFile is readLatest's stat and shared reload. It also returns the revision the credentials were read at: the stat's, or the reload's.
func (a *AuthStorage) readLatestFile(ctx context.Context) (*authStorageData, fileRevision, error) {
	state := a.read
	// The stat runs before the lock: the read takes effect at its stat, inside its own call window, and concurrent readers do not queue behind each other's syscalls. A stale stat can only start an extra reload.
	revision, ok := fileRevisionOf(a.path)
	state.mu.Lock()
	if ok && revision == state.revision {
		creds := state.creds
		state.mu.Unlock()
		return creds, revision, nil
	}
	reload := state.reload
	if reload == nil {
		workCtx, cancel := context.WithCancel(compat.WithoutCancel(ctx))
		reload = &authFileReload{cancel: cancel, done: make(chan struct{})}
		state.reload = reload
		go a.reloadFromStorage(workCtx, reload)
	}
	reload.readers++
	state.mu.Unlock()
	defer func() {
		state.mu.Lock()
		reload.readers--
		if reload.readers == 0 && state.reload == reload {
			state.reload = nil
			reload.cancel()
		}
		state.mu.Unlock()
	}()

	select {
	case <-ctx.Done():
		return nil, fileRevision{}, context.Cause(ctx)
	case <-reload.done:
		return reload.creds, reload.revision, reload.err
	}
}

func (a *AuthStorage) reloadFromStorage(ctx context.Context, reload *authFileReload) {
	state := a.read
	reload.err = a.withFileLock(ctx, true, func(lock *pilock.Lock) error {
		creds, err := a.loadLocked()
		if err != nil {
			return err
		}
		if err := lock.Check(); err != nil {
			return err
		}
		revision, _ := fileRevisionOf(a.path)
		state.mu.Lock()
		if state.reload == reload {
			state.creds = creds
			state.revision = revision
		}
		state.mu.Unlock()
		reload.creds, reload.revision = creds, revision
		return nil
	})
	state.mu.Lock()
	if state.reload == reload {
		state.reload = nil
	}
	close(reload.done)
	state.mu.Unlock()
	reload.cancel()
}

// fileReadSnapshot is one model operation's view of auth.json and models-store.json: the revision the operation last statted for each.
//
// Pi stats auth.json on every credential read, but an availability pass or a catalog restore with no extension provider makes all of its reads in
// one macrotask: nothing else in the process runs between them and no I/O completes during them, so an outside write lands before all of them or
// after all of them as far as any observer can tell. An operation therefore stats once. Its later reads answer from the published data while that
// data is still the version the operation statted; once a write in this process (Modify, Delete, Write) or a reload by another reader replaces it,
// the next read stats again. A read whose stored credentials contain a "!command" key runs that command, which can rewrite the files, so such a
// view is not reused: its reads stat as they do outside an operation.
type fileReadSnapshot struct {
	auth, models heldFile
	// onCaller marks an operation whose stores are this package's own (WithFileReadSnapshotOnCaller).
	onCaller bool
}

type fileReadSnapshotKey struct{}

// heldFile is the revision an operation last statted for one file. Its token admits one stat at a time, so concurrent first reads share one stat.
type heldFile struct {
	token chan struct{}
	held  atomic.Pointer[heldRevision]
}

// heldRevision is the read state a stat was published to and the revision it saw. The zero revision makes every read of that state stat.
type heldRevision struct {
	state    any
	revision fileRevision
}

// WithFileReadSnapshot starts one model operation's file-read snapshot: its auth.json and models-store.json reads stat once while no write
// replaces what they read. An operation that runs extension code between its reads does not see a rewrite of the files that this code makes on
// disk until its next operation (D628); a write through the stores ends the view at once.
func WithFileReadSnapshot(ctx context.Context) context.Context {
	return withFileReadSnapshot(ctx, false)
}

// WithFileReadSnapshotOnCaller is WithFileReadSnapshot for an operation whose credential and models stores are this package's own (the file and
// in-memory ones): an offline one does no I/O but reads of their one view, so its providers may run one after another on the caller
// (ProvidersRunOnCaller). A caller-supplied store reads with the caller's code, which can wait on anything; Pi races each provider's refresh and
// check with the caller's signal (models.ts:586,605,684), so an operation over one keeps a goroutine per provider and settles when the caller
// cancels while its reads finish on their own.
func WithFileReadSnapshotOnCaller(ctx context.Context) context.Context {
	return withFileReadSnapshot(ctx, true)
}

func withFileReadSnapshot(ctx context.Context, onCaller bool) context.Context {
	return context.WithValue(ctx, fileReadSnapshotKey{}, &fileReadSnapshot{
		auth:     heldFile{token: make(chan struct{}, 1)},
		models:   heldFile{token: make(chan struct{}, 1)},
		onCaller: onCaller,
	})
}

// ProvidersRunOnCaller reports whether ctx belongs to an operation that carries a file-read snapshot over this package's own stores
// (WithFileReadSnapshotOnCaller), and so runs no extension code and reads no caller-supplied store.
func ProvidersRunOnCaller(ctx context.Context) bool {
	snapshot := fileReadSnapshotOf(ctx)
	return snapshot != nil && snapshot.onCaller
}

func fileReadSnapshotOf(ctx context.Context) *fileReadSnapshot {
	snapshot, _ := ctx.Value(fileReadSnapshotKey{}).(*fileReadSnapshot)
	return snapshot
}

// runsNoCommands reports whether reading these credentials runs no "!command" key.
func (d *authStorageData) runsNoCommands() bool {
	if d == nil {
		return true
	}
	for _, credential := range d.values {
		if credential.Type == CredentialAPIKey && configvalue.IsCommandConfigValue(credential.Key) {
			return false
		}
	}
	return true
}

// modelsHoldable holds a models-store.json view only after a held auth.json view: a credential read that ran a command may have rewritten the store.
func (s *fileReadSnapshot) modelsHoldable([]storedModels) bool {
	held := s.auth.held.Load()
	return held != nil && held.revision != (fileRevision{})
}

// readHeld answers from state's published data when it is still the revision hold last statted for state, and otherwise reads through read
// (one stat and, when the file changed, the shared reload) under hold's token and holds the revision read returned.
func readHeld[T any](ctx context.Context, hold *heldFile, state any, mu *sync.Mutex, published func() (fileRevision, T), read func(context.Context) (T, fileRevision, error), holdable func(T) bool, cancelled func(context.Context) error) (T, error) {
	held := hold.held.Load()
	if held != nil && held.state == state {
		if held.revision == (fileRevision{}) {
			data, _, err := read(ctx)
			return data, err
		}
		if data, ok := publishedAt(mu, published, held.revision); ok {
			return data, nil
		}
	}
	select {
	case hold.token <- struct{}{}:
	case <-ctx.Done():
		var zero T
		return zero, cancelled(ctx)
	}
	defer func() { <-hold.token }()
	// Another reader may have statted while this one waited.
	if again := hold.held.Load(); again != held && again != nil && again.state == state && again.revision != (fileRevision{}) {
		if data, ok := publishedAt(mu, published, again.revision); ok {
			return data, nil
		}
	}
	data, revision, err := read(ctx)
	if err != nil {
		return data, err
	}
	if !holdable(data) {
		revision = fileRevision{}
	}
	hold.held.Store(&heldRevision{state: state, revision: revision})
	return data, nil
}

func publishedAt[T any](mu *sync.Mutex, published func() (fileRevision, T), revision fileRevision) (T, bool) {
	mu.Lock()
	current, data := published()
	mu.Unlock()
	return data, current == revision
}

// ModelAuth is request auth for a single model request. Mirrors upstream
// ModelAuth.
type ModelAuth struct {
	APIKey  string
	Headers ProviderHeaders
	BaseURL string
}

// AuthResult is the result of resolving auth for a provider or model.
type AuthResult struct {
	Auth ModelAuth
	// Env holds provider-scoped environment/config values resolved from the
	// credential and ambient context.
	Env map[string]string
	// Source is a status label such as "OPENAI_API_KEY" or "OAuth".
	Source string
	// SourcePresent preserves an explicitly empty source received over JSON.
	SourcePresent bool `json:"-"`
}

func (r *AuthResult) UnmarshalJSON(data []byte) error {
	type plain AuthResult
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	_, decoded.SourcePresent = fields["source"]
	*r = AuthResult(decoded)
	return nil
}

// AuthCheck reports that auth is configured without resolving it.
type AuthCheck struct {
	Source string
	Type   CredentialType
}

// AuthCheckType is the credential type the check found, "oauth" or "api_key" (the provider selector compares it with the option's auth type).
func (c *AuthCheck) AuthCheckType() string { return string(c.Type) }

// AuthCheckSource is where the configured auth comes from, as the provider selector prints it.
func (c *AuthCheck) AuthCheckSource() string { return c.Source }

// AuthContext is environment access for auth resolution. Env reports a
// value only when it is set and not blank.
type AuthContext struct {
	Env        func(name string) (string, bool)
	FileExists func(path string) bool
}

// DefaultProviderAuthContext reads process environment variables and checks files on disk. It treats ECMAScript-trimmed empty values as absent without trimming nonblank values. Mirrors upstream defaultProviderAuthContext.
func DefaultProviderAuthContext() AuthContext {
	return AuthContext{
		Env: func(name string) (string, bool) {
			value, ok := os.LookupEnv(name)
			if !ok || trimJSWhitespace(value) == "" {
				return "", false
			}
			return value, true
		},
		FileExists: func(path string) bool {
			if strings.HasPrefix(path, "~") {
				home, err := os.UserHomeDir()
				if err != nil {
					return false
				}
				path = home + path[1:]
			}
			_, err := os.Stat(path)
			return err == nil
		},
	}
}

// APIKeyAuthInput is the input to APIKeyAuth.Check and APIKeyAuth.Resolve.
// Credential is the stored api_key credential, if any.
type APIKeyAuthInput struct {
	Ctx        AuthContext
	Credential *Credential
}

// APIKeyAuth resolves stored-key and ambient API-key auth. Check is an
// optional side-effect-free availability check; without it availability is
// checked by resolving. Resolve returns nil when auth is not configured.
type APIKeyAuth struct {
	Name string
	// Login performs provider-owned setup. Nil denotes ambient-only authentication.
	Login   func(context.Context, AuthInteraction) (Credential, error)
	Check   func(ctx context.Context, input APIKeyAuthInput) (*AuthCheck, error)
	Resolve func(ctx context.Context, input APIKeyAuthInput) (*AuthResult, error)
}

// AuthMethodName is the method's display name, which the provider selector searches (oauth-selector.ts:136 `provider.method?.name`).
func (a *APIKeyAuth) AuthMethodName() string { return a.Name }

// LoginOptions is app-supplied context for Models.Login.
type LoginOptions struct {
	// GetDeviceID returns the stable ID of this app installation, for example sent to OpenAI as its agent host ID.
	// Login flows call it only when they need it, so apps can create the ID on first use; it must return the same ID on
	// every later call. Nil means the app supplies none.
	GetDeviceID func() string
	// AgentName is the name this app introduces itself with during login, for example OpenAI's agent name hint and the Codex originator. Nil means the flow's own default; an empty name is kept as given (auth/types.ts:206-213).
	AgentName *string
}

// OAuthAuth refreshes stored OAuth credentials and derives request auth
// from them.
type OAuthAuth struct {
	Name           string
	IsSubscription bool
	LoginLabel     string
	Login          func(context.Context, AuthInteraction, LoginOptions) (Credential, error)
	Refresh        func(ctx context.Context, credential Credential) (Credential, error)
	ToAuth         func(credential Credential) (ModelAuth, error)
	// store is the D40 extension-owned credential store of the OAuth provider whose flow Login runs; a login through it saves there instead of the core credential store.
	store OAuthCredentialStore
}

// AuthMethodName is the method's display name, which the provider selector searches (oauth-selector.ts:136 `provider.method?.name`).
func (a *OAuthAuth) AuthMethodName() string { return a.Name }

// ProviderAuth lists the auth methods a provider supports.
type ProviderAuth struct {
	APIKey *APIKeyAuth
	OAuth  *OAuthAuth
}

// AuthResolutionOverrides mirrors upstream AuthResolutionOverrides.
type AuthResolutionOverrides struct {
	APIKey *string
	Env    map[string]string
	// MinOAuthValidityMs requires this much remaining OAuth-token validity;
	// nil keeps the default five-minute refresh window without enforcing it.
	MinOAuthValidityMs *float64
}

// ModelsErrorCode mirrors upstream ModelsErrorCode.
type ModelsErrorCode string

const (
	ModelsErrorModelSource     ModelsErrorCode = "model_source"
	ModelsErrorModelValidation ModelsErrorCode = "model_validation"
	ModelsErrorProvider        ModelsErrorCode = "provider"
	ModelsErrorStream          ModelsErrorCode = "stream"
	ModelsErrorAuth            ModelsErrorCode = "auth"
	ModelsErrorOAuth           ModelsErrorCode = "oauth"
)

// ModelsError is a coded model-collection failure. Its message carries the
// cause's detail because callers surface only the message.
type ModelsError struct {
	Code    ModelsErrorCode
	Message string
	Cause   error
}

// Name is the upstream `name` property.
func (*ModelsError) Name() string { return "ModelsError" }

// NewModelsError mirrors the upstream ModelsError constructor, including ECMAScript trimming of the cause detail.
func NewModelsError(code ModelsErrorCode, message string, cause error) *ModelsError {
	if cause != nil {
		if detail := trimJSWhitespace(FormatThrownValue(cause)); detail != "" && !strings.Contains(message, detail) {
			message = message + ": " + detail
		}
	}
	e := &ModelsError{Code: code, Message: message, Cause: cause}
	return e
}

func (e *ModelsError) Error() string { return e.Message }

func (e *ModelsError) Unwrap() error { return e.Cause }

const (
	defaultOAuthMinimumValidityMs = float64(5 * 60 * 1000)
	defaultOAuthRefreshTimeout    = 15 * time.Second
)

// ResolveProviderAuth resolves request auth for a provider. A stored
// credential owns the provider: ambient environment is consulted only when
// nothing is stored, with no fallback after a failed refresh or for a
// credential type without a matching handler. Mirrors upstream
// resolveProviderAuth.
func ResolveProviderAuth(ctx context.Context, providerID string, auth ProviderAuth, credentials CredentialStore, authContext AuthContext, overrides AuthResolutionOverrides) (*AuthResult, error) {
	return resolveProviderAuth(ctx, providerID, auth, credentials, authContext, overrides, startOAuthRefreshWork)
}

// resolveProviderAuth is ResolveProviderAuth with the starter of the stored-credential refresh its caller owns.
func resolveProviderAuth(ctx context.Context, providerID string, auth ProviderAuth, credentials CredentialStore, authContext AuthContext, overrides AuthResolutionOverrides, start oauthRefreshStarter) (*AuthResult, error) {
	if ctx.Err() != nil {
		// resolve.ts:53 signal.throwIfAborted() throws the signal's reason: "This operation was aborted" for a plain abort().
		return nil, AbortReason(ctx)
	}
	requestContext := authContext
	if overrides.Env != nil {
		requestContext = overlayEnvAuthContext(authContext, overrides.Env)
	}
	if overrides.APIKey != nil && auth.APIKey != nil {
		return resolveAPIKey(ctx, requestContext, auth.APIKey, providerID, &Credential{Type: CredentialAPIKey, Key: *overrides.APIKey, Env: overrides.Env})
	}
	stored, err := readProviderCredential(ctx, credentials, providerID)
	if err != nil {
		return nil, err
	}
	if stored != nil {
		if stored.Type == CredentialOAuth && auth.OAuth != nil {
			return resolveStoredOAuth(ctx, credentials, providerID, auth.OAuth, *stored, overrides.MinOAuthValidityMs, start)
		}
		if stored.Type == CredentialAPIKey && auth.APIKey != nil {
			credential := stored
			if overrides.Env != nil {
				merged := cloneCredential(*stored)
				if merged.Env == nil {
					merged.Env = map[string]string{}
				}
				maps.Copy(merged.Env, overrides.Env)
				credential = &merged
			}
			return resolveAPIKey(ctx, requestContext, auth.APIKey, providerID, credential)
		}
		return nil, nil
	}
	if auth.APIKey == nil {
		return nil, nil
	}
	return resolveAPIKey(ctx, requestContext, auth.APIKey, providerID, nil)
}

// CheckProviderAuth reports whether a provider's auth is configured without
// refreshing OAuth or running request-time work where a check exists.
// Mirrors upstream Models.checkAuth for a known provider.
func CheckProviderAuth(ctx context.Context, providerID string, auth ProviderAuth, credentials CredentialStore, authContext AuthContext) (*AuthCheck, error) {
	if ctx.Err() != nil {
		return nil, AbortReason(ctx)
	}
	credential, err := readProviderCredential(ctx, credentials, providerID)
	if err != nil {
		return nil, err
	}
	if credential != nil && credential.Type == CredentialOAuth {
		if auth.OAuth == nil {
			return nil, nil
		}
		return &AuthCheck{Source: "OAuth", Type: CredentialOAuth}, nil
	}
	if auth.APIKey == nil {
		return nil, nil
	}
	if auth.APIKey.Check != nil {
		input := APIKeyAuthInput{Ctx: authContext}
		if credential != nil && credential.Type == CredentialAPIKey {
			input.Credential = credential
		}
		check, err := auth.APIKey.Check(ctx, input)
		if err != nil {
			return nil, NewModelsError(ModelsErrorAuth, fmt.Sprintf("API key auth check failed for provider %s", providerID), err)
		}
		return check, nil
	}
	resolution, err := ResolveProviderAuth(ctx, providerID, auth, credentials, authContext, AuthResolutionOverrides{})
	if err != nil || resolution == nil {
		return nil, err
	}
	return &AuthCheck{Source: resolution.Source, Type: CredentialAPIKey}, nil
}

func overlayEnvAuthContext(base AuthContext, env map[string]string) AuthContext {
	return AuthContext{
		Env: func(name string) (string, bool) {
			if value := env[name]; value != "" {
				return value, true
			}
			return base.Env(name)
		},
		FileExists: base.FileExists,
	}
}

// resolveStoredOAuth refreshes with double-checked locking: a token with less
// than the minimum validity remaining locks, re-checks expiry under the lock,
// refreshes once, and persists the rotated credential before release.
func resolveStoredOAuth(ctx context.Context, credentials CredentialStore, providerID string, oauth *OAuthAuth, stored Credential, minOAuthValidityMs *float64, start oauthRefreshStarter) (*AuthResult, error) {
	credential, err := refreshStoredOAuth(ctx, credentials, providerID, oauth, stored, minOAuthValidityMs, start)
	if err != nil || credential == nil {
		return nil, err
	}
	auth, err := oauth.ToAuth(*credential)
	if err != nil {
		return nil, NewModelsError(ModelsErrorOAuth, fmt.Sprintf("OAuth auth derivation failed for %s", providerID), err)
	}
	return &AuthResult{Auth: auth, Source: "OAuth"}, nil
}

// refreshStoredOAuth is resolveStoredOAuth's refresh step: it returns the credential to derive auth from, refreshed under the store's lock when it expires within the minimum validity, or nil when the credential was removed or replaced by a non-OAuth one meanwhile.
func refreshStoredOAuth(ctx context.Context, credentials CredentialStore, providerID string, oauth *OAuthAuth, stored Credential, minOAuthValidityMs *float64, start oauthRefreshStarter) (*Credential, error) {
	minimumValidityMs := defaultOAuthMinimumValidityMs
	if minOAuthValidityMs != nil {
		minimumValidityMs = math.Max(minimumValidityMs, *minOAuthValidityMs)
	}
	expiresSoon := func(credential Credential) bool {
		return float64(nowMillis())+minimumValidityMs >= credential.ExpiresMillis()
	}
	credential := stored
	if expiresSoon(credential) {
		// Optimistic check said expired; the authoritative check runs under the lock.
		post, err := refreshStoredOAuthCredential(ctx, credentials, providerID, oauth, expiresSoon, start)
		if err != nil {
			return nil, err
		}
		if post == nil || post.Type != CredentialOAuth {
			return nil, nil
		}
		credential = *post
		// The default window triggers a refresh without imposing a provider
		// contract. Explicit callers (bearer-token export) require the
		// requested minimum after the refresh.
		if minOAuthValidityMs != nil && expiresSoon(credential) {
			return nil, NewModelsError(ModelsErrorOAuth, fmt.Sprintf("OAuth refresh returned a token that expires too soon for %s", providerID), nil)
		}
	}
	return &credential, nil
}

// oauthRefreshWork owns the stored-credential refreshes that outlive a cancelled caller and belong to no Models collection. Each is bounded by the store's lock and the fifteen-second refresh timeout.
var oauthRefreshWork sync.WaitGroup

// oauthRefreshStarter starts a stored-credential refresh that outlives a cancelled caller, and reports false when its owner admits no more work. A Models
// collection supplies its own owned work, so draining it joins the credential write a cancelled caller leaves behind; the rest start it on oauthRefreshWork.
type oauthRefreshStarter func(run func()) bool

func startOAuthRefreshWork(run func()) bool {
	compat.Go(&oauthRefreshWork, run)
	return true
}

// refreshStoredOAuthCredential refreshes a stored OAuth credential under the credential store's lock and persists the result before the lock is released. needsRefresh is re-checked under the lock, so concurrent callers and processes refresh once.
// ctx cancels only the wait for the lock. Once a refresh starts, the provider may already have rotated the refresh token, so the refresh and its persistence ignore ctx and are bounded only by the fifteen-second timeout; otherwise a cancelled caller could discard the only valid refresh token. Upstream's callers race the promise with their signal; this call does that itself, so a cancelled caller returns the signal reason ([AbortReason]) while the refresh finishes and persists in the background. It returns nil when the credential was removed or replaced by a non-OAuth one meanwhile.
// upstream: packages/ai/src/auth/resolve.ts:refreshStoredOAuthCredential
func refreshStoredOAuthCredential(ctx context.Context, credentials CredentialStore, providerID string, oauth *OAuthAuth, needsRefresh func(Credential) bool, start oauthRefreshStarter) (*Credential, error) {
	if err := ctx.Err(); err != nil {
		return nil, AbortReason(ctx)
	}
	type outcome struct {
		credential *Credential
		err        error
	}
	done := make(chan outcome, 1)
	if !start(func() {
		credential, err := refreshStoredOAuthLocked(ctx, credentials, providerID, oauth, needsRefresh)
		done <- outcome{credential, err}
	}) {
		return nil, errModelsDraining
	}
	select {
	case result := <-done:
		return result.credential, result.err
	case <-ctx.Done():
		return nil, AbortReason(ctx)
	}
}

func refreshStoredOAuthLocked(ctx context.Context, credentials CredentialStore, providerID string, oauth *OAuthAuth, needsRefresh func(Credential) bool) (*Credential, error) {
	post, err := ModifyCredentialDetached(ctx, credentials, providerID, func(current *Credential) (*Credential, error) {
		if current == nil || current.Type != CredentialOAuth || !needsRefresh(*current) {
			return nil, nil // logged out meanwhile, or another process or request refreshed
		}
		refreshed, err := refreshOAuthWithTimeout(ctx, oauth, *current)
		if err != nil {
			return nil, NewModelsError(ModelsErrorOAuth, fmt.Sprintf("OAuth refresh failed for %s", providerID), err)
		}
		return &refreshed, nil
	})
	if err != nil {
		if _, ok := compat.AsType[*ModelsError](err); ok {
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, AbortReason(ctx)
		}
		return nil, NewModelsError(ModelsErrorAuth, fmt.Sprintf("Credential store modify failed for %s", providerID), err)
	}
	if post == nil || post.Type != CredentialOAuth {
		return nil, nil
	}
	return post, nil
}

// RefreshStoredOAuth is [refreshStoredOAuthCredential] for a provider whose OAuth refresh is not an [OAuthAuth] of a Models provider: refreshes the stored OAuth credential under the store's lock when needsRefresh still holds, and persists the result, with the caller's cancellation ending only the wait for the lock. It returns nil when the credential was removed or replaced by a non-OAuth one meanwhile.
// upstream: packages/ai/src/auth/resolve.ts:refreshStoredOAuthCredential
func RefreshStoredOAuth(ctx context.Context, credentials CredentialStore, providerID string, oauth *OAuthAuth, needsRefresh func(Credential) bool) (*Credential, error) {
	return refreshStoredOAuthCredential(ctx, credentials, providerID, oauth, needsRefresh, startOAuthRefreshWork)
}

// ModifyCredentialDetached is credentials.Modify for a transaction that may rotate a single-use token: ctx cancels only the wait for the store's lock. Once fn starts, a cancelled ctx neither stops fn's store write nor discards its result, so the rotated token is persisted; fn itself must not use ctx for the provider request, which is bounded by [RefreshOAuthDetached]. A ctx that ended before fn started returns [AbortReason]. A caller that returns when ctx ends owns running the transaction to its end, as refreshStoredOAuthCredential's goroutine does.
// upstream: packages/ai/src/auth/resolve.ts:refreshStoredOAuthCredential (modify under the store's lock; the refresh signal is AbortSignal.timeout only)
func ModifyCredentialDetached(ctx context.Context, credentials CredentialStore, providerID string, fn func(current *Credential) (*Credential, error)) (*Credential, error) {
	lockWait, cancelLockWait := context.WithCancelCause(compat.WithoutCancel(ctx))
	defer cancelLockWait(nil)
	stopLockWait := compat.AfterFunc(ctx, func() { cancelLockWait(context.Cause(ctx)) })
	defer stopLockWait()
	return credentials.Modify(lockWait, providerID, func(current *Credential) (*Credential, error) {
		stopLockWait()
		if err := ctx.Err(); err != nil {
			return nil, AbortReason(ctx)
		}
		return fn(current)
	})
}

// RefreshOAuthDetached refreshes credential with a signal bounded only by the fifteen-second refresh timeout: ctx's cancellation does not reach the provider, because the request may already have spent the single-use refresh token.
func RefreshOAuthDetached(ctx context.Context, oauth *OAuthAuth, credential Credential) (Credential, error) {
	return refreshOAuthWithTimeout(ctx, oauth, credential)
}

// refreshOAuthWithTimeout refreshes with a signal bounded only by the fifteen-second timeout, which stays live through refresh settlement and GC: ctx's cancellation does not reach the provider.
// upstream: packages/ai/src/auth/resolve.ts:refreshStoredOAuthCredential (AbortSignal.timeout(DEFAULT_OAUTH_REFRESH_TIMEOUT_MS))
func refreshOAuthWithTimeout(ctx context.Context, oauth *OAuthAuth, credential Credential) (Credential, error) {
	return oauth.Refresh(DetachedRefreshContext(ctx), credential)
}

// DetachedRefreshContext is the signal of a stored-credential refresh: bounded only by the fifteen-second timeout, which stays live through refresh settlement and GC, and marked with [WithOAuthRefreshTimeout]. ctx's cancellation and values do not reach it.
func DetachedRefreshContext(ctx context.Context) context.Context {
	refreshCtx, cancel := context.WithTimeout(compat.WithoutCancel(ctx), defaultOAuthRefreshTimeout)
	compat.
		// Cleanup follows the timeout; refresh return and Context-wrapper collection are not cancellation events.
		AfterFunc(refreshCtx, cancel)
	return WithOAuthRefreshTimeout(refreshCtx, defaultOAuthRefreshTimeout)
}

type oauthRefreshTimeoutKey struct{}

// WithOAuthRefreshTimeout marks the context of a provider refresh whose signal Pi builds as AbortSignal.timeout(timeout): the caller's cancellation does not reach it (auth/resolve.ts:refreshStoredOAuthCredential). A provider that hands its callback a signal, such as an extension bridge, reads the timeout with OAuthRefreshTimeout.
func WithOAuthRefreshTimeout(ctx context.Context, timeout time.Duration) context.Context {
	return context.WithValue(ctx, oauthRefreshTimeoutKey{}, timeout)
}

// OAuthRefreshTimeout returns the timeout that alone bounds the refresh signal, or ok false when the refresh signal is a caller's cancellation.
func OAuthRefreshTimeout(ctx context.Context) (timeout time.Duration, ok bool) {
	timeout, ok = ctx.Value(oauthRefreshTimeoutKey{}).(time.Duration)
	return timeout, ok
}

func resolveAPIKey(ctx context.Context, authContext AuthContext, apiKey *APIKeyAuth, providerID string, credential *Credential) (*AuthResult, error) {
	result, err := apiKey.Resolve(ctx, APIKeyAuthInput{Ctx: authContext, Credential: credential})
	if err != nil {
		return nil, NewModelsError(ModelsErrorAuth, fmt.Sprintf("API key auth failed for provider %s", providerID), err)
	}
	return result, nil
}

func readProviderCredential(ctx context.Context, credentials CredentialStore, providerID string) (*Credential, error) {
	credential, err := credentials.Read(ctx, providerID)
	if err != nil {
		return nil, NewModelsError(ModelsErrorAuth, fmt.Sprintf("Credential store read failed for %s", providerID), err)
	}
	return credential, nil
}

// MergeProviderHeaders overlays override onto base, replacing headers
// case-insensitively. Mirrors upstream mergeHeaders in models.ts.
func MergeProviderHeaders(base, override ProviderHeaders) ProviderHeaders {
	if base == nil && override == nil {
		return nil
	}
	merged := make(ProviderHeaders, len(base)+len(override))
	maps.Copy(merged, base)
	for name, value := range override {
		lowerName := jsstring.ToLower(name)
		for existing := range merged {
			if jsstring.ToLower(existing) == lowerName {
				delete(merged, existing)
			}
		}
		merged[name] = value
	}
	return merged
}

// CredentialInfo is non-secret credential metadata for account/status
// enumeration. Mirrors upstream CredentialInfo.
type CredentialInfo struct {
	ProviderID string
	Type       CredentialType
}

// CredentialStore is app-owned credential storage keyed by provider id.
// Modify serializes OAuth refreshes as read-modify-write operations; Delete
// removes a provider's credential for logout. Both honor the operation context.
type CredentialStore interface {
	// Read returns the stored credential, possibly expired, or nil when none
	// is stored. API-key values are resolved as configuration values.
	Read(ctx context.Context, providerID string) (*Credential, error)
	// List returns stored credential metadata in ECMAScript object-key order without resolving values.
	List(ctx context.Context) ([]CredentialInfo, error)
	// Modify runs fn with the current raw credential under the store's
	// lock. A nil result leaves the entry unchanged. It returns the
	// post-write credential.
	Modify(ctx context.Context, providerID string, fn func(current *Credential) (*Credential, error)) (*Credential, error)
	// Delete removes the stored credential, doing nothing if it is absent.
	Delete(ctx context.Context, providerID string) error
}

// resolveStoredCredential mirrors upstream AuthStorage.read: an API-key
// credential's key is resolved as a configuration value against its env.
func resolveStoredCredential(credential Credential) *Credential {
	out := cloneCredential(credential)
	if out.Type == CredentialAPIKey && out.Key != "" {
		out.Key = configvalue.Resolve(out.Key, out.Env)
	}
	return &out
}

// cloneCredential isolates all mutable provider metadata from callers and uncommitted mutations.
func cloneCredential(credential Credential) Credential {
	credential.Extra = cloneCredentialExtra(credential.Extra)
	credential.Env = maps.Clone(credential.Env)
	credential.AvailableModelIDs = slices.Clone(credential.AvailableModelIDs)
	credential.AvailableClassifierModelIDs = slices.Clone(credential.AvailableClassifierModelIDs)
	credential.GatewayConfig = slices.Clone(credential.GatewayConfig)
	credential.opaque = slices.Clone(credential.opaque)
	return credential
}

// authStorageData retains JSON object order through mutations, persistence, and credential enumeration. Integer-index keys precede other keys, as with Object.entries. The shared JSON codec keeps lone UTF-16 provider IDs distinct from replacement characters in both lookup and persistence.
type authStorageData struct {
	values map[string]Credential
	order  []string
	// root is the JSON kind of the file's top-level value. auth-storage.ts keeps whatever JSON.parse returns: a null root makes every operation throw,
	// an array reads and lists as an object keyed by index and is rewritten as an array by a delete, and another scalar reads as an empty object and is rewritten as itself by a delete.
	root authRootKind
	// arrayLen is the element count of an array root, which a delete keeps (a deleted element serializes as null).
	arrayLen int
	// scalar is the canonical JSON of a scalar root.
	scalar []byte
}

type authRootKind int

const (
	authRootObject authRootKind = iota
	authRootNull
	authRootArray
	authRootScalar
)

// errAuthNullRead and errAuthNullEntries are V8's TypeErrors for `null[provider]` and for Object.entries or delete on null.
func errAuthNullRead(providerID string) error {
	return fmt.Errorf("Cannot read properties of null (reading '%s')", providerID)
}

var errAuthNullEntries = errors.New("Cannot convert undefined or null to object")

func newAuthStorageData(values map[string]Credential) *authStorageData {
	data := &authStorageData{values: make(map[string]Credential, len(values))}
	// A Go map has no insertion order; sort only the unordered constructor input. Subsequent mutations retain their insertion order.
	for _, key := range slices.Sorted(maps.Keys(values)) {
		data.set(key, cloneCredential(values[key]))
	}
	return data
}

func (data *authStorageData) set(providerID string, credential Credential) {
	// {...currentData, [provider]: next} is an object whatever the file held.
	data.root, data.arrayLen, data.scalar = authRootObject, 0, nil
	if _, exists := data.values[providerID]; !exists {
		data.order = javascriptObjectKeyOrder(append(data.order, providerID))
	}
	data.values[providerID] = credential
}

func (data *authStorageData) delete(providerID string) {
	delete(data.values, providerID)
	data.order = slices.DeleteFunc(data.order, func(key string) bool { return key == providerID })
}

// infos lists provider ids and types like Object.entries(data).map(([providerId, credential]) => ({ providerId, type: credential.type })), which throws on a null entry.
func (data *authStorageData) infos() ([]CredentialInfo, error) {
	if data.root == authRootNull {
		return nil, errAuthNullEntries
	}
	infos := make([]CredentialInfo, 0, len(data.order))
	for _, providerID := range data.order {
		credential := data.values[providerID]
		if string(credential.opaque) == "null" {
			return nil, errors.New("Cannot read properties of null (reading 'type')")
		}
		infos = append(infos, CredentialInfo{ProviderID: providerID, Type: credential.Type})
	}
	return infos, nil
}

func (data *authStorageData) MarshalJSON() ([]byte, error) {
	if data.root == authRootScalar {
		return slices.Clone(data.scalar), nil
	}
	if data.root == authRootArray {
		var out bytes.Buffer
		out.WriteByte('[')
		{
			port120N1 := data.arrayLen
			for port120I2 := port120N1; port120I2 > 0; port120I2-- {
				i := port120N1 - port120I2
				if i > 0 {
					out.WriteByte(',')
				}
				value := []byte("null")
				if credential, ok := data.values[strconv.Itoa(i)]; ok {
					var err error
					if value, err = sdkjson.Marshal(credential); err != nil {
						return nil, err
					}
				}
				out.Write(value)
			}
		}

		out.WriteByte(']')
		return out.Bytes(), nil
	}
	var out bytes.Buffer
	out.WriteByte('{')
	for i, providerID := range data.order {
		if i > 0 {
			out.WriteByte(',')
		}
		key, err := sdkjson.Marshal(providerID)
		if err != nil {
			return nil, err
		}
		value, err := sdkjson.Marshal(data.values[providerID])
		if err != nil {
			return nil, err
		}
		out.Write(key)
		out.WriteByte(':')
		out.Write(value)
	}
	out.WriteByte('}')
	return out.Bytes(), nil
}

// authStorageObjectKeys reads the first insertion position of each key from a validated JSON object. JSON.parse replaces duplicate values without moving their keys.
func authStorageObjectKeys(raw []byte) ([]string, error) {
	decoder := sdkjson.NewDecoder(bytes.NewReader(raw))
	if _, err := decoder.Token(); err != nil {
		return nil, err
	}
	var keys []string
	seen := make(map[string]bool)
	for decoder.More() {
		token, err := decoder.Token()
		if err != nil {
			return nil, err
		}
		key, ok := token.(string)
		if !ok {
			return nil, errors.New("auth object key is not a string")
		}
		if !seen[key] {
			seen[key] = true
			keys = append(keys, key)
		}
		var value sdkjson.RawMessage
		if err := decoder.Decode(&value); err != nil {
			return nil, err
		}
	}
	return javascriptObjectKeyOrder(keys), nil
}

// Read implements CredentialStore. Concurrent readers share a reload; canceling one reader leaves the others running. A read without a cancellable context falls back to the last valid snapshot on reload failure.
func (a *AuthStorage) Read(ctx context.Context, providerID string) (*Credential, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	credentials, err := a.readCredentialData(ctx)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if credentials.root == authRootNull {
		return nil, errAuthNullRead(providerID)
	}
	credential, ok := credentials.values[providerID]
	if !ok {
		return nil, nil
	}
	return resolveStoredCredential(credential), nil
}

// List implements CredentialStore in ECMAScript object-key order without resolving configured key values. It shares Read's reload, cancellation, and unsignalled fallback behavior.
func (a *AuthStorage) List(ctx context.Context) ([]CredentialInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	credentials, err := a.readCredentialData(ctx)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return credentials.infos()
}

// Modify implements CredentialStore under the auth.json file lock. A caller waiting for process-local ownership can cancel without waiting for the active callback.
func (a *AuthStorage) Modify(ctx context.Context, providerID string, fn func(current *Credential) (*Credential, error)) (*Credential, error) {
	if err := ctx.Err(); err != nil {
		return nil, context.Cause(ctx)
	}
	if err := a.mu.LockContext(ctx); err != nil {
		return nil, err
	}
	defer a.mu.Unlock()
	var result, held, written *Credential
	err := a.withFileLock(ctx, true, func(lock *pilock.Lock) error {
		// The lock's context carries a heartbeat compromise as its cause, which withLockAsync's throwIfCompromised throws before the caller's abort (auth-storage.ts:168-172,180-184).
		ctx := lock.Context()
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		credentials, err := a.loadLocked()
		if err != nil {
			return err
		}
		if credentials.root == authRootNull {
			return errAuthNullRead(providerID)
		}
		var current *Credential
		if credential, ok := credentials.values[providerID]; ok {
			current = compat.Ptr(cloneCredential(credential))
		}
		next, err := fn(current)
		if err != nil {
			return err
		}
		// A compromise the heartbeat already reported is thrown as withLockAsync's throwIfCompromised throws it (auth-storage.ts:180-184): nothing is written.
		if err := heartbeatCompromise(ctx); err != nil {
			return err
		}
		if next != nil && lockCompromised(lock) {
			// The lock was taken over while fn ran and the heartbeat has not reported it yet (a refresh outlasting the sync lock's 10 s staleness window, which Pi
			// writes through): fn's credential may be the only copy of a single-use refresh token, so it is not dropped. It is written below under a lock of its
			// own, without the stale read it was computed from.
			held = compat.Ptr(cloneCredential(*next))
			return nil
		}
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		if next == nil {
			a.read.mu.Lock()
			a.read.creds = credentials
			a.read.revision, _ = authFileRevision(a.path)
			a.read.mu.Unlock()
			result = current
			return nil
		}
		credentials.set(providerID, cloneCredential(*next))
		if err := a.writeLocked(credentials, lock); err != nil {
			return err
		}
		result = compat.Ptr(cloneCredential(*next))
		written = result
		return nil
	})
	if err != nil || held == nil {
		if err == nil && written != nil && written.Type == CredentialAPIKey && written.Key != "" {
			configvalue.ClearCacheEntry(written.Key)
		}
		return result, err
	}
	// Persist that provider's entry alone into whatever auth.json holds now, so what the other holder wrote in the meantime stays.
	err = a.withFileLock(compat.WithoutCancel(ctx), true, func(lock *pilock.Lock) error {
		credentials, err := a.loadLocked()
		if err != nil {
			return err
		}
		if credentials.root == authRootNull {
			return errAuthNullRead(providerID)
		}
		credentials.set(providerID, cloneCredential(*held))
		return a.writeLocked(credentials, lock)
	})
	if err != nil {
		return nil, err
	}
	if held.Type == CredentialAPIKey && held.Key != "" {
		configvalue.ClearCacheEntry(held.Key)
	}
	return held, nil
}

// heartbeatCompromise is the compromise the lock's heartbeat reported through ctx, the context of the lock, or nil when it has reported none.
func heartbeatCompromise(ctx context.Context) error {
	if ctx.Err() == nil {
		return nil
	}
	cause := context.Cause(ctx)
	if _, ok := compat.AsType[*pilock.CompromisedError](cause); ok {
		return cause
	}
	return nil
}

// lockCompromised reports whether lock was removed or replaced by another process, as opposed to ended by its caller's cancellation.
func lockCompromised(lock *pilock.Lock) bool {
	var compromised *pilock.CompromisedError
	return errors.As(lock.Compromised(), &compromised)
}

// InMemoryAuthStorage is a process-local CredentialStore. Mirrors upstream
// AuthStorage.inMemory; it is a separate type because AuthStorage is bound to
// its auth.json path.
type InMemoryAuthStorage struct {
	mu          sync.Mutex
	pending     []memoryAuthOperation
	credentials *authStorageData // Accessed only by the active queued operation.
}

type memoryAuthOperation struct {
	ctx    context.Context
	run    func() error
	result chan error
}

// withLockAsync preserves the whole-store Promise chain independently of each caller's cancellation. The worker owns canceled callbacks through settlement; queued callbacks check cancellation before running.
// upstream: packages/coding-agent/src/core/auth-storage.ts:InMemoryAuthStorageBackend
func (s *InMemoryAuthStorage) withLockAsync(ctx context.Context, run func() error) error {
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	result := make(chan error, 1)
	s.mu.Lock()
	s.pending = append(s.pending, memoryAuthOperation{ctx: ctx, run: run, result: result})
	if len(s.pending) == 1 {
		go s.runPending()
	}
	s.mu.Unlock()
	select {
	case err := <-result:
		return err
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

func (s *InMemoryAuthStorage) runPending() {
	for {
		s.mu.Lock()
		op := s.pending[0]
		s.mu.Unlock()
		err := context.Cause(op.ctx)
		if err == nil {
			err = op.run()
		}
		// The buffered result observes settlement even when cancellation has released the caller.
		op.result <- err
		s.mu.Lock()
		s.pending[0] = memoryAuthOperation{}
		s.pending = s.pending[1:]
		if len(s.pending) == 0 {
			s.pending = nil
			s.mu.Unlock()
			return
		}
		s.mu.Unlock()
	}
}

// NewInMemoryAuthStorage returns a store seeded with a copy of data. Seed keys use lexical order because Go maps have no insertion order; later writes retain their insertion order.
func NewInMemoryAuthStorage(data map[string]Credential) *InMemoryAuthStorage {
	return &InMemoryAuthStorage{credentials: newAuthStorageData(data)}
}

// Read returns an isolated credential snapshot after preceding store operations settle. Cancellation releases the caller without bypassing an active mutation.
func (s *InMemoryAuthStorage) Read(ctx context.Context, providerID string) (*Credential, error) {
	var credential *Credential
	if err := s.withLockAsync(ctx, func() error {
		if current, ok := s.credentials.values[providerID]; ok {
			credential = compat.Ptr(cloneCredential(current))
		}
		return nil
	}); err != nil {
		return nil, err
	}
	if credential == nil {
		return nil, nil
	}
	return resolveStoredCredential(*credential), nil
}

// List implements CredentialStore after preceding store operations settle.
func (s *InMemoryAuthStorage) List(ctx context.Context) ([]CredentialInfo, error) {
	var infos []CredentialInfo
	if err := s.withLockAsync(ctx, func() (err error) {
		infos, err = s.credentials.infos()
		return err
	}); err != nil {
		return nil, err
	}
	return infos, nil
}

// Modify serializes callbacks across providers with isolated input and result snapshots. Cancellation releases the caller immediately, but an active callback keeps its queue position until settlement and cannot commit a canceled write.
func (s *InMemoryAuthStorage) Modify(ctx context.Context, providerID string, fn func(current *Credential) (*Credential, error)) (*Credential, error) {
	var result, written *Credential
	if err := s.withLockAsync(ctx, func() error {
		var current *Credential
		if credential, ok := s.credentials.values[providerID]; ok {
			current = compat.Ptr(cloneCredential(credential))
		}
		next, err := fn(current)
		if err != nil {
			return err
		}
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		if next == nil {
			result = current
			return nil
		}
		s.credentials.set(providerID, cloneCredential(*next))
		result = compat.Ptr(cloneCredential(*next))
		written = result
		return nil
	}); err != nil {
		return nil, err
	}
	if written != nil && written.Type == CredentialAPIKey && written.Key != "" {
		configvalue.ClearCacheEntry(written.Key)
	}
	return result, nil
}

// Delete removes a credential in the same cancellable queue as Modify.
func (s *InMemoryAuthStorage) Delete(ctx context.Context, providerID string) error {
	return s.withLockAsync(ctx, func() error {
		s.credentials.delete(providerID)
		return nil
	})
}

// ReadOnlyAuthStorage reads auth.json without creating it, its directory, or
// its lock, and never executes configured key commands. Mirrors upstream
// ReadOnlyAuthStorage.
type ReadOnlyAuthStorage struct {
	path string

	mu          sync.Mutex
	credentials *authStorageData
}

// NewReadOnlyAuthStorage returns a read-only view of the auth.json at path.
func NewReadOnlyAuthStorage(path string) *ReadOnlyAuthStorage {
	return &ReadOnlyAuthStorage{path: path}
}

func (s *ReadOnlyAuthStorage) load() (*authStorageData, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.credentials != nil {
		return s.credentials, nil
	}
	data, err := os.ReadFile(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		s.credentials = newAuthStorageData(nil)
		return s.credentials, nil
	}
	if err != nil {
		return nil, fmt.Errorf("Failed to read auth.json: %w", nodeerrno.FromPathError(err))
	}
	// Use the same lossless key decoder as writable storage before validating each credential.
	data = bytes.TrimPrefix(data, []byte("\uFEFF"))
	// auth-storage.ts load reports JSON.parse's SyntaxError with V8's message after "Failed to read auth.json: ".
	if err := jsonparse.Validate(data); err != nil {
		return nil, fmt.Errorf("Failed to read auth.json: %w", err)
	}
	var object map[string]sdkjson.RawMessage
	if err := sdkjson.Unmarshal(data, &object); err != nil {
		if _, ok := compat.AsType[*sdkjson.UnmarshalTypeError](err); ok {
			return nil, errors.New("Invalid auth.json: expected an object")
		}
		return nil, fmt.Errorf("Failed to read auth.json: %w", err)
	}
	if object == nil {
		return nil, errors.New("Invalid auth.json: expected an object")
	}
	order, err := authStorageObjectKeys(data)
	if err != nil {
		return nil, fmt.Errorf("Failed to read auth.json: %w", err)
	}
	credentials := &authStorageData{values: make(map[string]Credential, len(object)), order: order}
	for _, providerID := range order {
		credential, ok := readOnlyCredential(object[providerID])
		if !ok {
			return nil, fmt.Errorf("Invalid auth.json credential for provider %q", providerID)
		}
		credentials.values[providerID] = credential
	}
	s.credentials = credentials
	return credentials, nil
}

// readOnlyCredential validates the required fields without projecting away provider-owned metadata.
func readOnlyCredential(raw sdkjson.RawMessage) (Credential, bool) {
	var fields map[string]any
	if err := sdkjson.Unmarshal(raw, &fields); err != nil || fields == nil {
		return Credential{}, false
	}
	switch fields["type"] {
	case string(CredentialAPIKey):
		credential := Credential{Type: CredentialAPIKey}
		if raw, present := fields["key"]; present {
			key, ok := raw.(string)
			if !ok {
				return Credential{}, false
			}
			credential.Key = key
		}
		if raw, present := fields["env"]; present {
			env, ok := raw.(map[string]any)
			if !ok {
				return Credential{}, false
			}
			credential.Env = make(map[string]string, len(env))
			for name, entry := range env {
				text, ok := entry.(string)
				if !ok {
					return Credential{}, false
				}
				credential.Env[name] = text
			}
		}
		return retainReadOnlyCredentialFields(raw, credential)
	case string(CredentialOAuth):
		access, accessOK := fields["access"].(string)
		refresh, refreshOK := fields["refresh"].(string)
		expires, expiresOK := fields["expires"].(float64)
		if !accessOK || !refreshOK || !expiresOK || math.IsInf(expires, 0) || math.IsNaN(expires) {
			return Credential{}, false
		}
		credential := Credential{Type: CredentialOAuth, Access: access, Refresh: refresh}
		credential.SetExpiresMillis(expires)
		credential.ProjectID, _ = fields["projectId"].(string)
		credential.AccountID, _ = fields["accountId"].(string)
		credential.EnterpriseDomain, _ = fields["enterpriseUrl"].(string)
		credential.Scope, _ = fields["scope"].(string)
		return retainReadOnlyCredentialFields(raw, credential)
	}
	return Credential{}, false
}

// retainReadOnlyCredentialFields preserves unvalidated metadata and explicit empty properties as raw JSON. Known fields come only from their exact names, so an opaque differently-cased key cannot overwrite a validated field.
func retainReadOnlyCredentialFields(raw sdkjson.RawMessage, credential Credential) (Credential, bool) {
	known, err := sdkjson.Marshal(credential)
	if err != nil {
		return Credential{}, false
	}
	credential.Extra, err = credentialExtra(raw, known, credential.Type == CredentialOAuth)
	if err != nil {
		return Credential{}, false
	}
	if value, ok := credential.Extra["gatewayConfig"]; ok {
		credential.GatewayConfig = bytes.Clone(value)
		delete(credential.Extra, "gatewayConfig")
	}
	if value, ok := credential.Extra["availableModelIds"]; ok {
		credential.AvailableModelIDs = bytes.Clone(value)
		delete(credential.Extra, "availableModelIds")
	}
	if value, ok := credential.Extra["availableClassifierModelIds"]; ok {
		credential.AvailableClassifierModelIDs = bytes.Clone(value)
		delete(credential.Extra, "availableClassifierModelIds")
	}
	if credential.Env == nil {
		var values map[string]any
		if value, ok := credential.Extra["env"]; ok && sdkjson.Unmarshal(value, &values) == nil && len(values) > 0 {
			env := make(map[string]string, len(values))
			valid := true
			for key, value := range values {
				text, ok := value.(string)
				if !ok {
					valid = false
					break
				}
				env[key] = text
			}
			if valid {
				credential.Env = env
				delete(credential.Extra, "env")
			}
		}
	}
	if len(credential.Extra) == 0 {
		credential.Extra = nil
	}
	// Pi returns the JSON.parse'd entry (auth-storage.ts:260-269 ReadOnlyAuthStorage.read), so the credential keeps the file's member order, as a credential the writable store decodes does (decodeStoredCredential).
	credential.order = decodedCredentialOrder(raw).retainedFor(credential.marshalFields)
	return credential, true
}

// Read implements CredentialStore. Command-valued keys are returned
// unresolved, as upstream does, so a read-only check never runs them.
func (s *ReadOnlyAuthStorage) Read(ctx context.Context, providerID string) (*Credential, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	credentials, err := s.load()
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	credential, ok := credentials.values[providerID]
	if !ok {
		return nil, nil
	}
	if credential.Type != CredentialAPIKey || credential.Key == "" || configvalue.IsCommandConfigValue(credential.Key) {
		return compat.Ptr(cloneCredential(credential)), nil
	}
	return resolveStoredCredential(credential), nil
}

// List implements CredentialStore.
func (s *ReadOnlyAuthStorage) List(ctx context.Context) ([]CredentialInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	credentials, err := s.load()
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return credentials.infos()
}

// Modify always fails: the store is read-only.
func (s *ReadOnlyAuthStorage) Modify(context.Context, string, func(*Credential) (*Credential, error)) (*Credential, error) {
	return nil, errors.New("Read-only credential storage cannot modify auth.json")
}

// Delete always fails: the store is read-only.
func (s *ReadOnlyAuthStorage) Delete(context.Context, string) error {
	return errors.New("Read-only credential storage cannot modify auth.json")
}

// ReadRawCredential uses GetRaw when the store exposes it; an AuthStorage reads in ctx's operation. Otherwise it calls Read, which may resolve configuration values according to the supplied store's contract.
func ReadRawCredential(ctx context.Context, store CredentialStore, providerID string) (Credential, bool, error) {
	if auth, ok := store.(*AuthStorage); ok {
		return auth.credentialIn(ctx, providerID)
	}
	if raw, ok := store.(interface {
		GetRaw(string) (Credential, bool, error)
	}); ok {
		return raw.GetRaw(providerID)
	}
	credential, err := store.Read(ctx, providerID)
	if err != nil || credential == nil {
		return Credential{}, false, err
	}
	return *credential, true, nil
}

// CredentialStoreProviderEnv returns the provider-scoped environment overrides of providerID's API-key credential in store, or nil. It mirrors AuthStorage.GetProviderEnv over any CredentialStore.
func CredentialStoreProviderEnv(ctx context.Context, store CredentialStore, providerID string) (map[string]string, error) {
	credential, ok, err := ReadRawCredential(ctx, store, providerID)
	if err != nil || !ok || credential.Type != CredentialAPIKey || len(credential.Env) == 0 {
		return nil, err
	}
	return credential.Env, nil
}

// CredentialStoreAuthStatus reports whether auth is configured for providerID in store without refreshing OAuth tokens. It mirrors AuthStorage.GetAuthStatus over any CredentialStore.
func CredentialStoreAuthStatus(ctx context.Context, store CredentialStore, providerID string) AuthStatus {
	if _, ok, err := ReadRawCredential(ctx, store, providerID); err == nil && ok {
		return AuthStatus{Configured: true, Source: AuthSourceStored}
	}
	if key := firstAuthEnvKey(providerID); key != "" {
		return AuthStatus{Configured: false, Source: AuthSourceEnvironment, Label: key}
	}
	return AuthStatus{Configured: false}
}
