package ai

import (
	"bytes"
	"context"
	"errors"
	"github.com/MichaelKinsy/PiG/extensions/sdk/json"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"math"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
	"unsafe"
)

// nowMillis is Date.now() for OAuth expiry decisions.
var nowMillis = func() int64 { return time.Now().UnixMilli() }

// credentialExpiry retains an OAuth expires value that the int64 Expires projection cannot represent: an absent value, a fraction, an out-of-range number, or a non-number.
// It applies only while Expires still equals projection; a caller that assigns Expires replaces it.
// value is the JSON.stringify form and is never mutated in place; a nil value is undefined.
type credentialExpiry struct {
	value      json.RawMessage
	number     float64
	projection int64
	set        bool
}

// expiryFromJSON returns the int64 projection and the retained exact value for a decoded OAuth expires property.
func expiryFromJSON(raw json.RawMessage, present bool) (int64, credentialExpiry, error) {
	if !present {
		return 0, credentialExpiry{number: math.NaN(), set: true}, nil
	}
	number := jsnumber.FromJSON(raw)
	if token := bytes.TrimSpace(raw); len(token) > 0 && (token[0] == '-' || token[0] >= '0' && token[0] <= '9') {
		if integer, ok := exactInt64(number); ok {
			return integer, credentialExpiry{}, nil
		}
	}
	canonical, err := jsonstringify.Canonicalize(raw)
	if err != nil {
		return 0, credentialExpiry{}, err
	}
	projection := expiryProjection(number)
	return projection, credentialExpiry{value: canonical, number: number, projection: projection, set: true}, nil
}

// expiryFromNumber returns the representation of an in-memory JavaScript number.
func expiryFromNumber(value float64) (int64, credentialExpiry) {
	if integer, ok := exactInt64(value); ok {
		return integer, credentialExpiry{}
	}
	projection := expiryProjection(value)
	return projection, credentialExpiry{value: jsnumber.JSON(value), number: value, projection: projection, set: true}
}

// exactInt64 accepts only safe integers: JSON.stringify writes a larger integer with Number::toString digits (2**60 is 1152921504606847000), which strconv.FormatInt of the projection would not reproduce.
func exactInt64(value float64) (int64, bool) {
	if value != math.Trunc(value) || value < -(1<<53) || value > 1<<53 {
		return 0, false
	}
	return int64(value), true
}

func expiryProjection(value float64) int64 {
	if math.IsNaN(value) || math.IsInf(value, 0) || value < -(1<<63) || value >= 1<<63 {
		return 0
	}
	return int64(math.Trunc(value))
}

func (e credentialExpiry) current(expires int64) bool { return e.set && e.projection == expires }

// millis returns ToNumber(expires), the operand of Pi's relational expiry checks.
func (e credentialExpiry) millis(expires int64) float64 {
	if e.current(expires) {
		return e.number
	}
	return float64(expires)
}

// json returns the serialized expires property and whether it is present.
func (e credentialExpiry) json(expires int64) (json.RawMessage, bool) {
	if e.current(expires) {
		return e.value, e.value != nil
	}
	return json.RawMessage(strconv.FormatInt(expires, 10)), true
}

// ExpiresMillis returns ToNumber of the credential's expires value, the operand Pi compares with Date.now(). An absent value is NaN, so both orderings compare false.
func (c OAuthCredentials) ExpiresMillis() float64 { return c.expiry.millis(c.Expires) }

// HasExpires reports whether the credential carries an expires property.
func (c OAuthCredentials) HasExpires() bool {
	_, present := c.expiry.json(c.Expires)
	return present
}

// SetExpiresMillis stores a JavaScript number, including a fraction. Expires receives its truncated projection.
func (c *OAuthCredentials) SetExpiresMillis(value float64) {
	c.Expires, c.expiry = expiryFromNumber(value)
}

// ClearExpires removes the expires property, as a provider result without one does in Pi.
func (c *OAuthCredentials) ClearExpires() {
	c.Expires, c.expiry = 0, credentialExpiry{number: math.NaN(), set: true}
}

// ExpiresMillis returns ToNumber of an OAuth credential's expires value. An absent value is NaN, so both orderings compare false.
func (c Credential) ExpiresMillis() float64 { return c.expiry.millis(c.Expires) }

// HasExpires reports whether the credential carries an expires property.
func (c Credential) HasExpires() bool {
	if c.Type != CredentialOAuth && !c.expiry.set {
		return c.Expires != 0
	}
	_, present := c.expiry.json(c.Expires)
	return present
}

// SetExpiresMillis stores a JavaScript number, including a fraction. Expires receives its truncated projection.
func (c *Credential) SetExpiresMillis(value float64) { c.Expires, c.expiry = expiryFromNumber(value) }

// ClearExpires removes the expires property.
func (c *Credential) ClearExpires() {
	c.Expires, c.expiry = 0, credentialExpiry{number: math.NaN(), set: true}
}

// OAuthCredentials returns the OAuth token object stored in c, including provider-owned metadata and the exact expires value.
func (c Credential) OAuthCredentials() OAuthCredentials { return credentialToOAuth(c) }

// CredentialFromOAuth returns the stored OAuth credential for a token object, as Pi's `{ ...credential, type: "oauth" }` does. It fails only when retained metadata is not valid JSON.
func CredentialFromOAuth(value OAuthCredentials) (Credential, error) {
	return credentialFromOAuth(value)
}

// jsonNumberToken reports whether raw is a JSON number, the typeof "number" check Pi applies to parsed responses.
func jsonNumberToken(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) > 0 && (raw[0] == '-' || raw[0] >= '0' && raw[0] <= '9')
}

// Credential properties are case-sensitive JSON keys. Filter by exact tags before the Go struct decoder can fold opaque provider metadata into a known field. Extra is still collected from the original object.
// An OAuth credential (always, for tokenOnly OAuthCredentials) decodes its required tokens strictly but treats every other key as provider-owned JSON: API-key properties are not projected, and convenience strings project only string values. Extra retains the other shapes.
// An OAuth expires value is removed before typed decoding and returned as its projection and exact value, because Pi stores any JavaScript value there.
func unmarshalCredentialFields(data []byte, target any, tokenOnly bool) (int64, credentialExpiry, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(data, &object); err != nil {
		return 0, credentialExpiry{}, err
	}
	var expires int64
	var expiry credentialExpiry
	if tokenOnly || credentialObjectType(object) == CredentialOAuth {
		raw, present := object["expires"]
		delete(object, "expires")
		var err error
		if expires, expiry, err = expiryFromJSON(raw, present); err != nil {
			return 0, credentialExpiry{}, err
		}
		for _, key := range []string{"key", "apiKey", "env"} {
			delete(object, key)
		}
		for _, key := range []string{"projectId", "accountId", "enterpriseUrl", "scope"} {
			if raw, ok := object[key]; ok {
				var value string
				if json.Unmarshal(raw, &value) != nil {
					delete(object, key)
				}
			}
		}
		if tokenOnly {
			delete(object, "type")
		}
	} else if raw, present := object["expires"]; present {
		// API-key metadata keeps a value the integer field cannot hold in Extra.
		if _, exact, err := expiryFromJSON(raw, true); err != nil || exact.set {
			delete(object, "expires")
		}
	}
	typ := reflect.TypeOf(target).Elem()
	fields := make(map[string]json.RawMessage, typ.NumField())
	for _, field := range compat.TypeFields(typ) {
		name, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		if name == "" || name == "-" {
			continue
		}
		if value, present := object[name]; present {
			fields[name] = value
		}
	}
	encoded, err := json.Marshal(fields)
	if err != nil {
		return 0, credentialExpiry{}, err
	}
	return expires, expiry, json.Unmarshal(encoded, target)
}

func credentialObjectType(object map[string]json.RawMessage) CredentialType {
	var kind CredentialType
	if raw, ok := object["type"]; ok {
		_ = json.Unmarshal(raw, &kind)
	}
	return kind
}

// Credential extensions belong to the provider. Retain unknown fields and their UTF-16 string identity through typed projection, OAuth conversion, and persistence.
// A property absent from the omitempty projection (empty, null, or a provider-defined shape) stays in Extra so its presence survives a rewrite. Required OAuth fields always serialize from their typed values.
func credentialExtra(data []byte, known []byte, oauth bool) (map[string]json.RawMessage, error) {
	var all, fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &all); err != nil {
		return nil, err
	}
	if err := json.Unmarshal(known, &fields); err != nil {
		return nil, err
	}
	for key := range fields {
		delete(all, key)
	}
	if oauth {
		for _, key := range []string{"access", "refresh", "expires"} {
			delete(all, key)
		}
	}
	if len(all) == 0 {
		return nil, nil
	}
	return all, nil
}
func (c Credential) MarshalJSON() ([]byte, error) {
	if c.opaque != nil && c.sourceUnchanged() {
		return jsonstringify.Canonicalize(c.opaque)
	}
	return c.marshalTyped()
}

var apiKeyFirstCredentialMembers = []string{"type", "key", "env"}

// marshalTyped writes the typed form of a credential, in the member order it was decoded with.
func (c Credential) marshalTyped() ([]byte, error) {
	data, err := c.marshalFields()
	if err != nil {
		return nil, err
	}
	return c.order.apply(data)
}

func (c Credential) marshalFields() ([]byte, error) {
	type plain Credential
	data, err := json.Marshal(plain(c))
	if err != nil || (len(c.Extra) == 0 && c.Type != CredentialOAuth) {
		return data, err
	}
	fields := maps.Clone(c.Extra)
	if fields == nil {
		fields = map[string]json.RawMessage{}
	}
	var known map[string]json.RawMessage
	if err := json.Unmarshal(data, &known); err != nil {
		return nil, err
	}
	if c.Type == CredentialOAuth {
		// Pi's OAuth credential shape requires these fields even when empty or expired.
		known["access"], _ = json.Marshal(c.Access)
		known["refresh"], _ = json.Marshal(c.Refresh)
		if value, present := c.expiry.json(c.Expires); present {
			known["expires"] = value
		} else {
			delete(known, "expires")
		}
	}
	maps.Copy(fields, known)
	encoded, err := json.Marshal(fields)
	if err != nil {
		return encoded, err
	}
	if c.Type == CredentialAPIKey {
		// Pi's api-key credential literal is { type, key, env } (auth-storage.ts set from a login), so a credential built here without a decoded order writes that order first.
		return credentialKeyOrder{keys: apiKeyFirstCredentialMembers}.apply(encoded)
	}
	if c.Type != CredentialOAuth {
		return encoded, err
	}
	// A credential built without a provider's order has the one Pi's anthropic, github-copilot and meta literals write.
	return credentialKeyOrder{keys: refreshFirstCredentialMembers}.apply(encoded)
}
func (c *Credential) UnmarshalJSON(data []byte) error {
	type plain Credential
	var decoded plain
	expires, expiry, err := unmarshalCredentialFields(data, &decoded, false)
	if err != nil {
		return err
	}
	if decoded.Type == CredentialOAuth {
		decoded.Expires, decoded.expiry = expires, expiry
	}
	known, err := json.Marshal(decoded)
	if err != nil {
		return err
	}
	decoded.Extra, err = credentialExtra(data, known, decoded.Type == CredentialOAuth)
	if err != nil {
		return err
	}
	value := Credential(decoded)
	value.order = decodedCredentialOrder(data).retainedFor(value.marshalFields)
	*c = value
	return nil
}
func (c *rawCredential) UnmarshalJSON(data []byte) error {
	type plain rawCredential
	var decoded plain
	expires, expiry, err := unmarshalCredentialFields(data, &decoded, false)
	if err != nil {
		return err
	}
	if decoded.Type == CredentialOAuth {
		decoded.Expires, decoded.expiry = expires, expiry
	}
	known, err := json.Marshal(decoded)
	if err != nil {
		return err
	}
	decoded.Extra, err = credentialExtra(data, known, decoded.Type == CredentialOAuth)
	if err != nil {
		return err
	}
	// normalize migrates the legacy apiKey property; an empty legacy value is not provider metadata.
	delete(decoded.Extra, "apiKey")
	if len(decoded.Extra) == 0 {
		decoded.Extra = nil
	}
	decoded.order = decodedCredentialOrder(data)
	*c = rawCredential(decoded)
	return nil
}
func (c OAuthCredentials) MarshalJSON() ([]byte, error) {
	data, err := c.marshalFields()
	if err != nil {
		return nil, err
	}
	return c.order.apply(data)
}

func (c OAuthCredentials) marshalFields() ([]byte, error) {
	type plain OAuthCredentials
	data, err := json.Marshal(plain(c))
	if err != nil || (len(c.Extra) == 0 && !c.expiry.current(c.Expires)) {
		return data, err
	}
	fields := maps.Clone(c.Extra)
	if fields == nil {
		fields = map[string]json.RawMessage{}
	}
	var known map[string]json.RawMessage
	if err := json.Unmarshal(data, &known); err != nil {
		return nil, err
	}
	if value, present := c.expiry.json(c.Expires); present {
		known["expires"] = value
	} else {
		delete(known, "expires")
	}
	maps.Copy(fields, known)
	return json.Marshal(fields)
}
func (c *OAuthCredentials) UnmarshalJSON(data []byte) error {
	type plain OAuthCredentials
	var decoded plain
	expires, expiry, err := unmarshalCredentialFields(data, &decoded, true)
	if err != nil {
		return err
	}
	decoded.Expires, decoded.expiry = expires, expiry
	known, err := json.Marshal(decoded)
	if err != nil {
		return err
	}
	decoded.Extra, err = credentialExtra(data, known, true)
	// The credential store owns the discriminator; OAuthCredentials never carries it.
	delete(decoded.Extra, "type")
	if len(decoded.Extra) == 0 {
		decoded.Extra = nil
	}
	if err != nil {
		return err
	}
	value := OAuthCredentials(decoded)
	// The order keeps the position of the discriminator the store adds back (credentialFromOAuth). Pi stores { ...credential, type: "oauth" } (packages/coding-agent/src/core/provider-composer.ts:367 adaptOAuth): a flow's own type keeps its place, and apply writes an added one after the flow's properties.
	order := decodedCredentialOrder(data)
	value.order = order.retainedFor(value.marshalFields, value.storeFields)
	*c = value
	return nil
}

// credentialFromOAuth preserves provider-owned fields while promoting fields understood by the credential store into its typed representation.
func credentialFromOAuth(value OAuthCredentials) (Credential, error) {
	data, err := value.storeFields()
	if err != nil {
		return Credential{}, err
	}
	if data, err = value.order.apply(data); err != nil {
		return Credential{}, err
	}
	// Decode as an OAuth credential so provider-owned fields that share an API-key or convenience name keep their JSON shape.
	var credential Credential
	if err := json.Unmarshal(data, &credential); err != nil {
		return Credential{}, err
	}
	return credential, nil
}

// storeFields is the stored form of the credential without its decoded order: its properties and the oauth discriminator.
func (c OAuthCredentials) storeFields() ([]byte, error) {
	data, err := c.marshalFields()
	if err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	fields["type"] = json.RawMessage(`"oauth"`)
	encoded, err := json.Marshal(fields)
	if err != nil {
		return nil, err
	}
	return credentialKeyOrder{keys: refreshFirstCredentialMembers}.apply(encoded)
}

func cloneCredentialExtra(extra map[string]json.RawMessage) map[string]json.RawMessage {
	if extra == nil {
		return nil
	}
	out := make(map[string]json.RawMessage, len(extra))
	for key, value := range extra {
		out[key] = bytes.Clone(value)
	}
	return out
}

// credentialKeyOrder is the property order of a credential decoded from JSON: its top-level keys and the keys of its env object. Pi stores the object a login or refresh returned and writes it with JSON.stringify, which keeps that order (packages/coding-agent/src/core/auth-storage.ts:465-467), so a decoded credential writes its properties back in their decoded order. A credential built in Go has no order and keeps the codec's order. A property added after decoding follows the decoded ones, as a spread does.
type credentialKeyOrder struct {
	keys []string
	env  []string
}

// decodedCredentialOrder reads the property order of a credential object and its env object.
func decodedCredentialOrder(data []byte) credentialKeyOrder {
	keys, values, err := jsonObjectEntries(data)
	if err != nil {
		return credentialKeyOrder{}
	}
	order := credentialKeyOrder{keys: keys}
	if env, ok := values["env"]; ok && isJSONObject(env) {
		order.env, _, _ = jsonObjectEntries(env)
	}
	return order
}

// retainedFor drops an order that matches every default encoding, so a credential whose properties already follow the codec's order carries none.
func (o credentialKeyOrder) retainedFor(defaults ...func() ([]byte, error)) credentialKeyOrder {
	for _, encode := range defaults {
		data, err := encode()
		if err != nil {
			return o
		}
		keys, values, err := jsonObjectEntries(data)
		if err != nil || !slices.Equal(orderedKeys(o.keys, keys, values), keys) {
			return o
		}
		if env, ok := values["env"]; ok && o.env != nil && isJSONObject(env) {
			envKeys, envValues, err := jsonObjectEntries(env)
			if err != nil || !slices.Equal(orderedKeys(o.env, envKeys, envValues), envKeys) {
				return o
			}
		}
	}
	return credentialKeyOrder{}
}

// renamed is the order with the property from renamed to, unless to is already present.
func (o credentialKeyOrder) renamed(from, to string) credentialKeyOrder {
	if slices.Contains(o.keys, to) {
		return o
	}
	if index := slices.Index(o.keys, from); index >= 0 {
		o.keys = slices.Clone(o.keys)
		o.keys[index] = to
	}
	return o
}

// apply writes the JSON object data with the decoded properties first, in their decoded order, and the others after them in data's order.
func (o credentialKeyOrder) apply(data []byte) ([]byte, error) {
	if o.keys == nil && o.env == nil {
		return data, nil
	}
	keys, values, err := jsonObjectEntries(data)
	if err != nil {
		return nil, err
	}
	if env, ok := values["env"]; ok && o.env != nil && isJSONObject(env) {
		envKeys, envValues, err := jsonObjectEntries(env)
		if err != nil {
			return nil, err
		}
		if values["env"], err = writeOrderedJSONObject(orderedKeys(o.env, envKeys, envValues), envValues); err != nil {
			return nil, err
		}
	}
	return writeOrderedJSONObject(orderedKeys(o.keys, keys, values), values)
}

// orderedKeys lists the present keys: those named in first, in that order, then the others in their present order, with integer keys first as a JavaScript object lists them.
func orderedKeys(first, present []string, values map[string]json.RawMessage) []string {
	keys := make([]string, 0, len(present))
	for _, key := range first {
		if _, ok := values[key]; ok && !slices.Contains(keys, key) {
			keys = append(keys, key)
		}
	}
	for _, key := range present {
		if !slices.Contains(keys, key) {
			keys = append(keys, key)
		}
	}
	return javascriptObjectKeyOrder(keys)
}

// jsonObjectEntries reads a JSON object's keys at their first position and each key's last value, as JSON.parse keeps them. Keys and values come from one decoder, so a lone UTF-16 surrogate key matches its value.
func jsonObjectEntries(data []byte) ([]string, map[string]json.RawMessage, error) {
	decoder := json.NewDecoder(bytes.NewReader(data))
	if token, err := decoder.Token(); err != nil {
		return nil, nil, err
	} else if token != json.Delim('{') {
		return nil, nil, errors.New("credential JSON is not an object")
	}
	var keys []string
	values := map[string]json.RawMessage{}
	for decoder.More() {
		token, err := decoder.Token()
		if err != nil {
			return nil, nil, err
		}
		key, ok := token.(string)
		if !ok {
			return nil, nil, errors.New("credential object key is not a string")
		}
		var value json.RawMessage
		if err := decoder.Decode(&value); err != nil {
			return nil, nil, err
		}
		if _, seen := values[key]; !seen {
			keys = append(keys, key)
		}
		values[key] = value
	}
	return javascriptObjectKeyOrder(keys), values, nil
}

func isJSONObject(value json.RawMessage) bool {
	trimmed := bytes.TrimSpace(value)
	return len(trimmed) > 0 && trimmed[0] == '{'
}

// writeOrderedJSONObject encodes each key with the shared codec, which keeps a lone UTF-16 surrogate distinct from U+FFFD.
func writeOrderedJSONObject(keys []string, object map[string]json.RawMessage) ([]byte, error) {
	var out bytes.Buffer
	out.WriteByte('{')
	for i, key := range keys {
		if i > 0 {
			out.WriteByte(',')
		}
		name, err := json.Marshal(key)
		if err != nil {
			return nil, err
		}
		out.Write(name)
		out.WriteByte(':')
		out.Write(object[key])
	}
	out.WriteByte('}')
	return out.Bytes(), nil
}

// RuntimeCredentials is a credential store overlay for non-persistent runtime
// API keys (--api-key). An override reads as an api_key credential and is
// never written to the base store. Mirrors upstream
// packages/coding-agent/src/core/runtime-credentials.ts RuntimeCredentials.
type RuntimeCredentials struct {
	store CredentialStore

	mu        sync.RWMutex
	overrides map[string]string
	// order keeps override insertion order, as a JavaScript Map iterates:
	// replacing a key keeps its position, and removing it drops it.
	order []string

	// pending holds a channel per Modify that has not returned, as Pi's pendingModifications holds a promise per modify (b2cb62923).
	pendingMu sync.Mutex
	pending   map[chan struct{}]struct{}
}

// NewRuntimeCredentials overlays runtime API keys on store. A nil store holds
// no persistent credentials.
func NewRuntimeCredentials(store CredentialStore) *RuntimeCredentials {
	return &RuntimeCredentials{store: store, overrides: map[string]string{}}
}

// SetRuntimeAPIKey installs a non-persistent API key for providerID.
func (c *RuntimeCredentials) SetRuntimeAPIKey(providerID, apiKey string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.overrides[providerID]; !exists {
		c.order = append(c.order, providerID)
	}
	c.overrides[providerID] = apiKey
}

// RemoveRuntimeAPIKey drops providerID's runtime key, revealing the base
// store's credential.
func (c *RuntimeCredentials) RemoveRuntimeAPIKey(providerID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.overrides[providerID]; exists {
		delete(c.overrides, providerID)
		c.order = slices.DeleteFunc(c.order, func(id string) bool { return id == providerID })
	}
}

// HasRuntimeAPIKey reports whether providerID has a runtime key.
func (c *RuntimeCredentials) HasRuntimeAPIKey(providerID string) bool {
	_, ok := c.RuntimeAPIKey(providerID)
	return ok
}

// RuntimeAPIKey returns providerID's runtime key.
func (c *RuntimeCredentials) RuntimeAPIKey(providerID string) (string, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	key, ok := c.overrides[providerID]
	return key, ok
}

// Read implements CredentialStore: a runtime key reads as an api_key credential ahead of the base store. Cancellation returns the caller's cause.
func (c *RuntimeCredentials) Read(ctx context.Context, providerID string) (*Credential, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	if key, ok := c.RuntimeAPIKey(providerID); ok && key != "" {
		return &Credential{Type: CredentialAPIKey, Key: key}, nil
	}
	if c.store == nil {
		return nil, nil
	}
	return c.store.Read(ctx, providerID)
}

// List implements CredentialStore: base entries, with every runtime key listed as an api_key entry. It checks cancellation after the base list completes and preserves the caller's cause.
func (c *RuntimeCredentials) List(ctx context.Context) ([]CredentialInfo, error) {
	entries := map[string]CredentialInfo{}
	var order []string
	if c.store != nil {
		base, err := c.store.List(ctx)
		if err != nil {
			return nil, err
		}
		for _, entry := range base {
			if _, seen := entries[entry.ProviderID]; !seen {
				order = append(order, entry.ProviderID)
			}
			entries[entry.ProviderID] = entry
		}
	}
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	c.mu.RLock()
	for _, providerID := range c.order {
		if _, seen := entries[providerID]; !seen {
			order = append(order, providerID)
		}
		entries[providerID] = CredentialInfo{ProviderID: providerID, Type: CredentialAPIKey}
	}
	c.mu.RUnlock()
	infos := make([]CredentialInfo, 0, len(order))
	for _, providerID := range order {
		infos = append(infos, entries[providerID])
	}
	return infos, nil
}

// Modify implements CredentialStore by delegating to the base store; the
// runtime key is unaffected. Until it returns, with a result or an error, the
// modification counts as pending for [RuntimeCredentials.Settled].
func (c *RuntimeCredentials) Modify(ctx context.Context, providerID string, fn func(current *Credential) (*Credential, error)) (*Credential, error) {
	if c.store == nil {
		return nil, errors.New("runtime credentials: no base credential store")
	}
	// Every modification is tracked so process exit can wait for an OAuth refresh to be saved.
	done := make(chan struct{})
	c.pendingMu.Lock()
	if c.pending == nil {
		c.pending = map[chan struct{}]struct{}{}
	}
	c.pending[done] = struct{}{}
	c.pendingMu.Unlock()
	defer func() {
		c.pendingMu.Lock()
		delete(c.pending, done)
		c.pendingMu.Unlock()
		close(done)
	}()
	return c.store.Modify(ctx, providerID, fn)
}

// Settled returns when every modification started before the call has returned, written or failed. An OAuth refresh may already have spent the single-use refresh token, so exiting before its result is written would leave only the spent token in auth.json. A modification that starts later is not waited for. It fails only with ctx's cancellation cause; a modification's own error is its caller's, as Pi's settled() swallows it.
// upstream: packages/coding-agent/src/core/runtime-credentials.ts:settled (b2cb62923)
func (c *RuntimeCredentials) Settled(ctx context.Context) error {
	c.pendingMu.Lock()
	waiting := make([]chan struct{}, 0, len(c.pending))
	for done := range c.pending {
		waiting = append(waiting, done)
	}
	c.pendingMu.Unlock()
	for _, done := range waiting {
		select {
		case <-done:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
	return nil
}

// Delete removes providerID's credential from the base store, then its
// runtime key. Failed or cancelled deletion leaves the runtime key intact and preserves the cancellation cause.
func (c *RuntimeCredentials) Delete(ctx context.Context, providerID string) error {
	if err := context.Cause(ctx); err != nil {
		return err
	}
	if c.store != nil {
		if err := c.store.Delete(ctx, providerID); err != nil {
			return err
		}
	}
	c.RemoveRuntimeAPIKey(providerID)
	return nil
}

// InMemoryCredentialStore stores literal credentials and serializes mutations per provider. Unlike app AuthStorage, it does not evaluate configuration expressions.
type InMemoryCredentialStore struct {
	mu          sync.Mutex
	credentials map[string]Credential
	order       []string
	chains      map[string]chan struct{}
	operations  sync.WaitGroup
}

func NewInMemoryCredentialStore() *InMemoryCredentialStore {
	return &InMemoryCredentialStore{credentials: map[string]Credential{}, chains: map[string]chan struct{}{}}
}

func (s *InMemoryCredentialStore) Read(ctx context.Context, providerID string) (*Credential, error) {
	if err := ctx.Err(); err != nil {
		return nil, context.Cause(ctx)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	credential, ok := s.credentials[providerID]
	if !ok {
		return nil, nil
	}
	return compat.Ptr(cloneCredential(credential)), nil
}

func (s *InMemoryCredentialStore) List(ctx context.Context) ([]CredentialInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, context.Cause(ctx)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]CredentialInfo, 0, len(s.order))
	for _, id := range s.order {
		out = append(out, CredentialInfo{ProviderID: id, Type: s.credentials[id].Type})
	}
	return out, nil
}

type credentialMutationResult struct {
	credential *Credential
	err        error
}

func (s *InMemoryCredentialStore) enqueue(ctx context.Context, providerID string, task func() (*Credential, error)) (*Credential, error) {
	s.mu.Lock()
	previous := s.chains[providerID]
	done := make(chan struct{})
	s.chains[providerID] = done
	s.mu.Unlock()
	result := make(chan credentialMutationResult, 1)
	compat.Go(&s.operations, func() {
		defer func() {
			s.mu.Lock()
			if s.chains[providerID] == done {
				delete(s.chains, providerID)
			}
			close(done)
			s.mu.Unlock()
		}()
		if previous != nil {
			<-previous
		}
		if ctx.Err() != nil {
			result <- credentialMutationResult{err: context.Cause(ctx)}
			return
		}
		credential, err := task()
		result <- credentialMutationResult{credential, err}
	})
	select {
	case next := <-result:
		return next.credential, next.err
	case <-ctx.Done():
		return nil, context.Cause(ctx)
	}
}

func (s *InMemoryCredentialStore) Modify(ctx context.Context, providerID string, fn func(*Credential) (*Credential, error)) (*Credential, error) {
	return s.enqueue(ctx, providerID, func() (*Credential, error) {
		current, err := s.Read(ctx, providerID)
		if err != nil {
			return nil, err
		}
		next, err := fn(current)
		if err != nil {
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		if next == nil {
			return current, nil
		}
		s.mu.Lock()
		if _, exists := s.credentials[providerID]; !exists {
			s.order = append(s.order, providerID)
		}
		s.credentials[providerID] = cloneCredential(*next)
		s.mu.Unlock()
		return compat.Ptr(cloneCredential(*next)), nil
	})
}

func (s *InMemoryCredentialStore) Delete(ctx context.Context, providerID string) error {
	_, err := s.enqueue(ctx, providerID, func() (*Credential, error) {
		s.mu.Lock()
		defer s.mu.Unlock()
		delete(s.credentials, providerID)
		s.order = slices.DeleteFunc(s.order, func(id string) bool { return id == providerID })
		return nil, nil
	})
	return err
}

// pig additive (D112): DecodedFormBlock and DecodedFormUsage let the session store a message it just encoded without decoding the record again.

// DecodedFormBlock is the block decoding the JSON encoding of block yields, when that can be proven without encoding or decoding: a text, thinking, image or tool call block that holds only valid UTF-8 text and, for a tool call, arguments that are an object of plain JSON values (nil, bool, finite float64 other than negative zero, string, []any, map[string]any). It reports false for anything else, and the caller decodes the record.
func DecodedFormBlock(block ContentBlock) (ContentBlock, bool) {
	switch value := block.(type) {
	case TextContent:
		if !utf8.ValidString(value.Text) || !utf8.ValidString(value.TextSignature) {
			return nil, false
		}
		return value, true
	case ThinkingContent:
		if !utf8.ValidString(value.Thinking) || !utf8.ValidString(value.ThinkingSignature) {
			return nil, false
		}
		// Decoding sets the empty-signature mark only for a signature that is present and empty.
		value.thinkingSignatureEmpty = value.thinkingSignatureEmpty && value.ThinkingSignature == ""
		return value, true
	case ImageContent:
		if !utf8.ValidString(value.Data) || !utf8.ValidString(value.MimeType) {
			return nil, false
		}
		return value, true
	case ToolCall:
		if value.nonObjectArguments != nil || value.ArgumentsError != "" || value.Arguments == nil {
			return nil, false
		}
		if !utf8.ValidString(value.ID) || !utf8.ValidString(value.Name) || !utf8.ValidString(value.ThoughtSignature) || !utf8.ValidString(value.Namespace) {
			return nil, false
		}
		path := []unsafe.Pointer{reflect.ValueOf(value.Arguments).UnsafePointer()}
		for key, member := range value.Arguments {
			if !utf8.ValidString(key) || !plainJSONValue(member, path) {
				return nil, false
			}
		}
		// Decoding records the member order the arguments' text is written in, which the order walk reads without writing the text.
		return ToolCall{ID: value.ID, Name: value.Name, Arguments: cloneDecodedObject(value.Arguments), ThoughtSignature: value.ThoughtSignature,
			Namespace: value.Namespace, argumentOrder: writtenSchemaObjectOrder(value.Arguments, value.argumentOrder)}, true
	}
	return nil, false
}

// plainJSONValue reports whether v is a value that encodes to JSON and decodes back to itself: nil, bool, a finite float64 other than negative zero, a valid UTF-8 string, and []any and map[string]any of those.
// path holds the maps and slices that contain v. A value that contains itself is not plain: encoding it fails, so the caller takes
// the encode/decode path, which reports the cycle as encoding/json does.
func plainJSONValue(v any, path []unsafe.Pointer) bool {
	switch value := v.(type) {
	case nil, bool:
		return true
	case float64:
		return !math.IsNaN(value) && !math.IsInf(value, 0) && !(value == 0 && math.Signbit(value))
	case string:
		return utf8.ValidString(value)
	case []any:
		if value == nil {
			return false
		}
		if len(value) == 0 {
			return true
		}
		self := unsafe.Pointer(unsafe.SliceData(value)) //nolint:gosec // G103: the backing array's address is the slice's identity on the path; it is only compared
		if slices.Contains(path, self) {
			return false
		}
		path = append(path, self)
		for _, item := range value {
			if !plainJSONValue(item, path) {
				return false
			}
		}
		return true
	case map[string]any:
		if value == nil {
			return false
		}
		self := reflect.ValueOf(value).UnsafePointer()
		if slices.Contains(path, self) {
			return false
		}
		path = append(path, self)
		for key, item := range value {
			if !utf8.ValidString(key) || !plainJSONValue(item, path) {
				return false
			}
		}
		return true
	}
	return false
}

// DecodedFormUsage is the usage decoding the JSON encoding of usage yields, and false when a cost is not a finite number other than negative zero.
func DecodedFormUsage(usage Usage) (Usage, bool) {
	for _, cost := range [...]float64{usage.Cost.Input, usage.Cost.Output, usage.Cost.CacheRead, usage.Cost.CacheWrite, usage.Cost.Total} {
		if math.IsNaN(cost) || math.IsInf(cost, 0) || (cost == 0 && math.Signbit(cost)) {
			return Usage{}, false
		}
	}
	if usage.CacheWrite1h == nil && usage.Reasoning == nil {
		usage.splitsAfterCost = false
	}
	if usage.CacheWrite1h != nil {
		value := *usage.CacheWrite1h
		usage.CacheWrite1h = &value
	}
	if usage.Reasoning != nil {
		value := *usage.Reasoning
		usage.Reasoning = &value
	}
	return usage, true
}

func cloneDecodedObject(object JsonObject) JsonObject {
	out := make(JsonObject, len(object))
	for key, value := range object {
		out[key] = cloneDecoded(value)
	}
	return out
}

func cloneDecoded(v any) any {
	switch value := v.(type) {
	case []any:
		out := make([]any, len(value))
		for i, item := range value {
			out[i] = cloneDecoded(item)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(value))
		for key, item := range value {
			out[key] = cloneDecoded(item)
		}
		return out
	}
	return v
}
