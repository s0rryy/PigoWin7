package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/lazyregexp"
	"github.com/MichaelKinsy/PiG/internal/pigstrip"
	"github.com/MichaelKinsy/PiG/internal/sortx"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/randv2"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"io"
	"io/fs"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unicode"
)

// ProviderCatalogServesAPI reports whether the built-in catalog of providerID lists a model of api, that is, whether the provider has an implementation of that api of its own.
// upstream: compat.ts:236-239 (getBuiltinProviderForModel: the provider's own stream is used only when `provider.getModels().some((candidate) => candidate.api === model.api)`;
// any other api, a missing one included, goes to the API registry, which refuses a name nothing is registered for, compat.ts:244-247).
func ProviderCatalogServesAPI(providerID string, api API) bool {
	registryProviderOnce.Do(initRegistryProvider)
	for _, model := range registryByProvider[providerID] {
		if model.API == api {
			return true
		}
	}
	return false
}

// ownStreamProviders are the built-in providers that carry a stream implementation of their own besides the shared per-api ones. Each provider registers itself
// from its own file, so shared code never names a provider: it asks ProviderHasOwnStreamFor.
var ownStreamProviders = map[string]bool{}

// registerOwnStreamProvider records that providerID has its own stream implementation.
func registerOwnStreamProvider(providerID string) { ownStreamProviders[providerID] = true }

// ProviderHasOwnStreamFor reports whether providerID has a stream of its own and its catalog lists a model of api, which is when Pi uses the provider own stream
// (compat.ts:236-239 getBuiltinProviderForModel); any other api goes to the API registry and is refused when nothing is registered for it (compat.ts:244-247).
func ProviderHasOwnStreamFor(providerID string, api API) bool {
	return ownStreamProviders[providerID] && ProviderCatalogServesAPI(providerID, api)
}

// BuiltinProvider is the built-in "all" provider.
func BuiltinProvider() *ModelsProvider { return builtinProvider("all") }

// AnthropicProvider is the built-in "anthropic" provider.
func AnthropicProvider() *ModelsProvider { return builtinProvider("anthropic") }

// OpenaiProvider is the built-in "openai" provider.
func OpenaiProvider() *ModelsProvider { return builtinProvider("openai") }

// ProviderEnv holds provider-scoped environment overrides whose values take
// precedence over the process environment for provider configuration such as
// regional settings, endpoint placeholders, and proxy variables. Mirrors
// upstream types.ts ProviderEnv (Record<string, string>).
type ProviderEnv = map[string]string

// getProviderEnvValue resolves an environment value from provider-scoped
// overrides first, then the process environment. Mirrors upstream
// provider-env.ts getProviderEnvValue.
//
// The upstream Bun /proc/self/environ sandbox fallback is intentionally not
// ported: it works around a Bun-specific bug where a compiled binary's
// process.env can be empty inside a Linux sandbox. os.Getenv reads the real
// process environment in Go, so the fallback is unnecessary.
func mergeProviderEnv(configured, request ProviderEnv) ProviderEnv {
	if len(configured) == 0 && len(request) == 0 {
		return nil
	}
	merged := maps.Clone(configured)
	if merged == nil {
		merged = make(ProviderEnv, len(request))
	}
	maps.Copy(merged, request)
	return merged
}

func getProviderEnvValue(name string, env ProviderEnv) string {
	if v := env[name]; v != "" {
		return v
	}
	return os.Getenv(name)
}

func applyProviderHeaders(request *http.Request, headers ProviderHeaders) {
	for name, value := range headers {
		if strings.EqualFold(name, "host") {
			if value == nil {
				request.Host = ""
			} else {
				request.Host = *value
			}
			continue
		}
		if value == nil {
			request.Header.Del(name)
			continue
		}
		request.Header.Set(name, *value)
	}
}

type AssistantStreamBuilder = assistantStreamBuilder

type BodyReadOwner = bodyReadOwner

type BodyReadSignal = bodyReadSignal

type ObservedBodyReadiness = observedBodyReadiness

func BorrowedCurrentTools[M RoleMessage](messages TranscriptMessages[M]) []ToolSchema {
	return borrowedCurrentTools[M](messages)
}

func CollapsedMessages(context TranscriptContext) []Message {
	return collapsedMessages(context)
}

func ContextTransportError(ctx context.Context) error {
	return contextTransportError(ctx)
}

type ContinuationExecutor = continuationExecutor

type ContinuationTurn = continuationTurn

func FirstNonEmptyString(vals ...string) string {
	return firstNonEmptyString(vals...)
}

func GetJSONSchemaToolParameters(tool ToolSchema, strict *bool) (jsonSchemaToolParameters, error) {
	return getJSONSchemaToolParameters(tool, strict)
}

func GetProviderEnvValue(name string, env ProviderEnv) string {
	return getProviderEnvValue(name, env)
}

func HttpBodyReadOwner(conn net.Conn) *bodyReadOwner {
	return httpBodyReadOwner(conn)
}

func IsGoTransportError(err error) bool {
	return isGoTransportError(err)
}

func IsStrictToolLimitErrorMessage(message string) bool {
	return isStrictToolLimitErrorMessage(message)
}

// MarkStrictToolLimitsExceeded records that a session's strict tools exceeded Claude's limits (upstream markStrictToolLimitsExceeded).
func MarkStrictToolLimitsExceeded(sessionID string) {
	markStrictToolLimitsExceeded(sessionID)
}

// HasExceededStrictToolLimits reports whether the session's strict tools were rejected before (upstream hasExceededStrictToolLimits).
func HasExceededStrictToolLimits(sessionID string) bool {
	return hasExceededStrictToolLimits(sessionID)
}

func JsAwait[T any](awaiter jsAwaiter, operand jsOperand[T]) (T, error) {
	return jsAwait[T](awaiter, operand)
}

func JsPromiseOperand[T any](promise *jsPromise[T]) jsOperand[T] {
	return jsPromiseOperand[T](promise)
}

func MarshalInRecordedOrder(value any, order schemaObjectOrder) ([]byte, error) {
	return marshalInRecordedOrder(value, order)
}

func MarshalSchemaWithOrder(value any, order schemaObjectOrder, path string) ([]byte, error) {
	return marshalSchemaWithOrder(value, order, path)
}

func MarshalToolParameters(parameters map[string]any, order schemaObjectOrder) ([]byte, error) {
	return marshalToolParameters(parameters, order)
}

func MergeProviderEnv(configured ProviderEnv, request ProviderEnv) ProviderEnv {
	return mergeProviderEnv(configured, request)
}

func ModelProviderID(model *Model) string {
	return modelProviderID(model)
}

func NewDiagnosticDetails() diagnosticDetails {
	return newDiagnosticDetails()
}

func NewIdleTimeoutConn(conn net.Conn, network string) *idleTimeoutConn {
	return newIdleTimeoutConn(conn, network)
}

func NewObservedBodyReadiness(body *observedResponseBody) *observedBodyReadiness {
	return newObservedBodyReadiness(body)
}

func NewObservedProviderBuilder(ctx context.Context, api API, provider string, model string) *assistantStreamBuilder {
	return newObservedProviderBuilder(ctx, api, provider, model)
}

func NodeNetErrorMessage(err error) (string, bool) {
	return nodeNetErrorMessage(err)
}

type NodeReadable = nodeReadable

type NodeTransportError = nodeTransportError

func NormalizeJSONValue(value any) (any, error) {
	return normalizeJSONValue(value)
}

func ObserveProviderResponse(ctx context.Context, opts StreamOptions, response *http.Response, model *Model) error {
	return observeProviderResponse(ctx, opts, response, model)
}

type ObservedResponseBody = observedResponseBody

func PrefersJSONSchemaStrictSampling(tool ToolSchema) bool {
	return prefersJSONSchemaStrictSampling(tool)
}

func ProviderEventModel(selected *Model, api API, providerID string, id string) *Model {
	return providerEventModel(selected, api, providerID, id)
}

func ResolveJSONSchemaStrictSampling(tool ToolSchema, supportsStrictMode bool, isUnsupportedKeyword UnsupportedStrictSchemaKeywordCheck) (*bool, error) {
	return resolveJSONSchemaStrictSampling(tool, supportsStrictMode, isUnsupportedKeyword)
}

func SanitizeSurrogates(s string) string {
	return sanitizeSurrogates(s)
}

type SchemaObjectOrder = schemaObjectOrder

type StreamToolCallDelta = streamToolCallDelta

func SuspendContinuation(turn *continuationTurn) {
	suspendContinuation(turn)
}

func ToolChoiceName(choice any) (string, bool) {
	return toolChoiceName(choice)
}

func TrimJSWhitespace(value string) string {
	return trimJSWhitespace(value)
}

func Utf16Length(value string) int {
	return utf16Length(value)
}

func ValidateProviderRequest(ctx context.Context, transcript TranscriptContext) error {
	return validateProviderRequest(ctx, transcript)
}

func BorrowedWithoutInitialSystemMessage(messages []Message) []Message {
	return withoutInitialSystemMessage(messages)
}

func (r ToolCall) ArgumentsValue() any {
	return r.argumentsValue()
}

func (r TranscriptContext) WithRepairedToolFlow() TranscriptContext {
	return r.withRepairedToolFlow()
}

func (r *assistantStreamBuilder) CalculateCost(usage *Usage) {
	r.calculateCost(usage)
}

func (r *assistantStreamBuilder) Done(reason StopReason, usage *Usage, errorMessage string) {
	r.done(reason, usage, errorMessage)
}

func (r *assistantStreamBuilder) EndToolCall(index int) {
	r.endToolCall(index)
}

func (r *assistantStreamBuilder) Fail(reason StopReason, err error) {
	r.fail(reason, err)
}

func (r *assistantStreamBuilder) ObserveProviderEventData(data any) error {
	return r.observeProviderEventData(data)
}

func (r *assistantStreamBuilder) Publish() *AssistantMessage {
	return r.publish()
}

func (r *assistantStreamBuilder) ResponseTurn(body func() error) error {
	return r.responseTurn(body)
}

func (r *assistantStreamBuilder) RunResponse(run func() error) {
	r.runResponse(run)
}

func (r *assistantStreamBuilder) SetProviderEventObserver(opts StreamOptions, model *Model) {
	r.setProviderEventObserver(opts, model)
}

func (r *assistantStreamBuilder) SetResponseMetadata(responseID string, responseModel string, rawStopReason string, providerThinkingLevel string, endTurn *bool) {
	r.setResponseMetadata(responseID, responseModel, rawStopReason, providerThinkingLevel, endTurn)
}

func (r *assistantStreamBuilder) Start() {
	r.start()
}

func (r *assistantStreamBuilder) TextBlockDelta(contentIndex int, delta string) {
	r.textBlockDelta(contentIndex, delta)
}

func (r *assistantStreamBuilder) TextBlockEnd(contentIndex int, content string, signature string) {
	r.textBlockEnd(contentIndex, content, signature)
}

func (r *assistantStreamBuilder) TextBlockStart() int {
	return r.textBlockStart()
}

func (r *assistantStreamBuilder) ThinkingBlockDelta(contentIndex int, delta string) {
	r.thinkingBlockDelta(contentIndex, delta)
}

func (r *assistantStreamBuilder) ThinkingBlockEnd(contentIndex int, content string, signature string) {
	r.thinkingBlockEnd(contentIndex, content, signature)
}

func (r *assistantStreamBuilder) ThinkingBlockStartWithContent(content ThinkingContent) int {
	return r.thinkingBlockStartWithContent(content)
}

func (r *assistantStreamBuilder) ToolCallDelta(delta streamToolCallDelta) {
	r.toolCallDelta(delta)
}

func (r *assistantStreamBuilder) ToolCallStart(delta streamToolCallDelta) {
	r.toolCallStart(delta)
}

func (r *observedBodyReadiness) Begin(deliver func(bodyReadSignal)) (bodyReadSignal, bool) {
	return r.begin(deliver)
}

func (r *continuationExecutor) PostExternal(reaction func()) {
	r.postExternal(reaction)
}

func (r diagnosticDetails) Attach(diagnostic AssistantMessageDiagnostic) AssistantMessageDiagnostic {
	return r.attach(diagnostic)
}

func (r diagnosticDetails) Set(key string, value any, order json.RawMessage) {
	r.set(key, value, order)
}

func (r *JsAsyncGenerator[T]) Dispose() {
	r.dispose()
}

func (r *JsAsyncGenerator[T]) Next() *jsPromise[jsIterResult[T]] {
	return r.next()
}

func (r *nodeReadable) AsyncIterator() *JsAsyncGenerator[[]byte] {
	return r.asyncIterator()
}

func (r *nodeReadable) ErrorOrDestroy(err error) {
	r.errorOrDestroy(err)
}

func (r *nodeReadable) Push(chunk []byte, eof bool) bool {
	return r.push(chunk, eof)
}

func (r *observedResponseBody) Retire() {
	r.retire()
}

func (r *streamedBlocks) AppendSignature(contentIndex int, current string, delta string) string {
	return r.appendSignature(contentIndex, current, delta)
}

// The accessors below read and write the unexported fields of the kit types: a provider package builds its stream
// through them in the order the JavaScript source runs.

// Stream is the event stream the builder fills.
func (r *assistantStreamBuilder) Stream() *AssistantMessageEventStream { return r.stream }

// Partial is the message the builder has built so far. A provider reads and edits it in place before it publishes.
func (r *assistantStreamBuilder) Partial() *AssistantMessage { return r.partial }

// Turn is the continuation turn the response runs in, valid inside ResponseTurn.
func (r *assistantStreamBuilder) Turn() *continuationTurn { return r.turn }

// SetModelCost sets the prices the builder's usage cost uses (StreamOptions.ModelCost).
func (r *assistantStreamBuilder) SetModelCost(cost ModelCost) { r.modelCost = cost }

// SetAbort sets the function that cancels the request when the stream is aborted.
func (r *assistantStreamBuilder) SetAbort(abort context.CancelFunc) { r.abort = abort }

// SetManaged marks the response as read by the provider itself, so the builder does not drive it.
func (r *assistantStreamBuilder) SetManaged(managed bool) { r.managed = managed }

// ClearToolCalls forgets the streamed tool calls.
func (r *assistantStreamBuilder) ClearToolCalls() { compat.Clear(r.toolCalls) }

// NewStreamToolCallDelta is the delta that starts or continues the tool call at index.
func NewStreamToolCallDelta(index int, id, name, argumentsDelta string) StreamToolCallDelta {
	return streamToolCallDelta{index: index, id: id, name: name, argumentsDelta: argumentsDelta}
}

// RawThinking reports whether the provider sends the thinking options as given, as the API's own stream does, instead of through the simple stream's levels and budgets.
func (o StreamOptions) RawThinking() bool { return o.rawThinking }

// SignatureEmpty reports whether the thinking block carries an empty signature a provider streamed, as opposed to none.
func (c ThinkingContent) SignatureEmpty() bool { return c.thinkingSignatureEmpty }

// WithSignatureEmpty returns c marked as carrying an empty signature the provider streamed.
func (c ThinkingContent) WithSignatureEmpty(empty bool) ThinkingContent {
	c.thinkingSignatureEmpty = empty
	return c
}

// SetSplitsAfterCost records that the provider created CacheWrite1h or Reasoning after the other members (Usage.MarshalJSON).
func (u *Usage) SetSplitsAfterCost(splits bool) { u.splitsAfterCost = splits }

// NonObjectArguments is the JSON text of arguments that are valid JSON but not an object; Arguments is nil while it is set.
func (c ToolCall) NonObjectArguments() json.RawMessage { return c.nonObjectArguments }

// ArgumentOrder is the member order the arguments were received in.
func (c ToolCall) ArgumentOrder() SchemaObjectOrder { return c.argumentOrder }

// Order is the member order of the schema's objects.
func (p jsonSchemaToolParameters) Order() SchemaObjectOrder { return p.order }

// Empty reports whether no diagnostic value was set.
func (d diagnosticDetails) Empty() bool { return len(d.values) == 0 }

// NewNodeTransportError is the transport error with Node's message, wrapping cause.
func NewNodeTransportError(message string, cause error) *NodeTransportError {
	return &nodeTransportError{message: message, cause: cause}
}

// NewObservedResponseBody wraps body so the provider reads it as a continuation turn does, through the connection owner.
func NewObservedResponseBody(body io.ReadCloser, owner *BodyReadOwner) *ObservedResponseBody {
	return &observedResponseBody{ReadCloser: body, owner: owner}
}

// Data is the bytes a read delivered.
func (s bodyReadSignal) Data() []byte { return s.data }

// Err is the error a read ended with, io.EOF at the end of the body.
func (s bodyReadSignal) Err() error { return s.err }

// Executor is the executor the turn runs on.
func (t *continuationTurn) Executor() *continuationExecutor { return t.executor }

// NewIncomingMessageReadable is the Readable of a Node http.IncomingMessage.
func NewIncomingMessageReadable(executor *continuationExecutor) *NodeReadable {
	return newNodeReadable(executor, nodeReadableOptions{incomingMessage: true})
}

// Done reports whether the iterator completed.
func (r jsIterResult[T]) Done() bool { return r.done }

// Value is the item the iterator yielded.
func (r jsIterResult[T]) Value() T { return r.value }

// ThinkingBindingControlsBeta is the Anthropic beta that binds replayed signed thinking blocks to the system prompt and tools they were created with.
const ThinkingBindingControlsBeta = thinkingBindingControlsBeta

// Kit entries the provider packages' tests need: they drive the executor and read the ticks the way the Node oracle records them.

func AwaitContinuation[T any](turn *continuationTurn, promise *continuationPromise[T]) T {
	return awaitContinuation[T](turn, promise)
}

type ContinuationTurnKey = continuationTurnKey

func EventPartial(event AssistantMessageEvent) *AssistantMessage {
	return eventPartial(event)
}

func NewAssistantStreamBuilder(ctx context.Context, api API, provider string, model string) *assistantStreamBuilder {
	return newAssistantStreamBuilder(ctx, api, provider, model)
}

func WithContinuationExecutor(ctx context.Context) (context.Context, *continuationExecutor) {
	return withContinuationExecutor(ctx)
}

func (r *AssistantMessageEventStream) ResultContinuation(executor *continuationExecutor) *continuationPromise[*AssistantMessage] {
	return r.resultContinuation(executor)
}

func (r *continuationExecutor) Run(body func(*continuationTurn)) {
	r.run(body)
}

// SetTrace makes the executor call external before each external completion (a Node event-loop macrotask) and microtask before each ready reaction (a Node microtask job).
func (r *continuationExecutor) SetTrace(external, microtask func()) {
	r.trace = &executorTrace{external: external, microtask: microtask}
}

// NewProviderError is an error that carries the status and body of the response it reports, as an SDK error does.
func NewProviderError(message string, status *int, body any) error {
	return &providerError{message: message, status: status, body: body}
}

func bedrockLogin(ctx context.Context, interaction AuthInteraction) (Credential, error) {
	if ctx.Err() != nil {
		return Credential{}, context.Cause(ctx)
	}
	method, err := interaction.Prompt(ctx, AuthSelectPrompt{Message: "Select Amazon Bedrock authentication method:", Options: []AuthSelectOption{
		{ID: "bearer-token", Label: "Bearer token"}, {ID: "aws-profile", Label: "AWS profile"}, {ID: "credential-chain", Label: "Existing AWS credential chain"},
	}})
	if err != nil {
		return Credential{}, err
	}
	if ctx.Err() != nil {
		return Credential{}, context.Cause(ctx)
	}
	if method == "bearer-token" {
		return promptAPIKey(ctx, interaction, "Enter Amazon Bedrock bearer token")
	}
	interaction.Notify(AuthInfoEvent{Message: "Amazon Bedrock supports AWS profiles, IAM credentials, and role-based credentials.", Links: []AuthInfoLink{{Label: "AWS credential provider chain", URL: "https://docs.aws.amazon.com/sdkref/latest/guide/standardized-credentials.html"}}})
	if method == "aws-profile" {
		profile, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Enter AWS profile name"})
		if err != nil {
			return Credential{}, err
		}
		return Credential{Type: CredentialAPIKey, Env: map[string]string{"AWS_PROFILE": profile}}, nil
	}
	if method != "credential-chain" {
		return Credential{}, fmt.Errorf("Unknown Amazon Bedrock auth method: %s", method)
	}
	if _, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Configure AWS credentials, then press Enter to continue"}); err != nil {
		return Credential{}, err
	}
	return Credential{Type: CredentialAPIKey}, nil
}

func vertexLogin(ctx context.Context, interaction AuthInteraction) (Credential, error) {
	if ctx.Err() != nil {
		return Credential{}, context.Cause(ctx)
	}
	method, err := interaction.Prompt(ctx, AuthSelectPrompt{Message: "Select Google Vertex AI authentication method:", Options: []AuthSelectOption{
		{ID: "api-key", Label: "Google Cloud API key"}, {ID: "adc", Label: "Application Default Credentials"}, {ID: "service-account", Label: "Service account credentials file"},
	}})
	if err != nil {
		return Credential{}, err
	}
	if ctx.Err() != nil {
		return Credential{}, context.Cause(ctx)
	}
	if method == "api-key" {
		return promptAPIKey(ctx, interaction, "Enter Google Cloud API key")
	}
	if method != "adc" && method != "service-account" {
		return Credential{}, fmt.Errorf("Unknown Google Vertex AI auth method: %s", method)
	}
	message := "Run `gcloud auth application-default login`, then provide the project and location."
	if method == "service-account" {
		message = "Provide a service account credentials file, project, and location."
	}
	interaction.Notify(AuthInfoEvent{Message: message, Links: []AuthInfoLink{{Label: "Application Default Credentials", URL: "https://cloud.google.com/docs/authentication/provide-credentials-adc"}}})
	project, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Enter Google Cloud project ID"})
	if err != nil {
		return Credential{}, err
	}
	location, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Enter Google Cloud location"})
	if err != nil {
		return Credential{}, err
	}
	env := map[string]string{"GOOGLE_CLOUD_PROJECT": project, "GOOGLE_CLOUD_LOCATION": location}
	if method == "service-account" {
		path, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Enter service account credentials file path"})
		if err != nil {
			return Credential{}, err
		}
		if path != "" {
			env["GOOGLE_APPLICATION_CREDENTIALS"] = path
		}
	}
	return Credential{Type: CredentialAPIKey, Env: env}, nil
}

func cloudflareLogin(gateway bool) func(context.Context, AuthInteraction) (Credential, error) {
	return func(ctx context.Context, interaction AuthInteraction) (Credential, error) {
		credential, err := promptAPIKey(ctx, interaction, "Enter Cloudflare API key")
		if err != nil {
			return Credential{}, err
		}
		accountID, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Enter Cloudflare account ID"})
		if err != nil {
			return Credential{}, err
		}
		credential.Env = map[string]string{cloudflareAccountID: accountID}
		if gateway {
			gatewayID, err := interaction.Prompt(ctx, AuthTextPrompt{Message: "Enter Cloudflare AI Gateway ID"})
			if err != nil {
				return Credential{}, err
			}
			credential.Env[cloudflareGatewayID] = gatewayID
		}
		return credential, nil
	}
}

func promptAPIKey(ctx context.Context, interaction AuthInteraction, message string) (Credential, error) {
	key, err := interaction.Prompt(ctx, AuthSecretPrompt{Message: message})
	if err != nil {
		return Credential{}, err
	}
	credential := Credential{Type: CredentialAPIKey, Key: key}
	if key == "" {
		credential.Extra = map[string]json.RawMessage{"key": json.RawMessage(`""`)}
	}
	return credential, nil
}

// builtinProviderNames mirrors the `name` field of every built-in provider in
// upstream packages/ai/src/providers/*.ts. Upstream renders this name in the
// login selector (interactive-mode.ts:getLoginProviderOptions) and in login
// status labels, so the port must use the same strings.
var builtinProviderNames = compat.OnceValue(func() map[string]string {
	return map[string]string{
		"anthropic": "Anthropic",
		"openai":    "OpenAI",
	}
})

// ProviderDisplayName returns the upstream provider.name for a built-in
// provider, or providerID when the provider is not in the catalog.
func ProviderDisplayName(providerID string) string {
	if name, ok := builtinProviderNames()[providerID]; ok {
		return name
	}
	return providerID
}

// builtinProviderBaseURLs mirrors the `baseUrl` of each built-in provider in upstream packages/ai/src/providers/*.ts. It is the provider-level default that bug reports and provider composition read; model catalogs carry their own per-model base URLs. A provider with no entry declares none upstream.
var builtinProviderBaseURLs = compat.OnceValue(func() map[string]string {
	return map[string]string{
		"anthropic": "https://api.anthropic.com",
		"openai":    "https://api.openai.com/v1",
	}
})

// ProviderBaseURL returns the upstream provider.baseUrl of a built-in provider, or "" when the provider declares none.
func ProviderBaseURL(providerID string) string { return builtinProviderBaseURLs()[providerID] }

type providerRequestOptionsKey struct{}

type providerRequestTimeoutError struct{}

func (*providerRequestTimeoutError) Error() string { return context.DeadlineExceeded.Error() }
func (*providerRequestTimeoutError) Unwrap() error { return context.DeadlineExceeded }

func withProviderRequestOptions(ctx context.Context, options StreamOptions) context.Context {
	if options.MaxRetries != nil {
		ctx = WithProviderMaxRetries(ctx, *options.MaxRetries)
	}
	if options.MaxRetryDelayMs != nil {
		ctx = WithProviderRequestRetry(ctx, ProviderMaxRetries(ctx), options.MaxRetryDelayMs)
	}
	return context.WithValue(ctx, providerRequestOptionsKey{}, options)
}

// providerRequestTransport owns the SDK timeout for one header-establishment attempt. Like OpenAI/Anthropic fetchWithTimeout, receipt of response headers stops that timer; body lifetime remains owned by the request and body reader.
type providerRequestTransport struct{ base http.RoundTripper }

func (t *providerRequestTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	options, _ := request.Context().Value(providerRequestOptionsKey{}).(StreamOptions)
	if options.TimeoutMs == nil {
		return t.base.RoundTrip(request)
	}
	ctx, cancel := context.WithCancelCause(request.Context())
	delay := time.Duration(*options.TimeoutMs) * time.Millisecond
	if *options.TimeoutMs == 0 {
		// Node's setTimeout keeps an explicit zero armed and schedules it after one millisecond.
		delay = time.Millisecond
	}
	timer := time.AfterFunc(delay, func() { cancel(&providerRequestTimeoutError{}) })
	response, err := t.base.RoundTrip(request.WithContext(ctx))
	timer.Stop()
	if err != nil {
		cause := context.Cause(ctx)
		cancel(nil)
		if cause != nil {
			return nil, cause
		}
		return nil, err
	}
	response.Body = &providerResponseBody{ReadCloser: response.Body, cancel: cancel}
	return response, nil
}
func (t *providerRequestTransport) CloseIdleConnections() {
	if closer, ok := t.base.(interface{ CloseIdleConnections() }); ok {
		closer.CloseIdleConnections()
	}
}

type providerResponseBody struct {
	io.ReadCloser
	cancel context.CancelCauseFunc
}

func (b *providerResponseBody) Close() error { err := b.ReadCloser.Close(); b.cancel(nil); return err }

// Ports packages/ai/src/utils/headers.ts
// headersToRecord mirrors Headers.entries, including its last set-cookie value.
func headersToRecord(headers http.Header) map[string]string {
	out := make(map[string]string, len(headers))
	for name, values := range headers {
		key := strings.ToLower(name)
		if len(values) == 0 {
			continue
		}
		if key == "set-cookie" {
			out[key] = values[len(values)-1]
		} else {
			out[key] = strings.Join(values, ", ")
		}
	}
	return out
}

func observeProviderResponse(ctx context.Context, opts StreamOptions, response *http.Response, model *Model) error {
	if opts.OnResponse == nil {
		return nil
	}
	return opts.OnResponse(ctx, ProviderResponse{Status: response.StatusCode, Headers: headersToRecord(response.Header)}, model)
}

// defaultProviderMaxRetryDelayMs mirrors upstream provider-retry.ts
// DEFAULT_MAX_RETRY_DELAY_MS: a server-requested retry delay above this cap
// fails the request instead of waiting.
const defaultProviderMaxRetryDelayMs = 60_000

// Package-global provider-request retry policy, resolved from
// retry.provider.{maxRetries,maxRetryDelayMs}. maxRetries defaults to 0, so the
// retry transport is inert (one attempt, no retries) unless a user opts in -
// identical to the pre-configuration behavior. Mirrors upstream, where the SDK
// is always invoked with maxRetries:0 and retryProviderRequest supplies the
// retry loop from these same settings.
var (
	configuredProviderMaxRetries      atomic.Int64
	configuredProviderMaxRetryDelayMs atomic.Int64
)

func init() {
	configuredProviderMaxRetryDelayMs.Store(defaultProviderMaxRetryDelayMs)
}

// providerRetryJitter returns a value in [0,1) used to spread exponential
// backoff. It is a seam so tests can make the delay deterministic; production
// uses the same downward jitter as upstream's Math.random().
var providerRetryJitter = rand.Float64

// ConfigureProviderRetry sets the package-global provider-request retry policy.
// It mirrors the resolution of retry.provider.maxRetries / maxRetryDelayMs from
// settings (sdk.ts passes both into retryProviderRequest). maxRetries<=0 leaves
// the retry transport inert. Mirrors ConfigureHTTPDispatcher's global-config
// pattern for the sibling retry.provider.timeoutMs.
func ConfigureProviderRetry(maxRetries, maxRetryDelayMs int) error {
	if maxRetries < 0 {
		return fmt.Errorf("invalid provider maxRetries: %d", maxRetries)
	}
	if maxRetryDelayMs < 0 {
		return fmt.Errorf("invalid provider maxRetryDelayMs: %d", maxRetryDelayMs)
	}
	configuredProviderMaxRetries.Store(int64(maxRetries))
	configuredProviderMaxRetryDelayMs.Store(int64(maxRetryDelayMs))
	return nil
}

type providerMaxRetriesKey struct{}
type providerMaxRetryDelayKey struct{}

// WithProviderRequestRetry binds an independent caller's retry policy. A nil
// delay uses Pi's provider default rather than another Session's configuration.
func WithProviderRequestRetry(ctx context.Context, maxRetries int, maxRetryDelayMs *int) context.Context {
	delay := defaultProviderMaxRetryDelayMs
	if maxRetryDelayMs != nil {
		delay = compat.Max(0, *maxRetryDelayMs)
	}
	return context.WithValue(WithProviderMaxRetries(ctx, maxRetries), providerMaxRetryDelayKey{}, delay)
}

// providerRetryStreamOptions resolves the retry budget a provider that runs retryProviderRequest itself, rather than through the transport, must use: the options' own values, else the request context's override, else retry.provider.
func providerRetryStreamOptions(ctx context.Context, options StreamOptions) StreamOptions {
	if options.MaxRetries == nil {
		options.MaxRetries = compat.Ptr(ProviderMaxRetries(ctx))
	}
	if options.MaxRetryDelayMs == nil {
		delay, ok := ctx.Value(providerMaxRetryDelayKey{}).(int)
		if !ok {
			delay = int(configuredProviderMaxRetryDelayMs.Load())
		}
		options.MaxRetryDelayMs = &delay
	}
	return options
}

// WithProviderMaxRetries returns a context whose provider requests retry at
// most maxRetries times, overriding retry.provider.maxRetries. It carries
// upstream's per-request StreamOptions.maxRetries, which the transport-level
// retry policy cannot see.
func WithProviderMaxRetries(ctx context.Context, maxRetries int) context.Context {
	return context.WithValue(ctx, providerMaxRetriesKey{}, compat.Max(0, maxRetries))
}

// ProviderMaxRetries is the retry budget for requests made with ctx: the
// WithProviderMaxRetries override, else retry.provider.maxRetries.
func ProviderMaxRetries(ctx context.Context) int {
	if maxRetries, ok := ctx.Value(providerMaxRetriesKey{}).(int); ok {
		return maxRetries
	}
	return int(configuredProviderMaxRetries.Load())
}

// ConfiguredProviderRetry returns the currently configured provider retry
// policy: maxRetries and maxRetryDelayMs.
func ConfiguredProviderRetry() (maxRetries, maxRetryDelayMs int) {
	return int(configuredProviderMaxRetries.Load()), int(configuredProviderMaxRetryDelayMs.Load())
}

// isRetryableProviderResponse ports isRetryableProviderError. status 0 means no
// response was received (network failure), which upstream treats as an
// undefined status and retries.
func isRetryableProviderResponse(status int, headers http.Header) bool {
	switch headers.Get("x-should-retry") {
	case "true":
		return true
	case "false":
		return false
	}
	if status == 0 {
		return true
	}
	return status == 408 || status == 409 || status == 429 || status >= 500
}

// providerRetryDelayError is validateServerRetryDelayMs's failure: "Server requested Ns retry delay (max: Ms)" followed by the provider error's
// message. A transport-level retry has only the status line and the body, so it records them for the API module to compose that message the way
// its SDK does.
type providerRetryDelayError struct {
	head string
	tail string
	// status and body are the failed response's, set by retryTransport.
	status int
	body   []byte
}

func (err *providerRetryDelayError) Error() string { return err.head + ". " + err.tail }

// validateServerRetryDelay ports validateServerRetryDelayMs: a server-requested
// delay above the cap fails the request with the requested delay surfaced, so
// higher-level (agent) retry can handle it with user visibility. A cap of 0
// disables the limit. providerMsg is the provider's status line, the
// transport-level analog of the SDK APIError message upstream appends.
func validateServerRetryDelay(delayMs float64, maxRetryDelayMs int, providerMsg string) (time.Duration, error) {
	maxDelayMs := maxRetryDelayMs
	if maxDelayMs > 0 && delayMs > float64(maxDelayMs) {
		return 0, &providerRetryDelayError{
			head: fmt.Sprintf("Server requested %ds retry delay (max: %ds)", int(math.Ceil(delayMs/1000)), int(math.Ceil(float64(maxDelayMs)/1000))),
			tail: providerMsg,
		}
	}
	return time.Duration(delayMs) * time.Millisecond, nil
}

var jsFloatPrefix = lazyregexp.New(`^[+-]?(?:Infinity|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)`)

// jsParseFloat is Number.parseFloat: it reads the longest numeric prefix after leading whitespace and returns NaN when there is none.
func jsParseFloat(value string) float64 {
	value = strings.TrimLeftFunc(value, func(r rune) bool { return r == '\ufeff' || r != '\u0085' && unicode.IsSpace(r) })
	prefix := jsFloatPrefix.FindString(value)
	if prefix == "" {
		return math.NaN()
	}
	// A range error carries the Infinity value required by Number.parseFloat.
	parsed, _ := strconv.ParseFloat(prefix, 64)
	return parsed
}

// providerRetryDelay ports getRetryDelayMs (provider-retry.ts:52-66): a finite server-requested delay (retry-after-ms,
// or retry-after as seconds or any date Date.parse accepts) capped by maxRetryDelayMs, otherwise exponential backoff
// min(0.5*2^i, 8)s with downward jitter. A header whose delay is not finite (an unparseable date, Infinity) falls
// through to the next source. Server-requested delays are cap-validated; the exponential fallback is not (it never
// exceeds 8s).
func providerRetryDelay(headers http.Header, retryIndex, maxRetryDelayMs int, providerMsg string) (time.Duration, error) {
	if v := headers.Get("retry-after-ms"); v != "" {
		if ms := jsParseFloat(v); !math.IsNaN(ms) && !math.IsInf(ms, 0) {
			return validateServerRetryDelay(ms, maxRetryDelayMs, providerMsg)
		}
	}
	if v := headers.Get("retry-after"); v != "" {
		var delayMs float64
		if seconds := jsParseFloat(v); !math.IsNaN(seconds) {
			delayMs = seconds * 1000
		} else {
			// provider-retry.ts:60: Date.parse(retryAfter) - Date.now(); an unparseable date is NaN and falls through.
			delayMs = jsDateParse(v) - float64(time.Now().UnixMilli())
		}
		if !math.IsNaN(delayMs) && !math.IsInf(delayMs, 0) {
			return validateServerRetryDelay(delayMs, maxRetryDelayMs, providerMsg)
		}
	}
	exponentialMs := math.Min(0.5*math.Pow(2, float64(retryIndex)), 8) * 1000
	jitteredMs := exponentialMs * (1 - float64(providerRetryJitter()*0.25))
	return time.Duration(jitteredMs) * time.Millisecond, nil
}

// abortableSleep waits for d or context cancellation, whichever comes first,
// mirroring upstream's interruptible abortableSleep.
func abortableSleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			return nil
		}
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

// ProviderRequestError is the failure shape retryProviderRequest classifies (provider-retry.ts ProviderError): an optional
// HTTP status and the response headers. A nil status is a failure with no response, which is retried.
type ProviderRequestError interface {
	error
	ProviderStatus() *int
	ProviderHeaders() http.Header
}

// ProviderRetryOptions is provider-retry.ts ProviderRetryOptions; the signal is RetryProviderRequest's context.
type ProviderRetryOptions struct {
	// MaxRetries is the retry budget after a retryable failure. Nil means 0.
	MaxRetries *int
	// MaxRetryDelayMs caps a server-requested retry delay. Nil means 60000; 0 disables the cap.
	MaxRetryDelayMs *int
	// NoRetryStatuses are HTTP statuses that fail at once although the default policy would retry them.
	NoRetryStatuses []int
	// OnErrorResponse is called for each failed attempt carrying an HTTP status, before the retry decision.
	OnErrorResponse func(ProviderResponse) error
}

// errProviderRequestAborted is provider-retry.ts createAbortError: an Error named AbortError.
var errProviderRequestAborted = errors.New("Request aborted")

// RetryProviderRequest ports provider-retry.ts retryProviderRequest: the request runs again after a retryable
// ProviderRequestError, the backoff sleep is interruptible by ctx, and a provider-requested delay above MaxRetryDelayMs
// fails at once. A failure that is not a ProviderRequestError, or whose status is in NoRetryStatuses, is returned as is.
func RetryProviderRequest[T any](ctx context.Context, request func() (T, error), options ProviderRetryOptions) (T, error) {
	var zero T
	maxRetries := 0
	if options.MaxRetries != nil {
		maxRetries = *options.MaxRetries
	}
	maxRetryDelayMs := defaultProviderMaxRetryDelayMs
	if options.MaxRetryDelayMs != nil {
		maxRetryDelayMs = *options.MaxRetryDelayMs
	}
	retriesRemaining := maxRetries
	for {
		value, err := request()
		if err == nil {
			return value, nil
		}
		if ctx.Err() != nil {
			return zero, errProviderRequestAborted
		}
		failure, ok := compat.AsType[ProviderRequestError](err)
		if ok && failure.ProviderStatus() != nil && options.OnErrorResponse != nil {
			headers := map[string]string{}
			if rawHeaders := failure.ProviderHeaders(); rawHeaders != nil {
				headers = headersToRecord(rawHeaders)
			}
			if cbErr := options.OnErrorResponse(ProviderResponse{Status: *failure.ProviderStatus(), Headers: headers}); cbErr != nil {
				return zero, cbErr
			}
		}
		if retriesRemaining <= 0 || !ok {
			return zero, err
		}
		status, headers := 0, failure.ProviderHeaders()
		if reported := failure.ProviderStatus(); reported != nil {
			status = *reported
		}
		if !isRetryableProviderResponse(status, headers) {
			return zero, err
		}
		if status != 0 && slices.Contains(options.NoRetryStatuses, status) {
			return zero, err
		}
		retryIndex := maxRetries - retriesRemaining
		retriesRemaining--
		delay, delayErr := providerRetryDelay(headers, retryIndex, maxRetryDelayMs, failure.Error())
		if delayErr != nil {
			return zero, delayErr
		}
		if abortableSleep(ctx, delay) != nil {
			return zero, errProviderRequestAborted
		}
	}
}

// retryTransport wraps a base RoundTripper with the provider retry policy,
// reproducing upstream's retryProviderRequest. It retries only the initial
// request and its response headers: the RoundTrip boundary, which for a
// streaming response returns before the SSE body is read, matching upstream
// wrapping only `create().withResponse()`. Mid-stream errors are not retried.
type retryErrorResponseKey struct{}

// retryCallbackError marks an error returned by an OnResponse / onRetryResponse callback inside
// retryTransport so callers unwrap it cleanly instead of decorating it as an HTTP transport error.
type retryCallbackError struct {
	err error
}

func (e *retryCallbackError) Error() string { return e.err.Error() }
func (e *retryCallbackError) Unwrap() error { return e.err }

// withRetryErrorResponse attaches a callback invoked by retryTransport on each non-2xx HTTP response
// consumed by a retry attempt (before the retry delay). The final non-2xx response returned to the
// caller is observed by the caller itself.
func withRetryErrorResponse(ctx context.Context, fn func(*http.Response) error) context.Context {
	if fn == nil {
		return ctx
	}
	return context.WithValue(ctx, retryErrorResponseKey{}, fn)
}

type retryTransport struct {
	base http.RoundTripper
	// onRetryResponse observes responses consumed by retry handling rather than returned to the caller.
	onRetryResponse func(*http.Response) error
}

func (t *retryTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	maxRetries := ProviderMaxRetries(req.Context())
	if maxRetries <= 0 {
		return t.base.RoundTrip(req)
	}
	maxRetryDelayMs, ok := req.Context().Value(providerMaxRetryDelayKey{}).(int)
	if !ok {
		maxRetryDelayMs = int(configuredProviderMaxRetryDelayMs.Load())
	}
	retriesRemaining := maxRetries
	// A RoundTripper must not modify the caller's request, and the base
	// transport may still be reading the previous attempt's Body after an early
	// response (a 503 with Connection: close). Each retry therefore sends its
	// own clone with a fresh body and never writes req.Body.
	attemptReq := req
	for {
		resp, err := t.base.RoundTrip(attemptReq)

		// Cancellation takes precedence over the retryable check, mirroring
		// upstream's signal check before classifying the error.
		if ctxErr := req.Context().Err(); ctxErr != nil {
			drainClose(resp)
			return nil, ctxErr
		}

		status := 0
		var headers http.Header
		providerMsg := "provider request failed"
		if err == nil {
			status = resp.StatusCode
			headers = resp.Header
			providerMsg = resp.Status
			if status >= 200 && status < 300 {
				return resp, nil
			}
		}

		if retriesRemaining <= 0 || !isRetryableProviderResponse(status, headers) {
			return resp, err
		}

		// Retrying re-sends the request body; skip if it cannot be rewound.
		if req.Body != nil && req.GetBody == nil {
			return resp, err
		}

		if resp != nil {
			if observeErrFn, ok := req.Context().Value(retryErrorResponseKey{}).(func(*http.Response) error); ok && observeErrFn != nil {
				if observeErr := observeErrFn(resp); observeErr != nil {
					drainClose(resp)
					return nil, &retryCallbackError{err: observeErr}
				}
			}
			if t.onRetryResponse != nil {
				if observeErr := t.onRetryResponse(resp); observeErr != nil {
					drainClose(resp)
					return nil, &retryCallbackError{err: observeErr}
				}
			}
		}
		retryIndex := maxRetries - retriesRemaining
		delay, delayErr := providerRetryDelay(headers, retryIndex, maxRetryDelayMs, providerMsg)
		if delayErr != nil {
			if exceeded, ok := compat.AsType[*providerRetryDelayError](delayErr); ok && resp != nil {
				exceeded.status = resp.StatusCode
			}
			// The SDK error used by Pi's retry policy already carries the response body.
			if resp != nil && resp.Body != nil {
				body, readErr := readWebText(resp.Body)
				_ = resp.Body.Close()
				if ctxErr := req.Context().Err(); ctxErr != nil {
					return nil, ctxErr
				}
				if readErr != nil {
					return nil, fmt.Errorf("%w: %w", delayErr, readErr)
				}
				if len(body) > 0 {
					if exceeded, ok := compat.AsType[*providerRetryDelayError](delayErr); ok {
						exceeded.body = body
						exceeded.tail += ". " + string(body)
						return nil, exceeded
					}
					return nil, fmt.Errorf("%w. %s", delayErr, body)
				}
			}
			return nil, delayErr
		}

		drainClose(resp)
		attemptReq = req.Clone(req.Context())
		if req.GetBody != nil {
			newBody, gbErr := req.GetBody()
			if gbErr != nil {
				return nil, gbErr
			}
			attemptReq.Body = newBody
		}
		retriesRemaining--

		if sleepErr := abortableSleep(req.Context(), delay); sleepErr != nil {
			return nil, sleepErr
		}
	}
}

// drainClose discards and closes a failed response body so the connection can
// be reused for the retry. The drain is bounded; error bodies are small.
func drainClose(resp *http.Response) {
	if resp == nil || resp.Body == nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
	_ = resp.Body.Close()
}

// Ports the onProviderStreamEvent call sites of packages/ai/src/api/*.ts.

// providerEventModel is the model an OnProviderStreamEvent observer receives: the selected model when the provider was configured from one, otherwise the identity the provider knows.
func providerEventModel(selected *Model, api API, providerID, id string) *Model {
	if selected != nil {
		return selected
	}
	return &Model{ID: id, ProviderMeta: ProviderMetadata{ProviderID: providerID, API: api}}
}

// outputAPI is the api of the assistant message a stream builds: the selected model's api, as every api module's createOutput and the lazy
// setup error copy `api: model.api` (mistral-conversations.ts:221, openai-completions.ts:316, anthropic-messages.ts:585, lazy.ts:8). The
// module's own api applies when no model was selected or the model names none.
func outputAPI(selected *Model, module API) API {
	if selected != nil && selected.ProviderMeta.API != "" {
		return selected.ProviderMeta.API
	}
	return module
}

// setProviderEventObserver binds opts.OnProviderStreamEvent to the request. Without the option, observeProviderEvent does nothing.
func (builder *assistantStreamBuilder) setProviderEventObserver(opts StreamOptions, model *Model) {
	if opts.OnProviderStreamEvent == nil {
		return
	}
	ctx := builder.ctx
	builder.providerEventOption = opts.OnProviderStreamEvent
	builder.providerEventModel = model
	builder.providerEventWanted = opts.ProviderStreamEventWanted
	builder.providerEvent = func(data any) error { return opts.OnProviderStreamEvent(ctx, data, model) }
}

// observeProviderEvent hands the parsed JSON form of one wire event to the observer before the adapter normalizes it. The observer's error ends
// the request. Upstream awaits the callback at every call site, so a successful call is one microtask hop even when no observer is set.
func (builder *assistantStreamBuilder) observeProviderEvent(raw []byte) error {
	if builder.providerEvent == nil {
		builder.awaitProviderEvent()
		return nil
	}
	// An observer with nothing to do would return nil, so a wire event that is certain to parse is not parsed for it.
	if builder.providerEventWanted != nil && jsonParsesAsValue(raw) && !builder.awaitProviderEventUnlessWanted() {
		return nil
	}
	builder.settleDeferred()
	return builder.observeProviderEventJSON(raw, false)
}

// observeValidProviderEvent is observeProviderEvent for the text of a wire event that the adapter's decoder already accepted with json.Valid, so deciding whether an unwanted observer may skip it does not validate it again.
func (builder *assistantStreamBuilder) observeValidProviderEvent(text string) error {
	if builder.providerEvent == nil {
		builder.awaitProviderEvent()
		return nil
	}
	if builder.providerEventWanted != nil && validJSONParsesAsValue(text) && !builder.awaitProviderEventUnlessWanted() {
		return nil
	}
	builder.settleDeferred()
	return builder.observeProviderEventJSON([]byte(text), false)
}

func (builder *assistantStreamBuilder) observeProviderEventJSON(raw []byte, normalizeOpenAICompletions bool) error {
	var data any
	if err := json.Unmarshal(raw, &data); err != nil {
		return err
	}
	if normalizeOpenAICompletions {
		normalizeOpenAIChatCompletionChunkEvent(data)
	}
	return builder.observeProviderEventData(data)
}

// observeOpenAICompletionsProviderEvent is observeValidProviderEvent for openai-completions,
// normalizing choices[].finish_reason to null when absent to match openai 7.59.0
// normalizeChatCompletionStream (lib/chat-completions/streaming.mjs:1-22).
func (builder *assistantStreamBuilder) observeOpenAICompletionsProviderEvent(text string) error {
	if builder.providerEvent == nil {
		builder.awaitProviderEvent()
		return nil
	}
	if builder.providerEventWanted != nil && validJSONParsesAsValue(text) && !builder.awaitProviderEventUnlessWanted() {
		return nil
	}
	builder.settleDeferred()
	return builder.observeProviderEventJSON([]byte(text), true)
}

// observeDecodedOpenAICompletionsProviderEvent is observeDecodedProviderEvent for openai-completions.
// When allChoicesHaveFinishReason is true, the fast chunk decoder already proved every choice carries
// finish_reason (or choices is absent/empty), so no normalization pass is needed.
func (builder *assistantStreamBuilder) observeDecodedOpenAICompletionsProviderEvent(text string, parsesAsValue, allChoicesHaveFinishReason bool) error {
	if builder.providerEvent == nil {
		builder.awaitProviderEvent()
		return nil
	}
	if builder.providerEventWanted != nil && parsesAsValue && !builder.awaitProviderEventUnlessWanted() {
		return nil
	}
	builder.settleDeferred()
	return builder.observeProviderEventJSON([]byte(text), !allChoicesHaveFinishReason)
}

// normalizeOpenAIChatCompletionChunkEvent mirrors openai 7.59.0 normalizeChatCompletionChunk
// (lib/chat-completions/streaming.mjs:1-11) in place on a decoded JSON value: when chunk.choices
// is an array, every object choice lacking a finish_reason key gets finish_reason: nil.
// Zero allocations when every choice already carries finish_reason or choices is absent/empty/non-array.
func normalizeOpenAIChatCompletionChunkEvent(data any) {
	chunk, ok := data.(map[string]any)
	if !ok {
		return
	}
	choices, ok := chunk["choices"].([]any)
	if !ok || len(choices) == 0 {
		return
	}
	for _, item := range choices {
		choice, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if _, present := choice["finish_reason"]; !present {
			choice["finish_reason"] = nil
		}
	}
}

// jsonParsesAsValue reports that json.Unmarshal of raw into an any succeeds. A false answer only means it is not certain: raw is not valid JSON, or it holds a number with an exponent or of more than 300 characters, which may overflow a float64.
func jsonParsesAsValue(raw []byte) bool {
	return json.Valid(raw) && validJSONParsesAsValue(raw)
}

// recordScanHook, when a test sets it, is told of each pass over a wire record's bytes that is not the decode that reads the record: json.Valid in the stream decoder (recordScanValid) and validJSONParsesAsValue for an event observer (recordScanObserver), with the record's length. It is nil in production, so a pass costs one nil check beside the scan of the record's bytes.
var recordScanHook func(pass recordScanPass, bytes int)

type recordScanPass uint8

const (
	recordScanValid recordScanPass = iota
	recordScanObserver
)

// jsonValidRecord is json.Valid of a wire record the stream decoder checks.
func jsonValidRecord(data []byte) bool {
	if recordScanHook != nil {
		recordScanHook(recordScanValid, len(data))
	}
	return json.Valid(data)
}

// validJSONParsesAsValue is jsonParsesAsValue for raw that json.Valid accepts: false when it holds a number with an exponent or of more than 300 characters.
func validJSONParsesAsValue[T string | []byte](raw T) bool {
	if recordScanHook != nil {
		recordScanHook(recordScanObserver, len(raw))
	}
	inString := false
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if inString {
			switch c {
			case '\\':
				i++
			case '"':
				inString = false
			}
			continue
		}
		switch {
		case c == '"':
			inString = true
		case c == '-' || c >= '0' && c <= '9':
			start := i
			for i+1 < len(raw) && strings.IndexByte("0123456789.eE+-", raw[i+1]) >= 0 {
				i++
				if raw[i] == 'e' || raw[i] == 'E' {
					return false
				}
			}
			if i+1-start > 300 {
				return false
			}
		}
	}
	return true
}

// observeProviderEventData is observeProviderEvent for an adapter whose parsed event is not JSON, such as an SDK union member.
func (builder *assistantStreamBuilder) observeProviderEventData(data any) error {
	if builder.providerEvent != nil {
		builder.settleDeferred()
		if err := builder.providerEvent(data); err != nil {
			return err
		}
	}
	builder.awaitProviderEvent()
	return nil
}

// awaitProviderEvent is the microtask hop of `await options?.onProviderStreamEvent?.(...)` when no callback runs. The awaits the response turn deferred are made first, in the same row.
func (builder *assistantStreamBuilder) awaitProviderEvent() {
	if builder.turn != nil {
		suspendContinuation(builder.turn)
	}
}

// awaitProviderEventUnlessWanted asks the observer whether it wants the wire event where the observer would be called, after the awaits the response turn deferred, and unless it does makes the observer's hop in the same row. It reports the answer; the caller observes a wanted event.
func (builder *assistantStreamBuilder) awaitProviderEventUnlessWanted() bool {
	if builder.turn == nil {
		return builder.providerEventWanted()
	}
	return builder.turn.awaitResolvedUnless(builder.providerEventWanted)
}

// settleDeferred makes the awaits the response turn deferred (deferContinuation) before an observer runs.
func (builder *assistantStreamBuilder) settleDeferred() {
	if builder.turn != nil {
		builder.turn.settleDeferred()
	}
}

// observeCodexFrame observes one raw Codex frame before mapCodexEvents maps it. parseWebSocket (openai-codex-responses.ts:1331-1345) never queues a frame that JSON.parse rejects or a null value, whose `type` read throws, so neither reaches the observer; the mapper reports them.
func (builder *assistantStreamBuilder) observeCodexFrame(frame []byte) error {
	if builder.providerEvent == nil || !json.Valid(frame) || string(bytes.TrimSpace(frame)) == "null" {
		return nil
	}
	return builder.observeProviderEvent(frame)
}

// LazyAPICapabilities declares optional methods without loading the implementation.
type LazyAPICapabilities struct {
	FetchDeferred  bool
	CancelDeferred bool
}

// LazyStream returns before setup runs. Setup starts in the first promise reaction after the call, as the continuation of an async function whose first statement awaits; use LazyStreamSync when Pi's setup has no await before its provider call. The producer owns cancellation and its final event/result; forwarding never replaces an established terminal value with an iterator cancellation.
func LazyStream(ctx context.Context, model *Model, setup func(context.Context) (*AssistantMessageEventStream, error), observer ...LazyStreamObserver) *AssistantMessageEventStream {
	//portlint:allow asyncorder the continuation queue inside startLazyStream is the ordering point: body runs on the queue, and the observer is called from that queue
	return startLazyStream(ctx, model, setup, func(body func()) { go body() }, newLazyObservation(observer)) //portlint:allow golifetime the setup goroutine is owned by ctx and the producer (see the doc comment), which ends the stream
}

// LazyStreamSync is LazyStream for a setup that never awaits before it returns its stream. Like an async function without an await, setup runs to completion in the caller's synchronous prefix, before LazyStreamSync returns, and only the forwarding reaction is queued (packages/ai/src/api/lazy.ts:48-50). A caller that already owns the shared continuation queue runs setup inline; any other caller first acquires the queue.
func LazyStreamSync(ctx context.Context, model *Model, setup func(context.Context) (*AssistantMessageEventStream, error), observer ...LazyStreamObserver) *AssistantMessageEventStream {
	//portlint:allow asyncorder the continuation queue inside startLazyStreamSync is the ordering point: body runs on the queue, and the observer is called from that queue
	return startLazyStreamSync(ctx, model, setup, func(body func()) { go body() }, newLazyObservation(observer)) //portlint:allow golifetime the setup goroutine is owned by ctx and the producer (see the doc comment), which ends the stream
}

// LazyStreamObserver is a synchronous, read-only observation of the stream's existing forwarding path (lazy.ts LazyStreamObserver). OnEvent runs after each event is pushed to the outer stream, and OnResult once after the outer stream ends; a nil member is an omitted method, and OnResult receives nil for Pi's undefined result.
type LazyStreamObserver struct {
	OnEvent  func(AssistantMessageEvent)
	OnResult func(*AssistantMessage)
}

// lazyObservation is lazyStream's `observer` plus its `observedResult` guard: the result is observed once, whichever of the forwarding and the setup-failure path reaches it first. A nil *lazyObservation is the omitted observer. Its methods run inside the forwarding turn, one at a time.
type lazyObservation struct {
	observer LazyStreamObserver
	resulted bool
}

func newLazyObservation(observer []LazyStreamObserver) *lazyObservation {
	if len(observer) == 0 {
		return nil
	}
	return &lazyObservation{observer: observer[0]}
}

func (o *lazyObservation) onEvent(event AssistantMessageEvent) {
	if o != nil && o.observer.OnEvent != nil {
		o.observer.OnEvent(event)
	}
}

func (o *lazyObservation) onResult(result *AssistantMessage) {
	if o == nil || o.resulted {
		return
	}
	o.resulted = true
	if o.observer.OnResult != nil {
		o.observer.OnResult(result)
	}
}

type lazySetupResult struct {
	stream *AssistantMessageEventStream
	err    error
}

// startLazyStream models lazyStream(model, async () => { await x; ... }): the reserved turn is the await continuation that runs setup, and the setup promise settles when it returns.
func startLazyStream(ctx context.Context, model *Model, setup func(context.Context) (*AssistantMessageEventStream, error), launch func(func()), observation *lazyObservation) *AssistantMessageEventStream {
	ctx, executor := withContinuationExecutor(ctx)
	outer := NewAssistantMessageEventStream()
	outer.executor = executor
	turn := executor.newTurn()
	// Without an observer the closures capture nothing for it, so the unobserved path allocates as it did before observers existed.
	if observation == nil {
		launch(func() {
			turn.run(func(turn *continuationTurn) {
				inner, err := setup(context.WithValue(ctx, continuationTurnKey{}, turn))
				settled := newContinuationPromise[lazySetupResult](executor)
				settled.resolve(lazySetupResult{stream: inner, err: err})
				prepared := awaitContinuation(turn, settled)
				forwardLazySetup(ctx, turn, executor, outer, model, prepared.stream, prepared.err, nil)
			})
		})
		return outer
	}
	launch(func() {
		turn.run(func(turn *continuationTurn) {
			inner, err := setup(context.WithValue(ctx, continuationTurnKey{}, turn))
			settled := newContinuationPromise[lazySetupResult](executor)
			settled.resolve(lazySetupResult{stream: inner, err: err})
			prepared := awaitContinuation(turn, settled)
			forwardLazySetup(ctx, turn, executor, outer, model, prepared.stream, prepared.err, observation)
		})
	})
	return outer
}

// startLazyStreamSync models lazyStream(model, async () => { ...no await... }): setup completes in the caller's tick, and `setup().then(forwardStream)` registers its reaction on an already fulfilled promise before lazyStream returns.
func startLazyStreamSync(ctx context.Context, model *Model, setup func(context.Context) (*AssistantMessageEventStream, error), launch func(func()), observation *lazyObservation) *AssistantMessageEventStream {
	ctx, executor := withContinuationExecutor(ctx)
	outer := NewAssistantMessageEventStream()
	outer.executor = executor
	var prepared lazySetupResult
	var forward *continuationTurn
	// The forwarding reaction is registered while the setup turn still runs, so it queues behind every reaction setup already queued and ahead of any that a released producer queues later. A caller that does not own the queue must not register it after its acquired turn releases: the release drains a buffered producer, and the goroutine's later registration would land behind that whole response.
	run := func(ctx context.Context) {
		prepared.stream, prepared.err = setup(ctx)
		settled := newContinuationPromise[lazySetupResult](executor)
		settled.resolve(prepared)
		forward = executor.newDeferredTurn()
		settled.onResolved(func(lazySetupResult) { forward.grant() })
	}
	if owned := ownedContinuationTurn(ctx, executor); owned != nil {
		run(context.WithValue(ctx, continuationTurnKey{}, owned))
	} else {
		executor.run(func(turn *continuationTurn) { run(context.WithValue(ctx, continuationTurnKey{}, turn)) })
	}
	if observation == nil {
		launch(func() {
			forward.run(func(turn *continuationTurn) {
				forwardLazySetup(ctx, turn, executor, outer, model, prepared.stream, prepared.err, nil)
			})
		})
		return outer
	}
	launch(func() {
		forward.run(func(turn *continuationTurn) {
			forwardLazySetup(ctx, turn, executor, outer, model, prepared.stream, prepared.err, observation)
		})
	})
	return outer
}

// ownedContinuationTurn returns the turn currently executing the caller, or nil when the caller does not own the queue. A callback owns it when its context carries the running turn or the running observation.
func ownedContinuationTurn(ctx context.Context, executor *continuationExecutor) *continuationTurn {
	executor.mu.Lock()
	active := executor.active
	executor.mu.Unlock()
	if active == nil {
		return nil
	}
	if turn, _ := ctx.Value(continuationTurnKey{}).(*continuationTurn); turn == active {
		return active
	}
	if observation := StreamObservationFromContext(ctx); observation != nil && observation.turn == active {
		return active
	}
	return nil
}

// lazySetupError is a failure a Go provider raises from Stream for work Pi performs in lazyStream's setup outside the API module (azure.ts azureStreams resolving the endpoint), so it stays a setup rejection.
type lazySetupError struct{ err error }

func (e *lazySetupError) Error() string { return e.err.Error() }
func (e *lazySetupError) Unwrap() error { return e.err }

// APIModuleStream calls an API module's Go stream. Pi's API modules catch their own failures inside the stream they return
// (for example google-generative-ai.ts:288-298, azure-openai-responses.ts:115-125), so a Go provider's Stream error ends
// that stream instead: the module's message, timestamp from the call before errorMessage, with the abort-aware stop reason
// (`options?.signal?.aborted ? "aborted" : "error"`). A lazySetupError stays a returned error for lazyStream's setup.
func APIModuleStream(ctx context.Context, model *Model, stream func(context.Context) (*AssistantMessageEventStream, error)) (*AssistantMessageEventStream, error) {
	var api API
	if model != nil {
		api = model.ProviderMeta.API
	}
	return apiModuleStreamAs(ctx, api, model, stream)
}

// apiModuleStreamAs is APIModuleStream for a module whose output message carries api, which is not the model's for every module (apiModuleOutputAPI).
func apiModuleStreamAs(ctx context.Context, api API, model *Model, stream func(context.Context) (*AssistantMessageEventStream, error)) (*AssistantMessageEventStream, error) {
	//portlint:allow clock the module's stream and its output literal take Date.now() and performance.now() when the module starts (event-stream.ts:98-99, google-generative-ai.ts:64 and :83; lazy.ts:50 for setup); ai's clock seams are per-struct (oauth, bedrock backoff), none covers module streams
	started := time.Now()
	inner, err := stream(ctx)
	if err == nil {
		return inner, nil
	}
	return apiModuleFailure(ctx, api, model, started, err)
}

// apiModuleFailure is the catch block of an API module's stream: the module's message ends its stream with the abort-aware stop reason. A lazySetupError or a missing model stays the returned error.
// started is the one reading of the clock at the module's call: it stamps the failed stream (wall time and monotonic reading) and then the message, so the message is timed from the call, as a module whose stream exists before its request is.
func apiModuleFailure(ctx context.Context, api API, model *Model, started time.Time, err error) (*AssistantMessageEventStream, error) {
	if _, setup := compat.AsType[*lazySetupError](err); setup || model == nil {
		return nil, err
	}
	reason := StopReasonError
	if ctx.Err() != nil {
		reason = StopReasonAborted
	}
	builder := newObservedProviderBuilder(ctx, api, modelProviderID(model), model.ID)
	builder.stream.startedAt, builder.stream.startedMono = started.UnixMilli(), started
	builder.partial.Timestamp = started.UnixMilli()
	// google-generative-ai.ts:290 reports what its stream threw with formatProviderError(normalizeProviderError(error)), which names the
	// cause of a fetch rejection. The request is made inside that try block, so a failure before the response headers is reported the
	// same way as one after them (googleProvider.Stream sets the same on its own builder).
	builder.transportCauseDetail = api == APIGoogleGenerativeAI
	builder.fail(reason, err)
	return builder.stream, nil
}

// forwardLazySetup is lazy.ts:48-60. A rejected setup reaches the catch handler two reactions after it settles: the .then passthrough, then the handler.
func forwardLazySetup(ctx context.Context, turn *continuationTurn, executor *continuationExecutor, outer *AssistantMessageEventStream, model *Model, inner *AssistantMessageEventStream, err error, observation *lazyObservation) {
	if err == nil && inner == nil {
		err = fmt.Errorf("API returned no event stream")
	}
	if err == nil {
		forwarding := context.WithValue(compat.WithoutCancel(ctx), continuationTurnKey{}, turn)
		var result *AssistantMessage
		push := outer.Push
		if observation != nil {
			push = func(event AssistantMessageEvent) error {
				if err := outer.Push(event); err != nil {
					return err
				}
				observation.onEvent(event)
				return nil
			}
		}
		if result, err = forwardEvents(turn, forwarding, inner, push); err == nil {
			outer.End(result)
			observation.onResult(result)
			return
		}
	} else {
		passthrough := newContinuationPromise[struct{}](executor)
		passthrough.resolve(struct{}{})
		awaitContinuation(turn, passthrough)
	}
	// lazy.ts createSetupErrorMessage builds the message with errorMessage before timestamp. A failure an API module catches inside its own stream ends the provider's stream instead (for example google.go's request failure).
	// lazy.ts:83 `signal?.aborted ? "aborted" : "error"`: ctx carries the request signal.
	reason := lazySetupStopReason(ctx)
	message := &AssistantMessage{Content: []AssistantContentBlock{}, StopReason: reason, ErrorMessage: err.Error(), ErrorBeforeTimestamp: true, Timestamp: outer.startedAt}
	if model != nil {
		message.API = model.ProviderMeta.API
		message.Provider = modelProviderID(model)
		message.Model = model.ID
	}
	event := ErrorEvent{Reason: reason, Error: message}
	_ = outer.Push(event)
	observation.onEvent(event)
	observation.onResult(message)
}

// lazySetupStopReason is lazy.ts:83's `signal?.aborted ? "aborted" : "error"` for a setup that rejected.
func lazySetupStopReason(ctx context.Context) StopReason {
	if ctx != nil && ctx.Err() != nil {
		return StopReasonAborted
	}
	return StopReasonError
}

func (stream *AssistantMessageEventStream) isTerminated() bool {
	stream.mu.Lock()
	defer stream.mu.Unlock()
	return stream.terminal
}
func modelProviderID(model *Model) string {
	if model.ProviderMeta.ProviderID != "" {
		return model.ProviderMeta.ProviderID
	}
	if model.Provider != nil {
		return model.Provider.ID()
	}
	return ""
}

// LazyAPI invokes the loader per operation, as Pi does. Module caching belongs to the loader; unsupported deferred callbacks stay nil.
func LazyAPI(load func(context.Context) (*ProviderStreams, error), capabilities LazyAPICapabilities) *ProviderStreams {
	wrap := func(simple bool) ModelsStreamFunction {
		return func(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
			return LazyStream(ctx, model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
				api, err := load(ctx)
				if err != nil {
					return nil, err
				}
				if simple {
					return api.StreamSimple(ctx, model, transcript, options)
				}
				return api.Stream(ctx, model, transcript, options)
			}), nil
		}
	}
	api := &ProviderStreams{Stream: wrap(false), StreamSimple: wrap(true)}
	if capabilities.FetchDeferred {
		api.FetchDeferred = func(ctx context.Context, model *Model, handle DeferredHandle, options DeferredFetchOptions) (*AssistantMessageEventStream, error) {
			return LazyStream(ctx, model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
				loaded, err := load(ctx)
				if err != nil {
					return nil, err
				}
				if loaded.FetchDeferred == nil {
					return nil, fmt.Errorf("API does not support deferred responses")
				}
				return loaded.FetchDeferred(ctx, model, handle, options)
			}), nil
		}
	}
	if capabilities.CancelDeferred {
		api.CancelDeferred = func(ctx context.Context, model *Model, handle DeferredHandle, options DeferredCancelOptions) error {
			loaded, err := load(ctx)
			if err != nil {
				return err
			}
			if loaded.CancelDeferred == nil {
				return fmt.Errorf("API cannot cancel deferred responses")
			}
			return loaded.CancelDeferred(ctx, model, handle, options)
		}
	}
	return api
}

type strippedAPIsSnapshot struct {
	gen  uint64
	apis []API
}

var currentStrippedAPIs atomic.Pointer[strippedAPIsSnapshot]

// strippedAPIs lists the APIs this process runs without. It is empty in Stock PiG.
// The snapshot is keyed by pigstrip.Generation so lookups allocate nothing while the strip state is unchanged; callers must not mutate the returned slice.
func strippedAPIs() []API {
	gen := pigstrip.Generation()
	snap := currentStrippedAPIs.Load()
	for snap == nil || snap.gen < gen {
		ids := pigstrip.IDs(pigstrip.ListAPIs)
		var apis []API
		if len(ids) > 0 {
			apis = make([]API, len(ids))
			for i, id := range ids {
				apis[i] = API(id)
			}
		}
		fresh := &strippedAPIsSnapshot{gen: gen, apis: apis}
		if currentStrippedAPIs.CompareAndSwap(snap, fresh) {
			return fresh.apis
		}
		snap = currentStrippedAPIs.Load()
	}
	return snap.apis
}

// modelOffered reports whether model is offered under the current stripped API set. Non-chat models and nil models are unaffected by API strips.
func modelOffered[T AnyModel](model T) bool {
	chat, ok := any(model).(*Model)
	if !ok || chat == nil {
		return true
	}
	return !slices.Contains(strippedAPIs(), chat.ProviderMeta.API)
}

// OfferedModels returns models without the chat models of a stripped API. The generated catalog listing (ListModels) and every Models collection read omit them (via OfferedModels or modelOffered), so a stripped API's models are offered nowhere: not by --list-models, /model, the --models scope, startup's default model, RPC or the extension model registry. An exact catalog lookup (LookupModel, LookupModelExact) still finds such a model, so that using one reports the strip.
// pig additive (D92): Stock PiG strips no API and returns models unchanged.
func OfferedModels[T AnyModel](models []T) []T {
	stripped := strippedAPIs()
	if len(stripped) == 0 {
		return models
	}
	return slices.DeleteFunc(slices.Clone(models), func(model T) bool {
		chat, ok := any(model).(*Model)
		return ok && chat != nil && slices.Contains(stripped, chat.ProviderMeta.API)
	})
}

// OfferedGeneratedModels returns pointers to the entries of models whose built models OfferedModels keeps, in catalog order.
func OfferedGeneratedModels(models []GeneratedModel) []*GeneratedModel {
	stripped := strippedAPIs()
	offered := make([]*GeneratedModel, 0, len(models))
	for i := range models {
		if !slices.Contains(stripped, models[i].API) {
			offered = append(offered, &models[i])
		}
	}
	return offered
}

// StrippedModelError reports the strip that keeps a catalog model from being offered: the stripped API of providerID's catalog model modelID or, when that catalog lacks modelID, the stripped API of a provider whose catalog models are all on stripped APIs. An empty providerID matches modelID under every provider. Matching ignores case, as model resolution does. It returns nil when no strip explains the model's absence.
// pig additive (D92): Stock PiG strips no API, so this is always nil there.
func StrippedModelError(providerID, modelID string) error {
	if providerID == "" {
		for _, model := range GeneratedModels {
			if strings.EqualFold(model.ID, modelID) && pigstrip.Has(pigstrip.ListAPIs, string(model.API)) {
				return strippedAPIError(model.Provider, model.API)
			}
		}
		return nil
	}
	registryProviderOnce.Do(initRegistryProvider)
	models := registryByProvider[strings.ToLower(providerID)]
	if index := slices.IndexFunc(models, func(model *GeneratedModel) bool { return strings.EqualFold(model.ID, modelID) }); index >= 0 {
		if model := models[index]; pigstrip.Has(pigstrip.ListAPIs, string(model.API)) {
			return strippedAPIError(model.Provider, model.API)
		}
		return nil
	}
	if !ProviderStripped(providerID) {
		return nil
	}
	return strippedAPIError(models[0].Provider, models[0].API)
}

// ProviderStripped reports whether every generated catalog model of providerID is on a stripped API, so the provider
// offers no model and is no login provider. A provider without catalog models is never stripped. Matching ignores case.
// pig additive (D92): Stock PiG strips no API, so this is always false there.
func ProviderStripped(providerID string) bool {
	if len(strippedAPIs()) == 0 {
		return false
	}
	registryProviderOnce.Do(initRegistryProvider)
	models := registryByProvider[strings.ToLower(providerID)]
	return len(models) > 0 && !slices.ContainsFunc(models, func(model *GeneratedModel) bool { return !pigstrip.Has(pigstrip.ListAPIs, string(model.API)) })
}

// strippedDirectAPIError is the strip error of api for model, the one the API's provider constructor reports, or nil when api is not stripped. The stream entry points ask it before they look at any credential, so a request for a stripped API ends with the strip whether or not it carries a key.
// pig additive (D92): strips are PiG's own, so Pi has no order of the strip and the missing-key errors to match; Stock PiG strips no API and keeps Pi's order of errors.
func strippedDirectAPIError(api API, model *Model, env ProviderEnv) error {
	if !pigstrip.Has(pigstrip.ListAPIs, string(api)) {
		return nil
	}
	_, err := directAPIProviderFor(api, model, "", env)
	return err
}

// strippedAPIError is the error building providerID's provider reports when its API is stripped.
func strippedAPIError(providerID string, api API) error {
	return pigstrip.Error(fmt.Sprintf("Provider %s: API %s", providerID, api), pigstrip.ListAPIs, string(api))
}

// endpointProvider is a per-model Provider whose endpoint can be replaced for one request: the three HTTP API providers that hold the
// model's base URL.
type endpointProvider interface {
	Provider
	// endpointModel is the model the provider serves, as far as an API wrapper reads it: its endpoint.
	endpointModel() *Model
	// endpointEnv is the provider's configured Env: the auth resolution env Pi's Models.applyAuth puts under the request env.
	endpointEnv() ProviderEnv
	// withEndpoint is the provider with another base URL, sending through the same HTTP client; the original is unchanged. The same base
	// URL returns the provider itself.
	withEndpoint(baseURL string) Provider
}

func (p *openAIProvider) endpointModel() *Model {
	return &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: APIOpenAICompletions, BaseURL: p.cfg.BaseURL}}
}

func (p *openAIProvider) endpointEnv() ProviderEnv { return p.cfg.Env }

func (p *openAIProvider) withEndpoint(baseURL string) Provider {
	if baseURL == p.cfg.BaseURL {
		return p
	}
	cfg := p.cfg
	cfg.BaseURL = baseURL
	return &openAIProvider{
		cfg:               cfg,
		client:            p.client,
		compatIdentitySet: p.compatIdentitySet,
		compatProviderID:  p.compatProviderID,
		compatBaseURL:     baseURL,
	}
}

func (p *openAIResponsesProvider) endpointModel() *Model {
	return &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: APIOpenAIResponses, BaseURL: p.cfg.BaseURL}}
}

func (p *openAIResponsesProvider) endpointEnv() ProviderEnv { return p.cfg.Env }

func (p *openAIResponsesProvider) withEndpoint(baseURL string) Provider {
	if baseURL == p.cfg.BaseURL {
		return p
	}
	cfg := p.cfg
	cfg.BaseURL = baseURL
	return &openAIResponsesProvider{cfg: cfg, client: p.client}
}

func (p *anthropicProvider) endpointModel() *Model {
	return &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: APIAnthropicMessages, BaseURL: p.cfg.BaseURL}}
}

func (p *anthropicProvider) endpointEnv() ProviderEnv { return p.cfg.Env }

func (p *anthropicProvider) withEndpoint(baseURL string) Provider {
	if baseURL == p.cfg.BaseURL {
		return p
	}
	cfg := p.cfg
	cfg.BaseURL = baseURL
	return &anthropicProvider{cfg: cfg, client: p.client}
}

// wrappedStreamsProvider is a per-model Provider whose requests pass through the wrapper that the provider's upstream constructor puts on
// its API streams.
type wrappedStreamsProvider struct {
	Provider
	streams *ProviderStreams
	model   *Model
	env     ProviderEnv
}

// Stream hands the wrapper the env Pi's Models.applyAuth passes the provider's API streams: the resolution env under the request env,
// per field (models.ts:868). The API provider merges its configured Env the same way, so the wrapper and the request agree.
func (p *wrappedStreamsProvider) Stream(ctx context.Context, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	options.Env = mergeProviderEnv(p.env, options.Env)
	return p.streams.Stream(ctx, p.model, transcript, options)
}

// WrapBuiltinProvider applies to a per-model provider the wrapper that the built-in provider's upstream constructor puts on its API
// streams (providers/cloudflare-workers-ai.ts:20, providers/cloudflare-ai-gateway.ts:22-24: cloudflareStreams), the same table that
// registers the built-in providers uses. A provider without a wrapper, or whose API is not one of the HTTP providers that carry an
// endpoint, is returned as it is.
func WrapBuiltinProvider(providerID string, provider Provider) Provider {
	wrap := builtinStreamWrappers[providerID]
	endpoint, ok := provider.(endpointProvider)
	if wrap == nil || !ok {
		return provider
	}
	inner := func(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
		return endpoint.withEndpoint(model.ProviderMeta.BaseURL).Stream(ctx, transcript, options)
	}
	return &wrappedStreamsProvider{Provider: provider, streams: wrap(&ProviderStreams{Stream: inner, StreamSimple: inner}), model: endpoint.endpointModel(), env: endpoint.endpointEnv()}
}

// GeneratedProviders lists the built-in provider interfaces this build keeps:
// the OpenAI and Anthropic public APIs.
var GeneratedProviders = []string{
	"anthropic",
	"openai",
}

// GeneratedModelDataGeneratedAt is the generation time of the built-in model
// data. This build embeds none.
var GeneratedModelDataGeneratedAt *float64

// PreferredProviderIDs are the ids of the preferred partner providers, most preferred first (PREFERRED_PROVIDER_IDS).
var PreferredProviderIDs = []string{}

// IsPreferredProvider reports whether the provider is a preferred partner (isPreferredProvider).
func IsPreferredProvider(providerID string) bool {
	return slices.Contains(PreferredProviderIDs, providerID)
}

// APIKeyProviderInfo is a static description of a provider that authenticates
// with a raw API key (as opposed to OAuth/subscription flow).
type APIKeyProviderInfo struct {
	ID   string
	Name string
}

// APIKeyProviders returns the built-in providers that expose an API-key auth
// method, sorted by provider.name.
//
// Mirrors upstream interactive-mode.ts:getLoginProviderOptions filtered by
// auth.apiKey: upstream iterates ModelRuntime.getProviders() (the whole
// catalog) rather than a hand-maintained subset, so a provider such as
// opencode-go appears in /login → "Sign in with an API key". Deriving the
// list here keeps a newly added upstream provider from being silently
// omitted.
// pig additive (D92): a provider whose catalog models are all on stripped APIs (ProviderStripped) is left out.
func APIKeyProviders() []APIKeyProviderInfo {
	providerIDs := ListRuntimeProviders()
	out := make([]APIKeyProviderInfo, 0, len(providerIDs))
	for _, providerID := range providerIDs {
		auth, err := BuiltinProviderAuth(providerID)
		if err != nil || auth.APIKey == nil || ProviderStripped(providerID) {
			continue
		}
		out = append(out, APIKeyProviderInfo{ID: providerID, Name: ProviderDisplayName(providerID)})
	}
	sortx.Func(out, compareAPIKeyProviderNames)
	return out
}

// compareAPIKeyProviderNames orders the selector the way upstream's
// provider.name.localeCompare does: case-insensitive primary order with the
// original spelling as the tie-break.
func compareAPIKeyProviderNames(a, b APIKeyProviderInfo) int {
	if c := strings.Compare(strings.ToLower(a.Name), strings.ToLower(b.Name)); c != 0 {
		return c
	}
	return strings.Compare(a.Name, b.Name)
}

// APIKeyProviderName looks up the display name for an API-key provider id.
// Returns "" when the provider has no built-in API-key auth method.
func APIKeyProviderName(id string) string {
	for _, p := range APIKeyProviders() {
		if p.ID == id {
			return p.Name
		}
	}
	return ""
}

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

// KnownProvider is a built-in provider id. Ports packages/ai/src/types.ts (KnownProvider).
type KnownProvider string

const (
	KnownProviderAnthropic KnownProvider = "anthropic"
	KnownProviderOpenai    KnownProvider = "openai"
)

// ProviderID is a provider id: a KnownProvider or any other string (types.ts ProviderId = KnownProvider | string).
type ProviderID = string

// InterfaceModel builds a chat model for an OpenAI or Anthropic public API
// model id when no catalog entry or models.json model defines it. The id is
// passed to the API unchanged; the capabilities are conservative defaults.
func InterfaceModel(providerID, modelID string) *Model {
	api, _, ok := InterfaceAPI(providerID)
	if !ok {
		return nil
	}
	return InterfaceModelWithAPI(providerID, api, modelID)
}

// InterfaceModelWithAPI is InterfaceModel for an explicit API of the provider.
func InterfaceModelWithAPI(providerID string, api API, modelID string) *Model {
	if modelID == "" || !InterfaceAPIBelongsTo(providerID, api) {
		return nil
	}
	_, baseURL, _ := InterfaceAPI(providerID)
	return (&GeneratedModel{
		ID:              modelID,
		Provider:        providerID,
		DisplayName:     modelID,
		API:             api,
		BaseURL:         baseURL,
		ContextWindow:   128000,
		MaxOutputTokens: 16384,
		Capabilities:    []string{"text"},
	}).ToModel()
}

// InterfaceAPI returns the default API and base URL of a public interface
// provider. OpenAI defaults to the Chat Completions API; the
// openai-responses spec prefix selects the Responses API.
func InterfaceAPI(providerID string) (API, string, bool) {
	switch providerID {
	case "anthropic":
		return APIAnthropicMessages, "https://api.anthropic.com", true
	case "openai":
		return APIOpenAICompletions, "https://api.openai.com/v1", true
	}
	return "", "", false
}

// InterfaceAPIBelongsTo reports whether api is one of providerID's public
// interfaces.
func InterfaceAPIBelongsTo(providerID string, api API) bool {
	switch providerID {
	case "openai":
		return api == APIOpenAICompletions || api == APIOpenAIResponses
	case "anthropic":
		return api == APIAnthropicMessages
	}
	return false
}

// IsInterfaceProvider reports whether providerID is one of the public
// interfaces this build keeps.
func IsInterfaceProvider(providerID string) bool {
	_, _, ok := InterfaceAPI(providerID)
	return ok
}

// ParseInterfaceSpec maps a provider spec prefix to its provider and default
// API. This build has two generic interfaces: OpenAI (Chat Completions) and
// Anthropic (Messages). The model id is not part of the spec prefix.
func ParseInterfaceSpec(prefix string) (providerID string, api API, explicitAPI bool, ok bool) {
	switch strings.ToLower(strings.TrimSpace(prefix)) {
	case "openai":
		return "openai", APIOpenAICompletions, false, true
	case "anthropic":
		return "anthropic", APIAnthropicMessages, false, true
	}
	return "", "", false, false
}

// Ports packages/ai/src/api/anthropic-messages.ts
// Ports packages/ai/src/api/azure-openai-responses.ts
// Ports packages/ai/src/api/bedrock-converse-stream.ts
// Ports packages/ai/src/api/google-generative-ai.ts
// Ports packages/ai/src/api/mistral-conversations.ts
// Ports packages/ai/src/api/openai-codex-responses.ts
// Ports packages/ai/src/api/openai-completions.ts
// Ports packages/ai/src/api/openai-responses.ts

// StreamSimple invokes a direct API implementation with model metadata and simple options. Omitted Anthropic reasoning explicitly disables thinking where the selected model permits it. Bedrock leaves authentication to the AWS credential chain or an optional bearer token, and Google Vertex to Application Default Credentials or an express-mode key. Other APIs reject missing request authentication before an event stream exists.
func StreamSimple(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	if model == nil {
		return nil, fmt.Errorf("model is nil")
	}
	return streamSimpleAs(ctx, model.ProviderMeta.API, model, transcript, options)
}

// streamSimpleAs is the simple stream of one API for a model: the API module's streamSimple builds its request from the model's
// fields whatever the model's own api says, so the legacy per-API aliases pass their API explicitly.
func streamSimpleAs(ctx context.Context, api API, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	meta := model.ProviderMeta
	meta.API = api
	// upstream: compat.ts:290-293 (streamSimple resolves the api before the provider asserts any key)
	if !directAPIKnown(api) {
		return nil, NoAPIProviderError(api)
	}
	if err := strippedDirectAPIError(api, model, options.Env); err != nil {
		return nil, err
	}
	key, err := directSimpleAPIKey(meta, options)
	if err != nil {
		// The module's streamSimple asserts the key before its stream exists (for example openai-completions.ts streamSimple), so lazyApi's setup rejects.
		return nil, &lazySetupError{err: err}
	}
	provider, err := directAPIProviderFor(api, model, key, options.Env)
	if err != nil {
		return nil, err
	}
	options.IsReasoning = model.ProviderMeta.Reasoning
	if api == APIMistralConversations {
		// upstream: mistral-conversations.ts:streamSimple builds its MistralOptions from the base options and the reasoning level only: the raw promptMode and reasoningEffort of MistralOptions are not read.
		options.PromptMode, options.ReasoningEffort = "", ""
	}
	applyOmittedReasoningFor(api, model, &options)
	if api == APIBedrockConverseStream {
		// upstream: packages/ai/src/api/bedrock-converse-stream.ts:streamSimple builds BedrockOptions from buildBaseOptions, the tool choice and the reasoning level and budgets only: region, profile, bearer token, thinking display, interleaved thinking and request metadata are dropped, and without a reasoning level so are the budgets.
		options.Region, options.Profile, options.BearerToken, options.ThinkingDisplay, options.InterleavedThinking, options.RequestMetadata, options.RequestMetadataOrder = "", "", "", "", nil, nil, nil
		if options.Thinking == "" {
			options.ThinkingBudgets = nil
		}
	}
	options.ModelCost = model.CostRates()
	return provider.Stream(ctx, transcript, BuildBaseOptions(model, transcript, options, ""))
}

func directSimpleAPIKey(meta ProviderMetadata, options StreamOptions) (string, error) {
	if options.APIKey != "" {
		return options.APIKey, nil
	}
	allowed := []string{}
	switch meta.API {
	case APIBedrockConverseStream:
		// upstream: packages/ai/src/api/bedrock-converse-stream.ts:streamSimple
		return "", nil
	case APIGoogleVertex:
		// upstream: packages/ai/src/api/google-vertex.ts:313-321 (streamSimple asserts no key) and :430-434 (resolveApiKey: no key selects Application Default Credentials)
		return "", nil
	case APIAnthropicMessages:
		allowed = []string{"authorization", "x-api-key", "cf-aig-authorization"}
	case APIOpenAICompletions, APIOpenAIResponses:
		allowed = []string{"authorization", "cf-aig-authorization"}
	}
	for name, value := range options.Headers {
		if value == nil || trimJSWhitespace(*value) == "" {
			continue
		}
		for _, accepted := range allowed {
			if strings.EqualFold(name, accepted) {
				if meta.API == APIAnthropicMessages {
					return "", nil
				}
				return "unused", nil
			}
		}
	}
	// upstream: packages/ai/src/api/anthropic-messages.ts:935-937 (streamSimple skips the assertion for federation)
	if meta.API == APIAnthropicMessages && getAnthropicFederation(meta.ProviderID, "", anthropicHeadersFromProviderHeaders(options.Headers), options.Env) != nil {
		return "", nil
	}
	return "", fmt.Errorf("No API key for provider: %s", meta.ProviderID)
}

func directAPIProvider(model *Model, key string, env ProviderEnv) (Provider, error) {
	return directAPIProviderFor(model.ProviderMeta.API, model, key, env)
}

// directAPIProviderFor builds the provider of api for the model's fields (base URL, headers, compat), whatever the model's own api says.
func directAPIProviderFor(api API, model *Model, key string, env ProviderEnv) (Provider, error) {
	meta := model.ProviderMeta
	switch api {
	case APIAnthropicMessages:
		return NewAnthropicProvider(AnthropicConfig{ModelMetadata: model, APIKey: key, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers, Compat: meta.Compat, Env: env}), nil
	case APIOpenAICompletions:
		return NewOpenAIProvider(OpenAIConfig{ModelMetadata: model, APIKey: key, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers, Compat: meta.Compat, Env: env, ThinkingLevelMap: model.ThinkingLevelMap, SamplingParams: model.SamplingParams, SamplingParamsByThinkingLevel: model.SamplingParamsByThinkingLevel, SamplingParamsOrder: model.SamplingParamsOrder, SamplingParamsByThinkingLevelOrder: model.SamplingParamsByThinkingLevelOrder}), nil
	case APIOpenAIResponses:
		return NewOpenAIResponsesProvider(OpenAIResponsesConfig{ModelMetadata: model, APIKey: key, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers, Compat: meta.Compat, Env: env, ThinkingLevelMap: model.ThinkingLevelMap, SamplingParams: model.SamplingParams, SamplingParamsByThinkingLevel: model.SamplingParamsByThinkingLevel, SamplingParamsOrder: model.SamplingParamsOrder, SamplingParamsByThinkingLevelOrder: model.SamplingParamsByThinkingLevelOrder, IsReasoning: meta.Reasoning}), nil
	default:
		return nil, NoAPIProviderError(api)
	}
}

// directAPIKnown reports whether directAPIProviderFor builds a provider for api: the cases of its switch.
func directAPIKnown(api API) bool {
	switch api {
	case APIAnthropicMessages, APIOpenAICompletions, APIOpenAIResponses:
		return true
	}
	return false
}

// ApplyOmittedReasoning sets the native thinking options a simple stream sends for its API: Anthropic disables thinking when `reasoning` is omitted, Google and Vertex send `thinking: { enabled: false }` unless the caller supplied native thinking, and OpenAI Codex computes `reasoningEffort` from `Thinking` alone (sending `"none"` on reasoning models when omitted/off so `configuration_update` keeps the prompt cache).
func ApplyOmittedReasoning(model *Model, options *StreamOptions) {
	applyOmittedReasoningFor(model.ProviderMeta.API, model, options)
}

func applyOmittedReasoningFor(api API, model *Model, options *StreamOptions) {
	if options.Thinking != "" {
		return
	}
	switch api {
	case APIAnthropicMessages:
		// upstream: packages/ai/src/api/anthropic-messages.ts:streamSimple
		options.ThinkingEnabled = compat.Ptr(false)
	}
}

// apiStreams builds the streams of one API. The simple stream sends the simple reasoning and token-limit options. The plain stream sends the options as given, with the same request-authentication check, as the API module's own `stream` does.
func apiStreams(api API) *ProviderStreams {
	// api/lazy.ts lazyApi: the stream returns at once and the provider is built behind it, so a setup failure such as a missing API key ends the stream with an error event instead of failing the call. A nil model fails the call. Pi's model parameter cannot be undefined: an undefined model returns a stream that never ends, and reading model.api in lazy.ts createSetupErrorMessage rejects unhandled. The API module's stream and streamSimple do not compare model.api with their own: they build the request of their API from the model's fields.
	return &ProviderStreams{
		Stream: func(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
			if model == nil {
				return nil, fmt.Errorf("model is nil")
			}
			return LazyStream(ctx, model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
				return apiStream(ctx, api, model, transcript, options)
			}), nil
		},
		StreamSimple: func(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
			if model == nil {
				return nil, fmt.Errorf("model is nil")
			}
			return LazyStream(ctx, model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
				if api == APIPiMessages {
					return apiStream(ctx, api, model, transcript, options)
				}
				// The module's streamSimple throws a missing key synchronously (streamSimpleAs returns it as a lazySetupError, which lazyStream reports); every other failure ends the module's own stream.
				return apiModuleStreamAs(ctx, apiModuleOutputAPI(api, model), model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
					return streamSimpleAs(ctx, api, model, transcript, options)
				})
			}), nil
		},
	}
}

// apiStream is the API module's stream. Every module asserts request authentication inside the try block of its stream (for example openai-responses.ts:155-157, mistral-conversations.ts:137-138, pi-messages.ts:366-367), so a missing key ends the returned stream with the abort-aware stop reason (`options?.signal?.aborted ? "aborted" : "error"`) instead of failing the lazy setup.
func apiStream(ctx context.Context, api API, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	//portlint:allow clock each API module creates its stream and stamps its output with Date.now() and performance.now() when it starts (event-stream.ts:98-99; e.g. openai-responses.ts, mistral-conversations.ts output literals); ai's clock seams are per-struct (oauth, bedrock backoff), none covers module streams
	started := time.Now()
	outAPI := apiModuleOutputAPI(api, model)
	provider, err := apiStreamProvider(api, model, options)
	if err != nil {
		// Every failure before the request, a missing key or a provider that cannot be built, ends the module's own stream; only a lazySetupError is a setup rejection.
		return apiModuleFailure(ctx, outAPI, model, started, err)
	}
	// Each API module reads model.reasoning where it builds the request (openai-completions.ts: `model.reasoning && compat.supportsDeveloperRole`, `options.reasoningEffort && model.reasoning`).
	// bedrock-converse-stream.ts buildAdditionalModelRequestFields and streamSimple read model.reasoning the same way.
	if api == APIOpenAICompletions || api == APIBedrockConverseStream {
		options.IsReasoning = model.ProviderMeta.Reasoning
	}
	options.rawThinking = api == APIBedrockConverseStream
	// Usage cost comes from the model's own prices (calculateCost(model, usage)).
	options.ModelCost = model.CostRates()
	return apiModuleStreamAs(ctx, outAPI, model, func(ctx context.Context) (*AssistantMessageEventStream, error) {
		return provider.Stream(ctx, transcript, options)
	})
}

// apiModuleOutputAPI is the api an API module writes into its output message: its own API for azure-openai-responses.ts:50, bedrock-converse-stream.ts:140, google-generative-ai.ts:71, google-vertex.ts:80 and openai-codex-responses.ts:249, and the model's for the others (outputAPI).
func apiModuleOutputAPI(api API, model *Model) API {
	switch api {
	case APIAzureOpenAIResponses, APIBedrockConverseStream, APIGoogleGenerativeAI, APIGoogleVertex, APIOpenAICodexResponses:
		return api
	}
	return outputAPI(model, api)
}

func apiStreamProvider(api API, model *Model, options StreamOptions) (Provider, error) {
	meta := model.ProviderMeta
	if api == APIPiMessages {
		if options.APIKey == "" {
			return nil, fmt.Errorf("No API key provided for provider %q", meta.ProviderID)
		}
		return NewPiMessagesProvider(PiMessagesConfig{ModelMetadata: model, APIKey: options.APIKey, Model: model.ID, ProviderID: meta.ProviderID, BaseURL: meta.BaseURL, ExtraHeaders: meta.Headers}), nil
	}
	meta.API = api
	if err := strippedDirectAPIError(api, model, options.Env); err != nil {
		return nil, err
	}
	key, err := directSimpleAPIKey(meta, options)
	if err != nil {
		if api != APIAnthropicMessages {
			return nil, err
		}
		// upstream: anthropic-messages.ts:611-613 stream asserts the request auth inside its own try block, so a missing key ends the stream with the abort-aware stop reason, unlike streamSimple (:933-935), whose assertion is a setup failure.
		key = ""
	}
	return directAPIProviderFor(api, model, key, options.Env)
}

// AnthropicMessagesAPI is the anthropic-messages API (api/anthropic-messages.lazy.ts anthropicMessagesApi).
func AnthropicMessagesAPI() *ProviderStreams { return apiStreams(APIAnthropicMessages) }

// AzureOpenAIResponsesAPI is the azure-openai-responses API (azureOpenAIResponsesApi).
func AzureOpenAIResponsesAPI() *ProviderStreams { return apiStreams(APIAzureOpenAIResponses) }

// BedrockConverseStreamAPI is the bedrock-converse-stream API (bedrockConverseStreamApi).
func BedrockConverseStreamAPI() *ProviderStreams { return apiStreams(APIBedrockConverseStream) }

// GoogleGenerativeAIAPI is the google-generative-ai API (googleGenerativeAIApi).
func GoogleGenerativeAIAPI() *ProviderStreams { return apiStreams(APIGoogleGenerativeAI) }

// GoogleVertexAPI is the google-vertex API (googleVertexApi).
func GoogleVertexAPI() *ProviderStreams { return apiStreams(APIGoogleVertex) }

// MistralConversationsAPI is the mistral-conversations API (mistralConversationsApi).
func MistralConversationsAPI() *ProviderStreams { return apiStreams(APIMistralConversations) }

// OpenAICodexResponsesAPI is the openai-codex-responses API (openAICodexResponsesApi).
func OpenAICodexResponsesAPI() *ProviderStreams { return apiStreams(APIOpenAICodexResponses) }

// OpenAICompletionsAPI is the openai-completions API (openAICompletionsApi).
func OpenAICompletionsAPI() *ProviderStreams { return apiStreams(APIOpenAICompletions) }

// OpenAIResponsesAPI is the openai-responses API (openAIResponsesApi).
func OpenAIResponsesAPI() *ProviderStreams { return apiStreams(APIOpenAIResponses) }

// PiMessagesAPI is the pi-messages API (piMessagesApi).
func PiMessagesAPI() *ProviderStreams { return apiStreams(APIPiMessages) }

// The deprecated per-API stream functions of legacy-api-aliases.ts: each is the stream or simple stream of the API's implementation.

// StreamAnthropic is the anthropic-messages stream (legacy-api-aliases.ts streamAnthropic).
func StreamAnthropic(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return AnthropicMessagesAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleAnthropic is the anthropic-messages simple stream (legacy-api-aliases.ts streamSimpleAnthropic).
func StreamSimpleAnthropic(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return AnthropicMessagesAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamAzureOpenAIResponses is the azure-openai-responses stream (legacy-api-aliases.ts streamAzureOpenAIResponses).
func StreamAzureOpenAIResponses(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return AzureOpenAIResponsesAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleAzureOpenAIResponses is the azure-openai-responses simple stream (legacy-api-aliases.ts streamSimpleAzureOpenAIResponses).
func StreamSimpleAzureOpenAIResponses(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return AzureOpenAIResponsesAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamGoogle is the google-generative-ai stream (legacy-api-aliases.ts streamGoogle).
func StreamGoogle(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return GoogleGenerativeAIAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleGoogle is the google-generative-ai simple stream (legacy-api-aliases.ts streamSimpleGoogle).
func StreamSimpleGoogle(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return GoogleGenerativeAIAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamGoogleVertex is the google-vertex stream (legacy-api-aliases.ts streamGoogleVertex).
func StreamGoogleVertex(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return GoogleVertexAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleGoogleVertex is the google-vertex simple stream (legacy-api-aliases.ts streamSimpleGoogleVertex).
func StreamSimpleGoogleVertex(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return GoogleVertexAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamMistral is the mistral-conversations stream (legacy-api-aliases.ts streamMistral).
func StreamMistral(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return MistralConversationsAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleMistral is the mistral-conversations simple stream (legacy-api-aliases.ts streamSimpleMistral).
func StreamSimpleMistral(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return MistralConversationsAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamOpenAICodexResponses is the openai-codex-responses stream (legacy-api-aliases.ts streamOpenAICodexResponses).
func StreamOpenAICodexResponses(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return OpenAICodexResponsesAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleOpenAICodexResponses is the openai-codex-responses simple stream (legacy-api-aliases.ts streamSimpleOpenAICodexResponses).
func StreamSimpleOpenAICodexResponses(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return OpenAICodexResponsesAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamOpenAICompletions is the openai-completions stream (legacy-api-aliases.ts streamOpenAICompletions).
func StreamOpenAICompletions(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return OpenAICompletionsAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleOpenAICompletions is the openai-completions simple stream (legacy-api-aliases.ts streamSimpleOpenAICompletions).
func StreamSimpleOpenAICompletions(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return OpenAICompletionsAPI().StreamSimple(ctx, model, transcript, options)
}

// StreamOpenAIResponses is the openai-responses stream (legacy-api-aliases.ts streamOpenAIResponses).
func StreamOpenAIResponses(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return OpenAIResponsesAPI().Stream(ctx, model, transcript, options)
}

// StreamSimpleOpenAIResponses is the openai-responses simple stream (legacy-api-aliases.ts streamSimpleOpenAIResponses).
func StreamSimpleOpenAIResponses(ctx context.Context, model *Model, transcript TranscriptContext, options StreamOptions) (*AssistantMessageEventStream, error) {
	return OpenAIResponsesAPI().StreamSimple(ctx, model, transcript, options)
}

// StrippableAPIs lists the APIs a Piglet can strip (strip.apis). A Piglet
// Binary compiles each one's implementation out with the build tag
// pig_strip_<api> (see internal/pigstrip.Tag), and a Piglet that Stock PiG
// runs disables it at runtime. A stripped API's models are not offered
// (OfferedModels), and building a provider for one of them fails.
// pig additive (D92): Stock PiG strips no API.
func StrippableAPIs() []API {
	return []API{APIBedrockConverseStream, APIGoogleVertex, APIMistralConversations}
}

// Go links provider factories statically instead of using dynamic imports.

// ProviderFactory creates a Provider from an API key and model spec.
// Used by the built-in provider registry to construct providers on demand.
type ProviderFactory func(apiKey, model, baseURL string) Provider

// builtInProviders maps API identifiers to their provider constructors.
var builtInProviders = map[API]ProviderFactory{
	APIOpenAICompletions: func(apiKey, model, baseURL string) Provider {
		return NewOpenAIProvider(OpenAIConfig{
			APIKey:  apiKey,
			Model:   model,
			BaseURL: baseURL,
		})
	},
	APIOpenAIResponses: func(apiKey, model, baseURL string) Provider {
		return NewOpenAIResponsesProvider(OpenAIResponsesConfig{
			APIKey:  apiKey,
			Model:   model,
			BaseURL: baseURL,
		})
	},
	APIAnthropicMessages: func(apiKey, model, baseURL string) Provider {
		return NewAnthropicProvider(AnthropicConfig{
			APIKey:  apiKey,
			Model:   model,
			BaseURL: baseURL,
		})
	},
}

// LookupBuiltInProvider returns the factory for a built-in API, if registered.
func LookupBuiltInProvider(api API) (ProviderFactory, bool) {
	// pig additive (D92): an API a Piglet strips (strip.apis) is not registered, as in a Binary that compiles it out.
	if pigstrip.Has(pigstrip.ListAPIs, string(api)) {
		return nil, false
	}
	f, ok := builtInProviders[api]
	return f, ok
}

// RegisteredAPIs returns the set of built-in API identifiers.
func RegisteredAPIs() []API {
	apis := make([]API, 0, len(builtInProviders))
	for api := range builtInProviders {
		// pig additive (D92): see LookupBuiltInProvider.
		if !pigstrip.Has(pigstrip.ListAPIs, string(api)) {
			apis = append(apis, api)
		}
	}
	return apis
}

// optionalAPI describes a built-in API whose provider lives in a package under ai/providers instead of in ai, so a program that does not import that package does not link the provider's dependencies (the AWS SDK for bedrock-converse-stream).
type optionalAPI struct {
	// provider is the catalog provider the API's error messages name when the model carries no provider of its own.
	provider string
	// importPath is the package whose import registers the API's provider.
	importPath string
	// registration is the provider the imported package registered, nil while it is not linked.
	registration *OptionalAPIRegistration
}

// optionalAPIs lists the built-in APIs implemented outside ai. Importing the package of an entry (ai/all imports them all) registers the entry's provider from init.
var optionalAPIs = map[API]*optionalAPI{}

// responseErrorStatuses holds the status extractors the registered providers contributed, in registration order.
var responseErrorStatuses []func(error) (int, bool)

// OptionalAPIRegistration is what a package under ai/providers hands RegisterOptionalAPI from init.
type OptionalAPIRegistration struct {
	// API is the API the package implements; it must be one of the optional built-in APIs.
	API API
	// New builds the provider of a model on API, the provider every model-to-provider factory uses.
	New func(model Model) (Provider, error)
	// Factory is the ProviderFactory LookupBuiltInProvider and RegisteredAPIs offer for API.
	Factory ProviderFactory
	// ResponseErrorStatus reports the HTTP status of the provider SDK's response error in an error chain, for NormalizeProviderError. Nil when the provider has no such error.
	ResponseErrorStatus func(error) (int, bool)
}

// RegisterOptionalAPI makes the provider of an optional built-in API available to every factory of this process. A provider package calls it from init, so importing the package is what links the provider. It panics on an API that is not optional, on a missing constructor and on a second registration.
func RegisterOptionalAPI(registration OptionalAPIRegistration) {
	optional, ok := optionalAPIs[registration.API]
	switch {
	case !ok:
		panic(fmt.Sprintf("ai: RegisterOptionalAPI: %s is not an optional built-in API", registration.API))
	case registration.New == nil || registration.Factory == nil:
		panic(fmt.Sprintf("ai: RegisterOptionalAPI: %s has no constructor", registration.API))
	case optional.registration != nil:
		panic(fmt.Sprintf("ai: RegisterOptionalAPI: %s is registered twice", registration.API))
	}
	optional.registration = &registration
	builtInProviders[registration.API] = registration.Factory
	if registration.ResponseErrorStatus != nil {
		responseErrorStatuses = append(responseErrorStatuses, registration.ResponseErrorStatus)
	}
}

// NewOptionalAPIProvider builds the provider of model on an optional built-in API (bedrock-converse-stream). It fails with the strip error when a Piglet strips the API, and when no package registered the API's provider it names the package to import.
func NewOptionalAPIProvider(api API, model Model) (Provider, error) {
	optional, ok := optionalAPIs[api]
	if !ok {
		return nil, fmt.Errorf("API %s is not an optional built-in API", api)
	}
	// pig additive (D92): a Piglet's strip.apis disables the API at runtime the way a pig_strip_<api> build compiles it out.
	if pigstrip.Has(pigstrip.ListAPIs, string(api)) {
		return nil, strippedAPIError(cmp.Or(modelProviderID(&model), optional.provider), api)
	}
	if optional.registration == nil {
		return nil, fmt.Errorf("Provider %s: API %s is not linked into this program; import %s", cmp.Or(modelProviderID(&model), optional.provider), api, optional.importPath)
	}
	return optional.registration.New(model)
}

// responseErrorStatus reports the HTTP status of a provider SDK's response error in err's chain.
func responseErrorStatus(err error) (int, bool) {
	for _, extract := range responseErrorStatuses {
		if status, ok := extract(err); ok {
			return status, true
		}
	}
	return 0, false
}

// createNewFollowingLinks creates the file at path with create (an exclusive create) and, when path is a symlink whose target does not exist yet, creates the target. Exclusive creation reports "exists" for a dangling link and never creates its target, but Pi's ensureFileExists is writeFileSync(path, "{}"), which follows the link and creates it (auth-storage.ts:63-67). The agent directory of #11655 is such a link to a shared file that is not there yet. Other errors, and a file that exists, are create's own; a *fs.PathError naming the resolved target reports path as given, as writeFileSync does.
func createNewFollowingLinks(path string, create func(string) (*os.File, error)) (*os.File, error) {
	file, err := create(path)
	if !errors.Is(err, fs.ErrExist) || pathExists(path) {
		return file, err
	}
	// The kernel has resolved the chain: a stat that fails with anything but ENOENT (ELOOP for a cycle or a chain past its limit) is the error Node's open(O_CREAT) reports, and creates nothing.
	//perf:ok cold path: once per auth-file create, after the exclusive create reported a dangling link; the stat error decides the ELOOP text
	if _, statErr := os.Stat(path); !errors.Is(statErr, fs.ErrNotExist) {
		if errno, ok := compat.AsType[syscall.Errno](statErr); ok {
			return nil, &fs.PathError{Op: "open", Path: path, Err: errno}
		}
		return nil, err
	}
	target := path
	// The kernel bounded the chain; seen only guards a link rewritten while it is walked.
	seen := map[string]bool{}
	for !seen[target] {
		seen[target] = true
		//perf:ok cold path: runs only when the exclusive create reported a dangling link; each hop is a link of the chain being resolved
		info, statErr := os.Lstat(target)
		if statErr != nil || info.Mode()&fs.ModeSymlink == 0 {
			break
		}
		next, readErr := os.Readlink(target)
		if readErr != nil {
			return nil, err
		}
		if !filepath.IsAbs(next) {
			next = filepath.Join(filepath.Dir(target), next)
		}
		target = next
	}
	if target == path {
		return nil, err
	}
	file, createErr := create(target)
	if pathErr, ok := compat.AsType[*fs.PathError](createErr); ok && pathErr.Path == target {
		return file, &fs.PathError{Op: pathErr.Op, Path: path, Err: pathErr.Err}
	}
	return file, createErr
}
