package ai

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsonstringify"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/nodeurl"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"html"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// authorizationURLQuery is `new URL(value).searchParams` for a pasted value. ok is false when `new URL(value)` throws, so the caller treats the
// value as a code, a `code#state` pair or a query string.
func authorizationURLQuery(value string) (query url.Values, ok bool) {
	parsed, err := nodeurl.ParseURL(value)
	if err != nil {
		return nil, false
	}
	return nodeurl.SearchParams(parsed.Query), true
}

// authorizationFragmentPair is `value.split("#", 2)`: the text before the first "#" and the text between it and the next "#".
func authorizationFragmentPair(value string) (code, state string, ok bool) {
	code, rest, ok := strings.Cut(value, "#")
	if !ok {
		return "", "", false
	}
	state, _, _ = strings.Cut(rest, "#")
	return code, state, true
}

// authorizationQueryParams is `new URLSearchParams(value)`, which drops one leading "?".
func authorizationQueryParams(value string) url.Values {
	return nodeurl.SearchParams(strings.TrimPrefix(value, "?"))
}

// OAuthCallbackServerOptions configures the loopback redirect handler shared by the browser sign-in flows.
type OAuthCallbackServerOptions[T any] struct {
	// ProviderName is used on the browser page, for example "OpenAI".
	ProviderName string
	// Host is the address to listen on.
	Host string
	// Port is the port to listen on; 0 picks a free port.
	Port int
	Path string
	// RedirectHost is the host in the redirect URI when it differs from Host, for example "localhost".
	RedirectHost string
	// State is the expected state parameter. Nil skips the check for providers that send none.
	State *string
	// Complete finishes the sign-in with the received code before the browser page is sent, so the page can show
	// exchange failures. Its context is the one passed to StartOAuthCallbackServer.
	Complete func(ctx context.Context, code string) (T, error)
	// Timeout ends the wait with an error. Zero means no timeout.
	Timeout time.Duration
}

// oauthCallbackHeaderTimeout is the loopback servers' request-header deadline. Node's http.Server enforces its own
// default; Go's has none, and a silent local client must not hold a login server open.
const oauthCallbackHeaderTimeout = 10 * time.Second

// OAuthCallbackServer waits for one browser redirect.
type OAuthCallbackServer[T any] struct {
	// RedirectURI is the URI the provider redirects the browser to.
	RedirectURI string

	options  OAuthCallbackServerOptions[T]
	ctx      context.Context
	server   *http.Server
	served   chan struct{}
	done     chan struct{}
	stopCtx  func() bool
	timer    *time.Timer
	mu       sync.Mutex
	claimed  bool
	settled  bool
	value    T
	hasValue bool
	err      error
}

// StartOAuthCallbackServer listens for the provider's redirect. Cancelling ctx ends the wait with "Login cancelled".
func StartOAuthCallbackServer[T any](ctx context.Context, options OAuthCallbackServerOptions[T]) (*OAuthCallbackServer[T], error) {
	if ctx.Err() != nil {
		return nil, errors.New("Login cancelled")
	}
	listener, err := net.Listen("tcp", net.JoinHostPort(options.Host, strconv.Itoa(options.Port)))
	if err != nil {
		return nil, err
	}
	address, ok := listener.Addr().(*net.TCPAddr)
	if !ok {
		_ = listener.Close()
		return nil, errors.New("OAuth callback server did not bind to TCP")
	}
	redirectHost := options.RedirectHost
	if redirectHost == "" {
		redirectHost = options.Host
	}
	if strings.Contains(redirectHost, ":") {
		redirectHost = "[" + redirectHost + "]"
	}
	s := &OAuthCallbackServer[T]{
		RedirectURI: fmt.Sprintf("http://%s:%d%s", redirectHost, address.Port, options.Path),
		options:     options,
		ctx:         ctx,
		served:      make(chan struct{}),
		done:        make(chan struct{}),
	}
	s.server = &http.Server{Handler: http.HandlerFunc(s.handle), ReadHeaderTimeout: oauthCallbackHeaderTimeout}
	go func() {
		defer close(s.served)
		_ = s.server.Serve(listener) // returns when Close shuts the server down
	}()
	// finish reads both under the lock, so a watcher that fires at once waits for the assignments.
	s.mu.Lock()
	s.stopCtx = compat.AfterFunc(ctx, func() { s.finish(nil, false, errors.New("Login cancelled")) })
	if options.Timeout > 0 {
		s.timer = time.AfterFunc(options.Timeout, func() { s.finish(nil, false, fmt.Errorf("%s sign-in timed out", options.ProviderName)) })
	}
	s.mu.Unlock()
	return s, nil
}

// finish settles the wait once. A nil value with hasValue false is the cancelled outcome.
func (s *OAuthCallbackServer[T]) finish(value *T, hasValue bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.settled {
		return
	}
	s.settled = true
	if s.timer != nil {
		s.timer.Stop()
	}
	if s.stopCtx != nil {
		s.stopCtx()
	}
	if hasValue {
		s.value, s.hasValue = *value, true
	}
	s.err = err
	close(s.done)
}

func (s *OAuthCallbackServer[T]) sendPage(w http.ResponseWriter, status int, html string) {
	writeOAuthPage(w, status, html)
}

// writeOAuthPage sends a complete response before returning. Node's response.end() reaches the socket before the
// server closes its connections; Go buffers until the handler returns, so an immediate Close would drop the page.
func writeOAuthPage(w http.ResponseWriter, status int, html string) { writePage(w, status, html, true) }

// writePage is writeOAuthPage with the cache-control header optional.
func writePage(w http.ResponseWriter, status int, html string, noStore bool) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Content-Length", strconv.Itoa(len(html)))
	if noStore {
		w.Header().Set("Cache-Control", "no-store")
	}
	w.Header().Set("Connection", "close")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(html))
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

// requestPathAndQuery is the pathname and search parameters of new URL(request.url, base); a request target `new URL` rejects has neither.
func requestPathAndQuery(r *http.Request, base string) (string, url.Values) {
	resolved, err := nodeurl.ResolveURL(r.RequestURI, base)
	if err != nil {
		return "", url.Values{}
	}
	return resolved.Pathname, nodeurl.SearchParams(resolved.Query)
}

func (s *OAuthCallbackServer[T]) handle(w http.ResponseWriter, r *http.Request) {
	// callback-server.ts parses request.url with new URL(url, "http://localhost"): the pathname stays percent-encoded,
	// dot segments (including "%2e") and backslashes resolve, and a leading "//" names an authority.
	pathname, query := requestPathAndQuery(r, "http://localhost")
	if r.Method != http.MethodGet || pathname != s.options.Path {
		s.sendPage(w, http.StatusNotFound, OAuthErrorHTML("Callback route not found.", ""))
		return
	}
	if s.options.State != nil && query.Get("state") != *s.options.State {
		s.sendPage(w, http.StatusBadRequest, OAuthErrorHTML("State mismatch.", ""))
		return
	}
	s.mu.Lock()
	unavailable := s.claimed || s.settled
	s.mu.Unlock()
	if unavailable {
		s.sendPage(w, http.StatusConflict, OAuthErrorHTML("This sign-in has already been handled.", ""))
		return
	}
	providerName := s.options.ProviderName
	if failure := query.Get("error"); failure != "" {
		description := failure
		if values, present := query["error_description"]; present {
			description = values[0]
		}
		s.sendPage(w, http.StatusBadRequest, OAuthErrorHTML(providerName+" authorization failed.", description))
		s.finish(nil, false, fmt.Errorf("%s authorization failed: %s", providerName, description))
		return
	}
	code := query.Get("code")
	if code == "" {
		s.sendPage(w, http.StatusBadRequest, OAuthErrorHTML("Missing authorization code.", ""))
		return
	}
	s.mu.Lock()
	if s.claimed || s.settled {
		s.mu.Unlock()
		s.sendPage(w, http.StatusConflict, OAuthErrorHTML("This sign-in has already been handled.", ""))
		return
	}
	s.claimed = true
	s.mu.Unlock()
	value, err := s.options.Complete(s.ctx, code)
	if err != nil {
		s.sendPage(w, http.StatusBadGateway, OAuthErrorHTML(providerName+" sign-in failed.", err.Error()))
		s.finish(nil, false, err)
		return
	}
	s.sendPage(w, http.StatusOK, OAuthSuccessHTML("Signed in to "+providerName+". You may now close this page."))
	s.finish(&value, true, nil)
}

// Wait returns the result of Complete, or ok=false after Cancel. It fails when the provider redirects with an error,
// Complete fails, the context ends or the timeout elapses.
func (s *OAuthCallbackServer[T]) Wait() (value T, ok bool, err error) {
	<-s.done
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.value, s.hasValue, s.err
}

// Cancel stops waiting for the browser unless a callback is already being completed.
func (s *OAuthCallbackServer[T]) Cancel() {
	s.mu.Lock()
	claimed := s.claimed
	s.mu.Unlock()
	if !claimed {
		s.finish(nil, false, nil)
	}
}

// Close fails a pending wait, stops the listener and drops every connection (callback-server.ts:145-148). Node's
// server.close() also closes idle connections, so a browser's spare connection cannot keep the server alive past its
// login; http.Server.Close additionally ends a connection whose Complete is still running.
func (s *OAuthCallbackServer[T]) Close() {
	s.finish(nil, false, errors.New("OAuth callback server closed"))
	_ = s.server.Close()
	<-s.served
}

// OAuthCallbackOrManualInput is the outcome of WaitForCallbackOrManualInput: the callback result or the pasted input.
type OAuthCallbackOrManualInput[T any] struct {
	// Callback is true when the browser callback completed the sign-in.
	Callback bool
	Value    T
	Input    string
}

// WaitForCallbackOrManualInput waits for the browser callback, or for the user to paste the code or redirect URL when
// the browser cannot reach the loopback server (for example over SSH). Without a callback server only the manual prompt
// is used. The manual prompt's context ends, and the prompt is joined, before it returns.
func WaitForCallbackOrManualInput[T any](ctx context.Context, interaction AuthInteraction, callback *OAuthCallbackServer[T], prompt AuthManualCodePrompt) (OAuthCallbackOrManualInput[T], error) {
	var result OAuthCallbackOrManualInput[T]
	if interaction.Prompt == nil {
		return result, errors.New("manual code input is unavailable")
	}
	// The callback server owns cancellation of the parent context: it ends the wait with "Login cancelled". The manual
	// prompt ends when this wait does, as upstream aborts its own controller in finally. Without a callback server the
	// parent context also ends the prompt, since nothing else would.
	promptParent := ctx
	if callback != nil {
		promptParent = compat.WithoutCancel(ctx)
	}
	manualCtx, cancelManual := context.WithCancel(promptParent)
	var mu sync.Mutex
	var manualInput string
	var manualErr error
	manualDone := make(chan struct{})
	go func() {
		defer close(manualDone)
		input, err := interaction.Prompt(manualCtx, prompt)
		mu.Lock()
		manualInput, manualErr = input, err
		mu.Unlock()
		if callback != nil {
			callback.Cancel()
		}
	}()
	defer func() {
		cancelManual()
		<-manualDone
	}()
	manualFailure := func() error {
		mu.Lock()
		defer mu.Unlock()
		return manualErr
	}
	if callback != nil {
		value, ok, err := callback.Wait()
		if err != nil {
			return result, err
		}
		if err := manualFailure(); err != nil {
			return result, err
		}
		if ok {
			return OAuthCallbackOrManualInput[T]{Callback: true, Value: value}, nil
		}
	}
	<-manualDone
	if err := manualFailure(); err != nil {
		return result, err
	}
	mu.Lock()
	defer mu.Unlock()
	return OAuthCallbackOrManualInput[T]{Input: manualInput}, nil
}

// oauthCallbackHost is where the browser sign-in flows listen: PI_OAUTH_CALLBACK_HOST, or the IPv4 loopback address.
func oauthCallbackHost() string {
	return firstNonEmptyString(os.Getenv("PI_OAUTH_CALLBACK_HOST"), "127.0.0.1")
}

// manualCodeInteraction answers a flow's manual_code prompt with the caller's manual-code callbacks. A callback without
// a context cannot be interrupted, so it runs on its own goroutine and its result is dropped when the prompt's context
// ends first. Without any callback the prompt stays open until its context ends.
func manualCodeInteraction(callbacks OAuthLoginCallbacks) AuthInteraction {
	return AuthInteraction{Notify: func(AuthEvent) {}, Prompt: func(ctx context.Context, prompt AuthPrompt) (string, error) {
		if manual, ok := prompt.(AuthManualCodePrompt); ok && callbacks.OnManualCodePromptContext != nil {
			return callbacks.OnManualCodePromptContext(ctx, manual)
		}
		if callbacks.OnManualCodeInputContext != nil {
			return callbacks.OnManualCodeInputContext(ctx)
		}
		if callbacks.OnManualCodeInput == nil {
			<-ctx.Done()
			return "", context.Cause(ctx)
		}
		type manualInput struct {
			value string
			err   error
		}
		input := make(chan manualInput, 1)
		go func() {
			value, err := callbacks.OnManualCodeInput()
			input <- manualInput{value, err}
		}()
		select {
		case result := <-input:
			return result.value, result.err
		case <-ctx.Done():
			return "", context.Cause(ctx)
		}
	}}
}

const (
	deviceCodeCancelMessage   = "Login cancelled"
	deviceCodeTimeoutMessage  = "Device flow timed out"
	deviceCodeSlowDownMessage = "Device flow timed out after one or more slow_down responses. " +
		"This is often caused by clock drift in WSL or VM environments. " +
		"Please sync or restart the VM clock and try again."
	deviceCodeMinIntervalMS = 1000
	// RFC 8628 section 3.2: if the server omits `interval`, use 5 seconds.
	deviceCodeDefaultPollIntervalSeconds = 5
	// RFC 8628 section 3.5: `slow_down` means increase the interval by 5 seconds.
	deviceCodeSlowDownIncrementMS = 5000
)

// DeviceCodePollStatus is the outcome of one device-code poll attempt.
type DeviceCodePollStatus int

const (
	// DevicePollPending: keep polling.
	DevicePollPending DeviceCodePollStatus = iota
	// DevicePollSlowDown: keep polling but widen the interval (RFC 8628 §3.5).
	DevicePollSlowDown
	// DevicePollFailed: stop with Message as the error.
	DevicePollFailed
	// DevicePollComplete: stop and return Value.
	DevicePollComplete
)

// DeviceCodePollResult is one poll attempt's result. Mirrors upstream
// OAuthDeviceCodePollResult.
type DeviceCodePollResult[T any] struct {
	Status  DeviceCodePollStatus
	Value   T
	Message string
	// IntervalSeconds is the server-provided polling interval on a slow_down
	// result. Nil (or a non-positive value) applies the RFC 8628 +5s rule.
	IntervalSeconds *float64
}

// DeviceCodePollOptions configures PollOAuthDeviceCodeFlow. A nil
// IntervalSeconds defaults to 5s (RFC 8628 §3.2); a nil ExpiresInSeconds
// means no deadline. WaitBeforeFirstPoll sleeps one interval before the first
// poll. The Go API carries the upstream AbortSignal through ctx.
type DeviceCodePollOptions[T any] struct {
	IntervalSeconds     *float64
	ExpiresInSeconds    *float64
	WaitBeforeFirstPoll bool
	Poll                func() (DeviceCodePollResult[T], error)
}

// abortableDeviceSleep sleeps for d unless ctx is cancelled first, in which
// case it returns the cancel error. Mirrors upstream abortableSleep.
func abortableDeviceSleep(ctx context.Context, d time.Duration) error {
	if ctx.Err() != nil {
		return errors.New(deviceCodeCancelMessage)
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return errors.New(deviceCodeCancelMessage)
	}
}

// deviceCodeNow and deviceCodeSleep are the clock pollOAuthDeviceCodeFlow reads (Date.now) and waits on (abortableSleep). Tests replace them with a virtual clock.
var (
	deviceCodeNow   = func() float64 { return float64(nowMillis()) }
	deviceCodeSleep = abortableDeviceSleepMs
)

// abortableDeviceSleepMs waits ms as setTimeout would, or fails with the cancel message once ctx is done.
func abortableDeviceSleepMs(ctx context.Context, ms float64) error {
	if err := Sleep(ctx, ms); err != nil {
		return errors.New(deviceCodeCancelMessage)
	}
	return nil
}

// PollOAuthDeviceCodeFlow runs the RFC 8628 polling loop: it calls Poll,
// honoring pending/slow_down/failed/complete, sleeping the (possibly widened)
// interval between attempts, until Poll completes or the deadline/ctx fires.
// Times are floating-point milliseconds as in upstream, so a NaN or infinite
// interval or expiry behaves as it does there. Mirrors upstream
// pollOAuthDeviceCodeFlow.
func PollOAuthDeviceCodeFlow[T any](ctx context.Context, opts DeviceCodePollOptions[T]) (T, error) {
	var zero T

	deadline := math.Inf(1)
	if opts.ExpiresInSeconds != nil {
		deadline = deviceCodeNow() + float64(*opts.ExpiresInSeconds*1000)
	}

	intervalSeconds := float64(deviceCodeDefaultPollIntervalSeconds)
	if opts.IntervalSeconds != nil {
		intervalSeconds = *opts.IntervalSeconds
	}
	intervalMS := math.Max(deviceCodeMinIntervalMS, math.Floor(intervalSeconds*1000))

	slowDownResponses := 0
	if opts.WaitBeforeFirstPoll {
		if remainingMS := deadline - deviceCodeNow(); remainingMS > 0 {
			if err := deviceCodeSleep(ctx, math.Min(intervalMS, remainingMS)); err != nil {
				return zero, err
			}
		}
	}

	for deviceCodeNow() < deadline {
		if ctx.Err() != nil {
			return zero, errors.New(deviceCodeCancelMessage)
		}

		result, err := opts.Poll()
		if err != nil {
			return zero, err
		}
		switch result.Status {
		case DevicePollComplete:
			return result.Value, nil
		case DevicePollFailed:
			return zero, errors.New(result.Message)
		case DevicePollSlowDown:
			slowDownResponses++
			intervalMS = slowDownDeviceInterval(intervalMS, result.IntervalSeconds)
		case DevicePollPending:
		}

		remainingMS := deadline - deviceCodeNow()
		if remainingMS <= 0 {
			break
		}
		if err := deviceCodeSleep(ctx, math.Min(intervalMS, remainingMS)); err != nil {
			return zero, err
		}
	}

	if slowDownResponses > 0 {
		return zero, errors.New(deviceCodeSlowDownMessage)
	}
	return zero, errors.New(deviceCodeTimeoutMessage)
}

// slowDownDeviceInterval uses the server-provided interval when given (GitHub
// reports the new required minimum in `interval`); trusting only a
// client-tracked value risks polling early forever under WSL/VM clock drift.
// Otherwise it applies RFC 8628 section 3.5 to this and all later requests.
func slowDownDeviceInterval(intervalMS float64, serverSeconds *float64) float64 {
	if serverSeconds != nil && !math.IsInf(*serverSeconds, 0) && !math.IsNaN(*serverSeconds) && *serverSeconds > 0 {
		return math.Max(deviceCodeMinIntervalMS, math.Floor(*serverSeconds*1000))
	}
	return math.Max(deviceCodeMinIntervalMS, intervalMS+deviceCodeSlowDownIncrementMS)
}

const (
	// Muse Code CLI client id.
	metaClientID               = "1031625952748946"
	metaAuthHost               = "https://auth.meta.com"
	metaDeviceAuthorizationURL = metaAuthHost + "/oidc/device/authorization/"
	metaDeviceTokenURL         = metaAuthHost + "/oidc/device/token/"
	metaAPIKeyMintURL          = "https://api.meta.ai/muse-code/key"
	metaAPIKeyLifetime         = 24 * time.Hour
	metaRequestTimeout         = 30 * time.Second
)

type metaDeviceAuthorization struct {
	deviceCode       string
	userCode         string
	verificationURI  string
	intervalSeconds  *float64
	expiresInSeconds *float64
}

// metaOAuthProvider implements OAuthProviderInterface for Meta's Muse
// subscription. URLs, client, and clock are injectable for tests.
type metaOAuthProvider struct {
	client                 *http.Client
	deviceAuthorizationURL string
	deviceTokenURL         string
	apiKeyMintURL          string
	now                    func() time.Time
}

func newMetaOAuthProvider() metaOAuthProvider {
	return metaOAuthProvider{
		client:                 &http.Client{},
		deviceAuthorizationURL: metaDeviceAuthorizationURL,
		deviceTokenURL:         metaDeviceTokenURL,
		apiKeyMintURL:          metaAPIKeyMintURL,
		now:                    time.Now,
	}
}

func (metaOAuthProvider) ID() string               { return "meta" }
func (metaOAuthProvider) IsSubscription() bool     { return true }
func (metaOAuthProvider) Name() string             { return "Meta (Muse subscription)" }
func (metaOAuthProvider) UsesCallbackServer() bool { return false }

// GetAPIKey returns the minted Model API key, which is the request API key.
func (metaOAuthProvider) GetAPIKey(c OAuthCredentials) string { return c.Access }

// Login runs the flow without cancellation. Prefer LoginContext.
func (p metaOAuthProvider) Login(callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	return p.LoginContext(context.Background(), callbacks)
}

// LoginContext runs the device flow and key mint. Cancelling ctx mirrors
// aborting upstream's interaction.signal: any failure after cancellation
// reports "Login cancelled", as loginMeta's catch does.
func (p metaOAuthProvider) LoginContext(ctx context.Context, callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	credentials, err := p.login(ctx, callbacks)
	if err != nil && ctx.Err() != nil {
		return OAuthCredentials{}, errors.New(deviceCodeCancelMessage)
	}
	return credentials, err
}

func (p metaOAuthProvider) login(ctx context.Context, callbacks OAuthLoginCallbacks) (OAuthCredentials, error) {
	device, err := p.startDeviceAuthorization(ctx)
	if err != nil {
		return OAuthCredentials{}, err
	}
	if callbacks.OnDeviceCode != nil {
		info := OAuthDeviceCodeInfo{UserCode: device.userCode, VerificationURI: device.verificationURI}
		if device.intervalSeconds != nil {
			info.IntervalSeconds = *device.intervalSeconds
		}
		if device.expiresInSeconds != nil {
			info.ExpiresInSeconds = *device.expiresInSeconds
		}
		callbacks.OnDeviceCode(info)
	}
	identityToken, err := PollOAuthDeviceCodeFlow(ctx, DeviceCodePollOptions[string]{
		IntervalSeconds:     device.intervalSeconds,
		ExpiresInSeconds:    device.expiresInSeconds,
		WaitBeforeFirstPoll: true,
		Poll:                func() (DeviceCodePollResult[string], error) { return p.pollIdentityToken(ctx, device.deviceCode) },
	})
	if err != nil {
		return OAuthCredentials{}, err
	}
	if callbacks.OnProgress != nil {
		callbacks.OnProgress("Enabling Meta Model API access...")
	}
	return p.mintAPIKey(ctx, identityToken)
}

// RefreshToken re-mints the Model API key without cancellation. Prefer
// RefreshTokenContext.
func (p metaOAuthProvider) RefreshToken(creds OAuthCredentials) (OAuthCredentials, error) {
	return p.RefreshTokenContext(context.Background(), creds)
}

// RefreshTokenContext re-mints the Model API key from the stored identity
// token with the owning operation's cancellation.
func (p metaOAuthProvider) RefreshTokenContext(ctx context.Context, creds OAuthCredentials) (OAuthCredentials, error) {
	return p.mintAPIKey(ctx, creds.Refresh)
}

func (p metaOAuthProvider) startDeviceAuthorization(ctx context.Context) (metaDeviceAuthorization, error) {
	status, body, err := p.post(ctx, p.deviceAuthorizationURL, formHeaders(), formFields{{"client_id", metaClientID}}.Encode())
	if err != nil {
		return metaDeviceAuthorization{}, err
	}
	if !httpStatusOK(status) {
		return metaDeviceAuthorization{}, fmt.Errorf("Meta device authorization failed with status %d%s", status, metaErrorDetail(body))
	}
	deviceCode, _ := body.members["device_code"].(string)
	userCode, _ := body.members["user_code"].(string)
	verificationURI := trustedHTTPURL(body.members["verification_uri_complete"])
	if verificationURI == "" {
		verificationURI = trustedHTTPURL(body.members["verification_uri"])
	}
	if deviceCode == "" || userCode == "" || verificationURI == "" {
		return metaDeviceAuthorization{}, fmt.Errorf("Invalid Meta device authorization response: %s", body.text)
	}
	return metaDeviceAuthorization{
		deviceCode:       deviceCode,
		userCode:         userCode,
		verificationURI:  verificationURI,
		intervalSeconds:  metaPositiveNumber(body.members["interval"]),
		expiresInSeconds: metaPositiveNumber(body.members["expires_in"]),
	}, nil
}

func (p metaOAuthProvider) pollIdentityToken(ctx context.Context, deviceCode string) (DeviceCodePollResult[string], error) {
	status, body, err := p.post(ctx, p.deviceTokenURL, formHeaders(), formFields{
		{"grant_type", "urn:ietf:params:oauth:grant-type:device_code"},
		{"device_code", deviceCode},
		{"client_id", metaClientID},
	}.Encode())
	if err != nil {
		return DeviceCodePollResult[string]{}, err
	}
	if token, _ := body.members["access_token"].(string); httpStatusOK(status) && token != "" {
		return DeviceCodePollResult[string]{Status: DevicePollComplete, Value: token}, nil
	}
	errorCode, _ := body.members["error"].(string)
	switch errorCode {
	case "authorization_pending":
		return DeviceCodePollResult[string]{Status: DevicePollPending}, nil
	case "slow_down":
		return DeviceCodePollResult[string]{Status: DevicePollSlowDown, IntervalSeconds: metaPositiveNumber(body.members["interval"])}, nil
	case "access_denied":
		return DeviceCodePollResult[string]{Status: DevicePollFailed, Message: "Meta login was denied."}, nil
	case "expired_token":
		return DeviceCodePollResult[string]{Status: DevicePollFailed, Message: "Meta device authorization expired. Please restart login."}, nil
	default:
		return DeviceCodePollResult[string]{
			Status:  DevicePollFailed,
			Message: fmt.Sprintf("Meta device token request failed with status %d%s", status, metaErrorDetail(body)),
		}, nil
	}
}

// mintAPIKey exchanges an identity token for a Model API key.
func (p metaOAuthProvider) mintAPIKey(ctx context.Context, identityToken string) (OAuthCredentials, error) {
	headers := map[string]string{
		"Accept":        "application/json",
		"Authorization": "Bearer " + identityToken,
		"Content-Type":  "application/json",
		"x-api-version": "1.0.0",
	}
	status, body, err := p.post(ctx, p.apiKeyMintURL, headers, "{}")
	if err != nil {
		return OAuthCredentials{}, err
	}
	if status == http.StatusUnauthorized || status == http.StatusForbidden {
		// The identity token is not renewable; only a fresh device flow helps.
		return OAuthCredentials{}, fmt.Errorf("Meta session expired (status %d). Run `/login meta` to sign in again.%s", status, metaErrorDetail(body))
	}
	if !httpStatusOK(status) {
		return OAuthCredentials{}, fmt.Errorf("Meta API key mint failed with status %d%s", status, metaErrorDetail(body))
	}
	apiKey, _ := body.members["api_key"].(string)
	if apiKey == "" {
		message := "Meta did not issue an API key."
		if actionURL := trustedHTTPURL(body.members["action_url"]); actionURL != "" {
			message += " Complete setup at " + actionURL
		}
		return OAuthCredentials{}, errors.New(message)
	}
	return OAuthCredentials{
		Refresh: identityToken,
		Access:  apiKey,
		Expires: p.now().Add(metaAPIKeyLifetime).UnixMilli(),
		order:   credentialKeyOrder{keys: refreshFirstCredentialMembers},
	}, nil
}

// metaBody is upstream's readJson result: the members of a JSON object body (an array counts as an object with no members, a null body, a body that is not JSON and one that failed to read as null) and text, which JSON.stringify gives the value.
type metaBody struct {
	members map[string]any
	text    string
}

func readMetaJSON(body io.Reader) metaBody {
	raw, err := io.ReadAll(body)
	if err != nil {
		return metaBody{text: "null"}
	}
	value, text, _ := oauthJSONValue(raw)
	switch value := value.(type) {
	case map[string]any:
		return metaBody{members: value, text: text}
	case []any:
		return metaBody{text: text}
	default:
		return metaBody{text: "null"}
	}
}

// post sends one request and decodes a JSON object body; a body that is not
// a JSON object decodes as null, as upstream readJson does. A cancelled ctx
// sends nothing, as fetch rejects an already-aborted signal.
func (p metaOAuthProvider) post(ctx context.Context, endpoint string, headers map[string]string, body string) (int, metaBody, error) {
	if ctx.Err() != nil {
		return 0, metaBody{}, errors.New(deviceCodeCancelMessage)
	}
	requestCtx, cancel := context.WithTimeout(ctx, metaRequestTimeout)
	defer cancel()
	request, err := http.NewRequestWithContext(requestCtx, http.MethodPost, endpoint, bytes.NewReader([]byte(body)))
	if err != nil {
		return 0, metaBody{}, err
	}
	for name, value := range headers {
		request.Header.Set(name, value)
	}
	response, err := p.client.Do(request)
	if err != nil {
		if ctx.Err() != nil {
			return 0, metaBody{}, errors.New(deviceCodeCancelMessage)
		}
		return 0, metaBody{}, err
	}
	defer func() { _ = response.Body.Close() }()
	return response.StatusCode, readMetaJSON(response.Body), nil
}

func formHeaders() map[string]string {
	return map[string]string{"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
}

func httpStatusOK(status int) bool { return status >= 200 && status < 300 }

func metaErrorDetail(body metaBody) string {
	for _, key := range []string{"error_description", "detail", "message", "error"} {
		if value, ok := body.members[key].(string); ok && trimJSWhitespace(value) != "" {
			return ": " + trimJSWhitespace(value)
		}
	}
	return ""
}

func metaPositiveNumber(value any) *float64 {
	literal, ok := value.(json.Number)
	number := jsnumber.FromJSON([]byte(literal))
	if !ok || math.IsInf(number, 0) || math.IsNaN(number) || number <= 0 {
		return nil
	}
	return &number
}

const logoSVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800" aria-hidden="true"><path fill="#F09082" d="M165.29 165.29H517.36V400H400V282.65H165.29Z"/><path fill="#4D9ABF" d="M165.29 282.65H282.65V400H400V517.36H282.65V634.72H165.29Z"/><path fill="#F1BE58" d="M517.36 400H634.72V634.72H517.36Z"/></svg>`

// escapeOAuthPageHTML is Pi's escapeHtml: & < > " ' become &amp; &lt; &gt; &quot; &#39;. html.EscapeString escapes the same five characters and spells the double quote &#34;, which only a double quote can produce in its output.
func escapeOAuthPageHTML(value string) string {
	return strings.ReplaceAll(html.EscapeString(value), "&#34;", "&quot;")
}

// renderOAuthPage is Pi's renderPage template; every interpolated value is escaped and empty details omit the details block.
func renderOAuthPage(title, heading, message, details string) string {
	detailsHTML := ""
	if details != "" {
		detailsHTML = `<div class="details">` + escapeOAuthPageHTML(details) + `</div>`
	}
	var b strings.Builder
	b.WriteString(`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>`)
	b.WriteString(escapeOAuthPageHTML(title))
	b.WriteString(`</title>
  <style>
    :root {
      --text: #fafafa;
      --text-dim: #a1a1aa;
      --page-bg: #09090b;
      --font-sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans", sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji";
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }
    * { box-sizing: border-box; }
    html { color-scheme: dark; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background: var(--page-bg);
      color: var(--text);
      font-family: var(--font-sans);
      text-align: center;
    }
    main {
      width: 100%;
      max-width: 560px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }
    .logo {
      width: 72px;
      height: 72px;
      display: block;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 28px;
      line-height: 1.15;
      font-weight: 650;
      color: var(--text);
    }
    p {
      margin: 0;
      line-height: 1.7;
      color: var(--text-dim);
      font-size: 15px;
    }
    .details {
      margin-top: 16px;
      font-family: var(--font-mono);
      font-size: 13px;
      color: var(--text-dim);
      white-space: pre-wrap;
      word-break: break-word;
    }
  </style>
</head>
<body>
  <main>
    <div class="logo">`)
	b.WriteString(logoSVG)
	b.WriteString(`</div>
    <h1>`)
	b.WriteString(escapeOAuthPageHTML(heading))
	b.WriteString(`</h1>
    <p>`)
	b.WriteString(escapeOAuthPageHTML(message))
	b.WriteString(`</p>
    `)
	b.WriteString(detailsHTML)
	b.WriteString(`
  </main>
</body>
</html>`)
	return b.String()
}

// OAuthSuccessHTML returns the HTML page shown on successful OAuth callback.
func OAuthSuccessHTML(message string) string {
	return renderOAuthPage("Authentication successful", "Authentication successful", message, "")
}

// OAuthErrorHTML returns the HTML page shown on OAuth callback error.
func OAuthErrorHTML(message, details string) string {
	return renderOAuthPage("Authentication failed", "Authentication failed", message, details)
}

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

var utf8BOM = []byte("\xef\xbb\xbf")

// errOAuthResponseNotJSON marks a response body that `await response.json()` rejects.
var errOAuthResponseNotJSON = errors.New("response is not valid JSON")

// oauthJSONSyntaxError is the SyntaxError `await response.json()` rejects with: V8's JSON.parse message for the decoded body. errors.Is matches it
// to errOAuthResponseNotJSON.
type oauthJSONSyntaxError string

func (e oauthJSONSyntaxError) Error() string { return string(e) }

func (oauthJSONSyntaxError) Is(target error) bool { return target == errOAuthResponseNotJSON }

// fetchBodyReadError is the error a fetch Response's json() rejects with when its body fails to read: undici's TypeError "terminated" for a
// connection closed mid-body, or the AbortError when the request was aborted.
func fetchBodyReadError(ctx context.Context) error {
	if ctx.Err() != nil {
		return errors.New("This operation was aborted")
	}
	return errors.New("terminated")
}

// oauthJSONRejection is the error `await response.json()` rejects with for a body that is not JSON.
func oauthJSONRejection(raw []byte) error {
	if err := jsonparse.Validate([]byte(fetchBodyText(raw))); err != nil {
		return oauthJSONSyntaxError(err.Error())
	}
	return errOAuthResponseNotJSON
}

// oauthJSONValue is `await response.json()` of a provider response: fetchBodyText of the body parsed as JSON, numbers kept as json.Number so an out-of-range literal can read as Infinity, and canonical, the text JSON.stringify gives the value.
func oauthJSONValue(raw []byte) (value any, canonical string, ok bool) {
	raw = []byte(fetchBodyText(raw))
	if !json.Valid(raw) {
		return nil, "", false
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		return nil, "", false
	}
	text, err := jsonstringify.Canonicalize(raw)
	if err != nil {
		return nil, "", false
	}
	return value, string(text), true
}

// fetchBodyText is the text a Node fetch Response's text() and json() read: UTF-8 decoded with one U+FFFD for each maximal ill-formed subpart (WHATWG "UTF-8 decode"), not one per byte or per run, after up to two leading byte order marks are dropped. undici's utf8DecodeBytes drops one, then decodes with a TextDecoder that drops another; a third remains (Node 22.13 to 26.10).
func fetchBodyText(raw []byte) string {
	return jsstring.FromUTF8(bytes.TrimPrefix(bytes.TrimPrefix(raw, utf8BOM), utf8BOM))
}

// oauthTextSuffix is `${text ? ": " + text : ""}`.
func oauthTextSuffix(raw []byte) string {
	if text := fetchBodyText(raw); text != "" {
		return ": " + text
	}
	return ""
}

// fetchStatusText is a fetch Response's statusText: the reason phrase of the status line the server sent (net/http's Status without its leading code), which is empty when the server sends none.
func fetchStatusText(status string, code int) string {
	return strings.TrimPrefix(strings.TrimPrefix(status, strconv.Itoa(code)), " ")
}

// trustedURLHref is `new URL(value).href` for a verification URI the user's browser will open: ok is false where `new URL` throws or the protocol is
// not http: or https: (https: alone when httpsOnly). The WHATWG parser normalizes what Go's keeps as written: the scheme and host are lowercased, a
// default port, an empty port and an empty userinfo are dropped, an empty path becomes "/", and "https:host" and backslashes are read as authorities.
func trustedURLHref(value string, httpsOnly bool) (href string, ok bool) {
	parsed, err := nodeurl.ParseHTTPHref(value)
	if err != nil || (httpsOnly && parsed.Protocol != "https:") {
		return "", false
	}
	return parsed.Href, true
}

// trustedHTTPURL is trusted-url.ts trustedHttpUrl, shared by every login flow that opens a server-supplied URL: the normalized href of the http: or https:
// URL a string value names, or "" for any other value, a string that is not a URL, and a URL of another protocol (which the platform URL handler would
// launch as a file or a custom protocol).
func trustedHTTPURL(value any) string {
	raw, ok := value.(string)
	if !ok {
		return ""
	}
	href, _ := trustedURLHref(raw, false)
	return href
}

// Mirrors upstream .upstream/current/packages/ai/src/utils/oauth/types.ts.

// OAuthCredentials holds the tokens returned by an OAuth flow.
type OAuthCredentials struct {
	Extra   map[string]json.RawMessage `json:"-"`
	Refresh string                     `json:"refresh"`
	Access  string                     `json:"access"`
	// Expires is the truncated integer projection of expires in Unix milliseconds. ExpiresMillis returns Pi's exact JavaScript number, including a fraction or an absent property.
	// Expiry decisions must use ExpiresMillis. SetExpiresMillis stores a fraction; assigning Expires replaces any retained exact value.
	Expires int64 `json:"expires"`
	// ProjectID is used by Google Cloud Code Assist / Antigravity OAuth.
	// Other provider-owned fields are retained in Extra.
	ProjectID string `json:"projectId,omitempty"`
	// AccountID is the provider account associated with the access token.
	AccountID string `json:"accountId,omitempty"`
	// Scope is the granted scope returned by flows that report one (Radius).
	Scope string `json:"scope,omitempty"`

	expiry credentialExpiry
	order  credentialKeyOrder
}

// The member order of the credential literals Pi's providers build (pi-ai auth/oauth/*.ts), which auth.json keeps: anthropic and meta write refresh before access, the others access before refresh, and each adds the members of its own after expires.
var (
	refreshFirstCredentialMembers = []string{"type", "refresh", "access", "expires"}
	copilotCredentialMembers      = append(slices.Clone(refreshFirstCredentialMembers), "enterpriseUrl", "availableModelIds")
	accessFirstCredentialMembers  = []string{"type", "access", "refresh", "expires"}
	codexCredentialMembers        = append(slices.Clone(accessFirstCredentialMembers), "accountId")
	chatgptCredentialMembers      = append(slices.Clone(accessFirstCredentialMembers), "clientId", "scopes")
	radiusCredentialMembers       = append(slices.Clone(accessFirstCredentialMembers), "scope")
)

// OAuthPrompt describes an interactive prompt during the OAuth flow.
type OAuthPrompt struct {
	Message     string
	Placeholder string
	AllowEmpty  bool
}

// OAuthAuthInfo is the URL + instructions presented to the user.
type OAuthAuthInfo struct {
	URL          string
	Instructions string
}

// OAuthDeviceCodeInfo is the user code + verification URL presented during a
// device-code (RFC 8628) login flow. Mirrors upstream OAuthDeviceCodeInfo
// (types.ts:26-31).
type OAuthDeviceCodeInfo struct {
	UserCode        string
	VerificationURI string
	// OpenBrowserOnConfirm offers best-effort browser opening on user confirmation; nil (Pi's undefined) means true, and clients may ignore it.
	OpenBrowserOnConfirm *bool
	// CopyCodeOnConfirm offers copying UserCode on user confirmation, replacing the clipboard; nil (Pi's undefined) means true.
	CopyCodeOnConfirm *bool
	IntervalSeconds   float64
	ExpiresInSeconds  float64
}

// OAuthSelectOption is one selectable choice in an OAuth flow.
type OAuthSelectOption struct {
	ID    string
	Label string
}

// OAuthSelectPrompt describes an interactive selection prompt during the OAuth flow.
type OAuthSelectPrompt struct {
	Message string
	Options []OAuthSelectOption
}

// OAuthLoginCallbacks groups the callbacks used during an OAuth login flow.
type OAuthLoginCallbacks struct {
	OnAuth                   func(info OAuthAuthInfo)
	OnDeviceCode             func(info OAuthDeviceCodeInfo)
	OnPrompt                 func(prompt OAuthPrompt) (string, error)
	OnPromptContext          func(context.Context, OAuthPrompt) (string, error)
	OnProgress               func(message string)
	OnManualCodeInput        func() (string, error)
	OnManualCodeInputContext func(context.Context) (string, error)
	// OnManualCodePromptContext asks for a pasted code with the flow's own manual_code message and placeholder. Nil falls back to OnManualCodeInputContext, then OnManualCodeInput.
	OnManualCodePromptContext func(context.Context, AuthManualCodePrompt) (string, error)
	OnSelect                  func(prompt OAuthSelectPrompt) (string, error)
	OnSelectContext           func(context.Context, OAuthSelectPrompt) (string, error)
	// GetDeviceID returns the stable ID of this app installation. It comes from LoginOptions.GetDeviceID; nil means the
	// app supplies none.
	GetDeviceID func() string
	// AgentName comes from LoginOptions.AgentName; nil means the flow's own default name.
	AgentName *string
}

// OAuthCredentialStatus describes a stored credential owned by a registered
// OAuth provider outside auth.json. AuthType is "oauth" or "api_key" and Source
// is rendered by the login selector (for example "stored").
type OAuthCredentialStatus struct {
	AuthType string
	Source   string
}

// OAuthCredentialStore is an optional extension hook for OAuth providers whose
// credentials live outside auth.json. Built-in upstream providers do not need
// it; product extensions can implement it to keep their existing credential
// stores while still participating in the generic /login and /logout surfaces.
type OAuthCredentialStore interface {
	OAuthCredentialStatus() (OAuthCredentialStatus, bool)
	StoreOAuthCredentials(creds OAuthCredentials) (path string, err error)
	DeleteOAuthCredentials() (deleted bool, err error)
}

// OAuthProviderInterface is the contract for an OAuth provider.
type OAuthProviderInterface interface {
	// ID returns the provider identifier (e.g. "anthropic").
	ID() string
	// Name returns the human-readable provider name.
	Name() string
	// UsesCallbackServer returns true if the flow uses a local HTTP callback.
	UsesCallbackServer() bool
	// Login runs the OAuth authorization flow.
	Login(callbacks OAuthLoginCallbacks) (OAuthCredentials, error)
	// RefreshToken refreshes expired credentials.
	RefreshToken(creds OAuthCredentials) (OAuthCredentials, error)
	// GetAPIKey extracts the bearer token from credentials.
	GetAPIKey(creds OAuthCredentials) string
}

// OAuthSubscriptionProvider marks an OAuth login billed by a subscription.
// Mirrors upstream OAuth provider isSubscription.
type OAuthSubscriptionProvider interface {
	IsSubscription() bool
}

// IsOAuthSubscriptionProvider reports whether the provider's OAuth login is a
// subscription login. Mirrors upstream ModelRuntime.isUsingSubscription's
// auth.oauth?.isSubscription === true test.
func IsOAuthSubscriptionProvider(providerID string) bool {
	provider, ok := GetOAuthProvider(providerID)
	if !ok {
		return false
	}
	subscription, ok := provider.(OAuthSubscriptionProvider)
	return ok && subscription.IsSubscription()
}

// PKCE holds a code verifier and its corresponding S256 challenge.
type PKCE struct {
	Verifier  string
	Challenge string
}

// base64URLEncode encodes bytes as unpadded base64url.
func base64URLEncode(data []byte) string {
	return base64.RawURLEncoding.EncodeToString(data)
}

// GeneratePKCE creates a random PKCE verifier and SHA-256 challenge.
func GeneratePKCE() (PKCE, error) {
	verifierBytes := make([]byte, 32)
	if _, err := rand.Read(verifierBytes); err != nil {
		return PKCE{}, err
	}
	verifier := base64URLEncode(verifierBytes)

	hash := sha256.Sum256([]byte(verifier))
	challenge := base64URLEncode(hash[:])

	return PKCE{Verifier: verifier, Challenge: challenge}, nil
}
