package ai

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/MichaelKinsy/PiG/internal/codexwsobserve"
	"github.com/MichaelKinsy/PiG/internal/coding/pigidentity"
	gocompat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/lazyregexp"
	"github.com/MichaelKinsy/PiG/internal/nodeurl"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/internal/tlsdistrust"
	"github.com/gorilla/websocket"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

type codexMappedEvent struct {
	data     []byte
	terminal bool
	skip     bool
}

// mapCodexWebSocketEventFrame is parseWebSocket's onMessage (openai-codex-responses.ts:1325-1348) and mapCodexEvents for one text frame: an empty frame is skipped, any other text goes to JSON.parse as it is (so "[DONE]" is invalid), a null value fails reading its `type`, and a value that is not an object has no type and is skipped. The mapped data is compact, so a frame written over several lines stays one SSE data line.
func mapCodexWebSocketEventFrame(data []byte) (codexMappedEvent, error) {
	if len(data) == 0 {
		return codexMappedEvent{skip: true}, nil
	}
	if err := jsonparse.Validate(data); err != nil {
		return codexMappedEvent{}, fmt.Errorf("Invalid Codex WebSocket JSON: %w", err)
	}
	var value any
	if err := json.Unmarshal(data, &value); err != nil {
		return codexMappedEvent{}, fmt.Errorf("Invalid Codex WebSocket JSON: %w", err)
	}
	if value == nil {
		return codexMappedEvent{}, errors.New("Invalid Codex WebSocket JSON: Cannot read properties of null (reading 'type')")
	}
	event, ok := value.(map[string]any)
	if !ok {
		return codexMappedEvent{skip: true}, nil
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, data); err != nil {
		return codexMappedEvent{}, fmt.Errorf("Invalid Codex WebSocket JSON: %w", err)
	}
	return mapCodexEvent(event, compact.Bytes())
}

// mapCodexEvent is mapCodexEvents' per-event step (openai-codex-responses.ts:729-760) for a parsed JSON object.
func mapCodexEvent(event map[string]any, data []byte) (codexMappedEvent, error) {
	typeName, _ := event["type"].(string)
	if typeName == "" {
		return codexMappedEvent{skip: true}, nil
	}
	switch typeName {
	case "error":
		code, message := codexErrorCodeAndMessage(event)
		detail := message
		if detail == "" {
			detail = code
		}
		if detail == "" {
			detail = string(data)
		}
		return codexMappedEvent{}, errors.New("Codex error: " + detail)
	case "response.failed":
		message := "Codex response failed"
		if response, _ := event["response"].(map[string]any); response != nil {
			if failure, _ := response["error"].(map[string]any); failure != nil {
				if value, _ := failure["message"].(string); value != "" {
					message = value
				}
			}
		}
		return codexMappedEvent{}, errors.New(message)
	case "response.done", "response.completed", "response.incomplete":
		if response, _ := event["response"].(map[string]any); response != nil {
			if status, _ := response["status"].(string); !codexResponseStatuses[status] {
				delete(response, "status")
			}
		}
		event["type"] = "response.completed"
		mapped, err := json.Marshal(event)
		return codexMappedEvent{data: mapped, terminal: true}, err
	default:
		return codexMappedEvent{data: data}, nil
	}
}

func codexErrorCodeAndMessage(event map[string]any) (code, message string) {
	code, _ = event["code"].(string)
	message, _ = event["message"].(string)
	if nested, _ := event["error"].(map[string]any); nested != nil {
		if code == "" {
			code, _ = nested["code"].(string)
		}
		if message == "" {
			message, _ = nested["message"].(string)
		}
	}
	return code, message
}

var codexTerminalRateLimit = lazyregexp.NewJSIgnoreCase(`GoUsageLimitError|FreeUsageLimitError|Monthly usage limit reached|available balance|insufficient_quota|out of budget|quota exceeded|billing`)
var codexRetryableMessage = lazyregexp.NewJSIgnoreCase(`rate.?limit|overloaded|service.?unavailable|upstream.?connect|connection.?refused`)

type codexRetryDelayExceeded struct{ message string }

func (e *codexRetryDelayExceeded) Error() string { return e.message }

func codexRetryDelay(headers http.Header, attempt, maxDelayMs int) (time.Duration, error) {
	delay := math.NaN()
	// openai-codex-responses.ts:140-155 reads each header with Number(headers.get(name)): Headers.get joins repeated lines with ", ", and the value is a ByteString, one code unit per byte.
	if values, present := headers[http.CanonicalHeaderKey("retry-after-ms")]; present && len(values) > 0 {
		delay = jsnumber.Parse(jsstring.FromLatin1(strings.Join(values, ", ")))
	}
	if math.IsNaN(delay) || math.IsInf(delay, 0) {
		delay = math.NaN()
		if value := strings.Join(headers.Values("retry-after"), ", "); value != "" {
			if seconds := jsnumber.Parse(jsstring.FromLatin1(value)); !math.IsInf(seconds, 0) && !math.IsNaN(seconds) {
				delay = seconds * 1000
			} else if date := jsDateParse(value); !math.IsNaN(date) {
				// openai-codex-responses.ts:158-160: Date.parse(retryAfter) is accepted unless it is NaN.
				delay = date - float64(time.Now().UnixMilli())
			}
		}
	}
	if math.IsNaN(delay) {
		return time.Duration(math.Pow(2, float64(attempt))) * time.Second, nil
	}
	delay = gocompat.Max(0, delay)
	if maxDelayMs > 0 && delay > float64(maxDelayMs) {
		return 0, &codexRetryDelayExceeded{fmt.Sprintf("Server requested %ds retry delay (max: %ds)", int(math.Ceil(delay/1000)), int(math.Ceil(float64(maxDelayMs)/1000)))}
	}
	return time.Duration(delay * float64(time.Millisecond)), nil
}

// statusText is the response's reason phrase (fetchStatusText).
func codexHTTPError(status int, statusText string, raw []byte) error {
	// `raw || response.statusText || "Request failed"` (openai-codex-responses.ts:1598).
	message := cmp.Or(string(raw), statusText, "Request failed")
	// parseErrorResponse (openai-codex-responses.ts:1596-1621) reads `parsed?.error` and acts only when it is truthy; a body without one (an object
	// without `error`, an array, null, text) keeps the raw message. Its members are JavaScript values: `code || type` is coerced to a string by the
	// RegExp test, a truthy non-string plan_type throws inside the try (so the raw message stays), resets_at is coerced to a number, and a truthy
	// non-string message is converted with String.
	var top map[string]json.RawMessage
	if json.Unmarshal(raw, &top) == nil {
		if errValue := top["error"]; jsTruthyJSON(errValue) {
			var fields map[string]json.RawMessage
			_ = json.Unmarshal(errValue, &fields)
			codeValue := fields["code"]
			if !jsTruthyJSON(codeValue) {
				codeValue = fields["type"]
			}
			code := ""
			if jsTruthyJSON(codeValue) {
				code = jsnumber.StringFromJSON(codeValue)
			}
			if status == 429 || strings.Contains(jsstring.ToLower(code), "usage_limit_reached") || strings.Contains(jsstring.ToLower(code), "usage_not_included") || strings.Contains(jsstring.ToLower(code), "rate_limit_exceeded") {
				plan := ""
				if planValue := fields["plan_type"]; jsTruthyJSON(planValue) {
					var planType string
					if json.Unmarshal(planValue, &planType) != nil {
						// err.plan_type.toLowerCase is not a function: the TypeError is caught and the raw message stays.
						return errors.New(message)
					}
					plan = " (" + jsstring.ToLower(planType) + " plan)"
				}
				when := ""
				// resets_at is checked for truthiness (openai-codex-responses.ts:1610): zero means no reset time.
				if resetsAt := fields["resets_at"]; jsTruthyJSON(resetsAt) {
					//portlint:allow clock openai-codex-responses.ts:1612 reads Date.now() where it formats the error; the package's clock seams belong to OAuth and backoff structs
					minutes := math.Max(0, jsRound((float64(jsnumber.FromJSON(resetsAt)*1000)-float64(time.Now().UnixMilli()))/60000))
					when = " Try again in ~" + jsnumber.String(minutes) + " min."
				}
				return errors.New(strings.TrimSpace("You have hit your ChatGPT usage limit" + plan + "." + when))
			}
			if messageValue := fields["message"]; jsTruthyJSON(messageValue) {
				message = jsnumber.StringFromJSON(messageValue)
			}
		}
	}
	return errors.New(message)
}

// doCodexHeaders times only response-header acquisition. The child context stays alive until the caller runs the returned cancel function, after it finishes with the response body.
func (p *openAIResponsesProvider) doCodexHeaders(request *http.Request, timeout *int) (*http.Response, context.CancelFunc, error) {
	options, _ := request.Context().Value(providerRequestOptionsKey{}).(StreamOptions)
	// Codex owns a header-only timeout; the generic SDK zero-timeout rule does not apply.
	options.TimeoutMs = nil
	ctx, cancel := context.WithCancelCause(context.WithValue(WithProviderMaxRetries(request.Context(), 0), providerRequestOptionsKey{}, options))
	timeoutMs := 0
	if timeout != nil {
		timeoutMs = *timeout
	}
	timeoutErr := fmt.Errorf("Codex SSE response headers timed out after %dms", timeoutMs)
	var timer *time.Timer
	if timeoutMs > 0 {
		timer = time.AfterFunc(time.Duration(timeoutMs)*time.Millisecond, func() { cancel(timeoutErr) })
	}
	response, err := providerHTTPClient(p.client, options.Fetch).Do(request.WithContext(ctx))
	if timer != nil {
		timer.Stop()
	}
	if err != nil {
		cause := context.Cause(ctx)
		cancel(nil)
		if request.Context().Err() != nil {
			return nil, nil, errors.New("Request was aborted")
		}
		if errors.Is(cause, timeoutErr) {
			return nil, nil, timeoutErr
		}
		return nil, nil, err
	}
	return response, func() { cancel(nil) }, nil
}

// doCodexSSERequest returns the accepted response and the function that releases its request context.
func (p *openAIResponsesProvider) doCodexSSERequest(request *http.Request, opts StreamOptions) (*http.Response, context.CancelFunc, error) {
	retries := ProviderMaxRetries(request.Context())
	_, maxDelay := ConfiguredProviderRetry()
	if value, ok := request.Context().Value(providerMaxRetryDelayKey{}).(int); ok {
		maxDelay = value
	}
	if opts.MaxRetryDelayMs != nil {
		maxDelay = *opts.MaxRetryDelayMs
	}
	for attempt := 0; ; attempt++ {
		if request.Context().Err() != nil {
			return nil, nil, errors.New("Request was aborted")
		}
		current := request.Clone(request.Context())
		if attempt > 0 && request.GetBody != nil {
			body, err := request.GetBody()
			if err != nil {
				return nil, nil, err
			}
			current.Body = body
		}
		response, release, err := p.doCodexHeaders(current, opts.TimeoutMs)
		if err == nil {
			if observeErr := observeProviderResponse(request.Context(), opts, response, &Model{ID: p.cfg.Model, ProviderMeta: ProviderMetadata{ProviderID: p.cfg.ProviderID, API: p.api()}}); observeErr != nil {
				_ = response.Body.Close()
				release()
				return nil, nil, observeErr
			}
		}
		delay := time.Duration(math.Pow(2, float64(attempt))) * time.Second
		if err == nil && response.StatusCode >= 200 && response.StatusCode < 300 {
			return response, release, nil
		}
		if err == nil {
			raw, readErr := readWebText(response.Body)
			_ = response.Body.Close()
			release()
			if readErr != nil {
				err = readErr
			} else {
				status := response.StatusCode
				text := string(raw)
				retryable := (status != 429 || !codexTerminalRateLimit.MatchString(text)) && (status == 429 || status == 500 || status == 502 || status == 503 || status == 504 || codexRetryableMessage.MatchString(text))
				if attempt < retries && retryable {
					delay, err = codexRetryDelay(response.Header, attempt, maxDelay)
				} else {
					// parseErrorResponse reads `new Response(errorText)` with text() again, which drops up to two more byte order marks.
					err = codexHTTPError(status, fetchStatusText(response.Status, status), webTextBytes(raw))
				}
			}
		}
		if request.Context().Err() != nil {
			return nil, nil, errors.New("Request was aborted")
		}
		var delayExceeded *codexRetryDelayExceeded
		if attempt >= retries || errors.As(err, &delayExceeded) || (err != nil && strings.Contains(err.Error(), "usage limit")) {
			return nil, nil, err
		}
		if err := abortableSleep(request.Context(), delay); err != nil {
			return nil, nil, errors.New("Request was aborted")
		}
	}
}

// jsTruthyJSON is the JavaScript truthiness of the value JSON.parse produces for raw; a missing member (nil raw) is undefined.
func jsTruthyJSON(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 {
		return false
	}
	switch raw[0] {
	case 'n', 'f':
		return false
	case 't', '{', '[':
		return true
	case '"':
		return len(raw) > 2
	}
	value := jsnumber.FromJSON(raw)
	return value != 0 && !math.IsNaN(value)
}

// jsRound is Math.round: the nearest integer, a half rounding up.
func jsRound(value float64) float64 {
	rounded := math.Floor(value)
	if value-rounded >= 0.5 {
		rounded++
	}
	return rounded
}

const defaultCodexBaseURL = "https://chatgpt.com/backend-api"

// OpenAICodexResponsesConfig mirrors the upstream OpenAI Codex Responses
// provider (providers/openai-codex-responses.ts). Codex uses the same
// Responses wire format as OpenAI but with a different base URL, auth
// scheme (Bearer JWT), and endpoint path (/codex/responses).
//
// Codex uses SSE when explicitly selected. Its default auto transport prefers a
// session-scoped WebSocket and falls back to SSE before output starts.
type OpenAICodexResponsesConfig struct {
	APIKey        string
	Model         string
	ModelMetadata *Model
	// ThinkingLevelMap supplies an explicit map when selected ModelMetadata is absent.
	ThinkingLevelMap ThinkingLevelMap
	ProviderID       string
	BaseURL          string
	Compat           *OpenAIResponsesCompat
	// ExtraHeaders are the model's headers (models.json). They override the default originator and User-Agent; Authorization,
	// chatgpt-account-id and the transport headers stay the provider's.
	ExtraHeaders map[string]string
}

// NewOpenAICodexResponsesProvider creates an OpenAI Codex Responses provider.
// Mirrors upstream providers/openai-codex-responses.ts.
func NewOpenAICodexResponsesProvider(cfg OpenAICodexResponsesConfig) Provider {
	providerID := cfg.ProviderID
	if providerID == "" {
		providerID = string(APIOpenAICodexResponses)
	}
	compat := OpenAIResponsesCompat{}
	if cfg.Compat != nil {
		compat = *cfg.Compat
	}
	compat.SendSessionIdHeader = gocompat.Ptr(false)
	compat.SupportsLongCacheRetention = gocompat.Ptr(true)
	// Defaults first so model and caller headers can override them (openai-codex-responses.ts buildBaseCodexHeaders, #10429).
	extraHeaders := map[string]string{
		"OpenAI-Beta": "responses=experimental",
		// pig divergence (D26): PiG names itself as the Codex originator.
		"originator": pigidentity.CodexOriginator,
	}
	for name, value := range cfg.ExtraHeaders {
		for existing := range extraHeaders {
			if strings.EqualFold(existing, name) {
				delete(extraHeaders, existing)
			}
		}
		extraHeaders[name] = value
	}
	baseCfg := OpenAIResponsesConfig{
		StrictModeDefault:     true, // upstream openai-codex-responses.ts: supportsStrictMode ?? true
		StrictToolNull:        true, // codex passes strict: null
		ignoreSSEErrorObjects: true,
		Codex:                 true,
		IsReasoning:           true,
		Model:                 cfg.Model,
		ModelMetadata:         cfg.ModelMetadata,
		ThinkingLevelMap:      cfg.ThinkingLevelMap,
		ProviderID:            providerID,
		APIKeyHeader:          "Authorization",
		APIKeyPrefix:          "Bearer ",
		ExtraHeaders:          extraHeaders,
		Compat:                &compat,
		GetAPIKey: func(context.Context) (string, error) {
			apiKey := firstNonEmptyString(cfg.APIKey, os.Getenv("OPENAI_API_KEY"))
			if apiKey == "" {
				return "", fmt.Errorf("openai-codex-responses: OPENAI_API_KEY is required")
			}
			return apiKey, nil
		},
		BaseURLIsEndpoint: true,
		GetBaseURL: func(context.Context) (string, error) {
			return resolveCodexURL(cfg.BaseURL), nil
		},
	}
	return NewOpenAIResponsesProvider(baseCfg)
}

// resolveCodexURL mirrors upstream resolveCodexUrl.
// Ensures the URL ends with /codex/responses.
func resolveCodexURL(baseURL string) string {
	// Pi tests the trimmed text for emptiness but keeps the untrimmed text: whitespace around a base URL is the URL parser's to strip or keep.
	raw := baseURL
	if trimJSWhitespace(baseURL) == "" {
		raw = defaultCodexBaseURL
	}
	raw = strings.TrimRight(raw, "/")
	if strings.HasSuffix(raw, "/codex/responses") {
		return raw
	}
	if strings.HasSuffix(raw, "/codex") {
		return raw + "/responses"
	}
	return raw + "/codex/responses"
}

const (
	// codexFetchResolutionTicks is the number of microtask generations undici needs to resolve fetch() after the
	// socket data event that carried the response headers.
	codexFetchResolutionTicks = 8
	// codexBufferedReadHops is the read() latency, from the call to the promise resolution, when the body bytes were
	// already available: the promise resolves after two reactions and the awaiting code resumes one generation later.
	codexBufferedReadHops = 2
	// codexPendingReadHops is the same latency from a socket data event that completes a pending read().
	codexPendingReadHops = 3
	// codexCancelOpenTicks and codexCancelClosedTicks are the awaits of reader.cancel() on a readable and on a closed stream.
	codexCancelOpenTicks   = 2
	codexCancelClosedTicks = 1
)

var errCodexAborted = errors.New("Request was aborted")

// postAfter runs fn in the hops-th microtask generation after the caller.
func postAfter(executor *continuationExecutor, hops int, fn func()) {
	executor.post(func() {
		if hops <= 1 {
			fn()
			return
		}
		postAfter(executor, hops-1, fn)
	})
}

// codexBodyReader models the ReadableStreamDefaultReader parseSSE holds over undici's response body.
type codexBodyReader struct {
	ctx       context.Context
	readiness *observedBodyReadiness
	turn      *continuationTurn
	abort     context.CancelFunc
	// ending is set when the last data arrived together with EOF: the stream closes in a later event-loop turn.
	ending bool
	closed bool
	once   sync.Once
}

// newCodexBodyReader reads body through the readiness bridge, so a blocked network read never holds the executor. release closes the body once and releases the request.
func newCodexBodyReader(ctx context.Context, body io.ReadCloser, release func(), turn *continuationTurn, abort context.CancelFunc) *codexBodyReader {
	observed, ok := body.(*observedResponseBody)
	if !ok {
		// A body without a readiness owner is always pending: every read completes as an external event.
		observed = &observedResponseBody{ReadCloser: body, owner: &bodyReadOwner{}, alwaysPending: true}
	}
	readiness := newObservedBodyReadiness(observed)
	readiness.release = release
	return &codexBodyReader{ctx: ctx, readiness: readiness, turn: turn, abort: abort}
}

// read is `await reader.read()` (openai-codex-responses.ts:789). It returns the bytes, or done for a closed stream.
func (reader *codexBodyReader) read() (data []byte, done bool, err error) {
	turn := reader.turn
	executor := turn.executor
	if reader.closed {
		suspendContinuation(turn) // read() on a closed stream is an already resolved promise
		return nil, true, nil
	}
	promise := newContinuationPromise[bodyReadSignal](executor)
	complete := func(hops int, signal bodyReadSignal) {
		switch {
		case reader.ctx.Err() != nil:
			// The abort listener cancels the reader, which resolves the outstanding read as done (:781-783).
			signal = bodyReadSignal{err: io.EOF}
		case len(signal.data) > 0 && errors.Is(signal.err, io.EOF):
			// Node closes the stream in a later event-loop turn even when the final bytes arrived with the data.
			reader.ending = true
			signal.err = nil
		}
		postAfter(executor, hops, func() { promise.resolve(signal) })
	}
	if reader.ending {
		reader.ending = false
		executor.postExternal(func() { complete(codexPendingReadHops, bodyReadSignal{err: io.EOF}) })
	} else {
		signal, ready := reader.readiness.begin(func(signal bodyReadSignal) {
			executor.postExternal(func() { complete(codexPendingReadHops, signal) })
		})
		switch {
		case !ready:
			// The readiness source completes the read through the external queue.
		case len(signal.data) == 0 && errors.Is(signal.err, io.EOF):
			executor.postExternal(func() { complete(codexPendingReadHops, signal) })
		default:
			complete(codexBufferedReadHops, signal)
		}
	}
	result := awaitContinuation(turn, promise)
	switch {
	case result.err == nil:
		return result.data, false, nil
	case errors.Is(result.err, io.EOF):
		reader.closed = true
		return nil, true, nil
	default:
		return nil, false, result.err
	}
}

// cancel is `await reader.cancel()` (:826-828): it releases the network stream and awaits the cancellation promise.
func (reader *codexBodyReader) cancel() {
	ticks := codexCancelOpenTicks
	if reader.closed {
		ticks = codexCancelClosedTicks
	}
	reader.closed = true
	reader.close()
	{
		port120N1 := ticks
		for port120I2 := port120N1; port120I2 > 0; port120I2-- {
			suspendContinuation(reader.turn)
		}
	}

}

// close releases the request and joins the body worker.
func (reader *codexBodyReader) close() {
	reader.once.Do(func() {
		if reader.abort != nil {
			reader.abort()
		}
		_ = reader.readiness.Close()
	})
}

// codexTextDecoder is a TextDecoder("utf-8") used with {stream: true}: it holds an incomplete trailing sequence,
// replaces malformed input with U+FFFD and strips one leading byte order mark.
type codexTextDecoder struct {
	pending []byte
	started bool
}

func (decoder *codexTextDecoder) decode(data []byte, stream bool) string {
	data = append(decoder.pending, data...)
	decoder.pending = nil
	var text strings.Builder
	for len(data) > 0 {
		if !utf8.FullRune(data) {
			if stream {
				decoder.pending = append([]byte(nil), data...)
				break
			}
			text.WriteRune(utf8.RuneError)
			break
		}
		r, size := utf8.DecodeRune(data)
		if r == utf8.RuneError && size == 1 {
			size = openAIInvalidUTF8Prefix(data)
		}
		data = data[size:]
		if !decoder.started {
			decoder.started = true
			if r == '\ufeff' {
				continue
			}
		}
		text.WriteRune(r)
	}
	return text.String()
}

// decodeTo appends the decoded text of data to dst. Well-formed UTF-8 with no sequence pending is the text itself, without a leading byte order mark and with an incomplete trailing sequence of a streaming call kept for the next one; other data is decoded rune by rune.
func (decoder *codexTextDecoder) decodeTo(dst, data []byte, stream bool) []byte {
	if len(decoder.pending) == 0 {
		cut := len(data)
		if stream {
			cut -= incompleteUTF8Tail(data)
		}
		if utf8.Valid(data[:cut]) {
			text := data[:cut]
			if cut < len(data) {
				decoder.pending = append([]byte(nil), data[cut:]...)
			}
			if cut > 0 && !decoder.started {
				decoder.started = true
				text = bytes.TrimPrefix(text, utf8BOM)
			}
			return append(dst, text...)
		}
	}
	return append(dst, decoder.decode(data, stream)...)
}

// codexFrameBufferReuse is the largest pending-line buffer kept once its line is consumed.
const codexFrameBufferReuse = 64 << 10

// codexSSEFrames mirrors Pi's shared SseDecoder (packages/ai/src/utils/sse.ts, Pi da7e26cc8):
// lines end with LF, CRLF (including split across chunks), or lone CR; a blank line flushes
// the event; data lines strip at most one leading space after "data:" and join with "\n".
// Only newly appended bytes are scanned, so large events cost linear time.
type codexSSEFrames struct {
	pendingLine   []byte
	skipLeadingLF bool
	hasEvent      bool
	data          []string
	events        []string
	eventHead     int
}

func (frames *codexSSEFrames) processLine(line string) {
	if line == "" {
		frames.flush()
		return
	}
	if strings.HasPrefix(line, ":") {
		return
	}
	field, value, found := strings.Cut(line, ":")
	if !found {
		value = ""
	}
	value = strings.TrimPrefix(value, " ")
	switch field {
	case "event":
		frames.hasEvent = value != ""
	case "data":
		frames.data = append(frames.data, value)
	}
}

func (frames *codexSSEFrames) flush() {
	if !frames.hasEvent && len(frames.data) == 0 {
		return
	}
	if len(frames.data) > 0 {
		frames.events = append(frames.events, strings.Join(frames.data, "\n"))
	}
	frames.hasEvent = false
	gocompat.Clear(frames.data)
	frames.data = frames.data[:0]
}

func (frames *codexSSEFrames) feedText(chunk []byte, done bool) {
	if frames.eventHead > 0 && frames.eventHead == len(frames.events) {
		gocompat.Clear(frames.events)
		frames.events = frames.events[:0]
		frames.eventHead = 0
	}
	i := 0
	if frames.skipLeadingLF && len(chunk) > 0 {
		frames.skipLeadingLF = false
		if chunk[0] == '\n' {
			i = 1
		}
	}
	start := i
	for ; i < len(chunk); i++ {
		ch := chunk[i]
		if ch != '\r' && ch != '\n' {
			continue
		}
		var line string
		if len(frames.pendingLine) > 0 {
			frames.pendingLine = append(frames.pendingLine, chunk[start:i]...)
			line = string(frames.pendingLine)
			if cap(frames.pendingLine) > codexFrameBufferReuse {
				frames.pendingLine = nil
			} else {
				frames.pendingLine = frames.pendingLine[:0]
			}
		} else {
			line = string(chunk[start:i])
		}
		frames.processLine(line)
		if ch == '\r' {
			if i+1 < len(chunk) {
				if chunk[i+1] == '\n' {
					i++
				}
			} else {
				frames.skipLeadingLF = true
			}
		}
		start = i + 1
	}
	if start < len(chunk) {
		frames.pendingLine = append(frames.pendingLine, chunk[start:]...)
	}
	if done {
		frames.skipLeadingLF = false
		if len(frames.pendingLine) > 0 {
			line := string(frames.pendingLine)
			frames.pendingLine = frames.pendingLine[:0]
			frames.processLine(line)
		}
		frames.flush()
	}
}

// add appends the decoded text of one read and extracts every completed event's joined data payload.
func (frames *codexSSEFrames) add(decoder *codexTextDecoder, data []byte, done bool) {
	decoded := decoder.decodeTo(nil, data, !done)
	frames.feedText(decoded, done)
}

// next takes the next completed event's data payload.
func (frames *codexSSEFrames) next() (string, bool) {
	if frames.eventHead >= len(frames.events) {
		return "", false
	}
	ev := frames.events[frames.eventHead]
	frames.events[frames.eventHead] = ""
	frames.eventHead++
	if frames.eventHead == len(frames.events) {
		frames.events = frames.events[:0]
		frames.eventHead = 0
	}
	return ev, true
}

// codexSSEDecoder is processResponsesStream's `for await (const event of mapCodexEvents(parseSSE(...)))`.
type codexSSEDecoder struct {
	builder *assistantStreamBuilder
	turn    *continuationTurn
	ctx     context.Context
	reader  *codexBodyReader
	text    codexTextDecoder
	frames  codexSSEFrames
	current serverSentEvent
	err     error

	// parseSSE generator state.
	parseDone bool
	draining  bool // inside `while (idx !== -1)`, after a yield
	eof       bool
	// mapCodexEvents generator state.
	mapDone       bool
	mapAtTerminal bool // suspended at the yield of the terminal event
}

func newCodexSSEDecoder(ctx context.Context, reader *codexBodyReader, builder *assistantStreamBuilder) *codexSSEDecoder {
	return &codexSSEDecoder{builder: builder, turn: builder.turn, ctx: ctx, reader: reader}
}

func (decoder *codexSSEDecoder) suspend() { suspendContinuation(decoder.turn) }

// Next is one iteration of processResponsesStream's for-await: it calls mapCodexEvents.next() and awaits its promise.
func (decoder *codexSSEDecoder) Next() bool {
	decoder.builder.publish()
	ok := decoder.mapNext()
	decoder.suspend() // Await(mapCodexEvents.next()) resumes processResponsesStream (openai-responses-shared.ts:530)
	return ok
}

func (decoder *codexSSEDecoder) Event() serverSentEvent { return decoder.current }
func (decoder *codexSSEDecoder) Err() error             { return decoder.err }

// mapNext is mapCodexEvents.next() (openai-codex-responses.ts:725-762).
func (decoder *codexSSEDecoder) mapNext() bool {
	if decoder.mapDone {
		return false
	}
	if decoder.mapAtTerminal {
		// `yield ...; return;` resumes after the terminal event: leaving the for-await closes parseSSE (:756-757).
		decoder.mapDone = true
		decoder.parseReturn()
		decoder.suspend() // AsyncIteratorClose awaits parseSSE.return()
		return false
	}
	for {
		record, ok, err := decoder.parseNext()
		decoder.suspend() // for-await awaits parseSSE.next() (:729)
		if err != nil {
			decoder.mapDone = true
			decoder.err = err
			return false
		}
		if !ok {
			decoder.mapDone = true
			return false
		}
		// mapCodexEvents awaits the observer before it reads the event; a failing observer must not reach WebSocket recovery (ProviderStreamEventCallbackError).
		if err := decoder.builder.observeProviderEvent(record.raw); err != nil {
			decoder.mapDone = true
			decoder.err = err
			decoder.parseReturn()
			decoder.suspend()
			return false
		}
		if record.value == nil {
			// `null.type` throws a TypeError inside the for-await body, which closes parseSSE.
			decoder.mapDone = true
			decoder.err = errors.New("Cannot read properties of null (reading 'type')")
			decoder.parseReturn()
			decoder.suspend()
			return false
		}
		event, isObject := record.value.(map[string]any)
		if !isObject {
			continue // typeof event.type !== "string"
		}
		mapped, mapErr := mapCodexEvent(event, record.raw)
		if mapErr != nil {
			decoder.mapDone = true
			decoder.err = mapErr
			decoder.parseReturn()
			decoder.suspend() // AsyncIteratorClose awaits parseSSE.return() before rethrowing
			return false
		}
		if mapped.skip {
			continue
		}
		if mapped.terminal {
			if response, _ := event["response"].(map[string]any); response != nil {
				if endTurn, ok := response["end_turn"].(bool); ok {
					decoder.builder.partial.EndTurn = gocompat.Ptr(endTurn) // :743-745
					decoder.builder.publish()
				}
			}
			decoder.mapAtTerminal = true
		}
		decoder.current = serverSentEvent{Data: string(mapped.data)}
		decoder.suspend() // the yield awaits its value
		return true
	}
}

// codexRecord is one parsed SSE data record.
type codexRecord struct {
	value any
	raw   []byte
}

// parseNext is parseSSE.next() (openai-codex-responses.ts:773-830).
func (decoder *codexSSEDecoder) parseNext() (codexRecord, bool, error) {
	if decoder.parseDone {
		return codexRecord{}, false, nil
	}
	for {
		if !decoder.draining {
			if decoder.ctx.Err() != nil {
				return decoder.parseFinish(errCodexAborted) // :786-788
			}
			data, done, err := decoder.reader.read()
			if err != nil {
				return decoder.parseFinish(err)
			}
			if decoder.ctx.Err() != nil {
				return decoder.parseFinish(errCodexAborted) // :790-792
			}
			decoder.frames.add(&decoder.text, data, done)
			decoder.draining = true
			decoder.eof = done
		}
		for {
			chunk, ok := decoder.frames.next()
			if !ok {
				break
			}
			data := trimJSWhitespace(chunk)
			if data == "" || data == "[DONE]" {
				continue
			}
			// One copy of the record serves the syntax check, the decode and the record's raw bytes; neither check keeps or changes it.
			raw := []byte(data)
			var value any
			if err := jsonparse.Validate(raw); err != nil {
				// CodexProtocolError with JSON.parse's message (:811-817).
				return decoder.parseFinish(fmt.Errorf("Invalid Codex SSE JSON: %w", err))
			}
			if err := json.Unmarshal(raw, &value); err != nil {
				return decoder.parseFinish(fmt.Errorf("Invalid Codex SSE JSON: %w", err))
			}
			decoder.suspend() // the yield awaits its value (:810)
			return codexRecord{value: value, raw: raw}, true, nil
		}
		decoder.draining = false
		if decoder.eof {
			return decoder.parseFinish(nil)
		}
	}
}

// parseFinish runs parseSSE's finally block (:823-832) and completes the generator.
func (decoder *codexSSEDecoder) parseFinish(err error) (codexRecord, bool, error) {
	decoder.finishParse()
	return codexRecord{}, false, err
}

func (decoder *codexSSEDecoder) finishParse() {
	decoder.parseDone = true
	decoder.reader.cancel()
}

// parseReturn is parseSSE.return() on a generator suspended at its yield: the resumption awaits the return value,
// then the finally block runs.
func (decoder *codexSSEDecoder) parseReturn() {
	if decoder.parseDone {
		return
	}
	decoder.suspend()
	decoder.finishParse()
}

// finishCodexSSE is the code after processResponsesStream's for-await loop and the stream IIFE's catch and success paths.
func (p *openAIResponsesProvider) finishCodexSSE(ctx context.Context, builder *assistantStreamBuilder, decoder providerSSEDecoder, sawTerminal bool) {
	// processResponsesStream settles, processStream awaits it, and the stream IIFE awaits processStream (openai-codex-responses.ts:475,668).
	suspendContinuation(builder.turn)
	suspendContinuation(builder.turn)
	err := decoder.Err()
	if err == nil && !sawTerminal {
		err = errors.New("OpenAI Responses stream ended before a terminal response event") // openai-responses-shared.ts:758-760
	}
	if err == nil {
		err = unfinishedToolCallError(builder)
	}
	if err != nil {
		reason := StopReasonError
		if ctx.Err() != nil {
			reason = StopReasonAborted
		}
		builder.failUnfinished(reason, err)
		return
	}
	switch {
	case ctx.Err() != nil:
		builder.failUnfinished(StopReasonAborted, errCodexAborted) // :477-479
	case builder.partial.StopReason == StopReasonError:
		builder.failUnfinished(StopReasonError, errors.New(builder.partial.ErrorMessage)) // assertSuccessfulOutput
	default:
		builder.done(builder.partial.StopReason, nil, "")
	}
}

const (
	codexWebSocketBeta           = "responses_websockets=2026-02-06"
	codexWebSocketConnectTimeout = 15 * time.Second
	codexWebSocketCacheTTL       = 5 * time.Minute
	// The server closes a socket after 60 minutes, even mid-response, and the in-flight response is lost. New requests open a fresh socket after 45 minutes, leaving 15 minutes for long responses (Pi bb1a2b3542b5).
	codexWebSocketMaxAge = 45 * time.Minute // upstream: packages/ai/src/api/openai-codex-responses.ts:SESSION_WEBSOCKET_MAX_AGE_MS
)

// codexWebSocketError is a WebSocket transport failure as Node's WebSocket reports it to openai-codex-responses.ts: extractWebSocketError's "WebSocket error" for a failed handshake or a dropped connection, and extractWebSocketCloseError's WebSocketCloseError, with the close code, for a close frame (openai-codex-responses.ts:1250-1288).
type codexWebSocketError struct {
	name    string
	message string
	code    *int
	cause   error
}

func (e *codexWebSocketError) Error() string { return e.message }
func (e *codexWebSocketError) Name() string  { return e.name }
func (e *codexWebSocketError) Unwrap() error { return e.cause }

// DiagnosticCode is WebSocketCloseError's `code`, the close code.
func (e *codexWebSocketError) DiagnosticCode() any {
	if e.code == nil {
		return nil
	}
	return *e.code
}

// nodeWebSocketError maps a gorilla dial, write or read failure to the error Node's WebSocket gives. Node fires `error` before `close` for a connection that ends without a close frame (1006), so only a received close frame is a WebSocketCloseError.
func nodeWebSocketError(err error) error {
	if closeError, ok := gocompat.AsType[*websocket.CloseError](err); ok && closeError.Code != websocket.CloseAbnormalClosure {
		code := closeError.Code
		message := "WebSocket closed " + strconv.Itoa(code)
		if closeError.Text != "" {
			message += " " + closeError.Text
		} else if code == websocket.CloseMessageTooBig {
			message += " message too big"
		}
		return &codexWebSocketError{name: "WebSocketCloseError", message: message, code: &code, cause: err}
	}
	return &codexWebSocketError{name: "Error", message: "WebSocket error", cause: err}
}

// codexAPIError is CodexApiError, the error mapCodexEvents throws for an `error` event (openai-codex-responses.ts:682-693).
type codexAPIError struct {
	message string
	code    string
}

func (e *codexAPIError) Error() string { return e.message }
func (e *codexAPIError) Name() string  { return "CodexApiError" }
func (e *codexAPIError) DiagnosticCode() any {
	if e.code == "" {
		return nil
	}
	return e.code
}

// codexWebSocketTransportFailure marks a read failure after the message stream started, so the parser records the transport failure before it ends the message.
type codexWebSocketTransportFailure struct{ err error }

func (e *codexWebSocketTransportFailure) Error() string { return e.err.Error() }
func (e *codexWebSocketTransportFailure) Unwrap() error { return e.err }

// codexTransportFailureDiagnostic is the provider_transport_failure diagnostic openai-codex-responses.ts:356-365 appends when the WebSocket transport fails: before the message stream started the request falls back to SSE, after it the error ends the message.
func codexTransportFailureDiagnostic(failure error, transport Transport, started bool, requestBytes int) AssistantMessageDiagnostic {
	configured := string(transport)
	if configured == "" {
		configured = string(TransportAuto)
	}
	phase := "before_message_stream_start"
	if started {
		phase = "after_message_stream_start"
	}
	details := newDiagnosticDetails()
	details.set("configuredTransport", configured, nil)
	if !started {
		details.set("fallbackTransport", "sse", nil)
	}
	details.set("eventsEmitted", started, nil)
	details.set("phase", phase, nil)
	details.set("requestBytes", requestBytes, nil)
	return details.attach(CreateAssistantMessageDiagnostic("provider_transport_failure", failure, nil))
}

// codexTransportFailureReader appends the after-start transport failure diagnostic to the message, on the parser's goroutine, when the WebSocket feed fails.
type codexTransportFailureReader struct {
	io.Reader
	ctx          context.Context
	builder      *assistantStreamBuilder
	transport    Transport
	requestBytes int
	recorded     bool
}

func (r *codexTransportFailureReader) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if failure, ok := gocompat.AsType[*codexWebSocketTransportFailure](err); ok && !r.recorded && r.ctx.Err() == nil {
		r.recorded = true
		AppendAssistantMessageDiagnostic(r.builder.partial, codexTransportFailureDiagnostic(failure.err, r.transport, true, r.requestBytes))
		r.builder.touch()
	}
	return n, err
}

// OpenAICodexWebSocketDebugStats reports connection and continuation behavior
// for one logical Codex session.
type OpenAICodexWebSocketDebugStats struct {
	Requests                int
	ConnectionsCreated      int
	ConnectionsReused       int
	CachedContextRequests   int
	StoreTrueRequests       int
	FullContextRequests     int
	DeltaRequests           int
	LastInputItems          int
	LastDeltaInputItems     *int
	LastPreviousResponseId  string
	WebSocketFailures       int
	SSEFallbacks            int
	WebSocketFallbackActive bool
	LastWebSocketError      string
}

// codexWebSocketContinuation is what the next request on the connection is compared with (openai-codex-responses.ts
// getCachedWebSocketInputDelta). Pi compares JSON.stringify texts, so the previous request is kept as the text of its members and
// input items, not as a decoded tree.
type codexWebSocketContinuation struct {
	// lastRest is the previous request's members other than input and previous_response_id, in its order.
	lastRest       []jsonMember
	lastResponseID string
	// baseline is the previous request's input items, then the items of its response.
	baseline []json.RawMessage
}

type codexWebSocketEntry struct {
	connection   *websocket.Conn
	busy         bool
	finishing    bool
	released     chan struct{}
	createdAt    time.Time
	idleTimer    *time.Timer
	continuation *codexWebSocketContinuation
}

type codexWebSocketStore struct {
	mu       sync.Mutex
	sessions map[string]map[string]*codexWebSocketEntry
	stats    map[string]*OpenAICodexWebSocketDebugStats
	fallback map[string]bool
}

var codexWebSocketSessions = codexWebSocketStore{
	sessions: make(map[string]map[string]*codexWebSocketEntry),
	stats:    make(map[string]*OpenAICodexWebSocketDebugStats),
	fallback: make(map[string]bool),
}

func init() {
	RegisterSessionResourceCleanup(func(sessionID string) {
		CloseOpenAICodexWebSocketSessions(sessionID)
	})
}

// GetOpenAICodexWebSocketDebugStats returns a copy of one session's counters.
func GetOpenAICodexWebSocketDebugStats(sessionID string) *OpenAICodexWebSocketDebugStats {
	codexWebSocketSessions.mu.Lock()
	defer codexWebSocketSessions.mu.Unlock()
	stats := codexWebSocketSessions.stats[sessionID]
	if stats == nil {
		return nil
	}
	copy := *stats
	if stats.LastDeltaInputItems != nil {
		copy.LastDeltaInputItems = gocompat.Ptr(*stats.LastDeltaInputItems)
	}
	return &copy
}

// ResetOpenAICodexWebSocketDebugStats clears one session's counters, or all
// counters when no session id is supplied.
func ResetOpenAICodexWebSocketDebugStats(sessionID ...string) {
	codexWebSocketSessions.mu.Lock()
	var notified string
	if len(sessionID) > 0 && sessionID[0] != "" {
		notified = sessionID[0]
		delete(codexWebSocketSessions.stats, notified)
		delete(codexWebSocketSessions.fallback, notified)
	} else {
		gocompat.Clear(codexWebSocketSessions.stats)
		gocompat.Clear(codexWebSocketSessions.fallback)
	}
	codexWebSocketSessions.mu.Unlock()
	codexwsobserve.Notify(notified)
}

// CloseOpenAICodexWebSocketSessions closes one session's cached connections,
// or every cached connection when no session id is supplied.
func CloseOpenAICodexWebSocketSessions(sessionID ...string) {
	codexWebSocketSessions.mu.Lock()
	var entries []*codexWebSocketEntry
	if len(sessionID) > 0 && sessionID[0] != "" {
		for _, entry := range codexWebSocketSessions.sessions[sessionID[0]] {
			entries = append(entries, entry)
		}
		delete(codexWebSocketSessions.sessions, sessionID[0])
	} else {
		for _, accounts := range codexWebSocketSessions.sessions {
			for _, entry := range accounts {
				entries = append(entries, entry)
			}
		}
		gocompat.Clear(codexWebSocketSessions.sessions)
	}
	for _, entry := range entries {
		if entry.idleTimer != nil {
			entry.idleTimer.Stop()
		}
	}
	codexWebSocketSessions.mu.Unlock()
	for _, entry := range entries {
		closeCodexWebSocket(entry.connection, "debug_close")
	}
}

func codexDebugStatsLocked(sessionID string) *OpenAICodexWebSocketDebugStats {
	stats := codexWebSocketSessions.stats[sessionID]
	if stats == nil {
		stats = &OpenAICodexWebSocketDebugStats{}
		codexWebSocketSessions.stats[sessionID] = stats
	}
	return stats
}

func recordCodexWebSocketFailure(sessionID string, failure error) {
	if sessionID == "" || failure == nil {
		return
	}
	codexWebSocketSessions.mu.Lock()
	stats := codexDebugStatsLocked(sessionID)
	codexWebSocketSessions.fallback[sessionID] = true
	stats.WebSocketFailures++
	stats.WebSocketFallbackActive = true
	stats.LastWebSocketError = failure.Error()
	codexWebSocketSessions.mu.Unlock()
	codexwsobserve.Notify(sessionID)
}

func recordCodexWebSocketSSEFallback(sessionID string) {
	if sessionID == "" {
		return
	}
	codexWebSocketSessions.mu.Lock()
	stats := codexDebugStatsLocked(sessionID)
	stats.SSEFallbacks++
	stats.WebSocketFallbackActive = codexWebSocketSessions.fallback[sessionID]
	codexWebSocketSessions.mu.Unlock()
	codexwsobserve.Notify(sessionID)
}

func codexWebSocketFallbackActive(sessionID string) bool {
	if sessionID == "" {
		return false
	}
	codexWebSocketSessions.mu.Lock()
	defer codexWebSocketSessions.mu.Unlock()
	return codexWebSocketSessions.fallback[sessionID]
}

// resolveCodexWebSocketURL is resolveCodexWebSocketUrl for an endpoint that resolveCodexURL has produced: `new URL(endpoint)` with https: switched to wss: and http: to ws:. Pi's WebSocket constructor rejects any other
// scheme when it connects; the dial here fails earlier with an unsupported-scheme error.
func resolveCodexWebSocketURL(endpoint string) (string, error) {
	href, err := codexWebSocketHref(endpoint)
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(href, "wss:") || strings.HasPrefix(href, "ws:") {
		return href, nil
	}
	scheme, _, _ := strings.Cut(href, ":")
	return "", fmt.Errorf("openai-codex-responses: unsupported WebSocket URL scheme %q", scheme)
}

// codexWebSocketHref is `new URL(endpoint)` with the protocol setter applied for https: and http:, and serialized. Its error is the constructor's TypeError message, "Invalid URL".
func codexWebSocketHref(endpoint string) (string, error) {
	parsed, err := nodeurl.ParseURL(endpoint)
	if err != nil {
		return "", err
	}
	href := parsed.Href()
	switch parsed.Protocol {
	case "https:":
		return "wss:" + strings.TrimPrefix(href, "https:"), nil
	case "http:":
		return "ws:" + strings.TrimPrefix(href, "http:"), nil
	}
	return href, nil
}

func codexWebSocketHeaders(target ClientIdentityTarget, identity *ClientIdentity, base map[string]string, options ProviderHeaders, token, accountID, requestID string) http.Header {
	headers := make(http.Header, len(base)+7)
	// Defaults first so model and caller headers override them (buildBaseCodexHeaders, #10429).
	// pig divergence (D26): PiG names itself as the Codex originator.
	headers.Set("originator", pigidentity.CodexOriginator)
	// Codex expects an originator on every request; it is not attribution (openai-codex-responses.ts identityHeaders).
	applyIdentityHeaders(headers, target, identity)
	for name, value := range base {
		headers.Set(name, value)
	}
	for name, value := range options {
		if value == nil {
			headers.Del(name)
		} else {
			headers.Set(name, *value)
		}
	}
	headers.Set("Authorization", "Bearer "+token)
	headers.Set("chatgpt-account-id", accountID)
	headers.Set("OpenAI-Beta", codexWebSocketBeta)
	headers.Set("x-client-request-id", requestID)
	headers.Set("session-id", requestID)
	return headers
}

type acquiredCodexWebSocket struct {
	connection *websocket.Conn
	entry      *codexWebSocketEntry
	reused     bool
	sessionID  string
	accountID  string
}

func optionTimeout(value *int) time.Duration {
	if value == nil {
		return 0
	}
	return time.Duration(*value) * time.Millisecond
}

// codexWebSocketTLSConfig is the WebSocket handshake's TLS configuration.
// pig additive (D191): its chain is checked like every other TLS peer's.
func codexWebSocketTLSConfig() *tls.Config {
	return tlsdistrust.Harden(&tls.Config{MinVersion: tls.VersionTLS12})
}

func acquireCodexWebSocket(ctx context.Context, endpoint string, headers http.Header, sessionID, accountID string, connectTimeout time.Duration) (*acquiredCodexWebSocket, error) {
	cacheNewConnection := sessionID != ""
	if sessionID != "" {
		codexWebSocketSessions.mu.Lock()
		accounts := codexWebSocketSessions.sessions[sessionID]
		entry := accounts[accountID]
		if entry != nil && !entry.busy && time.Since(entry.createdAt) < codexWebSocketMaxAge {
			if entry.idleTimer != nil {
				entry.idleTimer.Stop()
				entry.idleTimer = nil
			}
			entry.busy = true
			entry.finishing = false
			entry.released = make(chan struct{})
			codexWebSocketSessions.mu.Unlock()
			return &acquiredCodexWebSocket{connection: entry.connection, entry: entry, reused: true, sessionID: sessionID, accountID: accountID}, nil
		}
		if entry != nil && entry.busy && entry.finishing {
			// Result publication can wake a sequential caller just before the
			// parser stores continuation state and releases the socket. Wait only
			// for that terminal handoff; genuinely concurrent active requests use
			// a separate one-shot connection below.
			released := entry.released
			codexWebSocketSessions.mu.Unlock()
			select {
			case <-released:
				return acquireCodexWebSocket(ctx, endpoint, headers, sessionID, accountID, connectTimeout)
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		if entry != nil && entry.busy {
			cacheNewConnection = false
		}
		if entry != nil && !entry.busy {
			delete(accounts, accountID)
			if len(accounts) == 0 {
				delete(codexWebSocketSessions.sessions, sessionID)
			}
			codexWebSocketSessions.mu.Unlock()
			closeCodexWebSocket(entry.connection, "connection_age_limit")
		} else {
			codexWebSocketSessions.mu.Unlock()
		}
	}

	webSocketURL, err := resolveCodexWebSocketURL(endpoint)
	if err != nil {
		return nil, err
	}
	var connectionMu sync.Mutex
	var dialingConnection net.Conn
	dialer := websocket.Dialer{Proxy: proxyFromEnvironment, HandshakeTimeout: connectTimeout, TLSClientConfig: codexWebSocketTLSConfig()}
	dialer.NetDialContext = func(dialCtx context.Context, network, address string) (net.Conn, error) {
		connection, dialErr := (&net.Dialer{}).DialContext(dialCtx, network, address)
		connectionMu.Lock()
		dialingConnection = connection
		if connection != nil && ctx.Err() != nil {
			_ = connection.SetDeadline(time.Now())
		}
		connectionMu.Unlock()
		return connection, dialErr
	}
	stopAbort := gocompat.AfterFunc(ctx, func() {
		connectionMu.Lock()
		if dialingConnection != nil {
			_ = dialingConnection.SetDeadline(time.Now())
		}
		connectionMu.Unlock()
	})
	connection, response, err := dialer.DialContext(ctx, webSocketURL, headers)
	stopAbort()
	if response != nil && response.Body != nil {
		_ = response.Body.Close()
	}
	if ctx.Err() != nil {
		if connection != nil {
			_ = connection.Close()
		}
		return nil, ctx.Err()
	}
	if err != nil {
		var networkError net.Error
		if errors.As(err, &networkError) && networkError.Timeout() {
			return nil, fmt.Errorf("WebSocket connect timeout after %dms", connectTimeout.Milliseconds())
		}
		return nil, nodeWebSocketError(err)
	}
	acquired := &acquiredCodexWebSocket{connection: connection, sessionID: sessionID, accountID: accountID}
	if !cacheNewConnection {
		return acquired, nil
	}
	entry := &codexWebSocketEntry{connection: connection, busy: true, released: make(chan struct{}), createdAt: time.Now()}
	acquired.entry = entry
	codexWebSocketSessions.mu.Lock()
	accounts := codexWebSocketSessions.sessions[sessionID]
	if accounts == nil {
		accounts = make(map[string]*codexWebSocketEntry)
		codexWebSocketSessions.sessions[sessionID] = accounts
	}
	accounts[accountID] = entry
	codexWebSocketSessions.mu.Unlock()
	return acquired, nil
}

func releaseCodexWebSocketWaiter(entry *codexWebSocketEntry) {
	if entry.released == nil {
		return
	}
	close(entry.released)
	entry.released = nil
}

func (acquired *acquiredCodexWebSocket) release(keep bool) {
	if acquired.entry == nil || acquired.sessionID == "" {
		closeCodexWebSocket(acquired.connection, "done")
		return
	}
	codexWebSocketSessions.mu.Lock()
	accounts := codexWebSocketSessions.sessions[acquired.sessionID]
	if accounts[acquired.accountID] != acquired.entry || !keep {
		if accounts[acquired.accountID] == acquired.entry {
			delete(accounts, acquired.accountID)
			if len(accounts) == 0 {
				delete(codexWebSocketSessions.sessions, acquired.sessionID)
			}
		}
		releaseCodexWebSocketWaiter(acquired.entry)
		codexWebSocketSessions.mu.Unlock()
		closeCodexWebSocket(acquired.connection, "done")
		return
	}
	acquired.entry.busy = false
	acquired.entry.finishing = false
	releaseCodexWebSocketWaiter(acquired.entry)
	entry := acquired.entry
	sessionID := acquired.sessionID
	accountID := acquired.accountID
	entry.idleTimer = time.AfterFunc(codexWebSocketCacheTTL, func() {
		codexWebSocketSessions.mu.Lock()
		accounts := codexWebSocketSessions.sessions[sessionID]
		if accounts[accountID] == entry && !entry.busy {
			delete(accounts, accountID)
			if len(accounts) == 0 {
				delete(codexWebSocketSessions.sessions, sessionID)
			}
			codexWebSocketSessions.mu.Unlock()
			closeCodexWebSocket(entry.connection, "idle_timeout")
			return
		}
		codexWebSocketSessions.mu.Unlock()
	})
	codexWebSocketSessions.mu.Unlock()
}

func readCodexWebSocket(ctx context.Context, connection *websocket.Conn, timeout time.Duration) (int, []byte, error) {
	deadline := time.Time{}
	if timeout > 0 {
		deadline = time.Now().Add(timeout)
	}
	_ = connection.SetReadDeadline(deadline)
	stopAbort := gocompat.AfterFunc(ctx, func() {
		_ = connection.SetReadDeadline(time.Now())
	})
	messageType, data, err := connection.ReadMessage()
	stopAbort()
	if ctx.Err() != nil {
		return 0, nil, ctx.Err()
	}
	var networkError net.Error
	if errors.As(err, &networkError) && networkError.Timeout() {
		return 0, nil, fmt.Errorf("WebSocket idle timeout after %dms", timeout.Milliseconds())
	}
	if err != nil {
		return 0, nil, nodeWebSocketError(err)
	}
	return messageType, data, nil
}

func closeCodexWebSocket(connection *websocket.Conn, reason string) {
	if connection == nil {
		return
	}
	deadline := time.Now().Add(time.Second)
	_ = connection.WriteControl(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, reason), deadline)
	_ = connection.Close()
}

// codexRequest is a Codex request body read as the members of its text. The body is JSON.stringify text (marshalRequestBody or a
// replacement's canonical form), so the text of a member is JSON.stringify of its value.
type codexRequest struct {
	// members is the body's members in the order the text has them; nil for a null body.
	members []jsonMember
	// input is the items of the input member; inputArray is false when the body has an input that is neither an array nor null.
	input      []json.RawMessage
	inputArray bool
}

// readCodexRequest reads the body the WebSocket sends. A body that is not a JSON object or null fails as decoding it into an
// object does.
func readCodexRequest(body []byte) (codexRequest, error) {
	request := codexRequest{inputArray: true}
	if trimmed := bytes.TrimSpace(body); string(trimmed) == "null" {
		return request, nil
	} else if len(trimmed) == 0 || trimmed[0] != '{' {
		var object map[string]any
		err := json.Unmarshal(body, &object)
		if err == nil {
			err = errors.New("not a JSON object")
		}
		return codexRequest{}, err
	}
	members, err := readJSONObjectMembers(body)
	if err != nil {
		var object map[string]any
		if decodeErr := json.Unmarshal(body, &object); decodeErr != nil {
			return codexRequest{}, decodeErr
		}
		return codexRequest{}, err
	}
	request.members = members
	if value, ok := request.member("input"); ok && string(value) != "null" {
		if json.Unmarshal(value, &request.input) != nil {
			request.input, request.inputArray = nil, false
		}
	}
	return request, nil
}

// member returns the text of the body's member key.
func (request codexRequest) member(key string) (json.RawMessage, bool) {
	for _, member := range request.members {
		if member.key == key {
			return member.value, true
		}
	}
	return nil, false
}

// rest is requestBodyWithoutInput: the members other than input and previous_response_id.
func (request codexRequest) rest() []jsonMember {
	rest := make([]jsonMember, 0, len(request.members))
	for _, member := range request.members {
		if member.key != "input" && member.key != "previous_response_id" {
			rest = append(rest, member)
		}
	}
	return rest
}

// codexDelta is a request continued from the previous response: previous_response_id names it, and input is the last count items.
type codexDelta struct {
	previousResponseID string
	count              int
}

// cachedCodexDelta is buildCachedWebSocketRequestBody (openai-codex-responses.ts): the delta of a request whose members other than
// input equal the previous request's and whose input starts with the previous input and response items, compared as
// JSON.stringify texts. Any other request ends the continuation and is sent whole (nil).
func cachedCodexDelta(entry *codexWebSocketEntry, request codexRequest) *codexDelta {
	if entry == nil || entry.continuation == nil {
		return nil
	}
	continuation := entry.continuation
	if !sameJSONMembers(request.rest(), continuation.lastRest) || !request.inputArray || len(request.input) < len(continuation.baseline) {
		entry.continuation = nil
		return nil
	}
	for index, item := range continuation.baseline {
		if !bytes.Equal(request.input[index], item) {
			entry.continuation = nil
			return nil
		}
	}
	return &codexDelta{previousResponseID: continuation.lastResponseID, count: len(request.input) - len(continuation.baseline)}
}

// sameJSONMembers reports whether two member lists stringify alike: the same keys in the same order with the same texts.
func sameJSONMembers(a, b []jsonMember) bool {
	return slices.EqualFunc(a, b, func(x, y jsonMember) bool { return x.key == y.key && bytes.Equal(x.value, y.value) })
}

// codexWebSocketMessage is JSON.stringify({ type: "response.create", ...requestBody }) (openai-codex-responses.ts:1542): type first, with the body's own type value
// when it has one, then the members of the request body in the order the body text has them. requestBody is the body after the cached continuation
// (cachedCodexDelta): a continuation replaces input with its tail and sets previous_response_id, as `{ ...body, previous_response_id, input: delta }`
// does, in place for a member the body has and last for one it lacks. Without one, a previous_response_id the body has is written as it decodes.
func codexWebSocketMessage(request codexRequest, delta *codexDelta) ([]byte, error) {
	out := make([]jsonMember, 1, len(request.members)+3)
	out[0] = jsonMember{key: "type", value: json.RawMessage(`"response.create"`)}
	hasPrevious, hasInput := delta != nil, delta != nil
	for _, member := range request.members {
		switch member.key {
		case "type":
			out[0].value = member.value
			continue
		case "previous_response_id":
			var previousID any
			if hasPrevious {
				previousID, hasPrevious = delta.previousResponseID, false
			} else if err := json.Unmarshal(member.value, &previousID); err != nil {
				return nil, err
			}
			encoded, err := marshalRequestBody(previousID)
			if err != nil {
				return nil, err
			}
			member.value = encoded
		case "input":
			if hasInput {
				hasInput = false
				// The delta is a tail of the body's input items; its items keep the body's text.
				if items := request.input; delta.count < len(items) {
					member.value = joinJSONArray(items[len(items)-delta.count:])
				}
			}
		}
		out = append(out, member)
	}
	if hasPrevious {
		encoded, err := marshalRequestBody(delta.previousResponseID)
		if err != nil {
			return nil, err
		}
		out = append(out, jsonMember{key: "previous_response_id", value: encoded})
	}
	if hasInput {
		// A body without input continues with `input: []` (body.input ?? []).
		out = append(out, jsonMember{key: "input", value: json.RawMessage("[]")})
	}
	return writeJSONObjectMembers(out)
}

// joinJSONArray is the JSON array of items' texts.
func joinJSONArray(items []json.RawMessage) json.RawMessage {
	size := 2
	for _, item := range items {
		size += len(item) + 1
	}
	out := make([]byte, 0, size)
	out = append(out, '[')
	for index, item := range items {
		if index > 0 {
			out = append(out, ',')
		}
		out = append(out, item...)
	}
	return append(out, ']')
}

// codexUsesCachedContext is `options?.transport === "websocket-cached" || options?.transport === "auto"` (openai-codex-responses.ts:1539): it reads the option as the caller passed it. Pi's default `options?.transport || "auto"`
// (:313) has one use, choosing the WebSocket path (and the transport the failure diagnostic names, :378); it does not make an unset transport "auto" here, so a request with no transport, or one that names neither, sends the full
// context. The path rule is the `transport != TransportSSE` test of the caller.
func codexUsesCachedContext(transport Transport) bool {
	return transport == TransportWebSocketCached || transport == TransportAuto
}

// startCodexWebSocket streams the request over the Codex WebSocket. A nil stream with a nil error falls back to SSE; fallback is the transport failure that caused it, or nil when the session's WebSocket is already disabled.
func (p *openAIResponsesProvider) startCodexWebSocket(ctx context.Context, endpoint string, body []byte, apiKey, accountID, cacheSessionID string, grammarProps map[string]string, configurationUpdateEffort string, opts StreamOptions) (stream *AssistantMessageEventStream, fallback, err error) {
	return p.startCodexWebSocketAttempt(ctx, endpoint, body, apiKey, accountID, cacheSessionID, grammarProps, configurationUpdateEffort, opts, true, true)
}

func (p *openAIResponsesProvider) startCodexWebSocketAttempt(ctx context.Context, endpoint string, body []byte, apiKey, accountID, cacheSessionID string, grammarProps map[string]string, configurationUpdateEffort string, opts StreamOptions, retryConnectionLimit, retryMissingContinuation bool) (stream *AssistantMessageEventStream, fallback, err error) {
	if codexWebSocketFallbackActive(cacheSessionID) {
		recordCodexWebSocketSSEFallback(cacheSessionID)
		return nil, nil, nil
	}
	request, err := readCodexRequest(body)
	if err != nil {
		return nil, nil, fmt.Errorf("openai-codex-responses: WebSocket payload: %w", err)
	}
	requestID := ClampOpenAIPromptCacheKey(cacheSessionID)
	if requestID == "" {
		// upstream: packages/ai/src/api/openai-codex-responses.ts: websocketRequestId = codexSessionId || uuidv7()
		id, err := UUIDv7(nil)
		if err != nil {
			return nil, nil, err
		}
		requestID = id
	}
	headers := codexWebSocketHeaders(ClientIdentityTarget{Provider: p.cfg.ProviderID, BaseURL: p.cfg.BaseURL}, opts.Identity, p.cfg.ExtraHeaders, opts.Headers, apiKey, accountID, requestID)
	connectTimeout := codexWebSocketConnectTimeout
	if opts.WebSocketConnectTimeoutMs != nil {
		connectTimeout = time.Duration(*opts.WebSocketConnectTimeoutMs) * time.Millisecond
	}
	acquired, err := acquireCodexWebSocket(ctx, endpoint, headers, cacheSessionID, accountID, connectTimeout)
	if err != nil {
		if ctx.Err() != nil {
			// connectWebSocket's onAbort rejects with "Request was aborted" (openai-codex-responses.ts:1134-1136, 1148-1150), and an aborted
			// WebSocket attempt is rethrown, not retried over SSE (:343-355).
			return nil, nil, errCodexAborted
		}
		recordCodexWebSocketFailure(cacheSessionID, err)
		recordCodexWebSocketSSEFallback(cacheSessionID)
		return nil, err, nil
	}
	useCachedContext := codexUsesCachedContext(opts.Transport)
	var delta *codexDelta
	if useCachedContext {
		delta = cachedCodexDelta(acquired.entry, request)
	}
	encoded, err := codexWebSocketMessage(request, delta)
	if err != nil {
		acquired.release(false)
		return nil, nil, err
	}
	if writeErr := acquired.connection.WriteMessage(websocket.TextMessage, encoded); writeErr != nil {
		err := nodeWebSocketError(writeErr)
		wasReused := acquired.reused
		acquired.release(false)
		if ctx.Err() != nil {
			return nil, nil, errCodexAborted
		}
		if wasReused {
			return p.startCodexWebSocketAttempt(ctx, endpoint, body, apiKey, accountID, cacheSessionID, grammarProps, configurationUpdateEffort, opts, retryConnectionLimit, retryMissingContinuation)
		}
		recordCodexWebSocketFailure(cacheSessionID, err)
		recordCodexWebSocketSSEFallback(cacheSessionID)
		return nil, err, nil
	}

	if cacheSessionID != "" {
		codexWebSocketSessions.mu.Lock()
		stats := codexDebugStatsLocked(cacheSessionID)
		stats.Requests++
		if acquired.reused {
			stats.ConnectionsReused++
		} else {
			stats.ConnectionsCreated++
		}
		if useCachedContext {
			stats.CachedContextRequests++
		}
		if store, _ := request.member("store"); string(store) == "true" {
			stats.StoreTrueRequests++
		}
		inputItems, previous := len(request.input), ""
		if delta != nil {
			inputItems, previous = delta.count, delta.previousResponseID
		} else if raw, ok := request.member("previous_response_id"); ok {
			_ = json.Unmarshal(raw, &previous)
		}
		stats.LastInputItems = inputItems
		if previous != "" {
			stats.DeltaRequests++
			count := inputItems
			stats.LastDeltaInputItems = &count
			stats.LastPreviousResponseId = previous
		} else {
			stats.FullContextRequests++
			stats.LastDeltaInputItems = nil
			stats.LastPreviousResponseId = ""
		}
		codexWebSocketSessions.mu.Unlock()
		codexwsobserve.Notify(cacheSessionID)
	}

	builder := newAssistantStreamBuilder(ctx, APIOpenAICodexResponses, p.cfg.ProviderID, p.cfg.Model)
	builder.modelCost = opts.ModelCost
	builder.requestServiceTier = requestServiceTierOf(opts)
	builder.setResponseMetadata("", "", "", configurationUpdateEffort, nil)
	builder.setProviderEventObserver(opts, providerEventModel(p.cfg.ModelMetadata, APIOpenAICodexResponses, p.cfg.ProviderID, p.cfg.Model))
	var messageType int
	var first []byte
	// websocketStarted (openai-codex-responses.ts:321-336) becomes true at the first event mapCodexEvents yields, a leading codex.rate_limits
	// event included. Every decision below reads that one flag: a started stream is not reconnected for the connection limit and is not retried or
	// moved to SSE after a read error; it ends in an error message, which the caller's retry handles.
	websocketStarted := false
	for {
		messageType, first, err = readCodexWebSocket(ctx, acquired.connection, optionTimeout(opts.TimeoutMs))
		if err != nil {
			break
		}
		if messageType == websocket.TextMessage || messageType == websocket.BinaryMessage {
			// mapCodexEvents observes every event, including one that ends this attempt with a retry. A failing observer is not a transport
			// failure, so it ends the request without a retry or SSE fallback (openai-codex-responses.ts:749-755, ProviderStreamEventCallbackError).
			if observeErr := builder.observeCodexFrame(first); observeErr != nil {
				acquired.release(false)
				builder.failUnfinished(StopReasonError, observeErr)
				return builder.stream, nil, nil
			}
		}
		var event struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(first, &event) != nil || event.Type != "codex.rate_limits" {
			break
		}
		websocketStarted = true
		// onStart pushes the start event at the first event the mapper yields (openai-codex-responses.ts:333-338).
		builder.start()
	}
	if err != nil && websocketStarted {
		// An aborted request ends the same way (consumeCodexWebSocket does not call a cancelled context a transport failure).
		go p.consumeCodexWebSocket(ctx, acquired, nil, err, request, len(body), grammarProps, useCachedContext, builder, opts)
		return builder.stream, nil, nil
	}
	if err != nil {
		wasReused := acquired.reused
		acquired.release(false)
		if ctx.Err() != nil {
			return nil, nil, errCodexAborted
		}
		if wasReused {
			return p.startCodexWebSocketAttempt(ctx, endpoint, body, apiKey, accountID, cacheSessionID, grammarProps, configurationUpdateEffort, opts, retryConnectionLimit, retryMissingContinuation)
		}
		recordCodexWebSocketFailure(cacheSessionID, err)
		recordCodexWebSocketSSEFallback(cacheSessionID)
		return nil, err, nil
	}
	if messageType != websocket.TextMessage && messageType != websocket.BinaryMessage {
		acquired.release(false)
		err := fmt.Errorf("openai-codex-responses: unexpected WebSocket message type %d", messageType)
		recordCodexWebSocketFailure(cacheSessionID, err)
		recordCodexWebSocketSSEFallback(cacheSessionID)
		return nil, err, nil
	}
	code := codexWebSocketEventErrorCode(first)
	if code == "previous_response_not_found" && retryMissingContinuation {
		if acquired.entry != nil {
			acquired.entry.continuation = nil
		}
		acquired.release(false)
		return p.startCodexWebSocketAttempt(ctx, endpoint, body, apiKey, accountID, cacheSessionID, grammarProps, configurationUpdateEffort, opts, retryConnectionLimit, false)
	}
	// connectionLimitBeforeStart := !websocketStarted && isWebSocketConnectionLimitReachedError(error) (openai-codex-responses.ts:362): a started stream keeps its error.
	if code == "websocket_connection_limit_reached" && !websocketStarted {
		acquired.release(false)
		if retryConnectionLimit {
			return p.startCodexWebSocketAttempt(ctx, endpoint, body, apiKey, accountID, cacheSessionID, grammarProps, configurationUpdateEffort, opts, false, retryMissingContinuation)
		}
		message := "Codex error: websocket_connection_limit_reached"
		if _, mapped := mapCodexWebSocketEventFrame(first); mapped != nil {
			message = mapped.Error()
		}
		eventErr := &codexAPIError{message: message, code: code}
		recordCodexWebSocketFailure(cacheSessionID, eventErr)
		recordCodexWebSocketSSEFallback(cacheSessionID)
		return nil, eventErr, nil
	}

	go p.consumeCodexWebSocket(ctx, acquired, first, nil, request, len(body), grammarProps, useCachedContext, builder, opts)
	return builder.stream, nil, nil
}

// codexWebSocketTerminalSeam is a test seam, nil outside tests. The feeder calls it with the stream's session id once it holds a terminal frame and before it stops the abort close: the window in which a
// cancel that lands concurrently has already closed the connection, which a test cannot hit by timing.
var codexWebSocketTerminalSeam atomic.Pointer[func(sessionID string)]

func markCodexWebSocketFinishing(entry *codexWebSocketEntry) {
	if entry == nil {
		return
	}
	codexWebSocketSessions.mu.Lock()
	entry.finishing = true
	codexWebSocketSessions.mu.Unlock()
}

// consumeCodexWebSocket feeds the stream from first and the frames after it. A non-nil readErr is the read error of a stream that has started (a leading
// codex.rate_limits event was yielded): it replaces first, as the error of the next read.
func (p *openAIResponsesProvider) consumeCodexWebSocket(ctx context.Context, acquired *acquiredCodexWebSocket, first []byte, readErr error, request codexRequest, requestBytes int, grammarProps map[string]string, useCachedContext bool, builder *assistantStreamBuilder, opts StreamOptions) {
	reader, writer := io.Pipe()
	feedDone := make(chan struct{})
	parseDone := make(chan struct{})
	// pull carries one token per record the parser asks for. mapCodexEvents observes an event only when processResponsesStream pulls it, after the previous event is
	// normalized (openai-codex-responses.ts:749-751), so the feeder holds each frame's observation until the parser has finished the frame before it.
	pull := make(chan struct{}, 1)
	go func() {
		defer close(feedDone)
		defer func() { _ = writer.Close() }()
		stopCancel := gocompat.AfterFunc(ctx, func() {
			closeCodexWebSocket(acquired.connection, "aborted")
		})
		defer stopCancel()
		message := first
		// startCodexWebSocketAttempt observed the first frame.
		observed := true
		pulled := false
		for {
			if !pulled {
				select {
				case <-pull:
					pulled = true
				case <-parseDone:
					return
				}
			}
			if readErr != nil {
				err := readErr
				if ctx.Err() == nil {
					recordCodexWebSocketFailure(acquired.sessionID, err)
					err = &codexWebSocketTransportFailure{err: err}
				}
				_ = writer.CloseWithError(err)
				return
			}
			if !observed {
				if err := builder.observeCodexFrame(message); err != nil {
					_ = writer.CloseWithError(err)
					return
				}
			}
			observed = false
			mapped, mapErr := mapCodexWebSocketEventFrame(message)
			if mapErr != nil {
				_ = writer.CloseWithError(mapErr)
				return
			}
			if !mapped.skip {
				if mapped.terminal {
					if seam := codexWebSocketTerminalSeam.Load(); seam != nil {
						(*seam)(acquired.sessionID)
					}
					markCodexWebSocketFinishing(acquired.entry)
					// The terminal frame ends the request: from here a cancelled context must not close the connection, which release keeps for the session's next request.
					stopCancel()
				}
				if _, err := fmt.Fprintf(writer, "data: %s\n\n", mapped.data); err != nil {
					return
				}
				pulled = false
				if mapped.terminal {
					return
				}
			}
			messageType, next, err := readCodexWebSocket(ctx, acquired.connection, optionTimeout(opts.TimeoutMs))
			if err != nil {
				if ctx.Err() == nil {
					recordCodexWebSocketFailure(acquired.sessionID, err)
					err = &codexWebSocketTransportFailure{err: err}
				}
				_ = writer.CloseWithError(err)
				return
			}
			if messageType != websocket.TextMessage && messageType != websocket.BinaryMessage {
				_ = writer.CloseWithError(fmt.Errorf("unexpected WebSocket message type %d", messageType))
				return
			}
			message = next
		}
	}()

	decoder := newSSEDecoder(&codexTransportFailureReader{Reader: reader, ctx: ctx, builder: builder, transport: opts.Transport, requestBytes: requestBytes})
	decoder.beforeNext = func() {
		builder.publishPending()
		select {
		case pull <- struct{}{}:
		case <-feedDone:
		}
	}
	p.parseResponses(ctx, decoder, builder, grammarProps)
	close(parseDone)
	_ = reader.Close()
	<-feedDone
	result := builder.stream.Result()
	keep := result != nil && result.StopReason != StopReasonError && result.StopReason != StopReasonAborted
	if keep && useCachedContext && acquired.entry != nil && result.ResponseID != "" {
		responseItems, err := p.convertMessages([]Message{*result}, grammarProps)
		baseline := make([]json.RawMessage, len(request.input), len(request.input)+len(responseItems))
		copy(baseline, request.input)
		// Each response item as the next request's body writes it: JSON.stringify text, compared byte for byte.
		for _, item := range responseItems {
			if err != nil {
				break
			}
			var encoded []byte
			encoded, err = marshalRequestBody(item)
			baseline = append(baseline, encoded)
		}
		if err == nil {
			codexWebSocketSessions.mu.Lock()
			acquired.entry.continuation = &codexWebSocketContinuation{
				lastRest:       request.rest(),
				lastResponseID: result.ResponseID,
				baseline:       baseline,
			}
			codexWebSocketSessions.mu.Unlock()
		}
	}
	acquired.release(keep)
}

func codexWebSocketEventErrorCode(message []byte) string {
	var event struct {
		Type  string `json:"type"`
		Code  string `json:"code"`
		Error *struct {
			Code string `json:"code"`
		} `json:"error"`
		Response *struct {
			Error *struct {
				Code string `json:"code"`
			} `json:"error"`
		} `json:"response"`
	}
	if json.Unmarshal(message, &event) != nil {
		return ""
	}
	if event.Code != "" {
		return event.Code
	}
	if event.Error != nil && event.Error.Code != "" {
		return event.Error.Code
	}
	if event.Response != nil && event.Response.Error != nil {
		return event.Response.Error.Code
	}
	return ""
}
