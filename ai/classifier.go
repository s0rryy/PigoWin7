package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/jsnumber"
	"github.com/MichaelKinsy/PiG/internal/jsonparse"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/nodeurl"
	"github.com/MichaelKinsy/PiG/internal/sortx"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	"github.com/MichaelKinsy/PiG/internal/stdlib/iter"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/telemetry"
	"io"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ClassifierQuestion is the closed union of classifier questions: ClassifierChoiceQuestion, ClassifierScoreQuestion and
// ClassifierBoolQuestion.
type ClassifierQuestion interface {
	classifierQuestion()
	// QuestionType is the wire `type` of the question: "choice", "score" or "bool".
	QuestionType() string
}

// ClassifierChoiceCriterion is one option of a choice question.
type ClassifierChoiceCriterion struct {
	Key         string
	Description string
}

// ClassifierChoiceQuestion asks for one of several named options. Criteria keep their declaration order.
type ClassifierChoiceQuestion struct {
	Instructions string
	Criteria     []ClassifierChoiceCriterion
}

// ClassifierScoreQuestion asks for a level; Criteria describe the levels from lowest to highest.
type ClassifierScoreQuestion struct {
	Instructions string
	Criteria     []string
}

// ClassifierBoolCriteria describes the two outcomes of a bool question.
type ClassifierBoolCriteria struct {
	True  string
	False string
}

// ClassifierBoolQuestion asks a yes/no question.
type ClassifierBoolQuestion struct {
	Instructions string
	Criteria     ClassifierBoolCriteria
}

func (ClassifierChoiceQuestion) classifierQuestion() {}
func (ClassifierScoreQuestion) classifierQuestion()  {}
func (ClassifierBoolQuestion) classifierQuestion()   {}

func (ClassifierChoiceQuestion) QuestionType() string { return "choice" }
func (ClassifierScoreQuestion) QuestionType() string  { return "score" }
func (ClassifierBoolQuestion) QuestionType() string   { return "bool" }

// ClassifierQuestionEntry is one named question.
type ClassifierQuestionEntry struct {
	ID       string
	Question ClassifierQuestion
}

// ClassifierQuestions keeps the questions of a request in insertion order.
type ClassifierQuestions []ClassifierQuestionEntry

// ClassifierContext is the input to a classification: the state to judge and the questions to answer about it.
type ClassifierContext struct {
	State JsonObject
	// Images are judged together with State. Only models whose Input includes "image" accept them; other models return an error result (types.ts:669-677).
	Images    []ImageContent
	Questions ClassifierQuestions
}

// ClassifierProbability is the probability of one option of a choice answer.
type ClassifierProbability struct {
	Key         string
	Probability float64
}

// ClassifierAnswer is the closed union of classifier answers: ClassifierChoiceAnswer, ClassifierScoreAnswer and
// ClassifierBoolAnswer.
type ClassifierAnswer interface {
	classifierAnswer()
	// AnswerType is the wire `type` of the answer: "choice", "score" or "bool".
	AnswerType() string
}

// ClassifierChoiceAnswer is the answer to a choice question.
type ClassifierChoiceAnswer struct {
	Choice        string
	Probabilities []ClassifierProbability
	Confidence    float64
}

// ClassifierScoreAnswer is the answer to a score question.
type ClassifierScoreAnswer struct {
	Score      float64
	Confidence float64
}

// ClassifierBoolAnswer is the answer to a bool question.
type ClassifierBoolAnswer struct {
	Probability float64
}

func (ClassifierChoiceAnswer) classifierAnswer() {}
func (ClassifierScoreAnswer) classifierAnswer()  {}
func (ClassifierBoolAnswer) classifierAnswer()   {}

func (ClassifierChoiceAnswer) AnswerType() string { return "choice" }
func (ClassifierScoreAnswer) AnswerType() string  { return "score" }
func (ClassifierBoolAnswer) AnswerType() string   { return "bool" }

// ClassifierAnswerEntry is the answer to one named question.
type ClassifierAnswerEntry struct {
	ID     string
	Answer ClassifierAnswer
}

// ClassifierAnswers keeps the answers of a result in the order the service returned them.
type ClassifierAnswers []ClassifierAnswerEntry

// ClassifierStopReason is why a classification ended.
type ClassifierStopReason string

const (
	ClassifierStopReasonStop    ClassifierStopReason = "stop"
	ClassifierStopReasonError   ClassifierStopReason = "error"
	ClassifierStopReasonAborted ClassifierStopReason = "aborted"
)

// ClassifierResult is the final result of a classification. Failures are results with StopReason error or aborted.
type ClassifierResult struct {
	API      ClassifierAPI
	Provider string
	Model    string
	Answers  ClassifierAnswers
	// Usage is the token usage priced at the model's catalog price, or the billed amount (Cost.TotalFromProvider) when the service reports one, such as OpenRouter.
	Usage *Usage
	// ResponseID is the provider-specific response identifier when the service reports one, such as OpenRouter's generation ID.
	ResponseID   string
	StopReason   ClassifierStopReason
	ErrorMessage string
	Timestamp    int64
}

// ClassifierOptions configures classifier provider requests. Cancellation comes from the request context.
type ClassifierOptions struct {
	// Telemetry is the explicit parent span for telemetry produced by this logical request; nil is Pi's omitted option, which uses the no-op span.
	Telemetry telemetry.TelemetrySpan
	// Fetch replaces HTTP execution without changing the caller's request context or redirect policy.
	Fetch  *http.Client
	APIKey string
	// APIKeySet distinguishes an explicit empty key from an omitted override.
	APIKeySet bool
	Headers   ProviderHeaders
	// Identity is how the request identifies the calling app: `User-Agent` and provider attribution headers.
	Identity *ClientIdentity
	Env      ProviderEnv
	// TimeoutMs bounds each HTTP attempt. Nil means no timeout.
	TimeoutMs *int
	// MaxRetries is the retry budget after a retryable failure. Nil means 2.
	MaxRetries *int
	// MaxRetryDelayMs caps a server-requested retry delay. Nil means 60000; 0 disables the cap.
	MaxRetryDelayMs *int
	// OnPayload inspects or replaces the request payload before it is sent. Returning false keeps the payload.
	OnPayload  func(payload any, model ClassifierModel) (any, bool, error)
	OnResponse func(response ProviderResponse, model ClassifierModel) error
	// Temperature divides the answer logits before they are normalized into probabilities. It must be positive; APIs
	// that cannot apply it ignore it.
	Temperature *float64
}

// ClassifierFunction classifies with one classifier API. It reports failures in the result.
type ClassifierFunction func(context.Context, ClassifierModel, ClassifierContext, ClassifierOptions) ClassifierResult

// ProviderClassifier is a classifier API module.
type ProviderClassifier struct {
	Classify func(context.Context, *ClassifierModel, ClassifierContext, ClassifierOptions) (ClassifierResult, error)
}

// ProviderClassifierMap keys classifier implementations by ClassifierModel.API.
type ProviderClassifierMap map[ClassifierAPI]*ProviderClassifier

// ModelsClassifierOptions is ClassifierOptions plus the per-request header transform Models applies.
type ModelsClassifierOptions struct {
	ClassifierOptions
	// TransformHeaders runs once after configured, auth, and request headers are merged.
	TransformHeaders func(context.Context, ProviderHeaders) (ProviderHeaders, error)
}

func classifierErrorResult(model *ClassifierModel, err error, aborted bool) ClassifierResult {
	reason := ClassifierStopReasonError
	if aborted {
		reason = ClassifierStopReasonAborted
	}
	return ClassifierResult{API: model.API, Provider: model.Provider, Model: model.ID, StopReason: reason, ErrorMessage: err.Error(), Timestamp: time.Now().UnixMilli()}
}

// Classify classifies structured state through the owning provider with auth resolved like Stream. It never returns an
// error: failures and cancellation are error or aborted results.
// Ports Models.classify (.upstream/v0.99.1/packages/ai/src/models.ts:966).
func (m *Models) Classify(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ...ModelsClassifierOptions) ClassifierResult {
	var opts ModelsClassifierOptions
	if len(options) > 0 {
		opts = options[0]
	}
	result, err := m.classify(ctx, model, request, opts)
	if err != nil {
		return classifierErrorResult(model, err, ctx.Err() != nil)
	}
	return result
}

func (m *Models) classify(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ModelsClassifierOptions) (ClassifierResult, error) {
	if err := AssertClassifierInputSupported(model, request); err != nil {
		return ClassifierResult{}, err
	}
	provider, err := m.requireProvider(model)
	if err != nil {
		return ClassifierResult{}, err
	}
	if provider.Classify == nil {
		return ClassifierResult{}, NewModelsError(ModelsErrorProvider, "Provider "+model.Provider+" does not support classification", nil)
	}
	auth, err := m.resolveRequestAuth(ctx, model, options.APIKey, options.APIKeySet, options.Headers, options.Env, "", options.Identity, options.TransformHeaders)
	if err != nil {
		return ClassifierResult{}, err
	}
	requestModel := model
	if auth.baseURL != "" {
		requestModel = compat.Ptr(*model)
		requestModel.BaseURL = auth.baseURL
	}
	requestOptions := options.ClassifierOptions
	requestOptions.APIKey, requestOptions.Headers, requestOptions.Env, requestOptions.Identity = auth.apiKey, auth.headers, auth.env, auth.identity
	return provider.Classify(ctx, requestModel, request, requestOptions)
}

// jsObjectKeyOrder orders the keys of a JavaScript object built from an entry list: array-index keys first in ascending
// order, then the other keys in insertion order.
func jsObjectKeyOrder(keys []string) []int {
	var indexes, others []int
	for i, key := range keys {
		if _, ok := arrayIndexKey(key); ok {
			indexes = append(indexes, i)
		} else {
			others = append(others, i)
		}
	}
	sortx.Stable(indexes, func(a, b int) int {
		x, _ := arrayIndexKey(keys[a])
		y, _ := arrayIndexKey(keys[b])
		return cmp.Compare(x, y)
	})
	return append(indexes, others...)
}

// arrayIndexKey reports whether key is a canonical array index (an integer from 0 to 2^32-2 without leading zeros).
func arrayIndexKey(key string) (uint64, bool) {
	if key == "" || len(key) > 10 || (len(key) > 1 && key[0] == '0') {
		return 0, false
	}
	value, err := strconv.ParseUint(key, 10, 64)
	if err != nil || value >= 1<<32-1 || strconv.FormatUint(value, 10) != key {
		return 0, false
	}
	return value, true
}

// marshalJSONString is JSON.stringify(value) for a string.
func marshalJSONString(value string) []byte {
	encoded, _ := jsstring.MarshalJSON(value)
	return encoded
}

// marshalJSONValue is JSON.stringify(value): negative zero is 0 and the line and paragraph separators are written literally.
func marshalJSONValue(value any) ([]byte, error) {
	return jsstring.MarshalJSON(value)
}

// writeJSONObject writes ordered entries as one JSON object.
func writeJSONObject(count int, key func(int) string, value func(int) ([]byte, error)) ([]byte, error) {
	var out bytes.Buffer
	out.WriteByte('{')
	{
		port120N1 := count
		for port120I2 := port120N1; port120I2 > 0; port120I2-- {
			i := port120N1 - port120I2
			if i > 0 {
				out.WriteByte(',')
			}
			out.Write(marshalJSONString(key(i)))
			out.WriteByte(':')
			encoded, err := value(i)
			if err != nil {
				return nil, err
			}
			out.Write(encoded)
		}
	}

	out.WriteByte('}')
	return out.Bytes(), nil
}

func (q ClassifierChoiceQuestion) MarshalJSON() ([]byte, error) {
	criteria, err := writeJSONObject(len(q.Criteria), func(i int) string { return q.Criteria[i].Key }, func(i int) ([]byte, error) { return marshalJSONValue(q.Criteria[i].Description) })
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, `{"type":"choice","instructions":%s,"criteria":%s}`, marshalJSONString(q.Instructions), criteria), nil
}

func (q ClassifierScoreQuestion) MarshalJSON() ([]byte, error) {
	criteria, err := marshalJSONValue(append([]string{}, q.Criteria...))
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, `{"type":"score","instructions":%s,"criteria":%s}`, marshalJSONString(q.Instructions), criteria), nil
}

func (q ClassifierBoolQuestion) MarshalJSON() ([]byte, error) {
	return fmt.Appendf(nil, `{"type":"bool","instructions":%s,"criteria":{"true":%s,"false":%s}}`, marshalJSONString(q.Instructions), marshalJSONString(q.Criteria.True), marshalJSONString(q.Criteria.False)), nil
}

// MarshalJSON writes the questions as an object keyed by question ID, in order.
func (q ClassifierQuestions) MarshalJSON() ([]byte, error) {
	return writeJSONObject(len(q), func(i int) string { return q[i].ID }, func(i int) ([]byte, error) { return json.Marshal(q[i].Question) })
}

// UnmarshalJSON reads an object keyed by question ID, keeping the order of the keys.
func (q *ClassifierQuestions) UnmarshalJSON(data []byte) error {
	entries, err := orderedJSONObject(data)
	if err != nil {
		return err
	}
	out := make(ClassifierQuestions, 0, len(entries))
	for _, entry := range entries {
		question, err := unmarshalClassifierQuestion(entry.value)
		if err != nil {
			return fmt.Errorf("question %q: %w", entry.key, err)
		}
		out = append(out, ClassifierQuestionEntry{ID: entry.key, Question: question})
	}
	*q = out
	return nil
}

func unmarshalClassifierQuestion(data []byte) (ClassifierQuestion, error) {
	var head struct {
		Type         string          `json:"type"`
		Instructions string          `json:"instructions"`
		Criteria     json.RawMessage `json:"criteria"`
	}
	if err := json.Unmarshal(data, &head); err != nil {
		return nil, err
	}
	switch head.Type {
	case "choice":
		entries, err := orderedJSONObject(head.Criteria)
		if err != nil {
			return nil, err
		}
		criteria := make([]ClassifierChoiceCriterion, 0, len(entries))
		for _, entry := range entries {
			var description string
			if err := json.Unmarshal(entry.value, &description); err != nil {
				return nil, err
			}
			criteria = append(criteria, ClassifierChoiceCriterion{Key: entry.key, Description: description})
		}
		return ClassifierChoiceQuestion{Instructions: head.Instructions, Criteria: criteria}, nil
	case "score":
		var criteria []string
		if err := json.Unmarshal(head.Criteria, &criteria); err != nil {
			return nil, err
		}
		return ClassifierScoreQuestion{Instructions: head.Instructions, Criteria: criteria}, nil
	case "bool":
		var criteria struct {
			True  string `json:"true"`
			False string `json:"false"`
		}
		if err := json.Unmarshal(head.Criteria, &criteria); err != nil {
			return nil, err
		}
		return ClassifierBoolQuestion{Instructions: head.Instructions, Criteria: ClassifierBoolCriteria{True: criteria.True, False: criteria.False}}, nil
	}
	return nil, fmt.Errorf("unknown question type %q", head.Type)
}

func (a ClassifierChoiceAnswer) MarshalJSON() ([]byte, error) {
	probabilities, err := writeJSONObject(len(a.Probabilities), func(i int) string { return a.Probabilities[i].Key }, func(i int) ([]byte, error) { return marshalJSONValue(a.Probabilities[i].Probability) })
	if err != nil {
		return nil, err
	}
	confidence, err := marshalJSONValue(a.Confidence)
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, `{"type":%s,"choice":%s,"probabilities":%s,"confidence":%s}`, marshalJSONString(a.AnswerType()), marshalJSONString(a.Choice), probabilities, confidence), nil
}

func (a ClassifierScoreAnswer) MarshalJSON() ([]byte, error) {
	score, err := marshalJSONValue(a.Score)
	if err != nil {
		return nil, err
	}
	confidence, err := marshalJSONValue(a.Confidence)
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, `{"type":%s,"score":%s,"confidence":%s}`, marshalJSONString(a.AnswerType()), score, confidence), nil
}

func (a ClassifierBoolAnswer) MarshalJSON() ([]byte, error) {
	probability, err := marshalJSONValue(a.Probability)
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, `{"type":%s,"probability":%s}`, marshalJSONString(a.AnswerType()), probability), nil
}

// MarshalJSON writes the answers as an object keyed by question ID, in order.
func (a ClassifierAnswers) MarshalJSON() ([]byte, error) {
	return writeJSONObject(len(a), func(i int) string { return a[i].ID }, func(i int) ([]byte, error) { return json.Marshal(a[i].Answer) })
}

// upstream: packages/ai/src/api/classifier-shared.ts:postClassifierRequest (maxRetries)
// upstream: packages/ai/src/api/json-request.ts:postJsonRequest
const defaultClassifierMaxRetries = 2

// ClassifierHTTPError is a failed HTTP attempt: a non-2xx response, or a timeout (no status, no headers). Only these
// errors are retried; a transport failure is not.
//
// Ports packages/ai/src/api/classifier-shared.ts (ClassifierHttpError: status, headers and body beside the message).
type ClassifierHTTPError struct {
	// Status is the HTTP status; nil for a timeout.
	Status *int
	// Headers are the response headers; nil for a timeout.
	Headers http.Header
	// Body is the response body text.
	Body    string
	Message string
}

func (e *ClassifierHTTPError) Error() string { return e.Message }

// Name is the `name` property (classifier-shared.ts:8-27): a timeout, which has no status or headers, is "TimeoutError" (timeoutError sets it),
// and an HTTP failure keeps Error's default name, "Error" (httpError sets none).
func (e *ClassifierHTTPError) Name() string {
	if e.Status == nil {
		return "TimeoutError"
	}
	return "Error"
}

// providerError is the error the shared provider error formatter reads.
func (e *ClassifierHTTPError) providerError() *providerError {
	return &providerError{status: e.Status, body: e.Body, message: e.Message}
}

func classifierHTTPError(label string, status int, headers http.Header, body string) *ClassifierHTTPError {
	return &ClassifierHTTPError{Status: &status, Headers: headers, Body: body, Message: fmt.Sprintf("%s returned %d", label, status)}
}

func classifierTimeoutError(timeoutMs int) *ClassifierHTTPError {
	return &ClassifierHTTPError{Message: fmt.Sprintf("Request timed out after %dms", timeoutMs)}
}

// classifierErrorMessage is formatProviderError(normalizeProviderError(error), `${label} error`).
func classifierErrorMessage(err error, label string) string {
	if request, ok := compat.AsType[*ClassifierHTTPError](err); ok {
		return FormatProviderError(NormalizeProviderError(request.providerError()), label+" error")
	}
	return FormatProviderError(NormalizeProviderError(err), label+" error")
}

var classifierClient = compat.OnceValue(streamingHTTPClientNoRetry)

// classifierHTTPClient executes requests with Fetch when given. Classifier retries are owned by retryClassifierRequest,
// so the client carries no retry transport.
func classifierHTTPClient(fetch *http.Client) *http.Client {
	return providerHTTPClient(classifierClient(), fetch)
}

// ProviderStatus and ProviderHeaders make a failed classifier attempt a ProviderRequestError: a timeout has neither.
func (e *ClassifierHTTPError) ProviderStatus() *int         { return e.Status }
func (e *ClassifierHTTPError) ProviderHeaders() http.Header { return e.Headers }

// retryClassifierRequest is retryProviderRequest with the classifier options: the retry budget defaults to 2 (classifier-shared.ts maxRetries).
// noRetryStatuses lists HTTP statuses that fail at once although they are normally retried (ProviderRetryOptions.noRetryStatuses).
func retryClassifierRequest[T any](ctx context.Context, options ClassifierOptions, request func() (T, error), noRetryStatuses ...int) (T, error) {
	maxRetries := defaultClassifierMaxRetries
	if options.MaxRetries != nil {
		maxRetries = *options.MaxRetries
	}
	return RetryProviderRequest(ctx, request, ProviderRetryOptions{MaxRetries: &maxRetries, MaxRetryDelayMs: options.MaxRetryDelayMs, NoRetryStatuses: noRetryStatuses})
}

type classifierResponse struct {
	status  int
	headers http.Header
	body    []byte
}

// classifierPost sends one JSON POST attempt with its own timeout. A response that is not 2xx is a
// ClassifierHTTPError carrying its body.
func classifierPost(ctx context.Context, options ClassifierOptions, label, target string, headers map[string]string, body []byte, observeModel *ClassifierModel) (classifierResponse, error) {
	attemptCtx, cancel := ctx, context.CancelFunc(func() {})
	if options.TimeoutMs != nil {
		attemptCtx, cancel = context.WithTimeout(ctx, timeoutDuration(*options.TimeoutMs))
	}
	defer cancel()
	fail := func(err error) (classifierResponse, error) {
		// A timeout that fired while the caller is still waiting is reported apart from a caller cancellation.
		if options.TimeoutMs != nil && attemptCtx.Err() != nil && ctx.Err() == nil {
			return classifierResponse{}, classifierTimeoutError(*options.TimeoutMs)
		}
		return classifierResponse{}, err
	}
	request, err := newFetchRequest(attemptCtx, http.MethodPost, target, bytes.NewReader(body), options.Fetch != nil)
	if err != nil {
		return classifierResponse{}, err
	}
	for name, value := range headers {
		if strings.EqualFold(name, "host") {
			request.Host = value
			continue
		}
		request.Header.Set(name, value)
	}
	response, err := classifierHTTPClient(options.Fetch).Do(request)
	if err != nil {
		// Pi's fetch rejection is the error itself ("fetch failed" for a transport failure); the Go client's "Post <url>:" decoration is not part of it.
		if requestError, ok := err.(*url.Error); ok { //nolint:errorlint // Only the direct client.Do decoration is stripped.
			err = requestError.Err
		}
		return fail(err)
	}
	defer func() { _ = response.Body.Close() }()
	// Reported before the body is read, so a body that fails to arrive still reports its status.
	if observeModel != nil && options.OnResponse != nil {
		if obsErr := options.OnResponse(ProviderResponse{Status: response.StatusCode, Headers: headersToRecord(response.Header)}, *observeModel); obsErr != nil {
			return fail(obsErr)
		}
	}
	data, err := io.ReadAll(response.Body)
	if err != nil {
		return fail(err)
	}
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		// classifier-shared.ts:88 hands httpError `await next.text()`.
		return classifierResponse{}, classifierHTTPError(label, response.StatusCode, response.Header, string(webTextBytes(data)))
	}
	return classifierResponse{status: response.StatusCode, headers: response.Header, body: data}, nil
}

// PostClassifierRequest posts one JSON classifier request with bearer auth, the OnPayload and OnResponse hooks, a fresh
// timeout per attempt, and provider retries. It returns the response body, which is valid JSON; failures are errors.
// noRetryStatuses lists HTTP statuses that fail at once although they are normally retried.
func PostClassifierRequest(ctx context.Context, label, target string, model ClassifierModel, payload any, options ClassifierOptions, noRetryStatuses []int) (json.RawMessage, error) {
	if options.APIKey == "" {
		return nil, fmt.Errorf("No API key for provider: %s", model.Provider)
	}
	if options.OnPayload != nil {
		transformed, replace, err := options.OnPayload(payload, model)
		if err != nil {
			return nil, err
		}
		if replace {
			payload = transformed
		}
	}
	body, err := marshalJSONValue(payload)
	if err != nil {
		return nil, err
	}
	headers := providerHeadersToRecord(identityProviderHeaders(ClientIdentityTarget{Provider: model.Provider, BaseURL: model.BaseURL}, options.Identity), ProviderHeadersFromStrings(map[string]string{"authorization": "Bearer " + options.APIKey, "content-type": "application/json"}), ProviderHeadersFromStrings(model.Headers), options.Headers)
	response, err := retryClassifierRequest(ctx, options, func() (classifierResponse, error) {
		response, err := classifierPost(ctx, options, label, target, headers, body, &model)
		if err == nil {
			response.body, err = classifierJSONBody(response.body)
		}
		return response, err
	}, noRetryStatuses...)
	if err != nil {
		return nil, err
	}
	return response.body, nil
}

// classifierJSONBody is `await response.json()` (classifier-shared.ts:90): the body is decoded as response.text() decodes it, and a text that JSON.parse
// rejects fails with V8's SyntaxError message.
func classifierJSONBody(body []byte) ([]byte, error) {
	body = webTextBytes(body)
	if err := jsonparse.Validate(body); err != nil {
		return nil, err
	}
	return body, nil
}

// IsRecord reports whether value is a JSON object, like classifier-shared.ts isRecord (a non-null, non-array object).
func IsRecord(value json.RawMessage) bool {
	_, ok := jsonObjectOf(value)
	return ok
}

// ParseClassifierUsage reads a { input_tokens, output_tokens } object and prices it from the model catalog like chat
// usage. A missing or malformed usage object leaves the result without usage instead of failing it.
// input_tokens_details.cached_tokens and cache_write_tokens are included in input_tokens, as in the Responses API,
// so they are split out of input.
func ParseClassifierUsage(raw json.RawMessage, model ClassifierModel) *Usage {
	value, ok := jsonObjectOf(raw)
	if !ok {
		return nil
	}
	inputRaw, hasInput := value["input_tokens"]
	outputRaw, hasOutput := value["output_tokens"]
	if !hasInput && !hasOutput {
		return nil
	}
	totalInput := classifierTokenCount(inputRaw, hasInput)
	output := classifierTokenCount(outputRaw, hasOutput)
	var cacheRead, cacheWrite int
	if details, ok := jsonObjectOf(value["input_tokens_details"]); ok {
		cachedRaw, hasCached := details["cached_tokens"]
		cacheWriteRaw, hasCacheWrite := details["cache_write_tokens"]
		cacheRead = compat.Min(classifierTokenCount(cachedRaw, hasCached), totalInput)
		cacheWrite = compat.Min(classifierTokenCount(cacheWriteRaw, hasCacheWrite), totalInput-cacheRead)
	}
	usage := Usage{
		Input:       totalInput - cacheRead - cacheWrite,
		Output:      output,
		CacheRead:   cacheRead,
		CacheWrite:  cacheWrite,
		TotalTokens: totalInput + output,
	}
	CalculateCost(&model, &usage)
	return &usage
}

func classifierTokenCount(raw json.RawMessage, present bool) int {
	if !present {
		return 0
	}
	if value, ok := finiteNumberOf(raw); ok && value > 0 {
		// tokenCount (classifier-shared.ts:106-108) keeps the JS number, so a whole count up to Number.MAX_SAFE_INTEGER is kept exactly.
		//portlint:allow numbers a fractional count truncates and a count above Number.MAX_SAFE_INTEGER caps because Usage counts are Go ints; both are reachable from a classifier response, see porter-wave/reports/review-ca-120-annex/i-tok.md: reachable fractional usage, owner decision pending
		return int(math.Min(value, maxSafeInteger))
	}
	return 0
}

// providerHeadersToRecord ports utils/headers.ts providerHeadersToRecord: sources merge case-insensitively in order, a later source
// replaces an earlier one (keeping the later source's spelling of the name), and a nil value removes it. It returns nil when no header is left (undefined).
func providerHeadersToRecord(sources ...ProviderHeaders) map[string]string {
	merged := map[string][2]string{}
	for _, source := range sources {
		for name, value := range source {
			normalized := strings.ToLower(name)
			delete(merged, normalized)
			if value != nil {
				merged[normalized] = [2]string{name, *value}
			}
		}
	}
	if len(merged) == 0 {
		return nil
	}
	record := make(map[string]string, len(merged))
	for _, header := range merged {
		record[header[0]] = header[1]
	}
	return record
}

func timeoutDuration(ms int) time.Duration { return time.Duration(ms) * time.Millisecond }

// runJoined runs the tasks concurrently, all at once like Promise.all, and waits for all of them. The first failure in time is the error returned. Like
// Promise.all, a failure does not stop the other tasks: they are already issued and run to completion under the caller's context (pi: llama-cpp-classify.ts:307,
// 316-327, 401-404 await Promise.all and pass no AbortController of their own), so the server sees the same requests whichever task fails; only the caller's context cancels them.
func runJoined(ctx context.Context, tasks ...func(context.Context) error) error {
	var wg sync.WaitGroup
	var once sync.Once
	var first error
	for _, task := range tasks {
		task := task
		compat.Go(&wg, func() {
			if err := task(ctx); err != nil {
				once.Do(func() { first = err })
			}
		})
	}
	wg.Wait()
	if first != nil {
		return first
	}
	return ctx.Err()
}

// inJSOrder applies the key order of the JavaScript object the questions form: array-index IDs first, ascending.
func (q ClassifierQuestions) inJSOrder() ClassifierQuestions {
	keys := make([]string, len(q))
	for i, entry := range q {
		keys[i] = entry.ID
	}
	ordered := make(ClassifierQuestions, len(q))
	for i, index := range jsObjectKeyOrder(keys) {
		ordered[i] = q[index]
	}
	return ordered
}

func orderedChoiceCriteria(criteria []ClassifierChoiceCriterion) []ClassifierChoiceCriterion {
	keys := make([]string, len(criteria))
	for i, criterion := range criteria {
		keys[i] = criterion.Key
	}
	ordered := make([]ClassifierChoiceCriterion, len(criteria))
	for i, index := range jsObjectKeyOrder(keys) {
		ordered[i] = criteria[index]
	}
	return ordered
}

// MarshalJSON writes the context as {state, images?, questions} (types.ts:669-677 declaration order); images is omitted when absent.
func (c ClassifierContext) MarshalJSON() ([]byte, error) {
	state := c.State
	if state == nil {
		state = JsonObject{}
	}
	stateJSON, err := json.Marshal(state)
	if err != nil {
		return nil, err
	}
	questions, err := c.Questions.MarshalJSON()
	if err != nil {
		return nil, err
	}
	if c.Images == nil {
		return fmt.Appendf(nil, `{"state":%s,"questions":%s}`, stateJSON, questions), nil
	}
	//portlint:allow nilslicenull a nil Images slice returned above, so the key is omitted as Pi omits an undefined images
	images, err := json.Marshal(c.Images)
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, `{"state":%s,"images":%s,"questions":%s}`, stateJSON, images, questions), nil
}

// UnmarshalJSON reads {state, images?, questions}, keeping the order of the questions.
func (c *ClassifierContext) UnmarshalJSON(data []byte) error {
	var wire struct {
		State     JsonObject          `json:"state"`
		Images    []ImageContent      `json:"images"`
		Questions ClassifierQuestions `json:"questions"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*c = ClassifierContext{State: wire.State, Images: wire.Images, Questions: wire.Questions}
	return nil
}

// UnmarshalJSON reads an object keyed by question ID, keeping the order of the keys.
func (a *ClassifierAnswers) UnmarshalJSON(data []byte) error {
	entries, err := orderedJSONObject(data)
	if err != nil {
		return err
	}
	out := make(ClassifierAnswers, 0, len(entries))
	for _, entry := range entries {
		answer, err := unmarshalClassifierAnswer(entry.value)
		if err != nil {
			return fmt.Errorf("answer %q: %w", entry.key, err)
		}
		out = append(out, ClassifierAnswerEntry{ID: entry.key, Answer: answer})
	}
	*a = out
	return nil
}

func unmarshalClassifierAnswer(data []byte) (ClassifierAnswer, error) {
	var head struct {
		Type          string          `json:"type"`
		Choice        string          `json:"choice"`
		Probabilities json.RawMessage `json:"probabilities"`
		Score         float64         `json:"score"`
		Confidence    float64         `json:"confidence"`
		Probability   float64         `json:"probability"`
	}
	if err := json.Unmarshal(data, &head); err != nil {
		return nil, err
	}
	switch head.Type {
	case "choice":
		probabilities := []ClassifierProbability{}
		if len(head.Probabilities) > 0 {
			entries, err := orderedJSONObject(head.Probabilities)
			if err != nil {
				return nil, err
			}
			for _, entry := range entries {
				var probability float64
				if err := json.Unmarshal(entry.value, &probability); err != nil {
					return nil, err
				}
				probabilities = append(probabilities, ClassifierProbability{Key: entry.key, Probability: probability})
			}
		}
		return ClassifierChoiceAnswer{Choice: head.Choice, Probabilities: probabilities, Confidence: head.Confidence}, nil
	case "score":
		return ClassifierScoreAnswer{Score: head.Score, Confidence: head.Confidence}, nil
	case "bool":
		return ClassifierBoolAnswer{Probability: head.Probability}, nil
	}
	return nil, fmt.Errorf("unknown answer type %q", head.Type)
}

type classifierResultWire struct {
	API          ClassifierAPI        `json:"api"`
	Provider     string               `json:"provider"`
	Model        string               `json:"model"`
	Answers      ClassifierAnswers    `json:"answers"`
	Usage        *Usage               `json:"usage,omitempty"`
	ResponseID   string               `json:"responseId,omitempty"`
	StopReason   ClassifierStopReason `json:"stopReason"`
	ErrorMessage string               `json:"errorMessage,omitempty"`
	Timestamp    int64                `json:"timestamp"`
}

// MarshalJSON writes the result with its answers in order.
func (r ClassifierResult) MarshalJSON() ([]byte, error) {
	return json.Marshal(classifierResultWire(r))
}

// UnmarshalJSON reads a result, keeping the order of its answers.
func (r *ClassifierResult) UnmarshalJSON(data []byte) error {
	var wire classifierResultWire
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*r = ClassifierResult(wire)
	return nil
}

// MarshalJSON writes the context as {input}.
func (c ImagesContext) MarshalJSON() ([]byte, error) {
	input := c.Input
	if input == nil {
		input = []ContentBlock{}
	}
	return json.Marshal(struct {
		Input []ContentBlock `json:"input"`
	}{input})
}

// UnmarshalJSON reads {input}.
func (c *ImagesContext) UnmarshalJSON(data []byte) error {
	var wire struct {
		Input ContentBlocks `json:"input"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*c = ImagesContext{Input: wire.Input}
	return nil
}

type assistantImagesWire struct {
	API          ImageAPI         `json:"api"`
	Provider     string           `json:"provider"`
	Model        string           `json:"model"`
	Output       []ContentBlock   `json:"output"`
	ResponseID   string           `json:"responseId,omitempty"`
	Usage        *Usage           `json:"usage,omitempty"`
	StopReason   ImagesStopReason `json:"stopReason"`
	ErrorMessage string           `json:"errorMessage,omitempty"`
	Timestamp    int64            `json:"timestamp"`
}

// MarshalJSON writes the result with its output blocks.
func (r AssistantImages) MarshalJSON() ([]byte, error) {
	wire := assistantImagesWire(r)
	if wire.Output == nil {
		wire.Output = []ContentBlock{}
	}
	return json.Marshal(wire)
}

// UnmarshalJSON reads a result.
func (r *AssistantImages) UnmarshalJSON(data []byte) error {
	var wire struct {
		assistantImagesWire
		Output ContentBlocks `json:"output"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*r = AssistantImages(wire.assistantImagesWire)
	r.Output = wire.Output
	return nil
}

const (
	ClassifierAPITypesafeSystemOne            ClassifierAPI = "typesafe-system-one"
	ClassifierAPICloudflareWorkersAISystemOne ClassifierAPI = "cloudflare-workers-ai-system-one"
	ClassifierAPILlamaCppClassify             ClassifierAPI = "llama-cpp-classify"
	ClassifierAPIOpenAIDecisions              ClassifierAPI = "openai-decisions"
	ClassifierAPIPiDecision                   ClassifierAPI = "pi-decision"
)

// SystemOneImageAsset is a System One image asset: base64 file bytes, referenced by its name from the state.
type SystemOneImageAsset struct {
	Format     string
	DataBase64 string
}

func (a SystemOneImageAsset) MarshalJSON() ([]byte, error) {
	return fmt.Appendf(nil, `{"type":"image","format":%s,"data_base64":%s}`, marshalJSONString(a.Format), marshalJSONString(a.DataBase64)), nil
}

// SystemOneImageAssets are the assets in insertion order, keyed by the names the state references.
type SystemOneImageAssets struct {
	Names  []string
	Assets []SystemOneImageAsset
}

// All yields the assets in insertion order.
func (a SystemOneImageAssets) All() iter.Seq2[string, SystemOneImageAsset] {
	return func(yield func(string, SystemOneImageAsset) bool) {
		for i, name := range a.Names {
			if !yield(name, a.Assets[i]) {
				return
			}
		}
	}
}

// Get returns the asset with the given name.
func (a SystemOneImageAssets) Get(name string) (SystemOneImageAsset, bool) {
	for i, have := range a.Names {
		if have == name {
			return a.Assets[i], true
		}
	}
	return SystemOneImageAsset{}, false
}

func (a SystemOneImageAssets) MarshalJSON() ([]byte, error) {
	//perf:ok once per image asset of a classifier request, which makes an HTTP call
	return writeJSONObject(len(a.Names), func(i int) string { return a.Names[i] }, func(i int) ([]byte, error) { return a.Assets[i].MarshalJSON() })
}

// SystemOneWireRequest is the System One request body without the transport-specific envelope.
type SystemOneWireRequest struct {
	// State is the context state, or with images a list of the images or their asset names followed by the state.
	State     any
	Questions SystemOneWireQuestions
	// Assets are the images as System One assets, keyed by the names the state references.
	Assets *SystemOneImageAssets `json:",omitempty"`
	// Images are the images as data URLs, Clef's extension to System One. nil is an absent `images` member and an empty slice
	// is an explicit `[]` (system-one-shared.ts SystemOneRequest.images?: string[]); Body and MarshalJSON both keep that difference.
	Images []string
}

// MarshalJSON writes the request's members in field order, with an absent assets or images member left out and an empty images list kept as [].
func (r SystemOneWireRequest) MarshalJSON() ([]byte, error) {
	wire := struct {
		State     any
		Questions SystemOneWireQuestions
		Assets    *SystemOneImageAssets `json:",omitempty"`
		Images    *[]string             `json:",omitempty"`
	}{State: r.State, Questions: r.Questions, Assets: r.Assets}
	if r.Images != nil {
		wire.Images = &r.Images
	}
	//perf:ok once per classifier request, which makes an HTTP call
	return json.Marshal(wire)
}

// Body is the request's members in Pi's insertion order: state, questions, then assets or images.
func (r SystemOneWireRequest) Body() map[string]any {
	body := map[string]any{"state": r.State, "questions": r.Questions}
	if r.Assets != nil {
		body["assets"] = r.Assets
	}
	if r.Images != nil {
		body["images"] = r.Images
	}
	return body
}

// SystemOneImageInput is how a service takes classifier images (SystemOneCompat.ImageInput).
type SystemOneImageInput string

const (
	// SystemOneImageInputAssets is TypeSafe's assets map, with the names placed before the state. PNG and JPEG only.
	SystemOneImageInputAssets SystemOneImageInput = "assets"
	// SystemOneImageInputImages is Clef's images list of data URLs: PNG, JPEG and WebP, at most four.
	SystemOneImageInputImages SystemOneImageInput = "images"
	// SystemOneImageInputStateImageURLs is OpenRouter's form: data URL parts placed before the state.
	SystemOneImageInputStateImageURLs SystemOneImageInput = "state-image-urls"
)

// SystemOneCompat holds the compatibility settings of System One classifier APIs (compat-schema.ts SystemOneCompatSchema).
// An unset field is detected from the provider, baseUrl and model ID.
type SystemOneCompat struct {
	ImageInput SystemOneImageInput `json:"imageInput,omitempty"`
	// SendImageOptInHeader sends TypeSafe-Danger-Zone-Images: true with requests that carry images.
	SendImageOptInHeader *bool `json:"sendImageOptInHeader,omitempty"`
}

// ResolvedSystemOneCompat is SystemOneCompat with every field resolved.
type ResolvedSystemOneCompat struct {
	ImageInput           SystemOneImageInput
	SendImageOptInHeader bool
}

// systemOneImageOptInHeaders is TypeSafe's opt-in header for its experimental image input.
var systemOneImageOptInHeaders = ProviderHeadersFromStrings(map[string]string{"TypeSafe-Danger-Zone-Images": "true"})

// SystemOneWireQuestions are the questions as System One names them: a public bool question is a wire-level noul.
type SystemOneWireQuestions ClassifierQuestions

func (q SystemOneWireQuestions) MarshalJSON() ([]byte, error) {
	return writeJSONObject(len(q), func(i int) string { return q[i].ID }, func(i int) ([]byte, error) {
		if bool, ok := q[i].Question.(ClassifierBoolQuestion); ok {
			return fmt.Appendf(nil, `{"type":"noul","instructions":%s,"criteria":{"true":%s,"false":%s}}`, marshalJSONString(bool.Instructions), marshalJSONString(bool.Criteria.True), marshalJSONString(bool.Criteria.False)), nil
		}
		return json.Marshal(q[i].Question)
	})
}

// SystemOneTransport holds the differences between services that serve System One models.
type SystemOneTransport struct {
	// API is the classifier API this transport implements.
	API ClassifierAPI
	// DetectCompat gives the settings of models that do not set them in Compat.
	DetectCompat func(model ClassifierModel) ResolvedSystemOneCompat
	// Label names the service in error messages.
	Label string
	URL   func(model ClassifierModel) string
	// Payload wraps the System One request in the service's request envelope.
	Payload func(model ClassifierModel, request SystemOneWireRequest) map[string]any
	// Output extracts the System One output ({ answers, usage }) from the service's response envelope.
	Output func(body json.RawMessage) (map[string]json.RawMessage, error)
}

func RequiredNumber(label string, value json.RawMessage, field string) (float64, error) {
	number, ok := finiteNumberOf(value)
	if !ok {
		return 0, fmt.Errorf("%s returned an invalid %s", label, field)
	}
	return number, nil
}

func parseProbabilities(label string, raw json.RawMessage, id string) ([]ClassifierProbability, error) {
	if !IsRecord(raw) {
		return nil, fmt.Errorf("%s returned invalid probabilities for %s", label, id)
	}
	entries, err := orderedJSONObject(raw)
	if err != nil {
		return nil, fmt.Errorf("%s returned invalid probabilities for %s", label, id)
	}
	// Object.entries visits the parsed object in JavaScript key order, so the first invalid probability reported is the
	// first in that order, not in source order (system-one-shared.ts:70-78).
	keys := make([]string, len(entries))
	for i, entry := range entries {
		keys[i] = entry.key
	}
	probabilities := make([]ClassifierProbability, 0, len(entries))
	for _, index := range jsObjectKeyOrder(keys) {
		entry := entries[index]
		probability, err := RequiredNumber(label, entry.value, fmt.Sprintf("probability for %s.%s", id, entry.key))
		if err != nil {
			return nil, err
		}
		probabilities = append(probabilities, ClassifierProbability{Key: entry.key, Probability: probability})
	}
	return probabilities, nil
}

// orderProbabilities applies the key order of a JavaScript object built from these entries.
func orderProbabilities(probabilities []ClassifierProbability) []ClassifierProbability {
	keys := make([]string, len(probabilities))
	for i, probability := range probabilities {
		keys[i] = probability.Key
	}
	ordered := make([]ClassifierProbability, len(probabilities))
	for i, index := range jsObjectKeyOrder(keys) {
		ordered[i] = probabilities[index]
	}
	return ordered
}

// orderAnswers applies the key order of a JavaScript object built from these entries.
func orderAnswers(answers ClassifierAnswers) ClassifierAnswers {
	keys := make([]string, len(answers))
	for i, answer := range answers {
		keys[i] = answer.ID
	}
	ordered := make(ClassifierAnswers, len(answers))
	for i, index := range jsObjectKeyOrder(keys) {
		ordered[i] = answers[index]
	}
	return ordered
}

func parseAnswers(label string, raw json.RawMessage, request ClassifierContext) (ClassifierAnswers, error) {
	value, ok := jsonObjectOf(raw)
	if !ok {
		return nil, fmt.Errorf("%s returned an unexpected response", label)
	}
	answers := make(ClassifierAnswers, 0, len(request.Questions))
	for _, entry := range request.Questions {
		id := entry.ID
		answer, ok := jsonObjectOf(value[id])
		if !ok {
			return nil, fmt.Errorf("%s did not return an answer for %s", label, id)
		}
		answerType, _ := jsonStringOf(answer["type"])
		switch entry.Question.(type) {
		case ClassifierChoiceQuestion:
			choice, isString := jsonStringOf(answer["choice"])
			if answerType != "choice" || !isString {
				return nil, fmt.Errorf("%s did not return a choice answer for %s", label, id)
			}
			probabilities, err := parseProbabilities(label, answer["probabilities"], id)
			if err != nil {
				return nil, err
			}
			confidence, err := RequiredNumber(label, answer["confidence"], "confidence for "+id)
			if err != nil {
				return nil, err
			}
			answers = append(answers, ClassifierAnswerEntry{ID: id, Answer: ClassifierChoiceAnswer{Choice: choice, Probabilities: probabilities, Confidence: confidence}})
		case ClassifierScoreQuestion:
			if answerType != "score" {
				return nil, fmt.Errorf("%s did not return a score answer for %s", label, id)
			}
			score, err := RequiredNumber(label, answer["score"], "score for "+id)
			if err != nil {
				return nil, err
			}
			confidence, err := RequiredNumber(label, answer["confidence"], "confidence for "+id)
			if err != nil {
				return nil, err
			}
			answers = append(answers, ClassifierAnswerEntry{ID: id, Answer: ClassifierScoreAnswer{Score: score, Confidence: confidence}})
		default:
			if answerType != "noul" {
				return nil, fmt.Errorf("%s did not return a bool answer for %s", label, id)
			}
			probability, err := RequiredNumber(label, answer["noul"], "probability for "+id)
			if err != nil {
				return nil, err
			}
			answers = append(answers, ClassifierAnswerEntry{ID: id, Answer: ClassifierBoolAnswer{Probability: probability}})
		}
	}
	return orderAnswers(answers), nil
}

// ClassifySystemOne runs one System One classification over the given transport.
func ClassifySystemOne(ctx context.Context, transport SystemOneTransport, model ClassifierModel, request ClassifierContext, options ClassifierOptions) ClassifierResult {
	//portlint:allow clock system-one-shared.ts:111 `timestamp: Date.now()`; ai's clock seams are per-struct (oauth, bedrock backoff), none covers classifiers
	output := ClassifierResult{API: model.API, Provider: model.Provider, Model: model.ID, Answers: ClassifierAnswers{}, StopReason: ClassifierStopReasonStop, Timestamp: time.Now().UnixMilli()}
	fail := func(err error) ClassifierResult {
		output.StopReason = ClassifierStopReasonError
		if ctx.Err() != nil {
			output.StopReason = ClassifierStopReasonAborted
		}
		output.ErrorMessage = classifierErrorMessage(err, transport.Label)
		return output
	}
	if model.API != transport.API {
		return fail(fmt.Errorf("Unsupported classifier API: %s", model.API))
	}
	wire := SystemOneWireRequest{State: request.State, Questions: SystemOneWireQuestions(request.Questions)}
	requestOptions := options
	if len(request.Images) > 0 {
		if !slices.Contains(model.Input, "image") {
			return fail(fmt.Errorf("%s does not support image input for %s", transport.Label, model.ID))
		}
		detected := transport.DetectCompat(model)
		imageInput := detected.ImageInput
		sendHeader := detected.SendImageOptInHeader
		if model.Compat != nil {
			if model.Compat.ImageInput != "" {
				imageInput = model.Compat.ImageInput
			}
			if model.Compat.SendImageOptInHeader != nil {
				sendHeader = *model.Compat.SendImageOptInHeader
			}
		}
		if err := addSystemOneImages(transport.Label, model, imageInput, request.Images, &wire); err != nil {
			return fail(err)
		}
		if sendHeader {
			requestOptions.Headers = MergeProviderHeaders(systemOneImageOptInHeaders, options.Headers)
		}
	}
	envelope, err := PostClassifierRequest(ctx, transport.Label, transport.URL(model), model, transport.Payload(model, wire), requestOptions, nil)
	if err != nil {
		return fail(err)
	}
	result, err := transport.Output(envelope)
	if err != nil {
		return fail(err)
	}
	if idRaw, ok := result["id"]; ok {
		var id string
		if json.Unmarshal(idRaw, &id) == nil && id != "" {
			output.ResponseID = id
		}
	}
	// Set before parsing answers: a request with malformed answers was still billed.
	usage := ParseClassifierUsage(result["usage"], model)
	if usage != nil {
		output.Usage = usage
	}
	answers, err := parseAnswers(transport.Label, result["answers"], request)
	if err != nil {
		return fail(err)
	}
	output.Answers = answers
	return output
}

var systemOneAssetFormats = map[string]string{"image/png": "png", "image/jpeg": "jpeg"}

// maxSystemOneDataURLImages is how many images Clef accepts per request.
const maxSystemOneDataURLImages = 4

// addSystemOneImages adds the context images to request in the service's form (system-one-shared.ts addImages).
func addSystemOneImages(label string, model ClassifierModel, input SystemOneImageInput, images []ImageContent, request *SystemOneWireRequest) error {
	switch input {
	case SystemOneImageInputImages:
		if len(images) > maxSystemOneDataURLImages {
			return fmt.Errorf("%s accepts at most %d images for %s, got %d", label, maxSystemOneDataURLImages, model.ID, len(images))
		}
		urls := make([]string, len(images))
		for i, image := range images {
			if image.MimeType != "image/png" && image.MimeType != "image/jpeg" && image.MimeType != "image/webp" {
				return fmt.Errorf("%s accepts PNG, JPEG, and WebP images for %s, got %s", label, model.ID, image.MimeType)
			}
			urls[i] = "data:" + image.MimeType + ";base64," + image.Data
		}
		request.Images = urls
		return nil
	case SystemOneImageInputStateImageURLs:
		// OpenRouter validates the images against the model that serves the request.
		state := make([]any, 0, len(images)+1)
		for _, image := range images {
			state = append(state, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:" + image.MimeType + ";base64," + image.Data}})
		}
		state = append(state, request.State)
		request.State = state
		return nil
	}
	assets := &SystemOneImageAssets{}
	for i, image := range images {
		format, ok := systemOneAssetFormats[image.MimeType]
		if !ok {
			return fmt.Errorf("%s accepts PNG and JPEG images for %s, got %s", label, model.ID, image.MimeType)
		}
		//perf:ok once per image of a classifier request, which makes an HTTP call
		assets.Names = append(assets.Names, fmt.Sprintf("<image-%d>", i+1))
		assets.Assets = append(assets.Assets, SystemOneImageAsset{Format: format, DataBase64: image.Data})
	}
	request.Assets = assets
	// Every asset must be referenced from the request. The names go before the state, where Clef also places its images.
	state := make([]any, 0, len(assets.Names)+1)
	for _, name := range assets.Names {
		state = append(state, name)
	}
	state = append(state, request.State)
	request.State = state
	return nil
}

// serviceURL is `new URL(path, \`${baseUrl.replace(/\/+$/u, "")}/\`)` as the System One and decisions transports build it. Pi's constructor throws inside the request's try block; the URL field returns a
// string, so an invalid base URL comes back concatenated and the request then fails on it.
func serviceURL(baseURL, path string) string {
	resolved, err := resolveServiceURL(baseURL, path)
	if err != nil {
		return strings.TrimRight(baseURL, "/") + "/" + path
	}
	return resolved
}

func resolveServiceURL(baseURL, path string) (string, error) {
	base, err := nodeurl.ParseURL(strings.TrimRight(baseURL, "/") + "/")
	if err != nil {
		return "", err
	}
	resolved, err := base.ResolveRelativePath(path)
	if err != nil {
		return "", err
	}
	return resolved.Href(), nil
}

// typesafeSystemOneTransport is TypeSafe's native System One protocol. OpenRouter serves the same protocol, so both
// providers use this API with different base URLs.
var typesafeSystemOneTransport = SystemOneTransport{
	API:   ClassifierAPITypesafeSystemOne,
	Label: "System One API",
	DetectCompat: func(model ClassifierModel) ResolvedSystemOneCompat {
		return ResolvedSystemOneCompat{ImageInput: SystemOneImageInputAssets, SendImageOptInHeader: true}
	},
	URL: func(model ClassifierModel) string { return serviceURL(model.BaseURL, "systemone") },
	Payload: func(model ClassifierModel, request SystemOneWireRequest) map[string]any {
		body := request.Body()
		body["model"] = model.ID
		return body
	},
	Output: func(body json.RawMessage) (map[string]json.RawMessage, error) {
		object, ok := jsonObjectOf(body)
		if !ok {
			return nil, errors.New("System One API returned an unexpected response")
		}
		return object, nil
	},
}

// ClassifyTypesafeSystemOne runs TypeSafe's native System One protocol with public bool values mapped to wire-level
// noul. OpenRouter, OpenCode Zen and Vercel AI Gateway serve the same protocol at other base URLs.
func ClassifyTypesafeSystemOne(ctx context.Context, model ClassifierModel, request ClassifierContext, options ClassifierOptions) ClassifierResult {
	return ClassifySystemOne(ctx, typesafeSystemOneTransport, model, request, options)
}

const cloudflareSystemOneLabel = "Cloudflare Workers AI"

func cloudflareErrorMessage(errors json.RawMessage) string {
	if entries, ok := jsonArrayOf(errors); ok {
		var messages []string
		for _, entry := range entries {
			if object, ok := jsonObjectOf(entry); ok {
				if message, ok := jsonStringOf(object["message"]); ok {
					messages = append(messages, message)
				}
			}
		}
		if len(messages) > 0 {
			return cloudflareSystemOneLabel + " error: " + strings.Join(messages, "; ")
		}
	}
	return cloudflareSystemOneLabel + " request failed"
}

// cloudflareSystemOneTransport serves System One models on the Workers AI REST endpoint: POST /accounts/{account}/ai/run
// with { model, input }. The REST API wraps the model output in Cloudflare's API envelope. Third-party models such as
// typesafe/jev add a run record: { success, result: { state: "Completed", result: { answers, usage } } }. Cloudflare-hosted
// models such as @cf/cloudflare/clef return the output directly: { success, result: { model, answers, usage } }.
var cloudflareSystemOneTransport = SystemOneTransport{
	API:   ClassifierAPICloudflareWorkersAISystemOne,
	Label: cloudflareSystemOneLabel,
	// Clef models take images as an images list of data URLs; TypeSafe's models take System One assets without the opt-in header.
	DetectCompat: func(model ClassifierModel) ResolvedSystemOneCompat {
		if strings.HasPrefix(model.ID, "@cf/cloudflare/clef") {
			return ResolvedSystemOneCompat{ImageInput: SystemOneImageInputImages}
		}
		return ResolvedSystemOneCompat{ImageInput: SystemOneImageInputAssets}
	},
	URL: func(model ClassifierModel) string { return serviceURL(model.BaseURL, "run") },
	Payload: func(model ClassifierModel, request SystemOneWireRequest) map[string]any {
		return map[string]any{"model": model.ID, "input": request.Body()}
	},
	Output: func(body json.RawMessage) (map[string]json.RawMessage, error) {
		object, ok := jsonObjectOf(body)
		if !ok {
			return nil, errors.New(cloudflareSystemOneLabel + " returned an unexpected response")
		}
		if string(bytes.TrimSpace(object["success"])) == "false" {
			return nil, errors.New(cloudflareErrorMessage(object["errors"]))
		}
		run, ok := jsonObjectOf(object["result"])
		if !ok {
			return nil, errors.New(cloudflareSystemOneLabel + " returned an unexpected response")
		}
		// upstream: packages/ai/src/api/cloudflare-workers-ai-system-one.ts:transport.Output (`"answers" in result`).
		if _, direct := run["answers"]; direct {
			return run, nil
		}
		if state, ok := jsonStringOf(run["state"]); !ok || state != "Completed" {
			return nil, fmt.Errorf("%s run did not complete (state: %s)", cloudflareSystemOneLabel, jsStateString(run["state"]))
		}
		result, ok := jsonObjectOf(run["result"])
		if !ok {
			return nil, errors.New(cloudflareSystemOneLabel + " returned an unexpected response")
		}
		return result, nil
	},
}

// jsStateString is String(value) for a parsed JSON value; an absent member is undefined.
func jsStateString(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return "undefined"
	}
	return jsJSONValueString(trimmed)
}

// jsJSONValueString is String(value) for a present JSON value: objects are "[object Object]", arrays join their
// elements with "," (null elements are empty) and numbers use JavaScript's number formatting.
func jsJSONValueString(raw json.RawMessage) string {
	if text, ok := jsonStringOf(raw); ok {
		return text
	}
	if trimmed := bytes.TrimSpace(raw); len(trimmed) > 0 && (trimmed[0] == '-' || (trimmed[0] >= '0' && trimmed[0] <= '9')) {
		return jsnumber.String(jsnumber.FromJSON(trimmed))
	}
	if elements, ok := jsonArrayOf(raw); ok {
		parts := make([]string, len(elements))
		for i, element := range elements {
			if element = bytes.TrimSpace(element); string(element) != "null" {
				parts[i] = jsJSONValueString(element)
			}
		}
		return strings.Join(parts, ",")
	}
	if IsRecord(raw) {
		return "[object Object]"
	}
	return string(bytes.TrimSpace(raw))
}

// ClassifyCloudflareWorkersAISystemOne runs System One models on the Workers AI REST endpoint, with public bool values
// mapped to wire-level noul.
func ClassifyCloudflareWorkersAISystemOne(ctx context.Context, model ClassifierModel, request ClassifierContext, options ClassifierOptions) ClassifierResult {
	return ClassifySystemOne(ctx, cloudflareSystemOneTransport, model, request, options)
}

func classifierModule(classify ClassifierFunction) *ProviderClassifier {
	return &ProviderClassifier{Classify: func(ctx context.Context, model *ClassifierModel, request ClassifierContext, options ClassifierOptions) (ClassifierResult, error) {
		return classify(ctx, *model, request, options), nil
	}}
}

// TypesafeSystemOneAPI is the typesafe-system-one classifier module.
func TypesafeSystemOneAPI() *ProviderClassifier { return classifierModule(ClassifyTypesafeSystemOne) }

// CloudflareWorkersAISystemOneAPI is the cloudflare-workers-ai-system-one classifier module.
func CloudflareWorkersAISystemOneAPI() *ProviderClassifier {
	return classifierModule(ClassifyCloudflareWorkersAISystemOne)
}
