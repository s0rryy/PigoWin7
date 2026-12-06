package ai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	iter "github.com/MichaelKinsy/PiG/internal/stdlib/iter"
)

func publicTestModel(provider string, api API) *Model {
	return &Model{
		ID:          "test-model",
		DisplayName: "Test Model",
		ProviderMeta: ProviderMetadata{
			ProviderID: provider,
			API:        api,
		},
		Input:        []string{"text"},
		Capabilities: ModelCapabilities{ContextWindow: 128000, MaxOutputTokens: 4096},
	}
}

var publicHello = Context{Messages: []Message{UserMessage{Content: UserText("hi")}}}

// runPublicStream runs a provider stream inside the stream continuation that
// owns its callbacks, consumes every event as Pi's for-await loop does, and
// returns the final message.
func runPublicStream(t *testing.T, open func(ctx context.Context) (*AssistantMessageEventStream, error)) *AssistantMessage {
	t.Helper()
	var result *AssistantMessage
	err := RunStreamContinuation(context.Background(), func(observation *StreamObservation) error {
		events, err := open(observation.Context(context.Background()))
		if err != nil {
			return err
		}
		next, stop := iter.Pull(events.Events(observation.Context(context.Background())))
		defer stop()
		for {
			if _, ok := next(); !ok {
				break
			}
		}
		result = events.Result()
		return nil
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if result == nil {
		t.Fatal("stream produced no result")
	}
	return result
}

func TestAnthropicMessagesStreamsThePublicAnswer(t *testing.T) {
	var path, key string
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path, key = r.URL.Path, r.Header.Get("x-api-key")
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: message_start\n"+
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"test-model\",\"usage\":{\"input_tokens\":3}}}\n\n"+
			"event: content_block_start\n"+
			"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
			"event: content_block_delta\n"+
			"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello from anthropic\"}}\n\n"+
			"event: content_block_stop\n"+
			"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
			"event: message_delta\n"+
			"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n"+
			"event: message_stop\n"+
			"data: {\"type\":\"message_stop\"}\n\n")
	}))
	defer server.Close()

	model := publicTestModel("anthropic", APIAnthropicMessages)
	model.ProviderMeta.BaseURL = server.URL
	result := runPublicStream(t, func(ctx context.Context) (*AssistantMessageEventStream, error) {
		return AnthropicMessagesAPI().Stream(ctx, model, NormalizeContext(publicHello), StreamOptions{APIKey: "key-1"})
	})
	if result.StopReason != StopReasonStop || len(result.Content) != 1 {
		t.Fatalf("result = %+v", result)
	}
	if text, ok := result.Content[0].(TextContent); !ok || text.Text != "hello from anthropic" {
		t.Fatalf("content = %#v", result.Content)
	}
	if !strings.HasSuffix(path, "/messages") || key != "key-1" {
		t.Fatalf("request path=%q key=%q", path, key)
	}
	if body["model"] != "test-model" {
		t.Fatalf("request model = %v", body["model"])
	}
	messages, _ := body["messages"].([]any)
	if len(messages) != 1 || !strings.Contains(string(mustJSONValue(t, messages[0])), "hi") {
		t.Fatalf("request messages = %v", body["messages"])
	}
}

func TestOpenAICompletionsStreamsTextAndToolCall(t *testing.T) {
	var path, auth string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path, auth = r.URL.Path, r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"test-model","choices":[{"index":0,"delta":{"content":"hello from openai"},"finish_reason":null}]}`+"\n\n"+
			`data: {"id":"c1","object":"chat.completion.chunk","model":"test-model","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":"}}]}}]}`+"\n\n"+
			`data: {"id":"c1","object":"chat.completion.chunk","model":"test-model","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"echo hi\"}"}}]}}]}`+"\n\n"+
			`data: {"id":"c1","object":"chat.completion.chunk","model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`+"\n\n"+
			"data: [DONE]\n\n")
	}))
	defer server.Close()

	model := publicTestModel("openai", APIOpenAICompletions)
	model.ProviderMeta.BaseURL = server.URL
	result := runPublicStream(t, func(ctx context.Context) (*AssistantMessageEventStream, error) {
		return OpenAICompletionsAPI().Stream(ctx, model, NormalizeContext(publicHello), StreamOptions{APIKey: "key-1"})
	})
	if result.StopReason != StopReasonToolUse {
		t.Fatalf("stop reason = %q, want toolUse", result.StopReason)
	}
	var text string
	var call *ToolCall
	for _, block := range result.Content {
		switch value := block.(type) {
		case TextContent:
			text += value.Text
		case ToolCall:
			copied := value
			call = &copied
		}
	}
	if text != "hello from openai" {
		t.Fatalf("text = %q", text)
	}
	if call == nil || call.ID != "call_1" || call.Name != "bash" || !strings.Contains(string(mustJSONValue(t, call.Arguments)), "echo hi") {
		t.Fatalf("tool call = %#v", call)
	}
	if !strings.HasSuffix(path, "/chat/completions") || auth != "Bearer key-1" {
		t.Fatalf("request path=%q auth=%q", path, auth)
	}
}

func TestOpenAIResponsesStreamsThePublicAnswer(t *testing.T) {
	var path string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.created\n"+
			"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"test-model\",\"status\":\"in_progress\"}}\n\n"+
			"event: response.output_item.added\n"+
			"data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"item_1\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n"+
			"event: response.content_part.added\n"+
			"data: {\"type\":\"response.content_part.added\",\"item_id\":\"item_1\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n"+
			"event: response.output_text.delta\n"+
			"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hello from responses\"}\n\n"+
			"event: response.completed\n"+
			"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"test-model\",\"status\":\"completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":4,\"total_tokens\":7}}}\n\n")
	}))
	defer server.Close()

	model := publicTestModel("openai", APIOpenAIResponses)
	model.ProviderMeta.BaseURL = server.URL
	result := runPublicStream(t, func(ctx context.Context) (*AssistantMessageEventStream, error) {
		return OpenAIResponsesAPI().Stream(ctx, model, NormalizeContext(publicHello), StreamOptions{APIKey: "key-1"})
	})
	if result.StopReason != StopReasonStop || len(result.Content) != 1 {
		t.Fatalf("result = %+v", result)
	}
	if text, ok := result.Content[0].(TextContent); !ok || text.Text != "hello from responses" {
		t.Fatalf("content = %#v", result.Content)
	}
	if !strings.HasSuffix(path, "/responses") {
		t.Fatalf("request path = %q", path)
	}
}

func TestAnthropicMessagesStreamsToolUse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: message_start\n"+
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"test-model\",\"usage\":{\"input_tokens\":3}}}\n\n"+
			"event: content_block_start\n"+
			"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"bash\",\"input\":{}}}\n\n"+
			"event: content_block_delta\n"+
			"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"command\\\":\"}}\n\n"+
			"event: content_block_delta\n"+
			"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"echo hi\\\"}\"}}\n\n"+
			"event: content_block_stop\n"+
			"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
			"event: message_delta\n"+
			"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n"+
			"event: message_stop\n"+
			"data: {\"type\":\"message_stop\"}\n\n")
	}))
	defer server.Close()

	model := publicTestModel("anthropic", APIAnthropicMessages)
	model.ProviderMeta.BaseURL = server.URL
	result := runPublicStream(t, func(ctx context.Context) (*AssistantMessageEventStream, error) {
		return AnthropicMessagesAPI().Stream(ctx, model, NormalizeContext(publicHello), StreamOptions{APIKey: "key-1"})
	})
	if result.StopReason != StopReasonToolUse {
		t.Fatalf("stop reason = %q, want toolUse", result.StopReason)
	}
	var call *ToolCall
	for _, block := range result.Content {
		if value, ok := block.(ToolCall); ok {
			copied := value
			call = &copied
		}
	}
	if call == nil || call.ID != "toolu_1" || call.Name != "bash" || !strings.Contains(string(mustJSONValue(t, call.Arguments)), "echo hi") {
		t.Fatalf("tool call = %#v", call)
	}
}

func mustJSONValue(t *testing.T, value any) []byte {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	return data
}
