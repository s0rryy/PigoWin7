package factoryload

import (
	"context"
	"fmt"
	"reflect"

	"github.com/MichaelKinsy/PiG/coding/extension"
)

// handlerEvent returns the event a runner passed to a handler as E, whether the runner passed it by value or by pointer.
func handlerEvent[E any](event string, args []any) (E, context.Context, []any, error) {
	var zero E
	if len(args) < 2 {
		return zero, nil, nil, fmt.Errorf("%s handler called with %d arguments, want the event and its context", event, len(args))
	}
	var evt E
	switch v := args[0].(type) {
	case *E:
		if v == nil {
			return zero, nil, nil, fmt.Errorf("%s handler called with a nil event", event)
		}
		evt = *v
	case E:
		evt = v
	default:
		return zero, nil, nil, fmt.Errorf("%s handler called with event %T", event, args[0])
	}
	ctx, ok := args[1].(context.Context)
	if !ok {
		return zero, nil, nil, fmt.Errorf("%s handler called with context %T", event, args[1])
	}
	return evt, ctx, args[2:], nil
}

// resultOrNil is a handler result that carries nothing as nil, as a handler that returns `undefined` upstream, and as a pointer
// otherwise, which is the form the runner's emit methods read.
func resultOrNil[R any](result R) any {
	if reflect.ValueOf(&result).Elem().IsZero() {
		return nil
	}
	return &result
}

// on registers call for event and returns the function that removes exactly that registration.
// upstream: core/extensions/loader.ts:271-288 (on)
func (a *api) on(event string, call extension.HandlerFn) func() {
	return a.register(event, call, a.ext.AddEventHandler)
}

// register is on with the registration function that records the handler.
func (a *api) register(event string, call extension.HandlerFn, add func(event string, id int, handler extension.HandlerFn)) func() {
	a.assertActive()
	a.mu.Lock()
	a.nextHandler++
	id := a.nextHandler
	a.mu.Unlock()
	add(event, id, call)
	return func() { a.ext.RemoveEventHandler(event, id) }
}

func noResultCall[E any](event string, handler func(context.Context, E) error) extension.HandlerFn {
	return func(args ...any) (any, error) {
		evt, ctx, _, err := handlerEvent[E](event, args)
		if err != nil {
			return nil, err
		}
		return nil, handler(ctx, evt)
	}
}

func onEvent[E any](a *api, event string, handler func(context.Context, E) error) func() {
	return a.on(event, noResultCall(event, handler))
}

func onResult[E, R any](a *api, event string, handler func(ctx context.Context, evt E) (R, error)) func() {
	return a.on(event, func(args ...any) (any, error) {
		evt, ctx, _, err := handlerEvent[E](event, args)
		if err != nil {
			return nil, err
		}
		result, err := handler(ctx, evt)
		return resultOrNil(result), err
	})
}

func (a *api) OnProjectTrust(handler extension.ProjectTrustHandler) func() {
	return a.on("project_trust", func(args ...any) (any, error) {
		evt, ctx, rest, err := handlerEvent[extension.ProjectTrustEvent]("project_trust", args)
		if err != nil {
			return nil, err
		}
		if len(rest) != 1 {
			return nil, fmt.Errorf("project_trust handler called without its trust context")
		}
		trust, ok := rest[0].(extension.ProjectTrustContext)
		if !ok {
			return nil, fmt.Errorf("project_trust handler called with trust context %T", rest[0])
		}
		return handler(ctx, evt, trust)
	})
}

func (a *api) OnResourcesDiscover(handler func(ctx context.Context, evt extension.ResourcesDiscoverEvent) (extension.ResourcesDiscoverResult, error)) func() {
	return onResult(a, "resources_discover", handler)
}

func (a *api) OnSessionStart(handler func(context.Context, extension.SessionStartEvent) error) func() {
	return onEvent(a, "session_start", handler)
}

// OnSessionStartReturningWithoutAwait is OnSessionStart for a handler that returns without awaiting, as a Pi handler that is not async does: the runner's await of it
// settles in microtasks and a host that binds the extensions asks the runner (Runner.HasHandlersThatMayAwait) before it serves the terminal for a handler that pends.
func (a *api) OnSessionStartReturningWithoutAwait(handler func(context.Context, extension.SessionStartEvent) error) func() {
	return a.register("session_start", noResultCall("session_start", handler), a.ext.AddEventHandlerReturningWithoutAwait)
}

func (a *api) OnSessionInfoChanged(handler func(context.Context, extension.SessionInfoChangedEvent) error) func() {
	return onEvent(a, "session_info_changed", handler)
}

func (a *api) OnMcpServersChange(handler func(context.Context, extension.McpServersChangeEvent) error) func() {
	return onEvent(a, "mcp_servers_change", handler)
}

func (a *api) OnSessionBeforeSwitch(handler func(ctx context.Context, evt extension.SessionBeforeSwitchEvent) (extension.SessionBeforeSwitchResult, error)) func() {
	return onResult(a, "session_before_switch", handler)
}

func (a *api) OnSessionBeforeFork(handler func(ctx context.Context, evt extension.SessionBeforeForkEvent) (extension.SessionBeforeForkResult, error)) func() {
	return onResult(a, "session_before_fork", handler)
}

func (a *api) OnSessionBeforeCompact(handler func(ctx context.Context, evt extension.SessionBeforeCompactEvent) (extension.SessionBeforeCompactResult, error)) func() {
	return onResult(a, "session_before_compact", handler)
}

func (a *api) OnSessionCompact(handler func(context.Context, extension.SessionCompactEvent) error) func() {
	return onEvent(a, "session_compact", handler)
}

func (a *api) OnSessionCompactFailed(handler func(context.Context, extension.SessionCompactFailedEvent) error) func() {
	return onEvent(a, "session_compact_failed", handler)
}

func (a *api) OnSessionShutdown(handler func(context.Context, extension.SessionShutdownEvent) error) func() {
	return onEvent(a, "session_shutdown", handler)
}

func (a *api) OnSessionBeforeTree(handler func(ctx context.Context, evt extension.SessionBeforeTreeEvent) (extension.SessionBeforeTreeResult, error)) func() {
	return onResult(a, "session_before_tree", handler)
}

func (a *api) OnSessionTree(handler func(context.Context, extension.SessionTreeEvent) error) func() {
	return onEvent(a, "session_tree", handler)
}

func (a *api) OnContext(handler func(ctx context.Context, evt extension.ContextEvent) (extension.ContextEventResult, error)) func() {
	return onResult(a, "context", handler)
}

func (a *api) OnContextWithSystem(handler func(ctx context.Context, evt extension.ContextWithSystemEvent) (extension.ContextEventResult, error)) func() {
	return onResult(a, "context_with_system", handler)
}

// OnBeforeProviderRequest registers a handler whose non-nil result replaces the payload, as the runner reads it.
func (a *api) OnBeforeProviderRequest(handler func(ctx context.Context, evt extension.BeforeProviderRequestEvent) (extension.BeforeProviderRequestEventResult, error)) func() {
	return a.on("before_provider_request", func(args ...any) (any, error) {
		evt, ctx, _, err := handlerEvent[extension.BeforeProviderRequestEvent]("before_provider_request", args)
		if err != nil {
			return nil, err
		}
		return handler(ctx, evt)
	})
}

func (a *api) OnAfterProviderResponse(handler func(context.Context, extension.AfterProviderResponseEvent) error) func() {
	return onEvent(a, "after_provider_response", handler)
}

func (a *api) OnBeforeProviderHeaders(handler func(context.Context, extension.BeforeProviderHeadersEvent) error) func() {
	return onEvent(a, "before_provider_headers", handler)
}

func (a *api) OnProviderStreamEvent(handler func(context.Context, extension.ProviderStreamEvent) error) func() {
	return onEvent(a, "provider_stream_event", handler)
}

func (a *api) OnBeforeAgentStart(handler func(ctx context.Context, evt extension.BeforeAgentStartEvent) (extension.BeforeAgentStartEventResult, error)) func() {
	return onResult(a, "before_agent_start", handler)
}

func (a *api) OnAgentStart(handler func(context.Context, extension.AgentStartEvent) error) func() {
	return onEvent(a, "agent_start", handler)
}

func (a *api) OnAgentEnd(handler func(context.Context, extension.AgentEndEvent) error) func() {
	return onEvent(a, "agent_end", handler)
}

func (a *api) OnAgentBeforeSettle(handler func(ctx context.Context, evt *extension.AgentBeforeSettleEvent) (extension.AgentBeforeSettleEventResult, error)) func() {
	return onResult(a, "agent_before_settle", handler)
}

func (a *api) OnAgentSettled(handler func(context.Context, extension.AgentSettledEvent) error) func() {
	return onEvent(a, "agent_settled", handler)
}

func (a *api) OnUiPromptStart(handler func(context.Context, extension.UIPromptStartEvent) error) func() {
	return onEvent(a, "ui_prompt_start", handler)
}

func (a *api) OnUiPromptEnd(handler func(context.Context, extension.UIPromptEndEvent) error) func() {
	return onEvent(a, "ui_prompt_end", handler)
}

func (a *api) OnCacheWarmingDecision(handler func(ctx context.Context, evt extension.CacheWarmingDecisionEvent) (extension.CacheWarmingDecisionEventResult, error)) func() {
	return onResult(a, "cache_warming_decision", handler)
}

func (a *api) OnTurnStart(handler func(context.Context, extension.TurnStartEvent) error) func() {
	return onEvent(a, "turn_start", handler)
}

func (a *api) OnTurnEnd(handler func(ctx context.Context, evt extension.TurnEndEvent) (extension.TurnEndEventResult, error)) func() {
	return onResult(a, "turn_end", handler)
}

func (a *api) OnMessageStart(handler func(context.Context, extension.MessageStartEvent) error) func() {
	return onEvent(a, "message_start", handler)
}

func (a *api) OnMessageUpdate(handler func(context.Context, extension.MessageUpdateEvent) error) func() {
	return onEvent(a, "message_update", handler)
}

func (a *api) OnMessageEnd(handler func(ctx context.Context, evt extension.MessageEndEvent) (extension.MessageEndEventResult, error)) func() {
	return onResult(a, "message_end", handler)
}

func (a *api) OnToolExecutionStart(handler func(context.Context, extension.ToolExecutionStartEvent) error) func() {
	return onEvent(a, "tool_execution_start", handler)
}

func (a *api) OnToolExecutionUpdate(handler func(context.Context, extension.ToolExecutionUpdateEvent) error) func() {
	return onEvent(a, "tool_execution_update", handler)
}

func (a *api) OnToolExecutionEnd(handler func(context.Context, extension.ToolExecutionEndEvent) error) func() {
	return onEvent(a, "tool_execution_end", handler)
}

func (a *api) OnModelSelect(handler func(context.Context, extension.ModelSelectEvent) error) func() {
	return onEvent(a, "model_select", handler)
}

func (a *api) OnThinkingLevelSelect(handler func(context.Context, extension.ThinkingLevelSelectEvent) error) func() {
	return onEvent(a, "thinking_level_select", handler)
}

func (a *api) OnToolCall(handler func(ctx context.Context, evt extension.ToolCallEvent) (extension.ToolCallEventResult, error)) func() {
	return onResult(a, "tool_call", handler)
}

func (a *api) OnToolResult(handler func(ctx context.Context, evt extension.ToolResultEvent) (extension.ToolResultEventResult, error)) func() {
	return onResult(a, "tool_result", handler)
}

func (a *api) OnUserBash(handler func(ctx context.Context, evt extension.UserBashEvent) (extension.UserBashEventResult, error)) func() {
	return onResult(a, "user_bash", handler)
}

// OnInput registers a handler whose result is the InputEventResult the runner reads as it is.
func (a *api) OnInput(handler func(ctx context.Context, evt extension.InputEvent) (extension.InputEventResult, error)) func() {
	return a.on("input", func(args ...any) (any, error) {
		evt, ctx, _, err := handlerEvent[extension.InputEvent]("input", args)
		if err != nil {
			return nil, err
		}
		return handler(ctx, evt)
	})
}
