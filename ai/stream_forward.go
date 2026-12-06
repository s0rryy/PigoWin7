package ai

import "context"

// forwardEvents is lazy.ts forwardStream's `for await (const event of inner) outer.push(event)` followed by `outer.end(await inner.result())`, run inside turn: it pushes every event of source through push and returns source's result, or the first push failure.
//
// Every await of the loop resumes turn by one queued reaction. Here that reaction runs the loop body itself, the push and the next iterator step, at the queue position the resuming reaction holds, so a forwarded event costs the same reactions without handing execution to turn's goroutine and back. turn parks once and resumes at the reaction that ends the loop: the one that resolves the result await, or the one whose push failed.
func forwardEvents(turn *continuationTurn, ctx context.Context, source *AssistantMessageEventStream, push func(AssistantMessageEvent) error) (*AssistantMessage, error) {
	// Go 1.20 port: forward synchronously from source's queue and waiters.
	var failure error
	source.ObservePublishedEvents(ctx)(func(_ *StreamObservation, event AssistantMessageEvent) bool {
		if err := push(event); err != nil {
			failure = err
			return false
		}
		return true
	})
	if failure != nil {
		return nil, failure
	}
	result, _ := source.ResultContext(context.Background())
	return result, nil
}
