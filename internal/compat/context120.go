package compat

import (
	"context"
	"time"
)

type withoutCancel struct {
	context.Context
}

func (withoutCancel) Deadline() (time.Time, bool) { return time.Time{}, false }
func (withoutCancel) Done() <-chan struct{}       { return nil }
func (withoutCancel) Err() error                  { return nil }

// WithoutCancel is context.WithoutCancel from Go 1.21: it returns a context
// that carries the parent's values but is never canceled.
func WithoutCancel(parent context.Context) context.Context {
	if parent == nil {
		panic("cannot create context from nil parent")
	}
	return withoutCancel{Context: parent}
}

// WithTimeoutCause is context.WithTimeoutCause from Go 1.21.
func WithTimeoutCause(parent context.Context, timeout time.Duration, cause error) (context.Context, context.CancelFunc) {
	return WithDeadlineCause(parent, time.Now().Add(timeout), cause)
}

// WithDeadlineCause is context.WithDeadlineCause from Go 1.21. Go 1.20 has a
// cancel cause but no deadline cause, so a timer sets the cause at the
// deadline; a parent that cancels first keeps its own cause.
func WithDeadlineCause(parent context.Context, d time.Time, cause error) (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancelCause(parent)
	timer := time.AfterFunc(time.Until(d), func() { cancel(cause) })
	return ctx, func() {
		timer.Stop()
		cancel(context.Canceled)
	}
}
