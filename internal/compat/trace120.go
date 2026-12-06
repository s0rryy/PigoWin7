package compat

import (
	"bytes"
	"io"
	"runtime/trace"
	"sync"
	"time"
)

// FlightRecorderConfig mirrors runtime/trace.FlightRecorderConfig from Go
// 1.25. The Go 1.20 shim records the whole trace instead of a rolling window,
// so MinAge and MaxBytes are accepted but not enforced.
type FlightRecorderConfig struct {
	MinAge   time.Duration
	MaxBytes int64
}

// FlightRecorder mirrors runtime/trace.FlightRecorder from Go 1.25.
type FlightRecorder struct {
	mu      sync.Mutex
	writer  lockedBuffer
	running bool
}

type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) writeTo(w io.Writer) (int64, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	n, err := w.Write(b.buf.Bytes())
	return int64(n), err
}

// NewFlightRecorder is trace.NewFlightRecorder from Go 1.25.
func NewFlightRecorder(FlightRecorderConfig) *FlightRecorder {
	return &FlightRecorder{}
}

// Start begins recording. Go 1.20 has one process-wide trace session, so it
// fails if another trace is already running.
func (r *FlightRecorder) Start() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.running {
		return nil
	}
	if err := trace.Start(&r.writer); err != nil {
		return err
	}
	r.running = true
	return nil
}

// Stop stops recording.
func (r *FlightRecorder) Stop() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.running {
		trace.Stop()
		r.running = false
	}
}

// WriteTo writes the trace recorded so far. Unlike the Go 1.25 recorder this
// does not keep a rolling window and does not clear what was written.
func (r *FlightRecorder) WriteTo(w io.Writer) (int64, error) {
	return r.writer.writeTo(w)
}
