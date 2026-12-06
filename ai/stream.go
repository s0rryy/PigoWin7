package ai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	sdkjson "github.com/MichaelKinsy/PiG/extensions/sdk/json"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/goroutineid"
	"github.com/MichaelKinsy/PiG/internal/jsloop"
	"github.com/MichaelKinsy/PiG/internal/jsonwire"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/sortx"
	"github.com/MichaelKinsy/PiG/internal/stackprime"
	"github.com/MichaelKinsy/PiG/internal/stdlib/cmp"
	port120iter "github.com/MichaelKinsy/PiG/internal/stdlib/iter"
	"github.com/MichaelKinsy/PiG/internal/stdlib/maps"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"io"
	"math"
	"net"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
	"unsafe"
)

// bodyReadiness is the transport side of the readiness bridge. It reports whether a body read completes in the current turn or becomes an external completion, using only what the transport knows: bytes its own buffer already holds are ready; a read that must wait for the network is pending. No sleep, goroutine schedule, or channel length decides it.
type bodyReadiness interface {
	// begin starts the only outstanding read. When the transport already holds the result, begin returns it with ready true. Otherwise begin returns ready false and calls deliver exactly once, from any goroutine, when the read finishes.
	begin(deliver func(bodyReadSignal)) (result bodyReadSignal, ready bool)
	// Close abandons the body and joins every goroutine the readiness source owns.
	Close() error
}

// bodyReadSize is the most one body read asks for.
const bodyReadSize = bufio.MaxScanTokenSize

var bodyReadBuffers = sync.Pool{New: func() any {
	buffer := make([]byte, bodyReadSize)
	return &buffer
}}

// bodyReadBuffer is the buffer of one body's reads: taken from the pool at its first read and returned when the body fails, ends or closes, so
// a collection between two reads of a stream does not cost the next read a new buffer, and back-to-back responses share one. A body has one
// read outstanding at a time, so its reads share it.
type bodyReadBuffer struct {
	buffer *[]byte
}

// read reads once into the buffer and returns a copy of the bytes read, so a chunk the stream queues costs its own length rather than the read
// size. A read that fails or ends the body returns the buffer to the pool.
func (buffer *bodyReadBuffer) read(body io.Reader) ([]byte, error) {
	if buffer.buffer == nil {
		buffer.buffer = bodyReadBuffers.Get().(*[]byte)
	}
	count, err := body.Read(*buffer.buffer)
	data := []byte{}
	if count > 0 {
		data = bytes.Clone((*buffer.buffer)[:count])
	}
	if err != nil {
		buffer.release()
	}
	return data, err
}

// release returns the buffer to the pool once no read can use it.
func (buffer *bodyReadBuffer) release() {
	if buffer.buffer != nil {
		//perf:ok fixed-size pool: every buffer is bodyReadSize and Read never grows it, so a Put cannot retain a larger one
		bodyReadBuffers.Put(buffer.buffer)
		buffer.buffer = nil
	}
}

// observedBodyReadiness reads an HTTP/1 response body. Each read runs in a coroutine that the caller resumes: a read that the transport's buffers serve completes in the caller's turn with no goroutine hand-off. The connection announces a network wait through bodyReadOwner before it blocks; the announcement suspends the read there and returns pending to the caller, and waitBody, the one goroutine the source owns, resumes the read, blocks for the network and delivers the result.
type observedBodyReadiness struct {
	body   *observedResponseBody
	read   bodyReadOperation
	buffer bodyReadBuffer
	// next resumes the read coroutine: it starts a read, or finishes one suspended at its network wait. Calls never overlap: the caller resumes a read only when none is outstanding, and waitBody resumes only the one handed to it.
	next func() (bodyReadSignal, bool)
	stop func()
	// waits hands a read suspended at its network wait to waitBody with its delivery. Only one read is outstanding, so a send never blocks.
	waits  chan func(bodyReadSignal)
	joined chan struct{}
	// release, when set, closes the body in place of body.Close: a reader whose request owns the body's close.
	release func()
	close   sync.Once
	err     error
}

func newObservedBodyReadiness(body *observedResponseBody) *observedBodyReadiness {
	readiness := &observedBodyReadiness{body: body, waits: make(chan func(bodyReadSignal), 1), joined: make(chan struct{})}
	readiness.next, readiness.stop = pull(readiness.reads)
	//portlint:allow golifetime waitBody ends when Close closes waits, and Close waits on joined
	go readiness.waitBody()
	return readiness
}

// reads is the read coroutine. It yields each read's result, and a pending signal when the connection announces that the read waits for the network. A body that failed or ended is not read again: the transport may already serve another request on the connection, whose reads must not reach this body's owner.
//
//perf:hot
func (readiness *observedBodyReadiness) reads(yield func(bodyReadSignal) bool) {
	readiness.read.yield = yield
	readiness.read.owner = goroutineid.Token()
	// The coroutine ends when Close stops it, after waitBody delivered any read that was waiting; no read runs after it.
	defer readiness.buffer.release()
	var failed error
	for {
		signal := bodyReadSignal{err: failed}
		if failed == nil {
			readiness.read.announced.Store(false)
			readiness.body.begin(&readiness.read)
			signal.data, signal.err = readiness.buffer.read(readiness.body)
			readiness.body.clear(&readiness.read)
			failed = signal.err
		}
		if !yield(signal) {
			return
		}
	}
}

// waitBody finishes each read that waits for the network and delivers it. A delivery may drain the executor's jobs on this goroutine, and a job may start the next read: that read runs in the coroutine, and if it waits too it is queued on waits for this loop.
func (readiness *observedBodyReadiness) waitBody() {
	//portlint:allow doubleclose only waitBody closes joined, once, when it returns
	defer close(readiness.joined)
	for deliver := range readiness.waits {
		signal, _ := readiness.next()
		deliver(signal)
	}
}

//perf:hot
func (readiness *observedBodyReadiness) begin(deliver func(bodyReadSignal)) (bodyReadSignal, bool) {
	signal, ok := readiness.next()
	if !ok {
		return bodyReadSignal{err: net.ErrClosed}, true
	}
	if !signal.pending {
		return signal, true
	}
	//perf:ok one hand-off per network read that must wait (pending); buffered reads return above without a hop
	readiness.waits <- deliver
	return bodyReadSignal{}, false
}

// Close closes the body, which fails a read blocked on the network, joins waitBody after it delivers that read, and ends the coroutine.
func (readiness *observedBodyReadiness) Close() error {
	readiness.close.Do(func() {
		if readiness.release != nil {
			readiness.release()
		} else {
			readiness.err = readiness.body.Close()
		}
		close(readiness.waits)
		<-readiness.joined
		readiness.stop()
	})
	return readiness.err
}

// opaqueBodyReadiness reads a body that cannot report its buffer state, such as an HTTP/2 stream or a caller-supplied fetch body. Every read is an external completion, as it is for a network body in Node.
type opaqueBodyReadiness struct {
	body    io.ReadCloser
	buffer  bodyReadBuffer
	readers sync.WaitGroup
	close   sync.Once
	err     error
}

func newOpaqueBodyReadiness(body io.ReadCloser) *opaqueBodyReadiness {
	return &opaqueBodyReadiness{body: body}
}

func (readiness *opaqueBodyReadiness) begin(deliver func(bodyReadSignal)) (bodyReadSignal, bool) {
	compat.Go(&readiness.readers, func() {
		data, err := readiness.buffer.read(readiness.body)
		deliver(bodyReadSignal{data: data, err: err})
	})
	return bodyReadSignal{}, false
}

func (readiness *opaqueBodyReadiness) Close() error {
	readiness.close.Do(func() {
		readiness.err = readiness.body.Close()
		readiness.readers.Wait()
		readiness.buffer.release()
	})
	return readiness.err
}

// bodyStream drives a Web ReadableStream from a bodyReadiness source. The stream models undici's response body, whose chunks Node enqueues when socket data arrives.
type bodyStream struct {
	ctx       context.Context
	executor  *continuationExecutor
	readiness bodyReadiness
	stream    *webReadableStream
	reading   bool
	// onCancel runs when the consumer cancels the stream, before the readiness source closes.
	onCancel func()
	started  bool
	// firstReadRounds delays the first buffered chunk by that many reactions.
	firstReadRounds int
	// hops delays every settlement by the reactions a consumer's reader.read() spends behind undici's byte stream; zero for bodies read through values().
	hops bodyReadHops
	// afterData records that the last chunk with bytes waited for the transport.
	afterData bool
	// deliver and settle are deliverPending and settlePending, bound once so that a read allocates no closure for its completion.
	deliver func(bodyReadSignal)
	settle  func()
	// pendingResult carries a read that waited for the network from deliverPending to its external reaction. Only one read is outstanding.
	pendingResult bodyReadSignal
}

// bodyReadHops counts the promise reactions between a byte source's readiness and the settlement of the reader.read() promise the consumer awaits. The values depend on how the data reached the stream, not on the consumer.
type bodyReadHops struct {
	// buffered applies to a read whose bytes were already available when the read was issued.
	buffered int
	// data applies to a read that was pending until the transport delivered bytes.
	data int
	// end applies to the end of the body after a buffered read, and endAfterData after a read that waited for the transport.
	end, endAfterData int
}

// settleAfterHops runs settle after hops promise reactions, each queued behind the reactions already ready; zero runs it now.
func settleAfterHops(executor *continuationExecutor, hops int, settle func()) {
	if hops <= 0 {
		settle()
		return
	}
	executor.post(func() { settleAfterHops(executor, hops-1, settle) })
}

func (source *bodyStream) endHops() int {
	if source.afterData {
		return source.hops.endAfterData
	}
	return source.hops.end
}

// newBodyStream returns a byte stream whose pull algorithm reads the source. A chunk the transport already holds is enqueued inside the pull, so the waiting read request settles in the current turn. Every other completion, and every end of stream, is an external reaction, because Node delivers end-of-stream and network bytes from separate macrotasks even when the final bytes were buffered with the last chunk.
func newBodyStream(ctx context.Context, executor *continuationExecutor, readiness bodyReadiness, onCancel func()) *webReadableStream {
	return newBodyStreamWithFirstRead(ctx, executor, readiness, onCancel, 0)
}

// newBodyStreamWithFirstRead is newBodyStream for a body whose first buffered chunk reaches the waiting read firstReadRounds reactions later than a plain ReadableStream's.
func newBodyStreamWithFirstRead(ctx context.Context, executor *continuationExecutor, readiness bodyReadiness, onCancel func(), firstReadRounds int) *webReadableStream {
	return newBodyStreamWithHops(ctx, executor, readiness, onCancel, firstReadRounds, bodyReadHops{})
}

// newBodyStreamWithHops is newBodyStreamWithFirstRead whose settlements trail the source by hops reactions.
func newBodyStreamWithHops(ctx context.Context, executor *continuationExecutor, readiness bodyReadiness, onCancel func(), firstReadRounds int, hops bodyReadHops) *webReadableStream {
	source := &bodyStream{ctx: ctx, executor: executor, readiness: readiness, onCancel: onCancel, firstReadRounds: firstReadRounds, hops: hops}
	source.deliver, source.settle = source.deliverPending, source.settlePending
	source.stream = newWebReadableStream(executor, false)
	source.stream.pull = source.pull
	source.stream.cancelSource = source.cancel
	return source.stream
}

// deliverPending completes a read that waited for the network: the readiness source calls it from its own goroutine, and the result reaches the stream as an external reaction.
func (source *bodyStream) deliverPending(result bodyReadSignal) {
	source.pendingResult = result
	source.executor.postExternal(source.settle)
}

func (source *bodyStream) settlePending() {
	result := source.pendingResult
	source.pendingResult = bodyReadSignal{}
	hops := source.hops.data
	if len(result.data) == 0 && result.err != nil {
		hops = source.endHops()
	}
	if hops <= 0 {
		source.apply(result, true)
		return
	}
	settleAfterHops(source.executor, hops, func() { source.apply(result, true) })
}

func (source *bodyStream) pull() {
	if source.reading {
		return
	}
	if source.ctx.Err() != nil {
		source.stream.errorController(context.Canceled)
		return
	}
	source.reading = true
	first := !source.started
	source.started = true
	result, ready := source.readiness.begin(source.deliver)
	if !ready {
		return
	}
	if len(result.data) == 0 && errors.Is(result.err, io.EOF) {
		source.executor.postExternal(func() {
			settleAfterHops(source.executor, source.endHops(), func() { source.apply(result, false) })
		})
		return
	}
	if first && len(result.data) > 0 && source.firstReadRounds > 0 {
		postAfter(source.executor, source.firstReadRounds, func() { source.apply(result, false) })
		return
	}
	if len(result.data) > 0 && source.hops.buffered > 0 {
		settleAfterHops(source.executor, source.hops.buffered, func() { source.apply(result, false) })
		return
	}
	source.apply(result, false)
}

// apply delivers one completed read to the stream. A read that waited for the network and finished after cancellation reports the cancellation instead of its result.
func (source *bodyStream) apply(result bodyReadSignal, waited bool) {
	source.reading = false
	// An abort keeps the transport's own rejection when it already carries the cancellation (undici's "This operation was aborted").
	if waited && source.ctx.Err() != nil && !errors.Is(result.err, context.Canceled) {
		result = bodyReadSignal{err: context.Canceled}
	}
	if len(result.data) > 0 {
		source.afterData = waited
		source.stream.enqueue(result.data)
		if result.err != nil {
			// The terminal event is still to come; no further read may start before it.
			source.reading = true
			source.executor.postExternal(func() {
				settleAfterHops(source.executor, source.endHops(), func() { source.finish(result.err) })
			})
		}
		return
	}
	source.finish(result.err)
}

func (source *bodyStream) finish(err error) {
	source.reading = false
	if errors.Is(err, io.EOF) {
		source.stream.closeController()
		return
	}
	source.stream.errorController(err)
}

func (source *bodyStream) cancel(error) *jsPromise[struct{}] {
	if source.onCancel != nil {
		source.onCancel()
	}
	_ = source.readiness.Close()
	return nil
}

type continuationExecutorKey struct{}
type continuationTurnKey struct{}

func withContinuationExecutor(ctx context.Context) (context.Context, *continuationExecutor) {
	if executor, ok := ctx.Value(continuationExecutorKey{}).(*continuationExecutor); ok {
		return ctx, executor
	}
	executor := &continuationExecutor{turns: jsloop.TurnsFrom(ctx)}
	return context.WithValue(ctx, continuationExecutorKey{}, executor), executor
}

// continuationExecutor orders promise reactions. A turn owns execution until it awaits or returns; posting a reaction never interrupts the current turn.
//
// Exactly one body runs at a time. A turn started by run is a coroutine: whichever goroutine serves the executor resumes it, so handing execution from one turn to another is a coroutine switch instead of a goroutine wake. A goroutine serves the executor only while it waits in run, runDirect or an await for its own turn, the times it would otherwise sleep; any other goroutine that posts a reaction drains plain reactions and wakes a serving goroutine for a coroutine turn.
type continuationExecutor struct {
	mu          sync.Mutex
	ready       continuationQueue
	ticks       continuationQueue
	tickPhase   bool
	external    continuationQueue
	watchers    []*continuationWatcher
	draining    bool
	active      *continuationTurn
	observation *StreamObservation
	// drainer is the turn whose home goroutine runs the current drain, which may then resume coroutine turns itself; nil when the drain runs on a goroutine that has other work.
	drainer *continuationTurn
	// drains counts ended drains; a drain whose count moved under it was ended in place by a turn it resumed (settle).
	drains uint64
	// frameless is the turn whose body holds the drain in progress, which has no loop on any stack: a body that its pause's drain resumed in place (settle) holds execution, and the goroutine that drives it goes on with that drain when the body next pauses or returns (advance), as the drain that would have resumed it would. Only that body's driver may do so: another turn's driver that takes the lock only after its own body switched back to it finds the drain here, but it is not its drain to run, and the body that holds it is running or settling beside it.
	frameless *continuationTurn
	// settling is set while a pausing turn runs the drain on its own stack (settle): its driver is awake and resumes the coroutines granted meanwhile.
	settling bool
	// drivers are the turns whose home goroutines sleep in serve, most recent last.
	drivers []*continuationTurn
	// arriving counts the turns whose goroutines will serve without a wake-up (arrive); a coroutine turn granted by a goroutine that cannot resume it waits for one of them instead of waking a sleeping one.
	arriving int
	// turns is told of each I/O completion, which is a turn of Pi's event loop: the timer callbacks an extension queued run then (jsloop.Turns). Nil when the run's owner holds none.
	turns *jsloop.Turns
	// trace observes scheduling boundaries in tests; production leaves it nil.
	trace *executorTrace
	// switchEveryPause makes every coroutine pause switch to its driver instead of settling on its own stack (settle); tests compare the two. Production leaves it false.
	switchEveryPause bool
}

// executorTrace reports the executor's macrotask boundaries and each pushed stream event.
type executorTrace struct {
	// external runs before each external completion, the analogue of one Node event-loop macrotask.
	external func()
	// idle runs when a drain ends with no reaction ready and no turn holding execution.
	idle func()
	// push runs before a stream event is queued.
	push func(*AssistantMessageEventStream, AssistantMessageEvent)
	// microtask runs before each ready reaction, the analogue of one Node microtask job.
	microtask func()
	// pause runs when a coroutine body switches to its driver, which a Pi program does not observe. The body has released execution, so other turns may run meanwhile.
	pause func()
	// afterReaction runs after each reaction a drain (settling false) or a pausing turn on its own stack (settling true) ran, with the lock released: the window in which another goroutine may take the executor's lock.
	afterReaction func(settling bool)
}

type continuationTurn struct {
	executor *continuationExecutor
	// The fields below up to unlessMet are guarded by executor.mu.
	state turnState
	// granted records a grant the granting drain could not resume itself: the body is not provided yet, runs a detached segment, is direct, or is a coroutine no serving goroutine resumed yet (needsDriver). The turn is the executor's active turn until its body consumes the grant.
	granted     bool
	needsDriver bool
	hasBody     bool
	// coroutine is set for a body started by run; a direct body (runDirect) runs on the goroutine that provided it.
	coroutine bool
	claimed   bool
	abandoned bool
	// parked is set while the turn's home goroutine sleeps in serve; wake rouses it.
	parked bool
	wake   chan struct{}
	// arriving is set from arrive until the body next suspends or returns.
	arriving bool
	// producer is the observation of a provider response turn, set while that turn runs its body. A host callback the provider invokes (an onResponse hook reaching an extension) awaits through it.
	producer *StreamObservation
	// owed counts the awaits of an already resolved promise a suspended body still has to make before it resumes: its grant makes them (awaitResolvedThen).
	owed int
	// unless is the check a suspended body runs after its owed awaits, which its grant runs at the body's place (checkLocked); unlessMet is its answer.
	unless    func() bool
	unlessMet bool

	// deferred counts the awaits of an already resolved promise the body owes (deferResolved); only the body reads and writes it.
	deferred int

	// The coroutine of a turn started by run. next and stop are called by one goroutine at a time under the state machine; yield only by the body.
	next  func() (turnStep, bool)
	stop  func()
	yield func(turnStep) bool
	// driver is the turn whose home goroutine resumed the body last (advance): written before each resume, read only by the body.
	driver *continuationTurn
	// panicked is a panic the coroutine body raised, rethrown on the turn's home goroutine.
	panicked any
}

// turnState is where a turn's body is.
type turnState uint8

const (
	// turnWaiting: the body has not started, or it is suspended until a grant resumes it.
	turnWaiting turnState = iota
	// turnRunning: a goroutine runs the body, holding execution or in a detached segment.
	turnRunning
	// turnDetached: the coroutine body released execution to keep running outside the executor, and its home goroutine has to run that segment.
	turnDetached
	// turnDone: the body returned.
	turnDone
)

// turnStep is what a coroutine body hands its driver when it stops running.
type turnStep uint8

const (
	// stepSuspend: the body awaits; a grant resumes it.
	stepSuspend turnStep = iota
	// stepDetach: the body released execution and continues outside the executor.
	stepDetach
)

// turnStopped unwinds a suspended coroutine body that is stopped instead of resumed.
type turnStopped struct{}

type continuationPromise[T any] struct {
	executor *continuationExecutor
	resolved bool
	value    T
	then     []continuationThen[T]
	// firstThen holds the first reaction, so a promise with one reaction allocates no list.
	firstThen [1]continuationThen[T]
}

// continuationThen is one reaction to a promise: reaction receives the value, or, when grant is set, the promise's resolution resumes that turn.
type continuationThen[T any] struct {
	reaction func(T)
	grant    *continuationTurn
}

// continuationReactor runs a promise reaction with the promise's value.
type continuationReactor interface {
	react(reaction any)
}

// continuationJob is one queued reaction: fn, a turn to resume, an observation whose turn takes execution back, or a promise reaction (a func(T) of promise) that receives the promise's value. A job is a value, so queuing one of the latter three allocates no closure.
type continuationJob struct {
	fn       func()
	grant    *continuationTurn
	acquire  *StreamObservation
	promise  continuationReactor
	reaction any
}

func (job continuationJob) run() {
	switch {
	case job.fn != nil:
		job.fn()
	case job.grant != nil:
		job.grant.grant()
	case job.acquire != nil:
		job.acquire.acquire()
	default:
		job.promise.react(job.reaction)
	}
}

// continuationQueue is a FIFO of jobs that reuses its storage once drained, so a queue that empties and refills does not allocate.
type continuationQueue struct {
	items []continuationJob
	head  int
}

func (queue *continuationQueue) push(job continuationJob) {
	if queue.head > 0 && len(queue.items) == cap(queue.items) {
		kept := copy(queue.items, queue.items[queue.head:])
		compat.Clear(queue.items[kept:])
		queue.items, queue.head = queue.items[:kept], 0
	}
	queue.items = append(queue.items, job)
}

func (queue *continuationQueue) len() int { return len(queue.items) - queue.head }

func (queue *continuationQueue) pop() continuationJob {
	job := queue.items[queue.head]
	queue.items[queue.head] = continuationJob{}
	queue.head++
	if queue.head == len(queue.items) {
		queue.items, queue.head = queue.items[:0], 0
	}
	return job
}

func (queue *continuationQueue) peek() continuationJob { return queue.items[queue.head] }

func (executor *continuationExecutor) post(reaction func()) {
	if drain := executor.postDeferred(reaction); drain != nil {
		drain()
	}
}

func (executor *continuationExecutor) postDeferred(reaction func()) func() {
	return executor.queueDeferred(&executor.ready, continuationJob{fn: reaction})
}

// postTickDeferred queues a process.nextTick callback: it runs after every ready reaction and before any I/O completion.
func (executor *continuationExecutor) postTickDeferred(reaction func()) func() {
	return executor.queueDeferred(&executor.ticks, continuationJob{fn: reaction})
}

// queueDeferred queues job on queue, one of the executor's, and returns the drain the caller runs once it released its own locks, or nil.
func (executor *continuationExecutor) queueDeferred(queue *continuationQueue, job continuationJob) func() {
	executor.mu.Lock()
	queue.push(job)
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		return executor.drain
	}
	return nil
}

func (executor *continuationExecutor) postExternal(reaction func()) {
	executor.mu.Lock()
	executor.external.push(continuationJob{fn: reaction})
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
}

func (executor *continuationExecutor) startDrainLocked() bool {
	if executor.draining || executor.active != nil || executor.idleLocked() {
		return false
	}
	executor.draining = true
	return true
}

func (executor *continuationExecutor) idleLocked() bool {
	return executor.ready.len() == 0 && executor.ticks.len() == 0 && executor.external.len() == 0
}

// popLocked takes the next reaction in Node's order: after an I/O completion its process.nextTick callbacks run first, then every ready promise reaction; microtasks run to exhaustion before the tick queue runs again, and I/O completions come last (lib/internal/process/task_queues.js processTicksAndRejections). external reports an I/O completion, which starts a new event-loop macrotask.
func (executor *continuationExecutor) popLocked() (reaction continuationJob, kind reactionKind) {
	if executor.tickPhase {
		if executor.ticks.len() != 0 {
			return executor.ticks.pop(), reactionTick
		}
		executor.tickPhase = false
	}
	switch {
	case executor.ready.len() != 0:
		return executor.ready.pop(), reactionMicrotask
	case executor.ticks.len() != 0:
		executor.tickPhase = true
		return executor.ticks.pop(), reactionTick
	default:
		executor.tickPhase = true
		return executor.external.pop(), reactionExternal
	}
}

// peekLocked is the reaction popLocked would take next, without taking it. Some queue must hold one.
func (executor *continuationExecutor) peekLocked() continuationJob {
	switch {
	case executor.tickPhase && executor.ticks.len() != 0, executor.ready.len() == 0 && executor.ticks.len() != 0:
		return executor.ticks.peek()
	case executor.ready.len() != 0:
		return executor.ready.peek()
	default:
		return executor.external.peek()
	}
}

// reactionKind tells the trace which queue a reaction came from.
type reactionKind uint8

const (
	reactionMicrotask reactionKind = iota
	reactionTick
	reactionExternal
)

// continuationWatcher runs fire as a ready reaction once its context is done.
type continuationWatcher struct {
	ctx  context.Context
	fire func()
}

// watch arms fire for ctx's cancellation. A JavaScript abort() takes effect in the job that calls it, and a Go cancel func has no hook, so the executor polls the armed contexts at every reaction boundary: the effect is queued as soon as the turn that canceled releases execution, ahead of any external completion. The returned func disarms the watcher.
func (executor *continuationExecutor) watch(ctx context.Context, fire func()) (disarm func()) {
	watcher := &continuationWatcher{ctx: ctx, fire: fire}
	executor.mu.Lock()
	executor.watchers = append(executor.watchers, watcher)
	executor.mu.Unlock()
	return func() {
		executor.mu.Lock()
		if index := slices.Index(executor.watchers, watcher); index >= 0 {
			executor.watchers = slices.Delete(executor.watchers, index, index+1)
		}
		executor.mu.Unlock()
	}
}

// pollWatchersLocked queues the reaction of every armed watcher whose context is done, in arming order.
func (executor *continuationExecutor) pollWatchersLocked() {
	for index := 0; index < len(executor.watchers); {
		watcher := executor.watchers[index]
		if watcher.ctx.Err() == nil {
			index++
			continue
		}
		executor.ready.push(continuationJob{fn: watcher.fire})
		executor.watchers = slices.Delete(executor.watchers, index, index+1)
	}
}

// drain runs reactions until execution is owned or nothing is ready. A grant reaction it runs resumes a coroutine turn in place when the drain runs on a serving goroutine (executor.drainer). A turn it resumes may end it from the turn's own stack (settle): the drain then returns without touching the executor.
func (executor *continuationExecutor) drain() {
	executor.mu.Lock()
	executor.drainLocked()
}

// drainLocked is drain, called with the lock held; it returns with the lock released.
func (executor *continuationExecutor) drainLocked() {
	drains := executor.drains
	for {
		if executor.drains != drains {
			executor.mu.Unlock()
			return
		}
		executor.pollWatchersLocked()
		if executor.active != nil || executor.idleLocked() {
			idle := executor.endDrainLocked()
			executor.mu.Unlock()
			if idle != nil {
				idle()
			}
			return
		}
		reaction, kind := executor.popLocked()
		trace := executor.trace
		executor.mu.Unlock()
		executor.traceReaction(trace, kind)
		reaction.run()
		if trace != nil && trace.afterReaction != nil {
			trace.afterReaction(false)
		}
		executor.mu.Lock()
	}
}

// endDrainLocked records that the running drain ended, and returns the trace's idle hook to run once the lock is released when it ended with nothing ready and no turn holding execution.
func (executor *continuationExecutor) endDrainLocked() (idle func()) {
	executor.draining = false
	executor.drainer = nil
	executor.frameless = nil
	executor.drains++
	if executor.active == nil && executor.idleLocked() && executor.trace != nil {
		return executor.trace.idle
	}
	return nil
}

// traceReaction reports a reaction of kind to the trace before it runs.
func (executor *continuationExecutor) traceReaction(trace *executorTrace, kind reactionKind) {
	if kind == reactionExternal {
		executor.turns.Turn()
	}
	if trace == nil {
		return
	}
	if kind == reactionExternal && trace.external != nil {
		trace.external()
	}
	if kind == reactionMicrotask && trace.microtask != nil {
		trace.microtask()
	}
}

func (executor *continuationExecutor) newTurn() *continuationTurn {
	turn := executor.newDeferredTurn()
	turn.resume()
	return turn
}

// newDeferredTurn creates a turn whose owner grants it from its own promise reaction.
func (executor *continuationExecutor) newDeferredTurn() *continuationTurn {
	return &continuationTurn{executor: executor}
}

func (executor *continuationExecutor) run(body func(*continuationTurn)) {
	executor.newTurn().run(body)
}

// run runs body as a coroutine turn and returns when it has returned, or at once when the turn was abandoned before it ran. Any serving goroutine resumes the body at its grants; the calling goroutine serves the executor meanwhile and runs the body's detached segments. A panic in body is rethrown here.
func (turn *continuationTurn) run(body func(*continuationTurn)) {
	// Go 1.20 port: turns run synchronously, without iter.Pull coroutines.
	body(turn)
	return
	executor := turn.executor
	next, stop := pull(func(yield func(turnStep) bool) {
		turn.yield = yield
		stackprime.Prime()
		defer func() {
			if recovered := recover(); recovered != nil {
				if _, stopped := recovered.(turnStopped); !stopped {
					turn.panicked = recovered
				}
			}
		}()
		body(turn)
		turn.settleDeferred()
	})
	executor.mu.Lock()
	if turn.abandoned {
		executor.mu.Unlock()
		stop()
		return
	}
	turn.next, turn.stop, turn.hasBody, turn.coroutine = next, stop, true, true
	if turn.granted {
		turn.granted, turn.needsDriver = false, true
	}
	executor.mu.Unlock()
	for {
		executor.serve(turn)
		executor.mu.Lock()
		state := turn.state
		executor.mu.Unlock()
		switch state {
		case turnDone:
			// The body's return released execution; drain what it left, as a goroutine with work of its own.
			executor.mu.Lock()
			drain := executor.startDrainLocked()
			executor.mu.Unlock()
			if drain {
				executor.drain()
			}
			if turn.panicked != nil {
				panic(turn.panicked)
			}
			return
		case turnRunning:
			// serve handed back the body's detached segment.
			executor.advance(turn, turn)
		default:
			// Abandoned before the body started.
			stop()
			return
		}
	}
}

// runDirect runs body on the calling goroutine once the turn is granted, for a caller that runs one short callback after another and must not pay a coroutine per callback. Its awaits serve the executor until the turn is granted again.
func (turn *continuationTurn) runDirect(body func(*continuationTurn)) {
	// Go 1.20 port: turns run synchronously.
	body(turn)
	return
	executor := turn.executor
	executor.mu.Lock()
	if turn.abandoned {
		executor.mu.Unlock()
		return
	}
	turn.hasBody = true
	if !turn.granted {
		executor.mu.Unlock()
		executor.serve(turn)
		executor.mu.Lock()
		if turn.abandoned {
			executor.mu.Unlock()
			return
		}
	}
	turn.granted, turn.claimed, turn.state = false, true, turnRunning
	executor.mu.Unlock()
	defer turn.finishDirect()
	body(turn)
	turn.settleDeferred()
}

func (turn *continuationTurn) finishDirect() {
	executor := turn.executor
	executor.mu.Lock()
	if executor.active != turn {
		executor.mu.Unlock()
		panic("stream continuation released without ownership")
	}
	executor.active = nil
	turn.state = turnDone
	executor.departLocked(turn)
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
}

// serve lends the calling goroutine, the home of self, to the executor until self needs it: a direct self holds execution again, a coroutine self has a detached segment to run or has returned, or self was abandoned before it ran. Meanwhile the goroutine drains reactions and resumes coroutine turns, so execution passes between turns without waking another goroutine, and it sleeps when there is nothing to run.
func (executor *continuationExecutor) serve(self *continuationTurn) {
	executor.mu.Lock()
	for {
		switch {
		case self.state == turnDone, self.abandoned && !self.claimed, !self.coroutine && self.granted:
			executor.mu.Unlock()
			return
		case executor.active == nil && !executor.draining && !executor.idleLocked():
			executor.draining, executor.drainer = true, self
			executor.mu.Unlock()
			executor.drain()
		case executor.active != nil && executor.active.needsDriver:
			turn := executor.active
			turn.needsDriver, turn.granted, turn.claimed, turn.state = false, false, true, turnRunning
			executor.mu.Unlock()
			executor.advance(turn, self)
		case self.state == turnDetached:
			// The executor ran what the release let run; now the segment.
			self.state = turnRunning
			executor.mu.Unlock()
			return
		default:
			if self.wake == nil {
				self.wake = make(chan struct{}, 1)
			}
			executor.departLocked(self)
			self.parked = true
			executor.drivers = append(executor.drivers, self)
			executor.mu.Unlock()
			<-self.wake
		}
		executor.mu.Lock()
	}
}

// advance resumes a coroutine turn's body on the calling goroutine, the home of self, until the body suspends, detaches or returns. turn holds execution unless it resumes a detached segment.
func (executor *continuationExecutor) advance(turn, self *continuationTurn) {
	turn.driver = self
	for {
		step, more := turn.next()
		executor.mu.Lock()
		if more && step == stepSuspend && turn.granted {
			// A detached segment suspended after its grant already ran: it holds execution and goes on.
			turn.granted = false
			executor.departLocked(turn)
			executor.mu.Unlock()
			continue
		}
		if executor.active == turn {
			executor.active = nil
		}
		turn.granted = false
		if !more || step == stepSuspend {
			executor.departLocked(turn)
		}
		switch {
		case !more:
			turn.state = turnDone
		case step == stepSuspend:
			turn.state = turnWaiting
		default:
			turn.state = turnDetached
		}
		if turn != self && turn.state != turnWaiting {
			executor.wakeLocked(turn)
		}
		if executor.frameless == turn {
			// The body ran, in place, the drain that resumed it (settle); that drain would have run on this goroutine, under the body, and goes on now.
			executor.frameless = nil
			executor.drainLocked()
			return
		}
		executor.mu.Unlock()
		return
	}
}

// wakeLocked rouses turn's home goroutine if it sleeps in serve.
func (executor *continuationExecutor) wakeLocked(turn *continuationTurn) {
	if !turn.parked {
		return
	}
	if index := slices.Index(executor.drivers, turn); index >= 0 {
		executor.drivers = slices.Delete(executor.drivers, index, index+1)
	}
	turn.parked = false
	turn.wake <- struct{}{}
}

// wakeDriverLocked rouses the goroutine that most recently began to sleep in serve, to resume the granted coroutine turn.
func (executor *continuationExecutor) wakeDriverLocked() {
	last := len(executor.drivers) - 1
	if last < 0 {
		// Every serving goroutine is awake and checks for a coroutine to resume before it sleeps.
		return
	}
	turn := executor.drivers[last]
	executor.drivers[last] = nil
	executor.drivers = executor.drivers[:last]
	turn.parked = false
	turn.wake <- struct{}{}
}

// arrive records that turn's body, running a detached segment whose wait has ended, is about to suspend: its goroutine will serve the executor without a wake-up, so a coroutine turn granted meanwhile waits for it instead of waking a sleeping goroutine. A turn already suspended is not arriving.
func (turn *continuationTurn) arrive() {
	executor := turn.executor
	executor.mu.Lock()
	if !turn.arriving && turn.state != turnWaiting && turn.state != turnDone {
		turn.arriving = true
		executor.arriving++
	}
	executor.mu.Unlock()
}

// departLocked clears turn's arrive once its body suspends, returns or its goroutine serves.
func (executor *continuationExecutor) departLocked(turn *continuationTurn) {
	if turn.arriving {
		turn.arriving = false
		executor.arriving--
	}
}

func (turn *continuationTurn) resume() {
	executor := turn.executor
	executor.mu.Lock()
	executor.ready.push(continuationJob{grant: turn})
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
}

// grant gives turn execution. It runs as a reaction in a drain: a serving drain resumes a suspended coroutine body in place; otherwise the turn's grant waits for its body, its home goroutine, or a serving goroutine.
func (turn *continuationTurn) grant() {
	executor := turn.executor
	executor.mu.Lock()
	if turn.abandoned || turn.state == turnDone {
		executor.mu.Unlock()
		return
	}
	if executor.active != nil {
		executor.mu.Unlock()
		panic("stream continuation resumed during another turn")
	}
	for turn.owed > 0 || turn.unless != nil {
		// The body owes awaits of an already resolved promise (awaitResolvedThen) and runs no code between them but, after the last, the check it left: this resumption is the next of those awaits, behind every queued reaction or, with none queued, at once, as awaitResolved makes it.
		if turn.owed == 0 && !turn.checkLocked() {
			break
		}
		turn.owed--
		if executor.ready.len() != 0 || executor.ticks.len() != 0 {
			executor.ready.push(continuationJob{grant: turn})
			executor.mu.Unlock()
			return
		}
		executor.active = turn
		trace := executor.resumeNextLocked()
		executor.mu.Unlock()
		if trace != nil && trace.microtask != nil {
			trace.microtask()
		}
		executor.mu.Lock()
		executor.active = nil
	}
	executor.active = turn
	waiting := turn.hasBody && turn.state == turnWaiting
	switch self := executor.drainer; {
	case waiting && turn.coroutine && self != nil && self.state != turnDone:
		turn.state, turn.claimed = turnRunning, true
		executor.mu.Unlock()
		executor.advance(turn, self)
		return
	case waiting && turn.coroutine:
		turn.granted, turn.needsDriver = true, true
		if executor.arriving == 0 && !executor.settling {
			executor.wakeDriverLocked()
		}
	case waiting:
		turn.granted = true
		if turn != self {
			executor.wakeLocked(turn)
		}
	default:
		turn.granted = true
	}
	executor.mu.Unlock()
}

// checkLocked runs, at the body's place, the check the body left to run after its owed awaits (awaitResolvedThen), with the lock released and execution held as the body would hold it. It reports whether the body makes one more await, which it does unless the check holds.
func (turn *continuationTurn) checkLocked() (more bool) {
	executor := turn.executor
	check := turn.unless
	turn.unless = nil
	executor.active = turn
	executor.mu.Unlock()
	met := check()
	executor.mu.Lock()
	executor.active = nil
	turn.unlessMet = met
	if !met {
		turn.owed = 1
	}
	return !met
}

// abandon cancels a turn whose body has not started, so its place in the queue no longer holds execution. It returns false once the body runs.
func (turn *continuationTurn) abandon() bool {
	executor := turn.executor
	executor.mu.Lock()
	if turn.claimed {
		executor.mu.Unlock()
		return false
	}
	if !turn.abandoned {
		turn.abandoned = true
		executor.wakeLocked(turn)
	}
	if executor.active == turn {
		executor.active = nil
		turn.granted, turn.needsDriver = false, false
	}
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
	return true
}

// suspend gives up execution, if the turn holds it, and returns once a grant the body registered gives it back. A coroutine body first runs, on its own stack, what its driver would run before that grant (settle), and switches only when something it may not run comes first.
func (turn *continuationTurn) suspend() {
	// Go 1.20 port: a synchronous turn never releases execution.
	return
	if turn.deferred != 0 {
		// Its grant is already registered: the owed awaits would come after it.
		panic("stream continuation suspended owing deferred awaits")
	}
	if turn.coroutine {
		if turn.executor.switchEveryPause || !turn.settle(stepSuspend) {
			turn.pause(stepSuspend)
		}
		return
	}
	executor := turn.executor
	executor.mu.Lock()
	executor.departLocked(turn)
	if turn.granted {
		turn.granted = false
		executor.mu.Unlock()
		return
	}
	if executor.active == turn {
		executor.active = nil
	}
	turn.state = turnWaiting
	executor.mu.Unlock()
	executor.serve(turn)
	executor.mu.Lock()
	turn.granted, turn.state = false, turnRunning
	executor.mu.Unlock()
}

// detach gives up execution while the body goes on outside the executor; the body later suspends to take execution back. What the release lets run runs first, as a JavaScript await's caller continues only after the microtasks it queued.
func (turn *continuationTurn) detach() {
	turn.settleDeferred()
	if turn.coroutine {
		if turn.executor.switchEveryPause || !turn.settle(stepDetach) {
			turn.pause(stepDetach)
		}
		return
	}
	executor := turn.executor
	executor.mu.Lock()
	if executor.active == turn {
		executor.active = nil
	}
	turn.granted = false
	drain := executor.startDrainLocked()
	if drain {
		executor.drainer = turn
	}
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
}

// pause switches the coroutine body to its driver.
func (turn *continuationTurn) pause(step turnStep) {
	if trace := turn.executor.trace; trace != nil && trace.pause != nil {
		trace.pause()
	}
	if !turn.yield(step) {
		panic(turnStopped{})
	}
}

// settle is the drain that a pause of turn would start on its driver, run on turn's own stack for as long as the next reaction is one that stack may run (settlesInPlaceLocked): in the drain's order, with the drain's watcher polls, tick phases and trace. It reports whether the body goes on without a coroutine switch: after a suspend, one of those reactions granted turn; after a detach, the drain ended, and the home goroutine, which drives the body, would now hand it its segment. Otherwise the queue is as the drain would leave it before its next reaction, and the pause hands that reaction to the driver.
func (turn *continuationTurn) settle(step turnStep) bool {
	executor := turn.executor
	executor.mu.Lock()
	if step == stepSuspend && turn.granted {
		// A detached segment whose grant already ran holds execution and goes on, as advance would make it after the switch.
		turn.granted = false
		executor.departLocked(turn)
		executor.mu.Unlock()
		return true
	}
	holds := executor.active == turn
	if step == stepDetach && (!holds || turn.driver != turn) || !holds && (executor.active != nil || executor.draining) || holds && executor.draining && executor.drainer != turn.driver {
		// A segment runs on the home goroutine, and a drain another turn or goroutine owns is not this stack's to run. A holding turn owns the drain only when the one that resumed it runs, or ran, on this body's driver (drainer is that turn: in place, or frameless). Any other drain is live on another stack, typically the one whose grant a serving goroutine claimed, which has not yet noticed it granted: this body must neither run reactions under that flag nor write it back after the drain ended, which would leave the executor draining with no loop, so the pause hands the queue to that drain or to the driver.
		executor.mu.Unlock()
		return false
	}
	// Turn releases execution. When its driver resumed it from a drain (draining), that drain is suspended under it and goes on after the pause; otherwise the driver starts one, and that drain then resumes turn and goes on under it. No body runs on this stack meanwhile: a coroutine a reaction grants waits for the driver, which is awake (settling), so it runs where the drain would have run it.
	draining, drainer := executor.draining, executor.drainer
	if holds {
		executor.active = nil
	}
	executor.draining, executor.drainer, executor.settling = true, nil, true
	ran := false
	for {
		executor.pollWatchersLocked()
		if executor.active != nil || executor.idleLocked() {
			break
		}
		if !turn.settlesInPlaceLocked(executor.peekLocked()) {
			break
		}
		reaction, kind := executor.popLocked()
		trace := executor.trace
		executor.mu.Unlock()
		executor.traceReaction(trace, kind)
		reaction.run()
		if trace != nil && trace.afterReaction != nil {
			trace.afterReaction(true)
		}
		ran = true
		executor.mu.Lock()
		if executor.active == turn && turn.granted {
			turn.granted = false
			executor.settling = false
			if draining {
				executor.drainer = drainer
			} else {
				// The drain the driver would have started resumed turn: it goes on when the body next pauses or returns.
				executor.drainer, executor.frameless = turn.driver, turn
			}
			executor.departLocked(turn)
			executor.mu.Unlock()
			return true
		}
	}
	executor.settling = false
	ended := executor.active == nil && executor.idleLocked() || executor.active != nil && !executor.active.needsDriver
	var idle func()
	switch {
	case step == stepDetach && ended:
		// The drain ended, and the home goroutine has nothing to resume before it hands the body its segment. A drain that would not have started reports nothing.
		idle = executor.endDrainLocked()
		if !draining && !ran {
			idle = nil
		}
	case !draining && ran && (ended || executor.active != nil):
		// The drain the driver would have started ran here, and ended.
		idle = executor.endDrainLocked()
	default:
		// The suspended drain, or the one the driver starts, goes on from here.
		executor.draining, executor.drainer = draining, drainer
	}
	executor.mu.Unlock()
	if idle != nil {
		idle()
	}
	return step == stepDetach && ended
}

// settlesInPlaceLocked reports whether turn's stack may run job, which a drain of turn's pause would run next: turn's own grant or acquire, a callback, a promise reaction, an I/O completion, or a grant that resumes no other body (one more deferred await, or a deferred check, of a turn that then queues itself again behind what is still queued, or a turn whose body is not waiting). The driver runs another turn's acquire and a grant that resumes or wakes another body: that body runs next either way, and its driver hands it a coroutine or a goroutine.
func (turn *continuationTurn) settlesInPlaceLocked(job continuationJob) bool {
	switch other := job.grant; {
	case other == turn, job.acquire != nil && job.acquire.turn == turn:
		return true
	case job.acquire != nil:
		return false
	case other == nil:
		return true
	case other.owed > 0 || other.unless != nil:
		executor := turn.executor
		return executor.ready.len()+executor.ticks.len() > 1
	default:
		return other.abandoned || other.state == turnDone || !other.hasBody || other.state != turnWaiting
	}
}

func newContinuationPromise[T any](executor *continuationExecutor) *continuationPromise[T] {
	return &continuationPromise[T]{executor: executor}
}

func (promise *continuationPromise[T]) resolve(value T) {
	if drain := promise.resolveDeferred(value); drain != nil {
		drain()
	}
}

func (promise *continuationPromise[T]) resolveDeferred(value T) func() {
	executor := promise.executor
	executor.mu.Lock()
	if promise.resolved {
		executor.mu.Unlock()
		return nil
	}
	promise.resolved = true
	promise.value = value
	for _, then := range promise.then {
		executor.ready.push(promise.job(then))
	}
	compat.Clear(promise.then)
	promise.then = nil
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		return executor.drain
	}
	return nil
}

func (promise *continuationPromise[T]) onResolved(reaction func(T)) {
	promise.addThen(continuationThen[T]{reaction: reaction})
}

// onResolvedGrant resumes turn as the promise's reaction.
func (promise *continuationPromise[T]) onResolvedGrant(turn *continuationTurn) {
	promise.addThen(continuationThen[T]{grant: turn})
}

func (promise *continuationPromise[T]) addThen(then continuationThen[T]) {
	executor := promise.executor
	executor.mu.Lock()
	if !promise.resolved {
		if promise.then == nil {
			promise.then = promise.firstThen[:0]
		}
		promise.then = append(promise.then, then)
		executor.mu.Unlock()
		return
	}
	executor.ready.push(promise.job(then))
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
}

// job is the queued form of a reaction to the resolved promise.
func (promise *continuationPromise[T]) job(then continuationThen[T]) continuationJob {
	if then.grant != nil {
		return continuationJob{grant: then.grant}
	}
	return continuationJob{promise: promise, reaction: then.reaction}
}

// react runs reaction, a func(T), with the value the promise resolved with. The value is set before any job of the promise is queued and never changes.
func (promise *continuationPromise[T]) react(reaction any) {
	reaction.(func(T))(promise.value)
}

func awaitContinuation[T any](turn *continuationTurn, promise *continuationPromise[T]) T {
	// Go 1.20 port: the synchronous paths resolve their promises before awaiting.
	return promise.value
	if turn.executor != promise.executor {
		panic("stream continuation awaited a different executor")
	}
	turn.settleDeferred()
	promise.onResolvedGrant(turn)
	turn.park()
	// The resolution happened before the reaction that resumed this turn, and a resolved promise's value never changes.
	return promise.value
}

// awaitSettled is `await` of an already settled value: one reaction resumes the turn, as onResolvedGrant on a resolved promise queues it.
func awaitSettled(turn *continuationTurn) {
	// Go 1.20 port: a synchronous turn never parks.
	return
	turn.settleDeferred()
	executor := turn.executor
	executor.mu.Lock()
	executor.ready.push(continuationJob{grant: turn})
	drain := executor.startDrainLocked()
	executor.mu.Unlock()
	if drain {
		executor.drain()
	}
	turn.park()
}

// park releases execution until a reaction already queued or registered grants the turn again.
func (turn *continuationTurn) park() {
	// Go 1.20 port: a synchronous turn never parks.
	return
	// The executor's observation is the running turn's. Other turns replace it while this one waits, so a turn that owns the observation takes it back when it resumes; a host call it makes next (a result wait, a nested await) then releases the turn that runs it.
	turn.executor.mu.Lock()
	observation := turn.executor.observation
	if observation != nil && observation.turn != turn {
		observation = nil
	}
	turn.executor.mu.Unlock()
	turn.suspend()
	if observation != nil {
		turn.executor.mu.Lock()
		turn.executor.observation = observation
		turn.executor.mu.Unlock()
	}
}

// awaitResolved is an await of an already resolved promise by turn: the turn resumes from a reaction queued behind every ready one. The awaits the body deferred are made first.
func (turn *continuationTurn) awaitResolved() {
	turn.awaitResolvedThen(1, nil)
}

// deferResolved is awaitResolved for a body that holds execution and whose code up to its next await or settleDeferred reads and writes nothing another turn or a host can observe: no published state, no promise, no queue, no I/O. The await is owed instead of made. The next await makes the owed ones first, all in a row (awaitResolvedThen), so every other reaction runs at the place and with the scheduling effects it would have had; only the body's own unobservable code ran before them.
func (turn *continuationTurn) deferResolved() {
	// Go 1.20 port: no deferred microtask awaits.
	return
	executor := turn.executor
	executor.mu.Lock()
	holds := executor.active == turn
	executor.mu.Unlock()
	if !holds {
		// Other turns run while the body does, so the await must take its place now.
		turn.awaitResolved()
		return
	}
	turn.deferred++
}

// settleDeferred makes the awaits the body owes (deferResolved) before it does what another turn or a host can observe. Every await settles them first; a body that suspends any other way owes none.
func (turn *continuationTurn) settleDeferred() {
	// Go 1.20 port: no deferred microtask awaits.
	return
	if turn.deferred != 0 {
		turn.awaitResolvedThen(0, nil)
	}
}

// awaitResolvedUnless makes the awaits the body owes (deferResolved), then runs check where the body stands after them, and unless check reports true makes one more await in the same row, for a body that reads state another turn can change before its next await. It reports check's answer.
func (turn *continuationTurn) awaitResolvedUnless(check func() bool) bool {
	return turn.awaitResolvedThen(0, check)
}

// awaitResolvedThen makes count awaits of an already resolved promise in a row, after the ones the body owes (deferResolved); then, if check is set, it runs check in the body's place and, unless check reports true, makes one more. Each await is awaitResolved: a turn that holds execution, with no ready reaction and no nextTick callback queued, would resume at once, since the drain its release starts polls the watchers and then pops the turn's own grant, so it takes those scheduling effects (the watchers' poll, the end of a tick phase, the trace's microtask) and goes on without suspending. Otherwise the turn queues its grant behind every ready reaction and parks once: the grant makes the awaits left, and runs check, as the executor reaches it, each await one more trip through the queue, and resumes the body after the last (grant). A turn that owns the executor's observation takes it back at each resume (park), so it parks for each await. It reports check's answer.
func (turn *continuationTurn) awaitResolvedThen(count int, check func() bool) (met bool) {
	count += turn.deferred
	turn.deferred = 0
	executor := turn.executor
	executor.mu.Lock()
	for {
		if count == 0 {
			if check == nil {
				break
			}
			executor.mu.Unlock()
			met = check()
			check = nil
			executor.mu.Lock()
			if met {
				break
			}
			count = 1
		}
		count--
		if executor.active != turn {
			executor.mu.Unlock()
			resolved := newContinuationPromise[struct{}](executor)
			resolved.resolve(struct{}{})
			awaitContinuation(turn, resolved)
			executor.mu.Lock()
			continue
		}
		if executor.ready.len() != 0 || executor.ticks.len() != 0 {
			handed := false
			if observation := executor.observation; observation == nil || observation.turn != turn {
				turn.owed, turn.unless, handed = count, check, check != nil
				count, check = 0, nil
			}
			executor.ready.push(continuationJob{grant: turn})
			executor.mu.Unlock()
			turn.park()
			executor.mu.Lock()
			if handed {
				met = turn.unlessMet
				break
			}
			continue
		}
		trace := executor.resumeNextLocked()
		executor.mu.Unlock()
		if trace != nil && trace.microtask != nil {
			trace.microtask()
		}
		executor.mu.Lock()
	}
	executor.mu.Unlock()
	return met
}

// resumeNextLocked takes the scheduling effects of a drain that pops the active turn's grant at once: the watchers' poll and the end of a tick phase. It returns the trace, whose microtask the caller reports.
func (executor *continuationExecutor) resumeNextLocked() *executorTrace {
	executor.pollWatchersLocked()
	executor.tickPhase = false
	return executor.trace
}

// postTick queues a process.nextTick callback and runs the drain it starts.
func (executor *continuationExecutor) postTick(reaction func()) {
	if drain := executor.postTickDeferred(reaction); drain != nil {
		drain()
	}
}

type eventDelivery struct {
	event AssistantMessageEvent
	done  bool
}

// eventWaiter is a pending iterator.next(). A push assigns it an event, or the end of the stream, under the stream lock.
type eventWaiter struct {
	onReady func(eventDelivery) func()
}

func (waiter *eventWaiter) deliver(delivery eventDelivery) func() {
	return waiter.onReady(delivery)
}

// AssistantMessageEventStream is an ordered in-process event stream. Result
// completes independently of event iteration; unread events remain available
// until consumed. Subprocess transports impose their own bounded backpressure.
type AssistantMessageEventStream struct {
	mu           sync.Mutex
	queue        []AssistantMessageEvent
	waiters      []*eventWaiter
	done         chan struct{}
	executor     *continuationExecutor
	publications assistantPublications
	// validated is the longest string of tool-call arguments that the last emission-time snapshot (publishPartialLocked) found to be valid UTF-8, which the next snapshot of a longer string does not read again.
	validated string
	// producer is the executor turn that owns pushes, if any. Only a producer under the executor publishes live partial views.
	producer *continuationTurn

	// startedAt is the wall-clock time in milliseconds and startedMono the monotonic reading of the stream's creation, which time the final message.
	startedAt   int64
	startedMono time.Time

	terminal      bool
	resolved      bool
	result        *AssistantMessage
	resultWaiters []*continuationPromise[*AssistantMessage]
}

// NewAssistantMessageEventStream creates an open stream.
func NewAssistantMessageEventStream() *AssistantMessageEventStream {
	//portlint:allow clock Pi stamps the stream with Date.now() and times durationMs with performance.now(); neither reads an injected clock (event-stream.ts:98-99)
	now := time.Now()
	stream := &AssistantMessageEventStream{done: make(chan struct{}), startedAt: now.UnixMilli(), startedMono: now}
	return stream
}

// timeLocked sets durationMs on the final message of a response the stream saw start: the monotonic milliseconds since the stream's creation, unless the stream is complete, the message already has one, or its timestamp predates the stream, as a deferred result fetched later does.
// upstream: event-stream.ts:99-129 (AssistantMessageEventStream.#time)
func (s *AssistantMessageEventStream) timeLocked(message *AssistantMessage) {
	if message == nil || s.terminal || s.startedMono.IsZero() || message.DurationMs != nil || message.Timestamp < s.startedAt {
		return
	}
	//portlint:allow numbers an elapsed-milliseconds value is finite and far below the int64 range
	message.DurationMs = compat.Ptr(compat.Max(int64(0), int64(math.Round(float64(time.Since(s.startedMono))/float64(time.Millisecond)))))
}

// Push appends an event. Pushes after termination are ignored, matching Pi's
// EventStream. Done and error may terminate without a start event. Missing data and invalid closed-union values return a payload error.
func (s *AssistantMessageEventStream) Push(event AssistantMessageEvent) error {
	return s.push(event, assistantMessageReplacements{})
}

// push is Push for a producer that assigned new nested objects to its partial since the last push. Earlier shallow copies keep the objects they retained.
func (s *AssistantMessageEventStream) push(event AssistantMessageEvent, replacements assistantMessageReplacements) error {
	if event == nil {
		return errors.New("assistant message stream event is nil")
	}
	s.mu.Lock()
	if executor := s.executor; executor != nil && executor.trace != nil && executor.trace.push != nil {
		trace := executor.trace
		s.mu.Unlock()
		trace.push(s, event)
		s.mu.Lock()
	}
	var continuations []func()
	defer func() {
		s.mu.Unlock()
		for _, continuation := range continuations {
			continuation()
		}
	}()
	if s.terminal {
		return nil
	}
	if err := s.validateLocked(event); err != nil {
		return err
	}
	event = mapAssistantEventPartial(event, func(message *AssistantMessage) *AssistantMessage {
		return s.publishPartialLocked(message, replacements)
	})

	terminal := false
	switch event := event.(type) {
	case DoneEvent:
		s.timeLocked(event.Message)
		s.publishTerminalLocked(event.Message, replacements)
		s.terminal = true
		s.result = event.Message
		terminal = true
	case ErrorEvent:
		s.timeLocked(event.Error)
		s.publishTerminalLocked(event.Error, replacements)
		s.terminal = true
		s.result = event.Error
		terminal = true
	}

	if terminal {
		s.validated = ""
		continuations = append(continuations, s.resolveResultLocked()...)
	}
	if len(s.waiters) == 0 {
		s.queue = append(s.queue, event)
	} else {
		waiter := s.waiters[0]
		// The waiter list is shifted down in place, so a consumer that registers again appends into the array it left and the list never reallocates per event.
		last := len(s.waiters) - 1
		copy(s.waiters, s.waiters[1:])
		s.waiters[last] = nil
		s.waiters = s.waiters[:last]
		if continuation := waiter.deliver(eventDelivery{event: event}); continuation != nil {
			continuations = append(continuations, continuation)
		}
	}

	if terminal {
		for _, waiter := range s.waiters {
			if continuation := waiter.deliver(eventDelivery{done: true}); continuation != nil {
				continuations = append(continuations, continuation)
			}
		}
		s.waiters = nil
	}
	return nil
}

func (s *AssistantMessageEventStream) validateLocked(event AssistantMessageEvent) error {
	switch value := event.(type) {
	case StartEvent:
		if value.Partial == nil {
			return errors.New("assistant message stream start is missing partial")
		}
	case DoneEvent:
		if value.Message == nil {
			return errors.New("assistant message stream done is missing message")
		}
		if value.Reason != StopReasonStop && value.Reason != StopReasonLength && value.Reason != StopReasonToolUse && value.Reason != StopReasonDeferred {
			return fmt.Errorf("assistant message stream done has invalid reason %q", value.Reason)
		}
	case ErrorEvent:
		if value.Error == nil {
			return errors.New("assistant message stream error is missing assistant message")
		}
		if value.Reason != StopReasonError && value.Reason != StopReasonAborted {
			return fmt.Errorf("assistant message stream error has invalid reason %q", value.Reason)
		}
	default:
		if partial := eventPartial(event); partial == nil {
			return fmt.Errorf("assistant message stream %s is missing partial", event.EventType())
		}
	}
	return nil
}

// Events returns a single-pass sequence over the stream's shared FIFO. Multiple
// iterators divide events in waiter-registration order, matching Pi's queue.
// Canceling ctx removes an outstanding waiter without a delivery goroutine.
func (s *AssistantMessageEventStream) Events(ctx context.Context) port120iter.Seq[AssistantMessageEvent] {
	return s.events(ctx, true)
}

// events is Events with optional delivery-time materialization. A forwarder passes false so a hop between streams neither copies nor observes the partial.
func (s *AssistantMessageEventStream) events(ctx context.Context, materialize bool) port120iter.Seq[AssistantMessageEvent] {
	if ctx == nil {
		panic("assistant message event stream: nil iterator context")
	}
	return func(yield func(AssistantMessageEvent) bool) {
		if turn, ok := ctx.Value(continuationTurnKey{}).(*continuationTurn); ok && turn != nil {
			iterator := newContinuationEventIterator(ctx, s, turn.executor)
			defer iterator.close()
			for {
				delivery := awaitContinuation(turn, iterator.next())
				if delivery.done || !yield(s.deliver(delivery.event, materialize)) {
					return
				}
			}
		}
		{
			port120Next0, port120Stop1 := port120iter.Pull2(s.observeEvents(ctx, materialize))
			defer port120Stop1()
			for {
				_, event, port120OK2 := port120Next0()
				if !port120OK2 {
					break
				}
				if !yield(event) {
					return
				}
			}
		}

	}
}

// deliver sets the event's partial fields to the stream state at the consumer's tick.
func (s *AssistantMessageEventStream) deliver(event AssistantMessageEvent, materialize bool) AssistantMessageEvent {
	if !materialize {
		return event
	}
	return RefreshEvent(event)
}

// End closes iteration without synthesizing an event. An optional result resolves Result once; ending without a result leaves it pending, as Pi's EventStream.end does.
func (s *AssistantMessageEventStream) End(result ...*AssistantMessage) {
	s.mu.Lock()
	var continuations []func()
	defer func() {
		s.mu.Unlock()
		for _, continuation := range continuations {
			continuation()
		}
	}()
	if len(result) > 0 {
		s.timeLocked(result[0])
	}
	s.terminal = true
	s.validated = ""
	if len(result) > 0 && !s.resolved {
		s.publishTerminalLocked(result[0], assistantMessageReplacements{})
		s.result = result[0]
		continuations = append(continuations, s.resolveResultLocked()...)
	}
	for _, waiter := range s.waiters {
		if continuation := waiter.deliver(eventDelivery{done: true}); continuation != nil {
			continuations = append(continuations, continuation)
		}
	}
	s.waiters = nil
}

// Result waits for a terminal event or End result and returns the first resolved message pointer.
func (s *AssistantMessageEventStream) Result() *AssistantMessage {
	result, _ := s.ResultContext(context.Background())
	return result
}

// ResultContext waits for the final result or the caller's cancellation without changing stream ownership. The goroutine that runs a consumer callback awaits the result as Pi's `await stream.result()` inside that callback does: it releases the callback's turn and resumes in FIFO order. Any other goroutine only waits, so it never yields a callback that is running.
func (s *AssistantMessageEventStream) ResultContext(ctx context.Context) (*AssistantMessage, error) {
	s.mu.Lock()
	executor := s.executor
	s.mu.Unlock()
	if executor != nil {
		executor.mu.Lock()
		observation := executor.observation
		executor.mu.Unlock()
		if observation != nil && observation.ownedByCaller() {
			select {
			case <-s.done:
				if ctx.Err() == nil {
					// An already settled result is an await of a resolved promise: its resume reaction is queued before execution is released, so it does not depend on when this goroutine is next scheduled.
					observation.Yield()
					s.mu.Lock()
					defer s.mu.Unlock()
					return s.result, nil
				}
			default:
			}
			resume := observation.suspend()
			defer func() { resume(ctx.Err() == nil) }()
		}
	}
	select {
	case <-s.done:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.result, nil
}

func eventPartial(event AssistantMessageEvent) *AssistantMessage {
	switch value := event.(type) {
	case TextStartEvent:
		return value.Partial
	case TextDeltaEvent:
		return value.Partial
	case TextEndEvent:
		return value.Partial
	case ThinkingStartEvent:
		return value.Partial
	case ThinkingDeltaEvent:
		return value.Partial
	case ThinkingEndEvent:
		return value.Partial
	case ToolCallStartEvent:
		return value.Partial
	case ToolCallDeltaEvent:
		return value.Partial
	case ToolCallEndEvent:
		return value.Partial
	default:
		return nil
	}
}

// SettledResult returns the stream's final message without waiting, and whether the stream has one: Pi's `await response.result()` of a result that is already resolved.
func (s *AssistantMessageEventStream) SettledResult() (*AssistantMessage, bool) {
	select {
	case <-s.done:
	default:
		return nil, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.result, true
}

// Ports packages/ai/src/utils/event-stream.ts (the async iterator and result promise of EventStream).
// continuationEventIterator models EventStream's async generator for one consumer loop. A buffered event awaits its yield value; a waiting iterator first awaits delivery and then awaits the yield value. The iterator owns the promises and the waiter of its current next: the consumer awaits next at once, and when it resumes every reaction of those promises has run, so the following next reuses them.
type continuationEventIterator struct {
	stream   *AssistantMessageEventStream
	executor *continuationExecutor
	ctx      context.Context
	// stopCancel stops the cancellation hook that the first wait registers on ctx.
	stopCancel func() bool
	result     continuationPromise[eventDelivery]
	waiting    continuationPromise[eventDelivery]
	value      continuationPromise[eventDelivery]
	waiter     eventWaiter
	// The promise reactions, bound once.
	resolveResult func(eventDelivery)
	delivered     func(eventDelivery)
}

// newContinuationEventIterator starts a consumer loop over stream. Canceling ctx ends a pending wait without an event; close ends the loop.
func newContinuationEventIterator(ctx context.Context, stream *AssistantMessageEventStream, executor *continuationExecutor) *continuationEventIterator {
	iterator := &continuationEventIterator{stream: stream, executor: executor, ctx: ctx}
	iterator.resolveResult = iterator.result.resolve
	iterator.delivered = iterator.deliver
	iterator.waiter.onReady = iterator.ready
	return iterator
}

func (iterator *continuationEventIterator) close() {
	if iterator.stopCancel != nil {
		iterator.stopCancel()
	}
}

// next is one iterator.next() call: its promise settles with the next event, or with done once the stream ends or ctx is canceled during a wait.
func (iterator *continuationEventIterator) next() *continuationPromise[eventDelivery] {
	iterator.result = continuationPromise[eventDelivery]{executor: iterator.executor}
	stream := iterator.stream
	stream.mu.Lock()
	if len(stream.queue) > 0 {
		event := stream.queue[0]
		stream.queue[0] = nil
		stream.queue = stream.queue[1:]
		if len(stream.queue) == 0 {
			stream.queue = nil
		}
		stream.mu.Unlock()
		iterator.yield(eventDelivery{event: event})
		return &iterator.result
	}
	if stream.terminal {
		stream.mu.Unlock()
		iterator.result.resolve(eventDelivery{done: true})
		return &iterator.result
	}
	iterator.waiting = continuationPromise[eventDelivery]{executor: iterator.executor}
	if iterator.ctx.Err() != nil {
		// The cancellation hook already ran; a wait it would end at once ends now.
		stream.mu.Unlock()
		iterator.waiting.resolve(eventDelivery{done: true})
	} else {
		if iterator.stopCancel == nil {
			iterator.stopCancel = compat.AfterFunc(iterator.ctx, iterator.cancel)
		}
		stream.waiters = append(stream.waiters, &iterator.waiter)
		stream.mu.Unlock()
	}
	iterator.waiting.onResolved(iterator.delivered)
	return &iterator.result
}

// ready settles the pending wait with the event a push assigned to it under the stream lock.
func (iterator *continuationEventIterator) ready(delivery eventDelivery) func() {
	return iterator.waiting.resolveDeferred(delivery)
}

// cancel ends a pending wait when ctx is canceled. A wait that a push already assigned an event to keeps it: the assignment is its place in the shared FIFO.
func (iterator *continuationEventIterator) cancel() {
	stream := iterator.stream
	stream.mu.Lock()
	index := slices.Index(stream.waiters, &iterator.waiter)
	if index < 0 {
		stream.mu.Unlock()
		return
	}
	stream.waiters = slices.Delete(stream.waiters, index, index+1)
	stream.mu.Unlock()
	iterator.waiting.resolve(eventDelivery{done: true})
}

func (iterator *continuationEventIterator) deliver(delivery eventDelivery) {
	if delivery.done {
		iterator.result.resolve(delivery)
		return
	}
	iterator.yield(delivery)
}

func (stream *AssistantMessageEventStream) resolveResultLocked() []func() {
	stream.resolved = true
	stream.clearPublicationsLocked()
	close(stream.done)
	var continuations []func()
	for _, waiter := range stream.resultWaiters {
		if continuation := waiter.resolveDeferred(stream.result); continuation != nil {
			continuations = append(continuations, continuation)
		}
	}
	stream.resultWaiters = nil
	return continuations
}

func (stream *AssistantMessageEventStream) resultContinuation(executor *continuationExecutor) *continuationPromise[*AssistantMessage] {
	result := newContinuationPromise[*AssistantMessage](executor)
	stream.mu.Lock()
	if !stream.resolved {
		stream.resultWaiters = append(stream.resultWaiters, result)
		stream.mu.Unlock()
		return result
	}
	continuation := result.resolveDeferred(stream.result)
	stream.mu.Unlock()
	if continuation != nil {
		continuation()
	}
	return result
}

// yield settles next's promise through the generator's yield value, one reaction later.
func (iterator *continuationEventIterator) yield(delivery eventDelivery) {
	iterator.value = continuationPromise[eventDelivery]{executor: iterator.executor, resolved: true, value: delivery}
	iterator.value.onResolved(iterator.resolveResult)
}

// EventStream delivers pushed events in order to its consumers and resolves one result. An event for which isComplete is true ends the stream and supplies the result through extractResult. Events pushed after the stream ended are dropped. Events are buffered without bound until read. Waiting consumers receive events in the order they began waiting.
type EventStream[T, R any] struct {
	isComplete    func(T) bool
	extractResult func(T) R

	mu      sync.Mutex
	queue   []T
	waiting []chan T
	done    bool
	result  R
	settled chan struct{}
	closed  bool
}

// NewEventStream creates a stream that ends when isComplete reports an event and then resolves with extractResult of that event.
func NewEventStream[T, R any](isComplete func(T) bool, extractResult func(T) R) *EventStream[T, R] {
	return &EventStream[T, R]{isComplete: isComplete, extractResult: extractResult, settled: make(chan struct{})}
}

func (s *EventStream[T, R]) settle(result R) {
	if s.closed {
		return
	}
	s.closed = true
	s.result = result
	//portlint:allow doubleclose settle returns early once closed is set, and every caller holds s.mu
	close(s.settled)
}

// Push delivers an event to the longest-waiting consumer, or buffers it. It ignores events after the stream ended.
func (s *EventStream[T, R]) Push(event T) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.done {
		return
	}
	if s.isComplete(event) {
		s.done = true
		s.settle(s.extractResult(event))
	}
	if len(s.waiting) > 0 {
		waiter := s.waiting[0]
		s.waiting = s.waiting[1:]
		waiter <- event
		return
	}
	s.queue = append(s.queue, event)
}

// End ends the stream and releases every waiting consumer; buffered events remain readable. With a result it resolves Result unless Result is already resolved; without one Result stays unresolved, as upstream end() without an argument leaves it. Only the first result counts.
func (s *EventStream[T, R]) End(result ...R) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.done = true
	if len(result) > 0 {
		s.settle(result[0])
	}
	s.finish()
}

func (s *EventStream[T, R]) finish() {
	s.done = true
	for _, waiter := range s.waiting {
		close(waiter)
	}
	s.waiting = nil
}

// Events yields buffered and future events in order and returns once the stream ended and its buffer is empty.
func (s *EventStream[T, R]) Events() port120iter.Seq[T] {
	return func(yield func(T) bool) {
		for {
			s.mu.Lock()
			if len(s.queue) > 0 {
				event := s.queue[0]
				var zero T
				s.queue[0] = zero
				s.queue = s.queue[1:]
				s.mu.Unlock()
				if !yield(event) {
					return
				}
				continue
			}
			if s.done {
				s.mu.Unlock()
				return
			}
			waiter := make(chan T, 1)
			s.waiting = append(s.waiting, waiter)
			s.mu.Unlock()
			event, ok := <-waiter
			if !ok || !yield(event) {
				return
			}
		}
	}
}

// Result blocks until the stream resolves its result.
func (s *EventStream[T, R]) Result() R {
	<-s.settled
	return s.result
}

// ResultContext is Result that gives up when ctx ends.
func (s *EventStream[T, R]) ResultContext(ctx context.Context) (R, error) {
	select {
	case <-s.settled:
		return s.result, nil
	case <-ctx.Done():
		var zero R
		return zero, context.Cause(ctx)
	}
}

// mapAssistantEventPartial returns event with its partial replaced by mapMessage's result. An event whose partial maps to itself is returned as it is, without a copy.
func mapAssistantEventPartial(event AssistantMessageEvent, mapMessage func(*AssistantMessage) *AssistantMessage) AssistantMessageEvent {
	switch typed := event.(type) {
	case StartEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case TextStartEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case TextDeltaEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case TextEndEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case ThinkingStartEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case ThinkingDeltaEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case ThinkingEndEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case ToolCallStartEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case ToolCallDeltaEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	case ToolCallEndEvent:
		if partial := mapMessage(typed.Partial); partial != typed.Partial {
			typed.Partial = partial
			return typed
		}
	}
	return event
}

// AssistantMessageEvent is Pi's closed stream-event union. External providers
// can construct exported variants but cannot define additional variants.
type AssistantMessageEvent interface {
	EventType() AssistantEventType
	assistantMessageEvent()
}

type StartEvent struct {
	Partial *AssistantMessage `json:"partial"`
}

func (StartEvent) EventType() AssistantEventType { return EventStart }
func (StartEvent) assistantMessageEvent()        {}
func (event StartEvent) MarshalJSON() ([]byte, error) {
	type plain StartEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type TextStartEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Partial      *AssistantMessage `json:"partial"`
}

func (TextStartEvent) EventType() AssistantEventType { return EventTextStart }
func (TextStartEvent) assistantMessageEvent()        {}
func (event TextStartEvent) MarshalJSON() ([]byte, error) {
	type plain TextStartEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type TextDeltaEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Delta        string            `json:"delta"`
	Partial      *AssistantMessage `json:"partial"`
}

func (TextDeltaEvent) EventType() AssistantEventType { return EventTextDelta }
func (TextDeltaEvent) assistantMessageEvent()        {}
func (event TextDeltaEvent) MarshalJSON() ([]byte, error) {
	type plain TextDeltaEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type TextEndEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Content      string            `json:"content"`
	Partial      *AssistantMessage `json:"partial"`

	// contentSignature is the backend's contentSignature when the event was forwarded from a pi-messages `text_end` (pi-messages.ts:272 `{ ...event, partial }`).
	contentSignature *string
}

func (TextEndEvent) EventType() AssistantEventType { return EventTextEnd }
func (TextEndEvent) assistantMessageEvent()        {}
func (event TextEndEvent) MarshalJSON() ([]byte, error) {
	if event.contentSignature != nil {
		return marshalAssistantEvent(event.EventType(), struct {
			ContentIndex     int               `json:"contentIndex"`
			Content          string            `json:"content"`
			ContentSignature string            `json:"contentSignature"`
			Partial          *AssistantMessage `json:"partial"`
		}{event.ContentIndex, event.Content, *event.contentSignature, event.Partial})
	}
	type plain TextEndEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ThinkingStartEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Partial      *AssistantMessage `json:"partial"`
}

func (ThinkingStartEvent) EventType() AssistantEventType { return EventThinkingStart }
func (ThinkingStartEvent) assistantMessageEvent()        {}
func (event ThinkingStartEvent) MarshalJSON() ([]byte, error) {
	type plain ThinkingStartEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ThinkingDeltaEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Delta        string            `json:"delta"`
	Partial      *AssistantMessage `json:"partial"`
}

func (ThinkingDeltaEvent) EventType() AssistantEventType { return EventThinkingDelta }
func (ThinkingDeltaEvent) assistantMessageEvent()        {}
func (event ThinkingDeltaEvent) MarshalJSON() ([]byte, error) {
	type plain ThinkingDeltaEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ThinkingEndEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Content      string            `json:"content"`
	Partial      *AssistantMessage `json:"partial"`

	// contentSignature and redacted are the backend's fields when the event was forwarded from a pi-messages `thinking_end` (pi-messages.ts:272 `{ ...event, partial }`).
	contentSignature *string
	redacted         *bool
}

func (ThinkingEndEvent) EventType() AssistantEventType { return EventThinkingEnd }
func (ThinkingEndEvent) assistantMessageEvent()        {}
func (event ThinkingEndEvent) MarshalJSON() ([]byte, error) {
	if event.contentSignature != nil || event.redacted != nil {
		return marshalAssistantEvent(event.EventType(), struct {
			ContentIndex     int               `json:"contentIndex"`
			Content          string            `json:"content"`
			ContentSignature *string           `json:"contentSignature,omitempty"`
			Redacted         *bool             `json:"redacted,omitempty"`
			Partial          *AssistantMessage `json:"partial"`
		}{event.ContentIndex, event.Content, event.contentSignature, event.redacted, event.Partial})
	}
	type plain ThinkingEndEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ToolCallStartEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Partial      *AssistantMessage `json:"partial"`
}

func (ToolCallStartEvent) EventType() AssistantEventType { return EventToolCallStart }
func (ToolCallStartEvent) assistantMessageEvent()        {}
func (event ToolCallStartEvent) MarshalJSON() ([]byte, error) {
	type plain ToolCallStartEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ToolCallDeltaEvent struct {
	ContentIndex int               `json:"contentIndex"`
	Delta        string            `json:"delta"`
	Partial      *AssistantMessage `json:"partial"`
}

func (ToolCallDeltaEvent) EventType() AssistantEventType { return EventToolCallDelta }
func (ToolCallDeltaEvent) assistantMessageEvent()        {}
func (event ToolCallDeltaEvent) MarshalJSON() ([]byte, error) {
	type plain ToolCallDeltaEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ToolCallEndEvent struct {
	ContentIndex int               `json:"contentIndex"`
	ToolCall     ToolCall          `json:"toolCall"`
	Partial      *AssistantMessage `json:"partial"`
}

func (ToolCallEndEvent) EventType() AssistantEventType { return EventToolCallEnd }
func (ToolCallEndEvent) assistantMessageEvent()        {}
func (event ToolCallEndEvent) MarshalJSON() ([]byte, error) {
	type plain ToolCallEndEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type DoneEvent struct {
	Reason  StopReason        `json:"reason"`
	Message *AssistantMessage `json:"message"`
}

func (DoneEvent) EventType() AssistantEventType { return EventDone }
func (DoneEvent) assistantMessageEvent()        {}
func (event DoneEvent) MarshalJSON() ([]byte, error) {
	type plain DoneEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

type ErrorEvent struct {
	Reason StopReason        `json:"reason"`
	Error  *AssistantMessage `json:"error"`
}

func (ErrorEvent) EventType() AssistantEventType { return EventError }
func (ErrorEvent) assistantMessageEvent()        {}
func (event ErrorEvent) MarshalJSON() ([]byte, error) {
	type plain ErrorEvent
	return marshalAssistantEvent(event.EventType(), plain(event))
}

func marshalAssistantEvent(eventType AssistantEventType, event any) ([]byte, error) {
	body, err := json.Marshal(event)
	if err != nil {
		return nil, err
	}
	// The discriminator precedes the variant fields, as in Pi's event object literals.
	prefix := []byte(fmt.Sprintf(`{"type":%q`, eventType))
	if len(body) > 2 {
		prefix = append(prefix, ',')
	}
	return append(prefix, body[1:]...), nil
}

// nativeBodyIterator reads an HTTP/1 response body the way Pi's SDKs do under Node: through undici's byte stream. Each ReadChunk call is one await of values().next(), or of getReader().read() for a reader built by newNativeBodyReader.
type nativeBodyIterator struct {
	turn      *continuationTurn
	readiness *observedBodyReadiness
	values    *webStreamValues
	reader    *webStreamReader
	partial   []byte
	abort     context.CancelFunc
	close     sync.Once
}

// newNativeBodyIterator reads through ReadableStream.prototype.values, as the OpenAI SDK's ReadableStreamToAsyncIterable does under Node.
func newNativeBodyIterator(ctx context.Context, body *observedResponseBody, turn *continuationTurn, abort context.CancelFunc) *nativeBodyIterator {
	readiness := newObservedBodyReadiness(body)
	// A buffered first read of Node 24.19.0's fetch body (undici's ReadableStream behind fetchFinale's pipeThrough) resumes its awaiter two generations later than a plain ReadableStream. Pi's tick oracle fixes the total: providers/azure-openai-responses/ticks.json, buffered rows, first block event 17 generations after start.
	values, err := newBodyStreamWithFirstRead(ctx, turn.executor, readiness, nil, 2).values()
	if err != nil {
		panic(err) // a new stream has no reader
	}
	return &nativeBodyIterator{turn: turn, readiness: readiness, values: values, abort: abort}
}

// newNativeBodyReader reads through getReader().read() and never cancels the stream on close, as a consumer that only releases its reader lock does.
func newNativeBodyReader(ctx context.Context, body *observedResponseBody, turn *continuationTurn, abort context.CancelFunc) *nativeBodyIterator {
	return newNativeBodyReaderWithHops(ctx, body, turn, abort, bodyReadHops{})
}

// newNativeBodyReaderWithHops is newNativeBodyReader for a provider whose measured reader.read() settlements trail undici's byte stream by hops reactions.
func newNativeBodyReaderWithHops(ctx context.Context, body *observedResponseBody, turn *continuationTurn, abort context.CancelFunc, hops bodyReadHops) *nativeBodyIterator {
	readiness := newObservedBodyReadiness(body)
	reader, err := newBodyStreamWithHops(ctx, turn.executor, readiness, nil, 0, hops).getReader()
	if err != nil {
		panic(err) // a new stream has no reader
	}
	return &nativeBodyIterator{turn: turn, readiness: readiness, reader: reader, abort: abort}
}

func (reader *nativeBodyIterator) Read(buffer []byte) (int, error) {
	if len(buffer) == 0 {
		return 0, nil
	}
	if len(reader.partial) == 0 {
		chunk, err := reader.ReadChunk()
		if err != nil {
			return 0, err
		}
		reader.partial = chunk
	}
	count := copy(buffer, reader.partial)
	reader.partial = reader.partial[count:]
	return count, nil
}

func (reader *nativeBodyIterator) ReadChunk() ([]byte, error) {
	if len(reader.partial) != 0 {
		chunk := reader.partial
		reader.partial = nil
		return chunk, nil
	}
	// The awaits the turn deferred come before the read reaches the stream.
	reader.turn.settleDeferred()
	var read *jsPromise[webReadResult]
	if reader.reader != nil {
		read = reader.reader.read()
	} else {
		read = reader.values.next()
	}
	result, err := jsAwait(reader.turn, jsPromiseOperand(read))
	switch {
	case err != nil:
		return nil, err
	case result.done:
		return nil, io.EOF
	}
	return result.value, nil
}

// Close is the for-await exit: a loop that stops before the stream ends calls values().return(), which cancels the stream and awaits the result. A stream that already ended or failed has nothing to cancel.
func (reader *nativeBodyIterator) Close() error {
	var err error
	reader.close.Do(func() {
		reader.turn.settleDeferred()
		if reader.abort != nil {
			reader.abort()
		}
		if reader.values != nil && !reader.values.done {
			_, err = jsAwait(reader.turn, jsPromiseOperand(reader.values.returnSteps(nil)))
		}
		if closeErr := reader.readiness.Close(); err == nil {
			err = closeErr
		}
	})
	return err
}

// suspendContinuation is an await of an already resolved promise: the turn resumes from a reaction queued behind every ready one. The awaits the turn deferred are made first.
func suspendContinuation(turn *continuationTurn) {
	turn.awaitResolved()
}

// deferContinuation is suspendContinuation for a turn whose code up to its next await reads and writes nothing another turn or a host can observe (deferResolved): the await is made, with the others deferred, at that next await.
func deferContinuation(turn *continuationTurn) {
	turn.deferResolved()
}

func (builder *assistantStreamBuilder) responseTurn(body func() error) error {
	if !builder.managed {
		err := body()
		return err
	}
	return builder.stream.responseContinuation(func(turn *continuationTurn) error {
		builder.turn = turn
		defer func() { builder.turn = nil }()
		err := body()
		return err
	})
}

func (stream *AssistantMessageEventStream) responseContinuation(body func(*continuationTurn) error) error {
	stream.mu.Lock()
	executor := stream.executor
	stream.mu.Unlock()
	if executor == nil {
		return body(nil)
	}
	turn := executor.newDeferredTurn()
	if drain := executor.queueDeferred(&executor.external, continuationJob{grant: turn}); drain != nil {
		drain()
	}
	var err error
	turn.run(func(turn *continuationTurn) {
		observation := &StreamObservation{turn: turn, owner: currentGoroutineID()}
		executor.mu.Lock()
		turn.producer = observation
		executor.mu.Unlock()
		stream.mu.Lock()
		stream.producer = turn
		stream.mu.Unlock()
		defer func() {
			stream.mu.Lock()
			stream.producer = nil
			stream.mu.Unlock()
			observation.end()
			executor.mu.Lock()
			turn.producer = nil
			executor.mu.Unlock()
		}()
		err = body(turn)
	})
	return err
}

func newObservedProviderBuilder(ctx context.Context, api API, provider, model string) *assistantStreamBuilder {
	ctx, executor := withContinuationExecutor(ctx)
	builder := newAssistantStreamBuilder(ctx, api, provider, model)
	builder.stream.executor = executor
	return builder
}

type assistantStreamBuilder struct {
	ctx          context.Context
	stream       *AssistantMessageEventStream
	partial      *AssistantMessage
	cell         *assistantMessageCell
	turn         *continuationTurn
	managed      bool
	abort        context.CancelFunc
	started      bool
	replacements assistantMessageReplacements
	partialCopy  func(*AssistantMessage) *AssistantMessage
	afterPush    func()
	// dirty records a mutation of partial that no push has published yet.
	dirty bool

	activeText     int
	activeThinking int
	toolCalls      map[int]*streamToolCall
	// streamedArguments is, by content index, the immutable snapshot a tool call's ToolCallArgumentsStream last returned when the
	// stream vouches for it (immutable): publishing keeps that map as the cell's copy instead of copying it.
	streamedArguments map[int]JsonObject
	// streamedBlocks appends deltas to open blocks without copying them again.
	streamedBlocks

	// modelCost is the requested model's price (StreamOptions.ModelCost).
	modelCost          ModelCost
	requestServiceTier string
	// errorMessage rewrites the message of a failed stream, or is nil.
	errorMessage func(string) string
	// causeDetail appends the deepest cause of a failure to its message (anthropic-messages.ts withCauseDetail).
	causeDetail bool
	// transportCauseDetail does the same for a failure that crossed the Node fetch boundary only (formatProviderError(normalizeProviderError(error)) of the OpenAI APIs); an error with a status keeps its own message.
	transportCauseDetail bool
	// providerEvent is the bound OnProviderStreamEvent observer, or nil.
	providerEvent func(data any) error
	// providerEventOption and providerEventModel are the request's OnProviderStreamEvent option and the model it receives, for an adapter that
	// passes the option on (processResponsesStream's options.onProviderStreamEvent and model).
	providerEventOption func(ctx context.Context, data any, model *Model) error
	providerEventModel  *Model
	// providerEventWanted is the request's ProviderStreamEventWanted, or nil.
	providerEventWanted func() bool
}

// streamToolCall is the stream state of an open tool call, kept beside the content block and never on it, so it never reaches
// partials: the JSON arguments of a function call, or the input of a custom (grammar) tool call.
type streamToolCall struct {
	contentIndex int
	// args reads a function call's argument deltas; nil for a custom call.
	args *ToolCallArgumentsStream
	// custom is a custom call's input; nil for a function call.
	custom *customToolInput
}

// customToolInput is the stream state of a custom (grammar) tool call's input.
type customToolInput struct {
	property string
	buffer   grammarToolInputJSONBuffer
	// unsent is the JSON text of an initial input, sent with the first delta.
	unsent string
}

// newCustomToolInput is the state of a custom tool call that starts with initialInput.
func newCustomToolInput(property, initialInput string) *customToolInput {
	input := &customToolInput{property: property}
	input.unsent, _, _ = appendGrammarToolInputJSONDelta(&input.buffer, property, initialInput)
	return input
}

type streamToolCallDelta struct {
	index            int
	id               string
	name             string
	argumentsDelta   string
	initialArguments JsonObject
	initialJSON      string
	// custom starts the call as a custom tool call.
	custom *customToolInput
	// skipEmpty does not read an empty argumentsDelta (openai-completions and the Responses stream read a delta only when it has text);
	// every other stream reads each delta, empty ones included.
	skipEmpty bool
	// initialUnparsed keeps initialJSON as the call's text without reading it (an added item's arguments that is not a string).
	initialUnparsed bool
	// recordOnly keeps the text for the final parse without reading it: the caller built the arguments itself (Google).
	recordOnly       bool
	thoughtSignature string
	namespace        string
}

func newAssistantStreamBuilder(ctx context.Context, api API, provider, model string) *assistantStreamBuilder {
	if ctx == nil {
		panic("assistant stream builder: nil context")
	}
	return &assistantStreamBuilder{
		ctx:    ctx,
		stream: NewAssistantMessageEventStream(),
		partial: &AssistantMessage{
			Content: []AssistantContentBlock{}, API: api, Provider: provider, Model: model,
			Usage: Usage{}, StopReason: StopReasonPending, Timestamp: time.Now().UnixMilli(),
		},
		activeText: -1, activeThinking: -1, toolCalls: map[int]*streamToolCall{},
	}
}

// calculateCost prices usage with the requested model, as upstream providers
// call calculateCost(model, output.usage).
func (builder *assistantStreamBuilder) calculateCost(usage *Usage) {
	calculateUsageCost(builder.modelCost, usage)
}

func (builder *assistantStreamBuilder) start() {
	if builder.started {
		return
	}
	builder.started = true
	builder.push(StartEvent{Partial: builder.partial})
}

func (builder *assistantStreamBuilder) textBlockStart() int {
	return builder.textBlockStartWithContent("")
}

func (builder *assistantStreamBuilder) textBlockStartWithContent(content string) int {
	return builder.textBlockStartWithBlock(TextContent{Text: content})
}

func (builder *assistantStreamBuilder) textBlockStartWithBlock(block TextContent) int {
	builder.start()
	contentIndex := len(builder.partial.Content)
	builder.partial.Content = append(builder.partial.Content, block)
	builder.push(TextStartEvent{ContentIndex: contentIndex, Partial: builder.partial})
	return contentIndex
}

func (builder *assistantStreamBuilder) textBlockDelta(contentIndex int, delta string) {
	block := builder.partial.Content[contentIndex].(TextContent)
	block.Text = builder.appendContent(contentIndex, block.Text, delta)
	builder.partial.Content[contentIndex] = block
	builder.pushView(TextDeltaEvent{ContentIndex: contentIndex, Delta: delta, Partial: builder.publishedView()})
}

func (builder *assistantStreamBuilder) textBlockEnd(contentIndex int, content, signature string) {
	block := builder.partial.Content[contentIndex].(TextContent)
	block.Text = content
	block.TextSignature = signature
	builder.partial.Content[contentIndex] = block
	builder.release(contentIndex)
	builder.push(TextEndEvent{ContentIndex: contentIndex, Content: content, Partial: builder.partial})
}

func (builder *assistantStreamBuilder) thinkingBlockStart() int {
	return builder.thinkingBlockStartWithContent(ThinkingContent{})
}

func (builder *assistantStreamBuilder) thinkingBlockStartWithContent(content ThinkingContent) int {
	builder.start()
	contentIndex := len(builder.partial.Content)
	builder.partial.Content = append(builder.partial.Content, content)
	builder.push(ThinkingStartEvent{ContentIndex: contentIndex, Partial: builder.partial})
	return contentIndex
}

func (builder *assistantStreamBuilder) thinkingBlockDelta(contentIndex int, delta string) {
	block := builder.partial.Content[contentIndex].(ThinkingContent)
	block.Thinking = builder.appendContent(contentIndex, block.Thinking, delta)
	builder.partial.Content[contentIndex] = block
	builder.pushView(ThinkingDeltaEvent{ContentIndex: contentIndex, Delta: delta, Partial: builder.publishedView()})
}

func (builder *assistantStreamBuilder) thinkingBlockSignature(contentIndex int, signature string) {
	block := builder.partial.Content[contentIndex].(ThinkingContent)
	block.ThinkingSignature = signature
	block.thinkingSignatureEmpty = signature == ""
	builder.partial.Content[contentIndex] = block
}

func (builder *assistantStreamBuilder) thinkingBlockEnd(contentIndex int, content, signature string) {
	block := builder.partial.Content[contentIndex].(ThinkingContent)
	block.Thinking = content
	block.ThinkingSignature = signature
	if signature != "" {
		block.thinkingSignatureEmpty = false
	}
	builder.partial.Content[contentIndex] = block
	builder.release(contentIndex)
	builder.push(ThinkingEndEvent{ContentIndex: contentIndex, Content: content, Partial: builder.partial})
}

func (builder *assistantStreamBuilder) textStart(content string) {
	builder.start()
	builder.endThinking()
	if builder.activeText >= 0 {
		return
	}
	builder.activeText = len(builder.partial.Content)
	builder.partial.Content = append(builder.partial.Content, TextContent{Text: content})
	builder.push(TextStartEvent{ContentIndex: builder.activeText, Partial: builder.partial})
}

func (builder *assistantStreamBuilder) textDelta(delta string) {
	builder.textStart("")
	block := builder.partial.Content[builder.activeText].(TextContent)
	block.Text = builder.appendContent(builder.activeText, block.Text, delta)
	builder.partial.Content[builder.activeText] = block
	builder.pushView(TextDeltaEvent{ContentIndex: builder.activeText, Delta: delta, Partial: builder.publishedView()})
}

func (builder *assistantStreamBuilder) textSignature(signature string) {
	if builder.activeText < 0 {
		return
	}
	block := builder.partial.Content[builder.activeText].(TextContent)
	block.TextSignature = signature
	builder.partial.Content[builder.activeText] = block
}

// activeTextSignature is the signature of the open text block, empty when there is none.
func (builder *assistantStreamBuilder) activeTextSignature() string {
	if builder.activeText < 0 {
		return ""
	}
	return builder.partial.Content[builder.activeText].(TextContent).TextSignature
}

// activeThinkingSignature is the signature of the open thinking block, empty when there is none.
func (builder *assistantStreamBuilder) activeThinkingSignature() string {
	if builder.activeThinking < 0 {
		return ""
	}
	return builder.partial.Content[builder.activeThinking].(ThinkingContent).ThinkingSignature
}

func (builder *assistantStreamBuilder) thinkingStart(content ThinkingContent) {
	builder.start()
	builder.endText()
	if builder.activeThinking >= 0 {
		return
	}
	builder.activeThinking = len(builder.partial.Content)
	builder.partial.Content = append(builder.partial.Content, content)
	builder.push(ThinkingStartEvent{ContentIndex: builder.activeThinking, Partial: builder.partial})
}

func (builder *assistantStreamBuilder) thinkingDelta(delta string, redacted bool) {
	builder.thinkingStart(ThinkingContent{Redacted: redacted})
	block := builder.partial.Content[builder.activeThinking].(ThinkingContent)
	block.Thinking = builder.appendContent(builder.activeThinking, block.Thinking, delta)
	block.Redacted = block.Redacted || redacted
	builder.partial.Content[builder.activeThinking] = block
	builder.pushView(ThinkingDeltaEvent{ContentIndex: builder.activeThinking, Delta: delta, Partial: builder.publishedView()})
}

func (builder *assistantStreamBuilder) thinkingSignature(signature string) {
	if builder.activeThinking < 0 {
		return
	}
	block := builder.partial.Content[builder.activeThinking].(ThinkingContent)
	block.ThinkingSignature = signature
	block.thinkingSignatureEmpty = signature == ""
	builder.partial.Content[builder.activeThinking] = block
}

func (builder *assistantStreamBuilder) toolCallStart(delta streamToolCallDelta) {
	builder.start()
	builder.endText()
	builder.endThinking()
	if builder.toolCalls[delta.index] != nil {
		return
	}
	state := &streamToolCall{contentIndex: len(builder.partial.Content), custom: delta.custom}
	arguments := delta.initialArguments
	var order schemaObjectOrder
	if delta.custom != nil {
		arguments = JsonObject{delta.custom.property: delta.custom.buffer.Input()}
	} else {
		state.args = NewToolCallArgumentsStream()
		switch {
		case delta.initialJSON == "":
		case delta.initialUnparsed:
			state.args.Record(delta.initialJSON)
		default:
			arguments, order = state.args.Append(delta.initialJSON)
		}
	}
	if arguments == nil {
		arguments = JsonObject{}
	}
	builder.toolCalls[delta.index] = state
	call := ToolCall{ID: delta.id, Name: delta.name, Arguments: arguments, Namespace: delta.namespace}
	call.argumentOrder = order
	builder.partial.Content = append(builder.partial.Content, call)
	builder.push(ToolCallStartEvent{ContentIndex: state.contentIndex, Partial: builder.partial})
}

func (builder *assistantStreamBuilder) toolCallDelta(delta streamToolCallDelta) {
	builder.toolCallStart(delta)
	state := builder.toolCalls[delta.index]
	block := builder.partial.Content[state.contentIndex].(ToolCall)
	if delta.id != "" {
		block.ID = delta.id
	}
	if delta.name != "" {
		block.Name = delta.name
	}
	if delta.thoughtSignature != "" {
		block.ThoughtSignature = delta.thoughtSignature
	}
	if delta.namespace != "" {
		block.Namespace = delta.namespace
	}
	switch {
	case state.args == nil:
	case delta.recordOnly:
		state.args.Record(delta.argumentsDelta)
	case delta.argumentsDelta != "" || !delta.skipEmpty:
		arguments, order := state.args.Append(delta.argumentsDelta)
		builder.showStreamedArguments(state.contentIndex, &block, state.args, arguments, order)
	}
	builder.partial.Content[state.contentIndex] = block
	builder.pushView(ToolCallDeltaEvent{ContentIndex: state.contentIndex, Delta: delta.argumentsDelta, Partial: builder.publishedView()})
}

// convertToCustomToolCall makes the open call at index a custom (grammar) tool call with the empty input of custom, when it is
// not one yet (openai-completions learns a call is custom from a later delta).
func (builder *assistantStreamBuilder) convertToCustomToolCall(index int, custom *customToolInput) {
	state := builder.toolCalls[index]
	if state == nil || state.custom != nil {
		return
	}
	state.custom, state.args = custom, nil
	block := builder.partial.Content[state.contentIndex].(ToolCall)
	block.Arguments = JsonObject{custom.property: ""}
	block.argumentOrder, block.nonObjectArguments = nil, nil
	builder.partial.Content[state.contentIndex] = block
}

// replaceToolCallArguments takes the provider's complete argument text of a function call (ToolCallArgumentsStream.Replace): the
// call shows the partial arguments of text, and delta is the piece of it the stream had not received, when text continues it.
func (builder *assistantStreamBuilder) replaceToolCallArguments(index int, text string) (delta string, hasDelta bool) {
	state := builder.toolCalls[index]
	if state == nil || state.args == nil {
		return "", false
	}
	delta, hasDelta, arguments, order := state.args.Replace(text)
	block := builder.partial.Content[state.contentIndex].(ToolCall)
	builder.showStreamedArguments(state.contentIndex, &block, state.args, arguments, order)
	builder.partial.Content[state.contentIndex] = block
	return delta, hasDelta
}

// showStreamedArguments makes the call at contentIndex show the partial arguments stream returned (arguments and their member order),
// and records them as the snapshot the cell may keep as it is (streamedArguments) when the stream says it is immutable, forgetting any
// earlier one otherwise.
func (builder *assistantStreamBuilder) showStreamedArguments(contentIndex int, call *ToolCall, stream *ToolCallArgumentsStream, arguments JsonObject, order schemaObjectOrder) {
	call.setParsedArguments(arguments, order, nil)
	if !stream.immutable() {
		delete(builder.streamedArguments, contentIndex)
		return
	}
	if builder.streamedArguments == nil {
		builder.streamedArguments = map[int]JsonObject{}
	}
	builder.streamedArguments[contentIndex] = arguments
}

// pushToolCallDelta pushes a toolcall_delta event for the call at index, whose arguments the caller already updated.
func (builder *assistantStreamBuilder) pushToolCallDelta(index int, delta string) {
	if state := builder.toolCalls[index]; state != nil {
		builder.pushView(ToolCallDeltaEvent{ContentIndex: state.contentIndex, Delta: delta, Partial: builder.publishedView()})
	}
}

// takeFunctionCallItem gives the function call at index the complete argument text of its finished item, when it has one, and the
// item's namespace; endToolCall then reads the final arguments from the text.
func (builder *assistantStreamBuilder) takeFunctionCallItem(index int, namespace, text string) {
	state := builder.toolCalls[index]
	if state == nil || state.args == nil {
		return
	}
	if text != "" {
		state.args.Replace(text)
	}
	block := builder.partial.Content[state.contentIndex].(ToolCall)
	if namespace != "" {
		block.Namespace = namespace
	}
	builder.partial.Content[state.contentIndex] = block
}

// appendCustomToolCallInput appends delta to the input of the custom tool call at index and returns the matching piece of its JSON
// arguments text; the call shows the input so far.
func (builder *assistantStreamBuilder) appendCustomToolCallInput(index int, delta string) (string, bool, error) {
	state := builder.toolCalls[index]
	if state == nil || state.custom == nil {
		return "", false, nil
	}
	jsonDelta, ok, err := appendGrammarToolInputJSONDelta(&state.custom.buffer, state.custom.property, delta)
	if err != nil {
		return "", false, err
	}
	present := ok || state.custom.unsent != ""
	return builder.sendCustomToolCallInput(state, jsonDelta), present, nil
}

// closeCustomToolCallInput closes the input of the custom tool call at index with the provider's complete input, if it sent one.
func (builder *assistantStreamBuilder) closeCustomToolCallInput(index int, finalInput *string) (string, bool, error) {
	state := builder.toolCalls[index]
	if state == nil || state.custom == nil {
		return "", false, nil
	}
	jsonDelta, ok, err := closeGrammarToolInputJSON(&state.custom.buffer, state.custom.property, finalInput)
	if err != nil {
		return "", false, err
	}
	present := ok || state.custom.unsent != ""
	return builder.sendCustomToolCallInput(state, jsonDelta), present, nil
}

func (builder *assistantStreamBuilder) sendCustomToolCallInput(state *streamToolCall, jsonDelta string) string {
	block := builder.partial.Content[state.contentIndex].(ToolCall)
	block.Arguments = JsonObject{state.custom.property: state.custom.buffer.Input()}
	block.argumentOrder, block.nonObjectArguments = nil, nil
	builder.partial.Content[state.contentIndex] = block
	if state.custom.unsent == "" {
		return jsonDelta
	}
	sent := state.custom.unsent + jsonDelta
	state.custom.unsent = ""
	return sent
}

func (builder *assistantStreamBuilder) setResponseMetadata(responseID, responseModel, rawStopReason, providerThinkingLevel string, endTurn *bool) {
	if responseID != "" && builder.partial.ResponseID == "" {
		builder.partial.ResponseID = responseID
	}
	if responseModel != "" && builder.partial.ResponseModel == "" {
		builder.partial.ResponseModel = responseModel
	}
	if rawStopReason != "" {
		builder.partial.RawStopReason = rawStopReason
	}
	if providerThinkingLevel != "" {
		builder.partial.ProviderThinkingLevel = providerThinkingLevel
	}
	if endTurn != nil {
		builder.partial.EndTurn = compat.Ptr(*endTurn)
	}
}

func (builder *assistantStreamBuilder) setUsage(usage *Usage) {
	if usage != nil {
		builder.partial.Usage = *usage
		builder.replacements.Usage = true
	}
}

func (builder *assistantStreamBuilder) done(reason StopReason, usage *Usage, errorMessage string) {
	builder.start()
	builder.finishBlocks()
	builder.setUsage(usage)
	builder.partial.StopReason = reason
	builder.partial.ErrorMessage = errorMessage
	builder.push(DoneEvent{Reason: reason, Message: builder.partial})
}

func (builder *assistantStreamBuilder) fail(reason StopReason, err error) {
	builder.recordTransportFailure(err)
	builder.finishBlocks()
	builder.partial.StopReason = reason
	if err != nil {
		builder.partial.ErrorMessage = builder.failureMessage(err)
	}
	builder.push(ErrorEvent{Reason: reason, Error: builder.partial})
}

// failFaux is fail for a faux provider's failure: faux.ts createErrorMessage builds the message with errorMessage before
// timestamp.
func (builder *assistantStreamBuilder) failFaux(reason StopReason, err error) {
	builder.partial.ErrorBeforeTimestamp = true
	builder.fail(reason, err)
}

// recordTransportFailure appends the provider_transport_failure diagnostic for a transport failure; the message, stop reason and events are untouched.
func (builder *assistantStreamBuilder) recordTransportFailure(err error) {
	if err == nil {
		return
	}
	builder.recordFailureResponse(err)
	if diagnostic, ok := transportFailureDiagnostic(err, builder.started); ok {
		AppendAssistantMessageDiagnostic(builder.partial, diagnostic)
	}
}

// recordFailureResponse stores the HTTP status, response headers and stream-start state of a failed request for a custom retry policy. It records
// nothing unless the request's context came from WithFailureResponse.
func (builder *assistantStreamBuilder) recordFailureResponse(err error) {
	recorder := failureResponseRecorderOf(builder.ctx)
	if recorder == nil {
		return
	}
	info := &FailureResponse{StreamStarted: builder.started}
	if own, ok := compat.AsType[*providerError](err); ok && own != nil {
		if own.status != nil {
			info.Status = *own.status
		}
	} else if reported, ok := compat.AsType[ProviderRequestError](err); ok {
		if st := reported.ProviderStatus(); st != nil {
			info.Status = *st
		}
		if hdr := reported.ProviderHeaders(); len(hdr) > 0 {
			info.Headers = headersToRecord(hdr)
		}
	}
	if info.Headers == nil {
		info.Headers = recorder.headersOf(info.Status)
	}
	builder.partial.FailureResponse = info
}

// failureMessage is the ErrorMessage recorded for err.
func (builder *assistantStreamBuilder) failureMessage(err error) string {
	message := err.Error()
	if builder.causeDetail {
		message = WithCauseDetail(err)
	} else if _, transport := compat.AsType[*nodeTransportError](err); transport && builder.transportCauseDetail {
		message = WithCauseDetail(err)
	}
	if builder.errorMessage != nil {
		return builder.errorMessage(message)
	}
	return message
}

func (builder *assistantStreamBuilder) finishBlocks() {
	builder.finishBlocksWithThinking()
}

func (builder *assistantStreamBuilder) finishBlocksWithThinking(thinkingContentIndices ...int) {
	blocks := make([]endingBlock, 0, len(builder.toolCalls)+len(thinkingContentIndices)+2)
	if builder.activeText >= 0 {
		blocks = append(blocks, endingBlock{contentIndex: builder.activeText, kind: "text"})
	}
	if builder.activeThinking >= 0 {
		blocks = append(blocks, endingBlock{contentIndex: builder.activeThinking, kind: "thinking"})
	}
	for _, contentIndex := range thinkingContentIndices {
		blocks = append(blocks, endingBlock{contentIndex: contentIndex, kind: "thinkingBlock"})
	}
	for toolIndex, tool := range builder.toolCalls {
		blocks = append(blocks, endingBlock{contentIndex: tool.contentIndex, kind: "tool", toolIndex: toolIndex})
	}
	sortEndingBlocks(blocks)
	for _, block := range blocks {
		switch block.kind {
		case "text":
			builder.endText()
		case "thinking":
			builder.endThinking()
		case "thinkingBlock":
			thinking := builder.partial.Content[block.contentIndex].(ThinkingContent)
			builder.thinkingBlockEnd(block.contentIndex, thinking.Thinking, thinking.ThinkingSignature)
		case "tool":
			builder.endToolCall(block.toolIndex)
		}
	}
}

func (builder *assistantStreamBuilder) endToolCall(index int) { builder.endToolCallWith(index, nil) }

// finalArgumentsAPI reports whether the API's tool-call end reads the complete arguments with parseToolCallArguments
// (Pi 87f9a364: anthropic-messages, bedrock-converse-stream, mistral-conversations, openai-completions and the
// openai-responses family). Google and faux build the whole call at once with their own fallback and keep
// parseStreamingJson's reading, so a non-object value such as [] stays as sent.
func finalArgumentsAPI(api API) bool {
	switch api {
	case APIAnthropicMessages, APIBedrockConverseStream, APIMistralConversations, APIOpenAICompletions, APIOpenAIResponses, APIAzureOpenAIResponses, APIOpenAICodexResponses:
		return true
	}
	return false
}

// endToolCallWith ends a tool call; finalize, when non-nil, edits the ToolCall of the end event only, as faux.ts pushes the response block while its partial message keeps the streamed block.
func (builder *assistantStreamBuilder) endToolCallWith(index int, finalize func(*ToolCall)) {
	state := builder.toolCalls[index]
	if state == nil {
		return
	}
	block := builder.partial.Content[state.contentIndex].(ToolCall)
	switch {
	case state.custom != nil:
		delta, emit, err := closeGrammarToolInputJSONState(state)
		if err != nil {
			builder.failUnfinished(StopReasonError, err)
			return
		}
		builder.partial.Content[state.contentIndex] = block
		if emit {
			builder.push(ToolCallDeltaEvent{ContentIndex: state.contentIndex, Delta: delta, Partial: builder.partial})
		}
	case finalArgumentsAPI(builder.partial.API):
		block.SetFinalArguments(state.args.Text())
	default:
		block.SetStreamingArguments(state.args.Text())
	}
	if block.ID == "" {
		// pig divergence (D120): a call streamed without an id gets a unique one, so its tool result can name it.
		block.ID = generatedToolCallID(block.Name)
	}
	builder.partial.Content[state.contentIndex] = block
	ended := block
	if finalize != nil {
		finalize(&ended)
	}
	builder.push(ToolCallEndEvent{ContentIndex: state.contentIndex, ToolCall: ended, Partial: builder.partial})
	delete(builder.toolCalls, index)
}

func (builder *assistantStreamBuilder) endText() {
	if builder.activeText < 0 {
		return
	}
	block := builder.partial.Content[builder.activeText].(TextContent)
	builder.push(TextEndEvent{ContentIndex: builder.activeText, Content: block.Text, Partial: builder.partial})
	builder.release(builder.activeText)
	builder.activeText = -1
}

func (builder *assistantStreamBuilder) endThinking() {
	if builder.activeThinking < 0 {
		return
	}
	block := builder.partial.Content[builder.activeThinking].(ThinkingContent)
	builder.push(ThinkingEndEvent{ContentIndex: builder.activeThinking, Content: block.Thinking, Partial: builder.partial})
	builder.release(builder.activeThinking)
	builder.activeThinking = -1
}

// touch records that the producer mutated partial outside a push, so that the next release of the executor publishes it. Upstream consumers read the live output object at their own tick.
func (builder *assistantStreamBuilder) touch() { builder.dirty = true }

// publishPending publishes mutations made since the last push before the producer releases execution.
func (builder *assistantStreamBuilder) publishPending() {
	if builder.dirty {
		builder.publish()
	}
}

// publishesViews reports whether pushes publish live views of the partial (publish). A producer outside the executor pushes
// emission-time snapshots.
func (builder *assistantStreamBuilder) publishesViews() bool {
	return builder.managed && builder.turn != nil
}

func (builder *assistantStreamBuilder) publish() *AssistantMessage {
	builder.dirty = false
	if builder.cell == nil {
		builder.cell = newAssistantMessageCell(builder.partial)
	} else {
		builder.cell.publishSharing(builder.partial, builder.replacements, builder.streamedArguments)
	}
	builder.replacements = assistantMessageReplacements{}
	if !builder.publishesViews() {
		// A producer outside the JavaScript-order executor pushes its construction message; Push stores an emission-time snapshot of it.
		return builder.partial
	}
	return builder.cell.view()
}

// publishedView publishes the partial and returns the message an event of this push carries as its partial.
func (builder *assistantStreamBuilder) publishedView() *AssistantMessage {
	view := builder.publish()
	if builder.partialCopy != nil {
		view = builder.partialCopy(view)
	}
	return view
}

func (builder *assistantStreamBuilder) push(event AssistantMessageEvent) {
	view := builder.publishedView()
	event = mapAssistantEventPartial(event, func(message *AssistantMessage) *AssistantMessage {
		if message == builder.partial {
			return view
		}
		return message
	})
	builder.pushView(event)
}

// pushView pushes an event whose partial is already the published view, so the event is boxed once. A delta pushes this way: it takes publishedView first and builds its event around the result.
func (builder *assistantStreamBuilder) pushView(event AssistantMessageEvent) {
	if err := builder.stream.Push(event); err != nil {
		builder.failInvariant(err)
	}
	// The stream timed the final message in place (event-stream.ts:127-128 mutates the same output object every earlier event shares), so the live view the earlier events retain shows durationMs too.
	switch event.(type) {
	case DoneEvent, ErrorEvent:
		builder.publish()
	}
	if builder.afterPush != nil {
		builder.afterPush()
	}
}

func (builder *assistantStreamBuilder) failInvariant(err error) {
	if builder.partial.StopReason == StopReasonError {
		return
	}
	builder.partial.StopReason = StopReasonError
	builder.partial.ErrorMessage = err.Error()
	_ = builder.stream.Push(ErrorEvent{Reason: StopReasonError, Error: builder.partial})
}

// streamedToolCallCounter numbers the ids generatedToolCallID gives tool calls a provider streamed without one.
var streamedToolCallCounter atomic.Int64

// generatedToolCallID is the id of a tool call streamed without one: name_<epoch ms>_<counter>, the form Pi's Google adapters generate for a missing id (google-generative-ai.ts:195-200), so it is unique across turns.
func generatedToolCallID(name string) string {
	//portlint:allow clock the id reads the wall clock as Pi's Date.now() does (google-generative-ai.ts:200); the ai package's clock seams are OAuth provider fields that do not reach the stream builder
	return name + "_" + strconv.FormatInt(time.Now().UnixMilli(), 10) + "_" + strconv.FormatInt(streamedToolCallCounter.Add(1), 10)
}

// endingBlock is a block still open when its stream ends.
type endingBlock struct {
	contentIndex int
	kind         string
	toolIndex    int
}

// sortEndingBlocks orders blocks by content index, the order their end events follow. Content indices are distinct, so the unstable sort is deterministic; the typed comparison avoids sort.Slice's reflective swapper, which allocates on every stream end.
func sortEndingBlocks(blocks []endingBlock) {
	sortx.Func(blocks, func(a, b endingBlock) int { return cmp.Compare(a.contentIndex, b.contentIndex) })
}

// closeGrammarToolInputJSONState closes the input of a custom tool call that ends without a complete input of its own.
func closeGrammarToolInputJSONState(state *streamToolCall) (string, bool, error) {
	jsonDelta, ok, err := closeGrammarToolInputJSON(&state.custom.buffer, state.custom.property, nil)
	if err != nil {
		return "", false, err
	}
	return jsonDelta, ok, nil
}

// Errors preserve the last parsed arguments but do not synthesize successful block ends.
// upstream: packages/ai/src/api/openai-completions.ts:stream
// upstream: packages/ai/src/api/openai-responses.ts:stream
func (builder *assistantStreamBuilder) failUnfinished(reason StopReason, err error) {
	compat.Clear(builder.toolCalls)
	builder.recordTransportFailure(err)
	builder.partial.StopReason = reason
	if err != nil {
		builder.partial.ErrorMessage = builder.failureMessage(err)
	}
	builder.push(ErrorEvent{Reason: reason, Error: builder.partial})
}

// Ports packages/ai/src/utils/event-stream.ts (the reaction-queue ordering a for-await consumer of EventStream observes).
// StreamContinuation reserves a FIFO continuation before its owner transfers work to another goroutine. Its owner must Run it once or Cancel it before abandoning queued work.
type StreamContinuation struct {
	turn    *continuationTurn
	started atomic.Bool
	// onReturn queues the owner's resume reaction when the callback returns, before the turn releases execution. AwaitContinuation sets it before the callback can run.
	onReturn func()
}

// WithStreamContinuations attaches a shared reaction queue without acquiring execution. Attach it before publishing a stable signal context that producers and subscribers must share by identity.
func WithStreamContinuations(ctx context.Context) context.Context {
	ctx, _ = withContinuationExecutor(ctx)
	return ctx
}

// RunStreamContinuation owns a caller's synchronous stream-creation prefix through iteration. The context must carry the shared reaction queue from WithStreamContinuations. The callback uses observation.Context(ctx) for its iterator and Yield when awaiting an already-returned stream.
func RunStreamContinuation(ctx context.Context, body func(*StreamObservation) error) error {
	_, executor := withContinuationExecutor(ctx)
	continuation := &StreamContinuation{turn: executor.newTurn()}
	return continuation.Run(body)
}

// PrepareContinuation reserves the next callback's place while the current observation still owns its synchronous prefix.
func (observation *StreamObservation) PrepareContinuation() *StreamContinuation {
	if observation == nil || observation.turn == nil {
		return nil
	}
	return &StreamContinuation{turn: observation.turn.executor.newTurn()}
}

// Run waits for the reserved continuation, runs its synchronous callback with an observation scope, and releases ownership on return. A canceled reservation returns context.Canceled without invoking the callback. The callback runs as a coroutine turn, so a long-lived callback that awaits many times hands execution to other turns without goroutine wakes; it identifies its goroutine once.
func (continuation *StreamContinuation) Run(body func(*StreamObservation) error) error {
	if !continuation.started.CompareAndSwap(false, true) {
		return errors.New("stream continuation already consumed")
	}
	result := error(context.Canceled)
	continuation.turn.run(func(turn *continuationTurn) {
		result = continuation.observe(turn, currentGoroutineID(), body)
	})
	return result
}

// StreamOwner identifies the goroutine that runs stream callbacks, so a goroutine that runs one callback after another identifies itself once instead of at each callback.
type StreamOwner struct{ id uint64 }

// CurrentStreamOwner is the owner of the calling goroutine.
func CurrentStreamOwner() StreamOwner { return StreamOwner{currentGoroutineID()} }

// RunOwned is Run for a caller that already holds its own StreamOwner: owner must be CurrentStreamOwner() of the goroutine that calls RunOwned, which is the goroutine the callback runs on. The callback runs directly on that goroutine, for a caller that runs one short callback after another.
func (continuation *StreamContinuation) RunOwned(owner StreamOwner, body func(*StreamObservation) error) error {
	if !continuation.started.CompareAndSwap(false, true) {
		return errors.New("stream continuation already consumed")
	}
	result := error(context.Canceled)
	continuation.turn.runDirect(func(turn *continuationTurn) {
		result = continuation.observe(turn, owner.id, body)
	})
	return result
}

// observe runs the callback under a new observation of turn that owner runs.
func (continuation *StreamContinuation) observe(turn *continuationTurn, owner uint64, body func(*StreamObservation) error) error {
	observation := &StreamObservation{turn: turn, owner: owner}
	turn.executor.mu.Lock()
	turn.executor.observation = observation
	turn.executor.mu.Unlock()
	if continuation.onReturn != nil {
		defer continuation.onReturn()
	}
	defer observation.end()
	return body(observation)
}

// Cancel releases an unclaimed reservation without waiting for its queue position. It returns false once Run owns the callback; that running callback must be canceled and joined by its caller.
func (continuation *StreamContinuation) Cancel() bool {
	return continuation.turn.abandon()
}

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

// Ports packages/agent/src/agent-loop.ts (the awaited event-sink continuations of the for-await loop in streamAssistantResponse).
// Ports packages/ai/src/utils/event-stream.ts (the observation of events a consumer of EventStream sees, ObserveEvents and ForwardStream).
// StreamObservation owns the synchronous part of a stream-consumer continuation. Await releases execution while an upstream asynchronous operation waits, then resumes through the same reaction queue. Its awaits are called by the callback it scopes, on the callback's goroutine.
type StreamObservation struct {
	turn *continuationTurn
	// owner is the goroutine that runs the callback this observation scopes.
	owner uint64

	mu          sync.Mutex
	suspensions int
	// detached is set from the release of the first suspension until the reaction that gives the turn execution back runs.
	detached   bool
	acquiring  bool
	ended      bool
	completion completionClass
}

// completionClass is the callback queue that settles the promise an asynchronous wait resolves.
type completionClass int

const (
	completionReady completionClass = iota
	completionTick
	completionExternal
)

type streamObservationContextKey struct{}

// Context carries the active observation through host callbacks without adding a wire field. A nil observation preserves the caller's context identity.
func (observation *StreamObservation) Context(ctx context.Context) context.Context {
	if observation == nil || observation.turn == nil {
		return ctx
	}
	ctx = context.WithValue(ctx, continuationExecutorKey{}, observation.turn.executor)
	ctx = context.WithValue(ctx, continuationTurnKey{}, observation.turn)
	return context.WithValue(ctx, streamObservationContextKey{}, observation)
}

// StreamObservationFromContext returns the host observation when the calling goroutine owns the active turn of a scoped stream continuation, or nil for any other goroutine. A callback that runs on a provider response turn while that turn holds execution belongs to that turn, even when its context was derived from a consumer that is parked in an await: an awaiting host callback must release the turn that is running, never another goroutine's turn.
func StreamObservationFromContext(ctx context.Context) *StreamObservation {
	if ctx == nil {
		return nil
	}
	observation, _ := ctx.Value(streamObservationContextKey{}).(*StreamObservation)
	if observation != nil {
		return observation.callbackObservation()
	}
	if executor, ok := ctx.Value(continuationExecutorKey{}).(*continuationExecutor); ok {
		executor.mu.Lock()
		observation = executor.observation
		executor.mu.Unlock()
		if observation == nil {
			return executor.activeProducer()
		}
		return observation.callbackObservation()
	}
	return observation
}

// callbackObservation resolves the observation a host callback derived from this one awaits through, only when the calling goroutine runs that observation's turn.
func (observation *StreamObservation) callbackObservation() *StreamObservation {
	if observation == nil || observation.turn == nil {
		return nil
	}
	executor := observation.turn.executor
	executor.mu.Lock()
	active := executor.active
	executor.mu.Unlock()
	if active == observation.turn {
		if observation.ownedByCaller() {
			return observation
		}
		return nil
	}
	if producer := executor.activeProducer(); producer != nil {
		return producer
	}
	if observation.suspendedOrResuming() && observation.ownedByCaller() {
		// No other turn runs, so a nested await on the owning goroutine is a no-op.
		return observation
	}
	return nil
}

// suspendedOrResuming reports whether the observation released execution, is reacquiring it, or has ended.
func (observation *StreamObservation) suspendedOrResuming() bool {
	observation.mu.Lock()
	defer observation.mu.Unlock()
	return observation.suspensions > 0 || observation.acquiring || observation.ended
}

// activeProducer returns the observation of the provider response turn that holds execution when the calling goroutine runs that turn, or nil.
func (executor *continuationExecutor) activeProducer() *StreamObservation {
	executor.mu.Lock()
	var producer *StreamObservation
	if executor.active != nil {
		producer = executor.active.producer
	}
	executor.mu.Unlock()
	if producer == nil || !producer.ownedByCaller() {
		return nil
	}
	return producer
}

// ownedByCaller reports whether the calling goroutine runs the callback this observation scopes.
func (observation *StreamObservation) ownedByCaller() bool {
	return observation.owner != 0 && observation.owner == currentGoroutineID()
}

// Owner is the goroutine that runs the callback this observation scopes.
func (observation *StreamObservation) Owner() StreamOwner { return StreamOwner{observation.owner} }

// Yield awaits an already resolved operation. It reserves the resume reaction before releasing execution, so synchronous completion never depends on goroutine admission.
func (observation *StreamObservation) Yield() {
	if observation == nil || observation.turn == nil {
		return
	}
	executor := observation.turn.executor
	executor.mu.Lock()
	if executor.observation == observation {
		executor.observation = nil
	}
	executor.mu.Unlock()
	suspendContinuation(observation.turn)
	executor.mu.Lock()
	executor.observation = observation
	executor.mu.Unlock()
}

// Await runs a blocking wait outside the synchronous observation and resumes in FIFO continuation order. Prepare any values that upstream reads before its await before calling Await.
func (observation *StreamObservation) Await(wait func() error) error {
	if observation == nil || observation.turn == nil {
		return wait()
	}
	resume := observation.suspend()
	err := wait()
	resume(true)
	return err
}

// AwaitContinuation is Await for a wait that ends when continuation's callback returns. The resume reaction is queued when the callback returns, before its turn releases execution, so the awaiting goroutine keeps its place ahead of any I/O completion that became ready while the callback ran, however late that goroutine is scheduled. An unclaimed or canceled continuation resumes when wait returns, as in Await.
//
// wait must return once the callback has returned: the returning callback also tells the executor that this goroutine is about to serve it, so a turn granted in between waits for this goroutine instead of waking another.
func (observation *StreamObservation) AwaitContinuation(continuation *StreamContinuation, wait func() error) error {
	if observation == nil || observation.turn == nil {
		return wait()
	}
	resume := observation.suspendWith(func(resume func(bool), suspended bool) {
		switch {
		case continuation == nil:
		case suspended:
			continuation.onReturn = func() {
				resume(false)
				observation.turn.arrive()
			}
		default:
			continuation.onReturn = func() { resume(false) }
		}
	})
	err := wait()
	resume(true)
	return err
}

// AwaitExternal is Await for a wait that Pi settles from an I/O completion or timer callback instead of a promise reaction. The continuation runs after every ready reaction, and every reaction those queue, has run, so a wait that ends while the provider's reactions are still running resumes deterministically at their end. An extension handler that awaits its process is such a wait. wait runs outside the observation, as in Await.
func (observation *StreamObservation) AwaitExternal(wait func() error) error {
	if observation == nil || observation.turn == nil {
		return wait()
	}
	resume := observation.suspend()
	err := wait()
	observation.mu.Lock()
	observation.completion = completionExternal
	observation.mu.Unlock()
	resume(true)
	return err
}

// AwaitTick is Await for a wait that Pi settles from a process.nextTick callback: the continuation runs after every ready reaction and before any I/O completion, including completions queued earlier. A synchronous pipe or file write's callback is such a wait (output-guard.ts:writeRawStdoutChunk). Node queues the callback while the caller still runs, so wait runs first, on the caller's goroutine and still holding the observation; it must not depend on the executor.
func (observation *StreamObservation) AwaitTick(wait func() error) error {
	if observation == nil || observation.turn == nil {
		return wait()
	}
	err := wait()
	for {
		observation.mu.Lock()
		if observation.ended || observation.suspensions > 0 {
			observation.mu.Unlock()
			return err
		}
		if observation.acquiring {
			// An earlier suspension's reacquire is queued: take execution back through it first.
			observation.mu.Unlock()
			observation.turn.suspend()
			continue
		}
		observation.detached = true
		observation.completion = completionTick
		drain := observation.acquireLocked()
		observation.mu.Unlock()
		if drain != nil {
			drain()
		}
		observation.turn.suspend()
		return err
	}
}

func (observation *StreamObservation) suspend() func(bool) {
	// Go 1.20 port: synchronous observations never suspend.
	return func(bool) {}
}

// suspendWith is suspend that hands the resume function to before ahead of releasing execution, so work the release admits can call it; suspended is false when the observation was already suspended or ended and resume does nothing. resume(true) returns once the turn holds execution again; resume(false) only queues the reacquire.
func (observation *StreamObservation) suspendWith(before func(resume func(bool), suspended bool)) func(bool) {
	// Go 1.20 port: synchronous observations never suspend.
	noop := func(bool) {}
	if before != nil {
		before(noop, false)
	}
	return noop
	observation.mu.Lock()
	if observation.ended || observation.suspensions > 0 {
		observation.mu.Unlock()
		noop := func(bool) {}
		if before != nil {
			before(noop, false)
		}
		return noop
	}
	if observation.acquiring {
		observation.mu.Unlock()
		observation.turn.suspend()
		return observation.suspendWith(before)
	}
	observation.suspensions++
	observation.detached = true
	observation.mu.Unlock()
	var once sync.Once
	resume := func(wait bool) {
		once.Do(func() {
			observation.mu.Lock()
			observation.suspensions--
			var drain func()
			if observation.suspensions == 0 && !observation.acquiring && !observation.ended {
				drain = observation.acquireLocked()
			}
			observation.mu.Unlock()
			if drain != nil {
				drain()
			}
		})
		if wait {
			observation.turn.suspend()
		}
	}
	if before != nil {
		before(resume, true)
	}
	observation.turn.detach()
	return resume
}

// acquireLocked queues the reaction that gives the observation's turn execution back, in the queue its completion class names.
func (observation *StreamObservation) acquireLocked() func() {
	observation.acquiring = true
	executor := observation.turn.executor
	queue := &executor.ready
	switch observation.completion {
	case completionTick:
		queue = &executor.ticks
	case completionExternal:
		queue = &executor.external
	}
	observation.completion = completionReady
	return executor.queueDeferred(queue, continuationJob{acquire: observation})
}

// acquire is the reaction acquireLocked queued: the observation becomes the executor's again and its turn is granted execution.
func (observation *StreamObservation) acquire() {
	executor := observation.turn.executor
	executor.mu.Lock()
	executor.observation = observation
	executor.mu.Unlock()
	observation.mu.Lock()
	observation.acquiring = false
	observation.detached = false
	observation.mu.Unlock()
	observation.turn.grant()
}

func (observation *StreamObservation) end() {
	observation.mu.Lock()
	observation.ended = true
	if observation.detached {
		// A suspension is still out: take execution back before the callback's turn returns.
		var drain func()
		if !observation.acquiring {
			drain = observation.acquireLocked()
		}
		observation.mu.Unlock()
		if drain != nil {
			drain()
		}
		observation.turn.suspend()
	} else {
		observation.mu.Unlock()
	}
	observation.turn.executor.mu.Lock()
	if observation.turn.executor.observation == observation {
		observation.turn.executor.observation = nil
	}
	observation.turn.executor.mu.Unlock()
}

// ObservationContext attaches this stream's continuation executor to owned setup and forwarding work.
func (stream *AssistantMessageEventStream) ObservationContext(ctx context.Context) context.Context {
	stream.mu.Lock()
	if stream.executor == nil {
		_, stream.executor = withContinuationExecutor(ctx)
	}
	executor := stream.executor
	stream.mu.Unlock()
	return context.WithValue(ctx, continuationExecutorKey{}, executor)
}

// ForwardStream awaits and forwards one source iterator without observing or cloning its partial references. Its caller owns setup, cancellation, errors and draining. A caller that owns the running turn forwards in it, so the source it just created cannot advance before the first await; any other caller acquires the queue, and a source it created earlier may already have run ahead.
func (stream *AssistantMessageEventStream) ForwardStream(ctx context.Context, source *AssistantMessageEventStream) error {
	ctx = stream.ObservationContext(ctx)
	executor := stream.executor
	var failure error
	forward := func(turn *continuationTurn) {
		observation := context.WithValue(compat.WithoutCancel(ctx), continuationTurnKey{}, turn)
		result, err := forwardEvents(turn, observation, source, stream.Push)
		if err != nil {
			failure = err
			return
		}
		stream.End(result)
	}
	if owned := ownedContinuationTurn(ctx, executor); owned != nil {
		forward(owned)
	} else {
		executor.run(forward)
	}
	return failure
}

// ObserveEvents yields the same FIFO as Events and exposes the continuation scope for callers that await asynchronous event handling.
func (stream *AssistantMessageEventStream) ObserveEvents(ctx context.Context) port120iter.Seq2[*StreamObservation, AssistantMessageEvent] {
	return stream.observeEvents(ctx, true)
}

// ObservePublishedEvents is ObserveEvents without refreshing each event's partial at delivery. A caller hands an event to a reader only through RefreshEvent, called at the tick the event arrives, before anything awaits; a caller that reads nothing of an event skips the copy.
func (stream *AssistantMessageEventStream) ObservePublishedEvents(ctx context.Context) port120iter.Seq2[*StreamObservation, AssistantMessageEvent] {
	return stream.observeEvents(ctx, false)
}

//perf:hot
func (stream *AssistantMessageEventStream) observeEvents(ctx context.Context, materialize bool) port120iter.Seq2[*StreamObservation, AssistantMessageEvent] {
	if ctx == nil {
		panic("assistant message event stream: nil iterator context")
	}
	// Go 1.20 port: this was a continuation-turn consumer built on port120iter.Pull
	// runtime coroutines. Read the stream's queue and waiters synchronously;
	// observations carry no turn, so the callbacks run without microtask
	// ordering.
	return func(yield func(*StreamObservation, AssistantMessageEvent) bool) {
		owner := currentGoroutineID()
		for {
			stream.mu.Lock()
			if len(stream.queue) > 0 {
				event := stream.queue[0]
				stream.queue = stream.queue[1:]
				stream.mu.Unlock()
				observation := &StreamObservation{owner: owner}
				if !yield(observation, stream.deliver(event, materialize)) {
					return
				}
				continue
			}
			if stream.terminal {
				stream.mu.Unlock()
				return
			}
			if ctx.Err() != nil {
				stream.mu.Unlock()
				return
			}
			ready := make(chan eventDelivery, 1)
			waiter := &eventWaiter{onReady: func(delivery eventDelivery) func() {
				ready <- delivery
				return nil
			}}
			stream.waiters = append(stream.waiters, waiter)
			stream.mu.Unlock()
			select {
			case delivery := <-ready:
				if delivery.done {
					return
				}
				observation := &StreamObservation{owner: owner}
				if !yield(observation, stream.deliver(delivery.event, materialize)) {
					return
				}
			case <-ctx.Done():
				stream.mu.Lock()
				for i, candidate := range stream.waiters {
					if candidate == waiter {
						stream.waiters = append(stream.waiters[:i], stream.waiters[i+1:]...)
						break
					}
				}
				stream.mu.Unlock()
				return
			}
		}
	}
}

// ShallowCapture is ShallowCopy taken now and copied later. Capture records what ShallowCopy would copy, without copying message data or parsing deferred tool arguments: a live view's published state is immutable once published and its nested-object references keep their identity, so the copy ShallowCopy builds from the capture at any later time equals the copy ShallowCopy would have built at the capture. A consumer that may never read the copy pays only for the capture.
type ShallowCapture struct {
	// current and references are what the view's observation captured at the cell's publication seq; cell is the producer cell the view reads. A message that is not a live view is kept in plain: it is an immutable emission-time snapshot (or a caller's message that nothing changes while the capture is held).
	current    AssistantMessage
	references assistantMessageReferences
	cell       *assistantMessageCell
	seq        uint64
	plain      *AssistantMessage
}

// Capture records message as it is now. Nil captures nil.
func (capture *ShallowCapture) Capture(message *AssistantMessage) {
	if message == nil || message.observation == nil {
		*capture = ShallowCapture{plain: message}
		return
	}
	current, references, seq := message.observation.capture(message)
	*capture = ShallowCapture{current: current, references: references, cell: message.observation.cell, seq: seq}
}

// Publication is the captured message's Publication at the capture: the producer cell and its publication count for a live view, (0, 0) otherwise. The copies the capture returns hold the state of that publication.
func (capture *ShallowCapture) Publication() (cell uintptr, seq uint64) {
	if capture.cell == nil {
		return 0, 0
	}
	return uintptr(unsafe.Pointer(capture.cell)), capture.seq //nolint:gosec // G103: the address is only an identity token for the publication cell; it is never converted back to a pointer or dereferenced
}

// ShallowCopy returns what message.ShallowCopy returned at the capture.
func (capture *ShallowCapture) ShallowCopy() *AssistantMessage {
	if capture.cell == nil {
		return capture.plain.ShallowCopy()
	}
	copy := clonePublishedAssistantMessage(capture.current)
	references := capture.references
	copy.observation = &assistantMessageObservation{cell: capture.cell, shallow: &references, seq: capture.seq}
	return &copy
}

// Observe returns what message.ShallowCopy().Observe() returned at the capture: owned message data at that publication.
func (capture *ShallowCapture) Observe() *AssistantMessage {
	if capture.cell == nil {
		return capture.plain.ShallowCopy().Observe()
	}
	owned := clonePublishedAssistantMessage(capture.current)
	return &owned
}

func (builder *assistantStreamBuilder) runResponse(run func() error) {
	stackprime.Prime()
	if builder.abort != nil {
		defer builder.abort()
	}
	if err := run(); err != nil {
		reason := StopReasonError
		if builder.ctx.Err() != nil {
			reason = StopReasonAborted
		}
		_ = builder.responseTurn(func() error {
			builder.failUnfinished(reason, err)
			return nil
		})
	}
}

// streamedBlocks keeps, for the open blocks of one streamed message, the buffers that make a delta append in amortized constant time. A block ends with release.
type streamedBlocks struct {
	accumulated map[accumulatorKey]*accumulatedString
}

// accumulatorField is the string of a block that grows.
type accumulatorField uint8

const (
	contentField accumulatorField = iota
	signatureField
)

// accumulatorKey names one growing string of a block.
type accumulatorKey struct {
	contentIndex int
	field        accumulatorField
}

// appendContent is current+delta for the content of the block at contentIndex, with the bytes of earlier deltas kept in one growing buffer instead of copied per delta.
func (blocks *streamedBlocks) appendContent(contentIndex int, current, delta string) string {
	return blocks.appendString(accumulatorKey{contentIndex: contentIndex}, current, delta)
}

// appendSignature is appendContent for the signature of the block.
func (blocks *streamedBlocks) appendSignature(contentIndex int, current, delta string) string {
	return blocks.appendString(accumulatorKey{contentIndex: contentIndex, field: signatureField}, current, delta)
}

func (blocks *streamedBlocks) appendString(key accumulatorKey, current, delta string) string {
	accumulated := blocks.accumulated[key]
	if accumulated == nil {
		if blocks.accumulated == nil {
			blocks.accumulated = map[accumulatorKey]*accumulatedString{}
		}
		accumulated = &accumulatedString{}
		blocks.accumulated[key] = accumulated
	}
	return accumulated.append(current, delta)
}

// release drops the growing buffers of a block that ended.
func (blocks *streamedBlocks) release(contentIndex int) {
	delete(blocks.accumulated, accumulatorKey{contentIndex: contentIndex})
	delete(blocks.accumulated, accumulatorKey{contentIndex: contentIndex, field: signatureField})
}

// ParseStreamingJson incrementally reconstructs a streamed tool-argument object.
// Invalid or incomplete input returns the object prefix parsed so far, or an
// empty object when no object prefix is available.
func ParseStreamingJson(input string) JsonObject {
	return parseStreamingJsonObject(input)
}

// parseStreamingJsonObject mirrors Pi's total parseStreamingJson contract for
// streamed tool arguments: strict and repaired JSON first, partial parsing second,
// and an empty object when neither can produce an object.
func parseStreamingJsonObject(input string) JsonObject {
	arguments, _ := parseStreamingJsonArguments(input)
	return arguments
}

// parseStreamingJsonArguments is parseStreamingJsonObject with the member order of the parsed text. The order is nil when every object of the result is in sorted order.
func parseStreamingJsonArguments(input string) (JsonObject, schemaObjectOrder) {
	arguments, order, nonObject := parseStreamingJsonValue(input)
	if nonObject != nil {
		return JsonObject{}, nil
	}
	return arguments, order
}

// parseStreamingJsonValue is parseStreamingJsonArguments that also returns the value of a result that is not an object ([], null, 5, "s"), as the
// JSON text JSON.stringify writes for it. Pi's parseStreamingJson returns such a value as it is; the object is nil when the value is returned.
func parseStreamingJsonValue(input string) (JsonObject, schemaObjectOrder, json.RawMessage) {
	if strings.TrimSpace(input) == "" {
		return JsonObject{}, nil, nil
	}
	if object, order, ok := parseValidJSONObject(input); ok {
		return object, order, nil
	}
	return parseStreamingJsonValueAfterFastPath(input)
}

// parseStreamingJsonValueAfterFastPath is parseStreamingJsonValue for text parseValidJSONObject did not read: the strict
// parse of the text and of its repair, then the partial parse.
func parseStreamingJsonValueAfterFastPath(input string) (JsonObject, schemaObjectOrder, json.RawMessage) {
	candidates := []string{input, repairJSON(input)}
	for _, candidate := range candidates {
		if trimmed := jsstring.Trim(candidate); trimmed != "" && trimmed[0] != '{' && jsonwire.Valid(trimmed) {
			if value, ok := jsonParseValue(trimmed); ok {
				order, err := readSchemaObjectOrder([]byte(trimmed))
				if err != nil {
					order = nil
				}
				return nil, nil, nonObjectArgumentsJSON(value, order)
			}
		}
		var strict JsonObject
		if sdkjson.Unmarshal([]byte(candidate), &strict) != nil {
			strict = nil
			if jsonwire.Valid(candidate) {
				// Valid JSON that encoding/json refuses is a number out of float64 range, which JSON.parse reads as an infinity.
				if value, ok := jsonParseValue(candidate); ok {
					if object, isObject := value.(map[string]any); isObject {
						strict = JsonObject(nonFiniteToNull(object).(map[string]any))
					}
				}
			}
		}
		if strict != nil {
			strict = JsonObject(nonFiniteToNull(map[string]any(strict)).(map[string]any))
			order, err := readSchemaObjectOrder([]byte(candidate))
			if err != nil {
				order = nil
			}
			return strict, order, nil
		}
	}
	// parseStreamingJson: partialParse(text), and only when it throws partialParse(repairJson(text)). Either result is returned as parsed, a value that is not an object included.
	for _, candidate := range candidates {
		parser := partialJSONParser{input: jsstring.Trim(candidate)}
		if parser.input == "" {
			continue
		}
		if value, ok := parser.parseAny(""); ok {
			if object, ok := value.(map[string]any); ok && object != nil {
				return JsonObject(nonFiniteToNull(object).(map[string]any)), parser.order, nil
			}
			if value == nil {
				// `result ?? {}`: the partial parser's null (and undefined) is the empty object, unlike a strict parse of "null".
				return JsonObject{}, nil, nil
			}
			return nil, nil, nonObjectArgumentsJSON(value, parser.order)
		}
	}
	return JsonObject{}, nil, nil
}

// partialJSONParser is partial-json 0.1.7's _parseJSON (the parser behind Pi's parseStreamingJson) with every Allow flag set. It reads text by
// UTF-16-agnostic byte index: every delimiter it tests is ASCII, and substring bounds come only from indexes it has already walked.
type partialJSONParser struct {
	input string
	index int
	order schemaObjectOrder
	// objectProtoNull is the protoNull state of the object parseMembers returned last; parseMembers reads it right after a member value that is an object.
	objectProtoNull bool
}

// parseValidJSONObject is the first candidate of parseStreamingJsonValue when it succeeds: input whose trimmed text is
// valid JSON with an object at the top, decoded once with its member order. ok is false for anything else, which the
// full path handles (a value that is not an object, a number out of float64 range, text the repair would change).
func parseValidJSONObject(input string) (JsonObject, schemaObjectOrder, bool) {
	trimmed := jsstring.Trim(input)
	if trimmed == "" || trimmed[0] != '{' {
		return nil, nil, false
	}
	var strict JsonObject
	if sdkjson.Unmarshal([]byte(input), &strict) != nil || strict == nil {
		return nil, nil, false
	}
	order, err := readSchemaObjectOrder([]byte(input))
	if err != nil {
		order = nil
	}
	return JsonObject(nonFiniteToNull(map[string]any(strict)).(map[string]any)), order, true
}

// nonFiniteToNull replaces the Infinity, -Infinity and NaN that partial-json produces (and JSON.parse produces for 1e400) with null, and -0 with 0.
// Pi keeps either number in memory but every serialization of it, JSON.stringify, writes null or 0 (as String writes "0" for -0). Go's encoding/json
// refuses to serialize a non-finite float at all, so a tool-argument object that held one could not be sent or stored, and it writes -0 as "-0".
func nonFiniteToNull(value any) any {
	switch typed := value.(type) {
	case float64:
		if math.IsInf(typed, 0) || math.IsNaN(typed) {
			return nil
		}
		if typed == 0 {
			return 0.0
		}
	case []any:
		for i, item := range typed {
			typed[i] = nonFiniteToNull(item)
		}
	case map[string]any:
		for key, item := range typed {
			typed[key] = nonFiniteToNull(item)
		}
	}
	return value
}

// jsSubstring is String.prototype.substring: bounds are clamped to the string and swapped when start is past end.
func jsSubstring(text string, start, end int) string {
	start, end = compat.Min(compat.Max(start, 0), len(text)), compat.Min(compat.Max(end, 0), len(text))
	if start > end {
		start, end = end, start
	}
	return text[start:end]
}

// jsonParseValue is JSON.parse on text: JSON grammar, surrounding JSON whitespace allowed, a number out of range read as an infinity.
func jsonParseValue(text string) (any, bool) {
	if !jsonwire.Valid(text) {
		return nil, false
	}
	// sdkjson keeps a lone surrogate escape as one UTF-16 unit, as JSON.parse does. Unmarshal reads a number as
	// strconv.ParseFloat does; only a literal out of float64 range fails it, and the Number path reads that one as the
	// infinity JSON.parse gives. A Decoder allocates its refill buffer per call, so it runs only for that case.
	var direct any
	if sdkjson.Unmarshal([]byte(text), &direct) == nil {
		return direct, true
	}
	decoder := sdkjson.NewDecoder(strings.NewReader(text))
	decoder.UseNumber()
	var value any
	if decoder.Decode(&value) != nil {
		return nil, false
	}
	return numbersToFloats(value), true
}

func numbersToFloats(value any) any {
	switch typed := value.(type) {
	case json.Number:
		number, _ := strconv.ParseFloat(typed.String(), 64) // an out-of-range literal parses to the infinity JSON.parse gives
		return number
	case []any:
		for i, item := range typed {
			typed[i] = numbersToFloats(item)
		}
	case map[string]any:
		for key, item := range typed {
			typed[key] = numbersToFloats(item)
		}
	}
	return value
}

func (parser *partialJSONParser) charAt(index int) (byte, bool) {
	if index < 0 || index >= len(parser.input) {
		return 0, false
	}
	return parser.input[index], true
}

// parseAny is parseAny: false is a thrown PartialJSON or MalformedJSON. path keys the member order the parser records; only a container reads it.
func (parser *partialJSONParser) parseAny(path string) (any, bool) {
	parser.skipBlank()
	text := parser.input
	if parser.index >= len(text) {
		return nil, false
	}
	switch text[parser.index] {
	case '"':
		return parser.parseStr()
	case '{':
		return parser.parseObj(path)
	case '[':
		return parser.parseArr(path)
	}
	rest := text[parser.index:]
	literal := func(name string, value any) (any, bool) {
		if strings.HasPrefix(rest, name) || (len(rest) < len(name) && strings.HasPrefix(name, rest)) {
			parser.index += len(name)
			return value, true
		}
		return nil, false
	}
	if value, ok := literal("null", nil); ok {
		return value, true
	}
	if value, ok := literal("true", true); ok {
		return value, true
	}
	if value, ok := literal("false", false); ok {
		return value, true
	}
	if value, ok := literal("Infinity", math.Inf(1)); ok {
		return value, true
	}
	const negativeInfinity = "-Infinity"
	if strings.HasPrefix(rest, negativeInfinity) || (len(rest) > 1 && len(rest) < len(negativeInfinity) && strings.HasPrefix(negativeInfinity, rest)) {
		parser.index += len(negativeInfinity)
		return math.Inf(-1), true
	}
	if value, ok := literal("NaN", math.NaN()); ok {
		return value, true
	}
	return parser.parseNum()
}

func (parser *partialJSONParser) parseStr() (any, bool) {
	text := parser.input
	start := parser.index
	escape := false
	parser.index++
	for parser.index < len(text) && (text[parser.index] != '"' || (escape && text[parser.index-1] == '\\')) {
		escape = text[parser.index] == '\\' && !escape
		parser.index++
	}
	if character, ok := parser.charAt(parser.index); ok && character == '"' {
		parser.index++
		value, ok := jsonParseValue(jsSubstring(text, start, parser.index-boolToInt(escape)))
		return value, ok
	}
	return parser.unterminatedStr(start, escape)
}

// unterminatedStr is the tail of parseStr for a string that runs to the end of the input; escape is whether the input ends inside an escape.
func (parser *partialJSONParser) unterminatedStr(start int, escape bool) (any, bool) {
	text := parser.input
	if value, ok := jsonParseValue(jsSubstring(text, start, parser.index-boolToInt(escape)) + `"`); ok {
		return value, true
	}
	return jsonParseValue(jsSubstring(text, start, strings.LastIndex(text, `\`)) + `"`)
}

func boolToInt(value bool) int {
	if value {
		return 1
	}
	return 0
}

func (parser *partialJSONParser) parseObj(path string) (any, bool) {
	parser.index++
	parser.skipBlank()
	return parser.parseMembers(path, map[string]any{}, nil, false)
}

// parseMembers reads the members of the object at path from parser.index, adding them to object and keys.
// partial-json assigns obj[key] = value, so a "__proto__" member runs Object.prototype's setter while the object's prototype chain reaches it: null makes the object's prototype null, an object or array replaces the prototype, and any other value is ignored; none of these makes a property. The setter is out of reach once the prototype is null, or is an object whose own chain ends without it (its prototype was set to null, or to such an object) or that holds an own "__proto__" member; a later "__proto__" member is then an ordinary member. An array's chain always reaches the setter. protoNull is that state; it is true on entry when the object was resumed after such a member. Apart from that case a `__proto__` member of streamed tool arguments is dropped, as Pi's parser drops it, and it stays so: it must not reach extension JavaScript as an own key.
func (parser *partialJSONParser) parseMembers(path string, object map[string]any, keys []string, protoNull bool) (any, bool) {
	defer func() {
		parser.objectProtoNull = protoNull
		if enumerated := unsortedKeyOrder(keys); enumerated != nil {
			if parser.order == nil {
				parser.order = schemaObjectOrder{}
			}
			parser.order[path] = enumerated
		}
	}()
	for {
		if character, ok := parser.charAt(parser.index); ok && character == '}' {
			break
		}
		parser.skipBlank()
		if parser.index >= len(parser.input) {
			return object, true
		}
		key, ok := parser.parseStr()
		if !ok {
			return object, true
		}
		parser.skipBlank()
		parser.skipUnit() // the colon, whatever it is
		name, _ := key.(string)
		_, repeated := object[name]
		var replaced schemaObjectOrder
		if repeated && parser.order != nil {
			// obj[key] = value keeps the first position and the new value's member order replaces the old one's.
			replaced = parser.order.dropSubtree(schemaPath(path, name))
		}
		value, ok := parser.parseAny(parser.childPath(path, name))
		if !ok {
			// The value threw: the object is returned as it is, and the caller reads on from here.
			maps.Copy(parser.order, replaced)
			return object, true
		}
		if name != "__proto__" || protoNull {
			if !repeated {
				keys = append(keys, name)
			}
			object[name] = value
		} else {
			switch typed := value.(type) {
			case nil:
				protoNull = true
			case map[string]any:
				_, ownProto := typed["__proto__"]
				protoNull = ownProto || parser.objectProtoNull
			}
		}
		parser.skipBlank()
		if character, ok := parser.charAt(parser.index); ok && character == ',' {
			parser.index++
		}
	}
	parser.index++
	return object, true
}

func (parser *partialJSONParser) parseArr(path string) (any, bool) {
	parser.index++
	values := []any{}
	for {
		if character, ok := parser.charAt(parser.index); ok && character == ']' {
			break
		}
		value, ok := parser.parseAny(parser.childPath(path, strconv.Itoa(len(values))))
		if !ok {
			return values, true
		}
		values = append(values, value)
		parser.skipBlank()
		if character, ok := parser.charAt(parser.index); ok && character == ',' {
			parser.index++
		}
	}
	parser.index++
	return values, true
}

func (parser *partialJSONParser) parseNum() (any, bool) {
	text := parser.input
	if parser.index == 0 {
		if text == "-" {
			return nil, false
		}
		if value, ok := jsonParseValue(text); ok {
			return value, true
		}
		return jsonParseValue(jsSubstring(text, 0, strings.LastIndex(text, "e")))
	}
	start := parser.index
	if character, ok := parser.charAt(parser.index); ok && character == '-' {
		parser.index++
	}
	for parser.index < len(text) && !strings.ContainsRune(",]}", rune(text[parser.index])) {
		parser.index++
	}
	literal := jsSubstring(text, start, parser.index)
	if value, ok := jsonParseValue(literal); ok {
		return value, true
	}
	if literal == "-" {
		return nil, false
	}
	return jsonParseValue(jsSubstring(text, start, strings.LastIndex(text, "e")))
}

// skipUnit is `index++` over one UTF-16 unit: a character outside the BMP is two units, and skipping its first byte leaves what the read
// of its second unit finds, a lone surrogate no value starts with.
func (parser *partialJSONParser) skipUnit() {
	if parser.index >= len(parser.input) {
		parser.index++
		return
	}
	rest := parser.input[parser.index:]
	_, size := utf8.DecodeRuneInString(rest)
	// A lone surrogate, which a Go string holds as WTF-8: ED A0..BF 80..BF, the three-byte encoding of U+D800..U+DFFF.
	const surrogateLen = len("\xed\xa0\x80")
	if size == 1 && len(rest) >= surrogateLen && rest[0] == 0xed && rest[1] >= 0xa0 && rest[1] <= 0xbf && rest[2]&0xc0 == 0x80 {
		size = surrogateLen
	}
	if size == 4 {
		size = 1
	}
	parser.index += size
}

func (parser *partialJSONParser) skipBlank() {
	for parser.index < len(parser.input) && strings.ContainsRune(" \n\r\t", rune(parser.input[parser.index])) {
		parser.index++
	}
}

// childPath is the path of the member the parser is about to read, or "" when that member is not a container and never reads it.
func (parser *partialJSONParser) childPath(parent, segment string) string {
	parser.skipBlank()
	if parser.index < len(parser.input) && (parser.input[parser.index] == '{' || parser.input[parser.index] == '[') {
		return schemaPath(parent, segment)
	}
	return ""
}

// Incremental, tolerant parsing of JSON text that arrives in pieces, such as streamed tool-call arguments. It ports Pi's
// StreamingJsonParser (packages/ai/src/utils/streaming-json.ts): Append reads each piece once, so a stream costs time and memory
// linear in its length, and Snapshot returns the value of the text read so far. A snapshot never changes once returned: the parser
// copies the containers that are still open (the open path) into every new snapshot and shares completed containers and strings.
// The rules for incomplete text follow ParseStreamingJson:
//
//   - An unterminated string shows the characters read so far; an unterminated escape is held back until complete.
//   - An unterminated container shows the members and elements read so far.
//   - A member whose key or value has not started is omitted.
//   - An unterminated literal shows its value once it is a prefix of true, false or null; an unterminated number shows its value
//     when the digits read so far form a number (an exponent without digits is ignored).
//
// Malformed text is read leniently, the way repairJson and ParseStreamingJson treat it: raw control characters in strings are
// kept, an invalid escape such as \d stays literal text, missing commas and colons are tolerated, values in invalid positions
// and unknown words are dropped, and text after the root value is ignored. The parser never fails. Callers that need the exact
// value of the finished text parse it once, with parseToolCallArguments.
//
// Cost: copying the open path costs its member and element count. Each Append earns copy credit proportional to its length plus
// a constant; Snapshot spends it and returns the previous snapshot while the open path costs more than the credit. So a document
// that keeps a very large container open shows a preview that lags a little behind the text, and no input makes the total work
// grow faster than the text.

// JSONPath is a path from the root value: member keys (string) and array indices (int).
type JSONPath []any

// JSONChange is one change a piece of text made to the value: "set" when a key, an array item or a finished value appears (a
// new string is set once with its first text, a container empty), "append" when the piece extended an open string. Unterminated
// numbers and literals are not reported until they end. A container nested more than 32 levels deep is reported as one set of
// its whole value when it closes, so paths stay short.
type JSONChange struct {
	Kind  string // "set" or "append"
	Path  JSONPath
	Value any    // set
	Text  string // append
}

const (
	jsonChangeSet    = "set"
	jsonChangeAppend = "append"

	// streamingMaxReportedDepth: changes are reported at most this deep, so a path costs O(1) to build.
	streamingMaxReportedDepth = 32
	// Copy credit per append and per appended character. The floor keeps small documents fresh at every snapshot.
	streamingCreditPerAppend    = 256
	streamingCreditPerCharacter = 8
	// An unterminated number longer than this is not shown until it ends, so Snapshot stays cheap.
	streamingMaxPendingScalarLength = 64
)

type streamingSlotKind uint8

const (
	slotRoot streamingSlotKind = iota + 1
	slotMember
	slotElement
)

// streamingSlot is where a value sits in its parent; nil for a value in an invalid position, which is read but dropped.
type streamingSlot struct {
	kind  streamingSlotKind
	key   string
	index int
}

type streamingPhase uint8

const (
	phaseKey streamingPhase = iota
	phaseColon
	phaseValue
	phaseComma
)

// streamingFrame is an open object or array. Its container is never handed out while open; snapshots get copies.
type streamingFrame struct {
	isArray bool
	object  map[string]any
	keys    []string // an object's keys in the order they were first read
	array   []any
	slot    *streamingSlot
	// path is where the container sits when its changes are reported; nil when it is in an invalid position.
	path          JSONPath
	hasPath       bool
	reportsInside bool
	// size is the member or element count: what a copy of the container costs.
	size   int
	key    string
	hasKey bool
	phase  streamingPhase
}

// streamingOpenChange is a change still being extended by the piece being read.
type streamingOpenChange struct {
	kind  string
	path  JSONPath
	value any
	text  string
}

// streamingOpenString is an unterminated string.
type streamingOpenString struct {
	isKey bool
	slot  *streamingSlot
	text  strings.Builder
	// high is a pending high surrogate read from a \u escape (0 for none): a JavaScript string shows it as a lone unit until its
	// low surrogate arrives.
	high rune
	// escape is the escape read so far: "" for none, otherwise a backslash and up to five more characters.
	escape  string
	path    JSONPath
	hasPath bool
	change  *streamingOpenChange
	// validLen is the length of the prefix of text already found valid UTF-8, which ends between two characters.
	validLen int
}

// StreamingJSONParser is the incremental, tolerant JSON parser described above.
type StreamingJSONParser struct {
	root     any
	hasRoot  bool
	done     bool
	stack    []*streamingFrame
	str      *streamingOpenString
	scalar   string
	scalarSl *streamingSlot
	// pathCost is the sum of size+1 over the open path: what a fresh snapshot copies.
	pathCost int
	credit   int
	dirty    bool

	snapshotValue   any
	snapshotDefined bool
	snapshotOrder   schemaObjectOrder
	snapshotVersion uint64
	snapshotValid   bool
	// invalid is set once a finished string or key is not valid UTF-8 (or WTF-8, for a value); every later snapshot is then not
	// valid.
	invalid bool
	// quiet stops the parser from recording the changes Append returns, for a caller that reads only Snapshot.
	quiet bool

	// order holds the member order of completed containers by path.
	order   schemaObjectOrder
	changes []*streamingOpenChange
}

// StreamingJSONSnapshot is the value of the text read so far.
type StreamingJSONSnapshot struct {
	// Value is nil before a value starts (Defined is false); otherwise a plain JSON value that never changes afterwards.
	Value   any
	Defined bool
	// Order is the member order of the objects in Value that are not in sorted order, by path.
	Order schemaObjectOrder
	// valid is true when every string in Value is valid UTF-8 or WTF-8 and every key is valid UTF-8: Value is then what
	// cloneArgumentsValue returns for it (a number that is not finite is copied as it is), so a holder in this package may keep it as
	// the immutable copy of itself.
	valid bool
	// Version changes whenever Snapshot made a fresh copy.
	Version uint64
}

// Append reads the next piece of text and returns the changes it made, in order. It costs time linear in the length of text.
func (p *StreamingJSONParser) Append(text string) []JSONChange {
	p.credit += streamingCreditPerAppend + streamingCreditPerCharacter*jsstring.Length(text)
	p.changes = p.changes[:0]
	if p.str != nil {
		p.str.change = nil
	}
	index := 0
	for index < len(text) && !p.done {
		switch {
		case p.str != nil:
			index = p.readString(p.str, text, index)
		case p.scalar != "":
			index = p.readScalar(text, index)
		default:
			r, size := utf8.DecodeRuneInString(text[index:])
			if r == utf8.RuneError && size == 1 {
				// A byte that is not UTF-8 starts a scalar word that is dropped when it ends, as an unknown character does.
				p.structural(text[index : index+1])
			} else {
				p.structural(text[index : index+size])
			}
			index += size
		}
	}
	if len(p.changes) == 0 {
		return nil
	}
	changes := make([]JSONChange, len(p.changes))
	for i, change := range p.changes {
		changes[i] = JSONChange{Kind: change.kind, Path: change.path, Value: change.value, Text: change.text}
	}
	return changes
}

// Snapshot returns the value of the text read so far. It returns the previous snapshot (same Version) while the text read since
// did not change the value, or while a fresh copy of the open path is not yet paid for.
func (p *StreamingJSONParser) Snapshot() StreamingJSONSnapshot {
	if p.dirty {
		pending := p.pendingScalar()
		cost := p.pathCost
		if pending != nil {
			cost++
		}
		if cost <= p.credit {
			p.credit -= cost
			p.dirty = false
			p.snapshotValue, p.snapshotDefined, p.snapshotOrder = p.copyOpenPath(pending)
			p.snapshotValid = p.valueIsValid()
			p.snapshotVersion++
		}
	}
	return StreamingJSONSnapshot{Value: p.snapshotValue, Defined: p.snapshotDefined, Order: p.snapshotOrder, valid: p.snapshotValid, Version: p.snapshotVersion}
}

// valueIsValid reports whether the snapshot just copied holds only what cloneArgumentsValue copies as it is: every finished string
// valid UTF-8 or WTF-8 (invalid is sticky once one is not) and the string being read valid so far. A number that is not finite is
// copied as it is too, so it does not count.
func (p *StreamingJSONParser) valueIsValid() bool {
	if p.invalid {
		return false
	}
	return p.str == nil || p.str.isKey || p.str.slot == nil || p.str.valid()
}

// readString reads string characters from start until the string ends or the text does; it returns the next index.
func (p *StreamingJSONParser) readString(open *streamingOpenString, text string, start int) int {
	runStart := start
	for index := start; index < len(text); index++ {
		char := text[index]
		if open.escape != "" {
			if p.continueEscape(open, text[index]) {
				runStart = index + 1
				continue
			}
			// Not part of the escape: read it as a normal string character below.
			runStart = index
		}
		if char == '"' {
			if index > runStart {
				p.appendString(open, text[runStart:index])
			}
			p.endString(open)
			return index + 1
		}
		if char == '\\' {
			if index > runStart {
				p.appendString(open, text[runStart:index])
			}
			open.escape = "\\"
			runStart = index + 1
		}
	}
	if len(text) > runStart {
		p.appendString(open, text[runStart:])
	}
	return len(text)
}

// readScalar reads number or literal characters from start up to the next delimiter; it returns the delimiter's index.
func (p *StreamingJSONParser) readScalar(text string, start int) int {
	end := start
	for end < len(text) && !streamingDelimiter(text[end]) {
		end++
	}
	if end > start {
		p.scalar += text[start:end]
		if p.scalarSl != nil {
			p.dirty = true
		}
	}
	if end < len(text) {
		p.endScalar()
	}
	return end
}

// structural handles one character outside strings.
func (p *StreamingJSONParser) structural(char string) {
	switch char {
	case " ", "\t", "\n", "\r":
	case `"`:
		p.startString()
	case "{":
		p.openContainer(false)
	case "[":
		p.openContainer(true)
	case "}", "]":
		p.closeContainer()
	case ":":
		if frame := p.top(); frame != nil && !frame.isArray && frame.phase == phaseColon {
			frame.phase = phaseValue
		}
	case ",":
		if frame := p.top(); frame != nil {
			if frame.isArray {
				frame.phase = phaseValue
			} else {
				frame.phase = phaseKey
			}
		}
	default:
		p.scalar = char
		p.scalarSl = p.valueSlot()
		if p.scalarSl != nil {
			p.dirty = true
		}
	}
}

func (p *StreamingJSONParser) top() *streamingFrame {
	if len(p.stack) == 0 {
		return nil
	}
	return p.stack[len(p.stack)-1]
}

// valueSlot is where a value starting now goes, or nil when this position takes no value.
func (p *StreamingJSONParser) valueSlot() *streamingSlot {
	frame := p.top()
	if frame == nil {
		if !p.hasRoot {
			return &streamingSlot{kind: slotRoot}
		}
		return nil
	}
	if frame.isArray {
		return &streamingSlot{kind: slotElement, index: len(frame.array)}
	}
	// A missing colon is tolerated: {"a" 1} reads as {"a": 1}.
	if (frame.phase == phaseValue || frame.phase == phaseColon) && frame.hasKey {
		return &streamingSlot{kind: slotMember, key: frame.key}
	}
	return nil
}

func (p *StreamingJSONParser) startString() {
	frame := p.top()
	// A missing comma is tolerated: {"a": 1 "b": 2} reads the second member.
	if frame != nil && !frame.isArray && (frame.phase == phaseKey || frame.phase == phaseComma) {
		p.str = &streamingOpenString{isKey: true}
		return
	}
	slot := p.valueSlot()
	path, hasPath := p.reportedPath(slot)
	open := &streamingOpenString{slot: slot, path: path, hasPath: hasPath}
	p.str = open
	p.place(slot, "")
	if hasPath {
		open.change = p.report(&streamingOpenChange{kind: jsonChangeSet, path: path, value: ""})
	}
}

// reportedPath is the path of a value at slot in the innermost open container, when its changes are reported.
func (p *StreamingJSONParser) reportedPath(slot *streamingSlot) (JSONPath, bool) {
	if p.quiet {
		return nil, false
	}
	if slot == nil {
		return nil, false
	}
	if slot.kind == slotRoot {
		return JSONPath{}, true
	}
	frame := p.top()
	if !frame.reportsInside {
		return nil, false
	}
	path := make(JSONPath, len(frame.path), len(frame.path)+1)
	copy(path, frame.path)
	if slot.kind == slotMember {
		path = append(path, slot.key)
	} else {
		path = append(path, slot.index)
	}
	return path, true
}

func (p *StreamingJSONParser) report(change *streamingOpenChange) *streamingOpenChange {
	p.changes = append(p.changes, change)
	return change
}

// continueEscape continues an escape with char; it returns false when char is not part of it and must be read normally.
func (p *StreamingJSONParser) continueEscape(open *streamingOpenString, char byte) bool {
	if open.escape == "\\" {
		if decoded, ok := streamingSimpleEscape(char); ok {
			open.escape = ""
			p.appendString(open, decoded)
			return true
		}
		if char == 'u' {
			open.escape = "\\u"
			return true
		}
		// Invalid escape: keep the backslash as text and read the character normally, as repairJson does.
		open.escape = ""
		p.appendString(open, "\\")
		return false
	}
	if streamingHexDigit(char) {
		open.escape += string(char)
		if len(open.escape) < 6 {
			return true
		}
		code, _ := strconv.ParseUint(open.escape[2:], 16, 16)
		open.escape = ""
		p.appendUnit(open, rune(code))
		return true
	}
	// \u without four hex digits: keep it as text and read the character normally, as repairJson does.
	literal := open.escape
	open.escape = ""
	p.appendString(open, literal)
	return false
}

// appendUnit appends the UTF-16 unit code of a \u escape, joining a surrogate pair into one character. A surrogate is reported as
// its own unit, so a writer that concatenates the changes as JavaScript strings gets the pair.
func (p *StreamingJSONParser) appendUnit(open *streamingOpenString, code rune) {
	switch {
	case code >= 0xD800 && code <= 0xDBFF:
		p.flushHigh(open)
		open.high = code
		p.placeString(open, wtf8Surrogate(code))
	case code >= 0xDC00 && code <= 0xDFFF && open.high != 0:
		joined := 0x10000 + (open.high-0xD800)<<10 + (code - 0xDC00)
		open.high = 0
		open.text.WriteString(string(joined))
		p.placeString(open, wtf8Surrogate(code))
	case code >= 0xDC00 && code <= 0xDFFF:
		p.flushHigh(open)
		open.text.WriteString(wtf8Surrogate(code))
		p.placeString(open, wtf8Surrogate(code))
	default:
		p.flushHigh(open)
		open.text.WriteString(string(code))
		p.placeString(open, string(code))
	}
}

// flushHigh turns a pending high surrogate that no low surrogate followed into text, as a lone unit.
func (p *StreamingJSONParser) flushHigh(open *streamingOpenString) {
	if open.high == 0 {
		return
	}
	open.text.WriteString(wtf8Surrogate(open.high))
	open.high = 0
}

// wtf8Surrogate is the three-byte form of a lone UTF-16 surrogate, the way a Go string holds a JavaScript string that has one.
func wtf8Surrogate(code rune) string {
	return string([]byte{0xE0 | byte(code>>12), 0x80 | byte(code>>6)&0x3F, 0x80 | byte(code)&0x3F})
}

// current is the text of the string so far, a pending high surrogate included.
func (open *streamingOpenString) current() string {
	if open.high == 0 {
		return open.text.String()
	}
	return open.text.String() + wtf8Surrogate(open.high)
}

func (p *StreamingJSONParser) appendString(open *streamingOpenString, text string) {
	if text == "" {
		return
	}
	p.flushHigh(open)
	open.text.WriteString(text)
	if open.isKey {
		return
	}
	p.placeString(open, text)
}

// placeString stores the string's value and records the change text made; text is "" when only a pending surrogate changed.
func (p *StreamingJSONParser) placeString(open *streamingOpenString, text string) {
	if open.isKey {
		return
	}
	p.place(open.slot, open.current())
	if !open.hasPath || text == "" {
		return
	}
	// Extend this string's newest change while nothing came after it; otherwise report an append.
	change := open.change
	if change != nil && len(p.changes) > 0 && p.changes[len(p.changes)-1] == change {
		if change.kind == jsonChangeSet {
			change.value = jsstring.Concat(change.value.(string), text)
		} else {
			change.text = jsstring.Concat(change.text, text)
		}
		return
	}
	open.change = p.report(&streamingOpenChange{kind: jsonChangeAppend, path: open.path, text: text})
}

func (p *StreamingJSONParser) endString(open *streamingOpenString) {
	p.flushHigh(open)
	p.str = nil
	frame := p.top()
	if open.isKey {
		if frame == nil {
			return
		}
		frame.key, frame.hasKey = open.text.String(), true
		frame.phase = phaseColon
		// A key is checked strictly, as clonePlainObject checks it: a lone surrogate in a key is not valid there.
		if !utf8.ValidString(frame.key) {
			p.invalid = true
		}
		return
	}
	if !open.valid() {
		p.invalid = true
	}
	p.valueEnded(frame)
}

// valid reports whether the string read so far is valid UTF-8, or WTF-8 (the form a lone UTF-16 surrogate takes), as
// isWTF8 reports it. It reads only what follows the prefix an earlier call found valid, so checking a growing string at
// every snapshot costs the new text, not the whole string. A pending high surrogate shows as a lone unit, which is not
// strictly valid until its low surrogate arrives, so that text takes the full check.
func (open *streamingOpenString) valid() bool {
	text := open.current()
	if utf8.ValidString(text[open.validLen:]) {
		open.validLen = len(text)
		return true
	}
	return isWTF8(text)
}

func (p *StreamingJSONParser) endScalar() {
	token, slot := p.scalar, p.scalarSl
	p.scalar, p.scalarSl = "", nil
	if value, ok := streamingScalarValue(token); ok {
		p.place(slot, value)
		if path, has := p.reportedPath(slot); has {
			p.report(&streamingOpenChange{kind: jsonChangeSet, path: path, value: value})
		}
	}
	p.valueEnded(p.top())
}

type streamingPending struct {
	slot  *streamingSlot
	value any
}

// pendingScalar is the value of the unterminated scalar at the end of the text, if it shows.
func (p *StreamingJSONParser) pendingScalar() *streamingPending {
	if p.scalarSl == nil || p.scalar == "" || jsstring.Length(p.scalar) > streamingMaxPendingScalarLength {
		return nil
	}
	value, ok := streamingPendingScalarValue(p.scalar)
	if !ok {
		return nil
	}
	return &streamingPending{slot: p.scalarSl, value: value}
}

func (p *StreamingJSONParser) openContainer(isArray bool) {
	slot := p.valueSlot()
	path, hasPath := p.reportedPath(slot)
	frame := &streamingFrame{isArray: isArray, slot: slot, path: path, hasPath: hasPath, phase: phaseKey}
	frame.reportsInside = hasPath && len(path) < streamingMaxReportedDepth
	if isArray {
		frame.phase = phaseValue
	} else {
		frame.object = map[string]any{}
	}
	if isArray {
		p.place(slot, &frame.array)
	} else {
		p.place(slot, frame.object)
	}
	p.stack = append(p.stack, frame)
	p.pathCost++
	p.dirty = true
	// A fresh container: the working one keeps changing, and a change never does.
	if hasPath {
		if isArray {
			p.report(&streamingOpenChange{kind: jsonChangeSet, path: path, value: []any{}})
		} else {
			p.report(&streamingOpenChange{kind: jsonChangeSet, path: path, value: map[string]any{}})
		}
	}
}

// orderPathOf is the schemaObjectOrder path of frame, which sits above the frames of the stack that are open: the paths of its
// ancestors, read from their slots. It is built when an object closes with keys out of order, never per level while opening, so
// nesting costs time linear in its depth.
func (p *StreamingJSONParser) orderPathOf(frame *streamingFrame) string {
	path := ""
	for _, ancestor := range p.stack {
		path = frameSlotPath(path, ancestor.slot)
	}
	return frameSlotPath(path, frame.slot)
}

// orderPathAt is orderPathOf for the open frame at depth in the stack.
func (p *StreamingJSONParser) orderPathAt(depth int) string {
	path := ""
	for _, ancestor := range p.stack[:depth+1] {
		path = frameSlotPath(path, ancestor.slot)
	}
	return path
}

// frameSlotPath is the path of a container at slot inside a container at parent; "" for a container in an invalid position.
func frameSlotPath(parent string, slot *streamingSlot) string {
	switch {
	case slot == nil, slot.kind == slotRoot:
		return ""
	case slot.kind == slotMember:
		return schemaPath(parent, slot.key)
	}
	return schemaPath(parent, strconv.Itoa(slot.index))
}

func (p *StreamingJSONParser) closeContainer() {
	if len(p.stack) == 0 {
		// A stray closer outside any container is ignored.
		return
	}
	frame := p.stack[len(p.stack)-1]
	p.stack = p.stack[:len(p.stack)-1]
	p.pathCost -= frame.size + 1
	p.dirty = true
	if frame.slot != nil {
		if frame.isArray {
			// The array was placed by reference while open; completed, it is the slice itself.
			p.replacePlaced(frame.slot, frame.array)
		} else if keys := unsortedKeyOrder(frame.keys); keys != nil {
			if p.order == nil {
				p.order = schemaObjectOrder{}
			}
			p.order[p.orderPathOf(frame)] = keys
		}
	}
	// Too deep to report inside: the whole value, final now that it is closed.
	if frame.hasPath && !frame.reportsInside {
		if frame.isArray {
			p.report(&streamingOpenChange{kind: jsonChangeSet, path: frame.path, value: frame.array})
		} else {
			p.report(&streamingOpenChange{kind: jsonChangeSet, path: frame.path, value: frame.object})
		}
	}
	p.valueEnded(p.top())
}

// valueEnded: a value in frame, or the root value when there is no frame, has ended.
func (p *StreamingJSONParser) valueEnded(frame *streamingFrame) {
	if frame == nil {
		// Text after the root value is ignored, but only once a root value exists.
		if p.hasRoot {
			p.done = true
		}
		return
	}
	frame.phase = phaseComma
}

// place sets the value at slot in the open path; nothing for a value in an invalid position. An array being opened is passed as
// a pointer to the frame's slice, which keeps the placed value current as elements arrive.
func (p *StreamingJSONParser) place(slot *streamingSlot, value any) {
	if slot == nil {
		return
	}
	p.dirty = true
	if slot.kind == slotRoot {
		p.root, p.hasRoot = value, true
		return
	}
	frame := p.top()
	if slot.kind == slotElement {
		if slot.index == len(frame.array) {
			frame.size++
			p.pathCost++
			frame.array = append(frame.array, value)
		} else {
			frame.array[slot.index] = value
		}
		return
	}
	if _, exists := frame.object[slot.key]; !exists {
		frame.size++
		p.pathCost++
		frame.keys = append(frame.keys, slot.key)
	} else if p.order != nil {
		// A repeated key keeps its position but takes the last value, whose own member order replaces the earlier value's.
		p.order.dropSubtree(schemaPath(p.orderPathAt(len(p.stack)-1), slot.key))
	}
	frame.object[slot.key] = value
}

// replacePlaced stores the final slice of a closed array where its placeholder, a pointer to the frame's slice, was placed.
func (p *StreamingJSONParser) replacePlaced(slot *streamingSlot, array []any) {
	switch slot.kind {
	case slotRoot:
		p.root = array
	case slotMember:
		if parent := p.top(); parent != nil {
			parent.object[slot.key] = array
		}
	case slotElement:
		if parent := p.top(); parent != nil && slot.index < len(parent.array) {
			parent.array[slot.index] = array
		}
	}
}

// copyOpenPath is a fresh snapshot: copies of the open containers, innermost first, each holding the copy of its open child.
func (p *StreamingJSONParser) copyOpenPath(pending *streamingPending) (any, bool, schemaObjectOrder) {
	if len(p.stack) == 0 {
		if pending != nil && pending.slot.kind == slotRoot {
			return pending.value, true, p.order
		}
		return p.root, p.hasRoot, p.order
	}
	order := maps.Clone(p.order)
	var child any
	var childSlot *streamingSlot
	{
		port120Next0, port120Stop1 := port120iter.Pull2(slices.Backward(p.stack))
		defer port120Stop1()
		for {
			depth, frame, port120OK2 := port120Next0()
			if !port120OK2 {
				break
			}

			var copyValue any
			if frame.isArray {
				elements := make([]any, len(frame.array), len(frame.array)+1)
				copy(elements, frame.array)
				if depth == len(p.stack)-1 && pending != nil {
					elements = setSlotArray(elements, pending.slot, pending.value)
				}
				if child != nil && childSlot != nil {
					elements = setSlotArray(elements, childSlot, child)
				}
				copyValue = elements
			} else {
				members := make(map[string]any, len(frame.object)+1)
				maps.Copy(members, frame.object)
				keys := frame.keys
				if depth == len(p.stack)-1 && pending != nil {
					keys = setSlotObject(members, keys, pending.slot, pending.value)
				}
				if child != nil && childSlot != nil {
					keys = setSlotObject(members, keys, childSlot, child)
				}
				if frame.slot != nil {
					// The path is built only when this object's order matters: it costs its depth, which nested objects would pay at every level.
					if unsorted := unsortedKeyOrder(keys); unsorted != nil {
						if order == nil {
							order = schemaObjectOrder{}
						}
						order[p.orderPathAt(depth)] = unsorted
					} else if len(order) > 0 {
						delete(order, p.orderPathAt(depth))
					}
				}
				copyValue = members
			}
			child, childSlot = copyValue, frame.slot
		}
	}

	// The outermost open container is the root unless it sits in an invalid position.
	if childSlot != nil && childSlot.kind == slotRoot {
		return child, true, order
	}
	return p.root, p.hasRoot, p.order
}

func setSlotArray(elements []any, slot *streamingSlot, value any) []any {
	if slot.kind != slotElement {
		return elements
	}
	for len(elements) <= slot.index {
		elements = append(elements, nil)
	}
	elements[slot.index] = value
	return elements
}

func setSlotObject(members map[string]any, keys []string, slot *streamingSlot, value any) []string {
	if slot.kind != slotMember {
		return keys
	}
	if _, exists := members[slot.key]; !exists {
		keys = append(keys[:len(keys):len(keys)], slot.key)
	}
	members[slot.key] = value
	return keys
}

func streamingSimpleEscape(char byte) (string, bool) {
	switch char {
	case '"':
		return `"`, true
	case '\\':
		return `\`, true
	case '/':
		return "/", true
	case 'b':
		return "\b", true
	case 'f':
		return "\f", true
	case 'n':
		return "\n", true
	case 'r':
		return "\r", true
	case 't':
		return "\t", true
	}
	return "", false
}

func streamingDelimiter(char byte) bool {
	switch char {
	case ' ', '\t', '\n', '\r', ',', ':', '{', '}', '[', ']', '"':
		return true
	}
	return false
}

func streamingHexDigit(char byte) bool {
	return (char >= '0' && char <= '9') || (char >= 'a' && char <= 'f') || (char >= 'A' && char <= 'F')
}

// streamingNumber is NUMBER: -?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?, as a complete token.
func streamingNumber(token string) bool {
	i := 0
	if i < len(token) && token[i] == '-' {
		i++
	}
	if i >= len(token) {
		return false
	}
	switch {
	case token[i] == '0':
		i++
	case token[i] >= '1' && token[i] <= '9':
		for i < len(token) && token[i] >= '0' && token[i] <= '9' {
			i++
		}
	default:
		return false
	}
	if i < len(token) && token[i] == '.' {
		i++
		start := i
		for i < len(token) && token[i] >= '0' && token[i] <= '9' {
			i++
		}
		if i == start {
			return false
		}
	}
	if i < len(token) && (token[i] == 'e' || token[i] == 'E') {
		i++
		if i < len(token) && (token[i] == '+' || token[i] == '-') {
			i++
		}
		start := i
		for i < len(token) && token[i] >= '0' && token[i] <= '9' {
			i++
		}
		if i == start {
			return false
		}
	}
	return i == len(token)
}

func streamingNumberValue(token string) float64 {
	value, err := strconv.ParseFloat(token, 64)
	if err != nil {
		// Out of range: ParseFloat returns the infinity or zero JavaScript's Number() does.
		return value
	}
	return value
}

// streamingScalarValue is the value of a complete number or literal token; false for anything else, which is dropped.
func streamingScalarValue(token string) (any, bool) {
	switch token {
	case "true":
		return true, true
	case "false":
		return false, true
	case "null":
		return nil, true
	}
	if streamingNumber(token) {
		return streamingNumberValue(token), true
	}
	return nil, false
}

// streamingPendingScalarValue is the value an unterminated number or literal token shows.
func streamingPendingScalarValue(token string) (any, bool) {
	for _, literal := range []string{"true", "false", "null"} {
		if strings.HasPrefix(literal, token) {
			value, _ := streamingScalarValue(literal)
			return value, true
		}
	}
	if streamingNumber(token) {
		return streamingNumberValue(token), true
	}
	// An exponent without digits is ignored.
	if n := len(token); n > 0 {
		mantissa := token
		if token[n-1] == '+' || token[n-1] == '-' {
			mantissa = token[:n-1]
		}
		if len(mantissa) > 0 && (mantissa[len(mantissa)-1] == 'e' || mantissa[len(mantissa)-1] == 'E') {
			mantissa = mantissa[:len(mantissa)-1]
			if streamingNumber(mantissa) {
				return streamingNumberValue(mantissa), true
			}
		}
	}
	return nil, false
}

// ToolCallArgumentsStream is the arguments of one streaming tool call: the raw text, for the one full parse when the call ends, and
// a StreamingJSONParser for the partial arguments in between (Pi's ToolCallArgumentsStream). Providers keep one per call in their own
// stream state, never on the content block, so the raw text never reaches partial messages or transcripts.
type ToolCallArgumentsStream struct {
	text      strings.Builder
	parser    StreamingJSONParser
	version   uint64
	arguments JsonObject
	order     schemaObjectOrder
	// valid is whether arguments are immutable (see immutable).
	valid bool
}

// NewToolCallArgumentsStream returns an empty stream; its partial arguments are the empty object.
func NewToolCallArgumentsStream() *ToolCallArgumentsStream {
	return &ToolCallArgumentsStream{arguments: JsonObject{}, valid: true}
}

// Text is the raw argument text received so far.
func (stream *ToolCallArgumentsStream) Text() string { return stream.text.String() }

// Append adds a piece of argument text and returns the partial arguments: a new object whenever they changed.
func (stream *ToolCallArgumentsStream) Append(delta string) (JsonObject, schemaObjectOrder) {
	stream.text.WriteString(delta)
	// Only the snapshot is read, so the parser need not record the changes each piece made.
	stream.parser.quiet = true
	stream.parser.Append(delta)
	return stream.partial()
}

// Replace takes the provider's complete argument text. When it continues the text so far, it returns the missing piece as delta
// (hasDelta true); otherwise it starts over with text. Either way it returns the partial arguments of text.
func (stream *ToolCallArgumentsStream) Replace(text string) (delta string, hasDelta bool, arguments JsonObject, order schemaObjectOrder) {
	if current := stream.text.String(); strings.HasPrefix(text, current) {
		delta = text[len(current):]
		if delta == "" {
			arguments, order = stream.partial()
		} else {
			arguments, order = stream.Append(delta)
		}
		return delta, true, arguments, order
	}
	stream.text.Reset()
	stream.parser = StreamingJSONParser{}
	stream.version, stream.arguments, stream.order, stream.valid = 0, JsonObject{}, nil, true
	arguments, order = stream.Append(text)
	return "", false, arguments, order
}

// Record adds argument text whose arguments the caller already has, without reading it as a delta.
func (stream *ToolCallArgumentsStream) Record(text string) { stream.text.WriteString(text) }

// Finish is the final arguments: one full parse of the complete text, which reports malformed arguments.
func (stream *ToolCallArgumentsStream) Finish() (JsonObject, schemaObjectOrder, string) {
	return parseToolCallArguments(stream.text.String())
}

func (stream *ToolCallArgumentsStream) partial() (JsonObject, schemaObjectOrder) {
	snapshot := stream.parser.Snapshot()
	if snapshot.Version == stream.version {
		return stream.arguments, stream.order
	}
	stream.version = snapshot.Version
	// Tool arguments are an object; any other partial value shows as no arguments yet.
	if object, ok := snapshot.Value.(map[string]any); ok && snapshot.Defined {
		stream.arguments, stream.order, stream.valid = JsonObject(object), snapshot.Order, snapshot.valid
	} else {
		stream.arguments, stream.order, stream.valid = JsonObject{}, nil, true
	}
	return stream.arguments, stream.order
}

// immutable reports whether the arguments the last Append or Replace returned are the parser's own snapshot and already what
// cloneJSONValue copies them to (valid strings, finite numbers): a holder that never changes them may share them instead of
// copying them again.
func (stream *ToolCallArgumentsStream) immutable() bool { return stream.valid }
