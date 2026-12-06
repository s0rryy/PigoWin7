package ai

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/MichaelKinsy/PiG/internal/bodyreadhook"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/goroutineid"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/internal/lazyregexp"
	"github.com/MichaelKinsy/PiG/internal/nodeerrno"
	"github.com/MichaelKinsy/PiG/internal/nodeurl"
	"github.com/MichaelKinsy/PiG/internal/stdlib/slices"
	"github.com/MichaelKinsy/PiG/internal/tlsdistrust"
	"io"
	"math"
	"mime"
	"net"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unicode"
)

// bodyReadOwner identifies one HTTP/1 response's active body read. A network read announces suspension before it blocks; a buffered body read completes without that announcement.
type bodyReadOwner struct {
	mu      sync.Mutex
	current *bodyReadOperation
}

// bodyReadOperation is the read a body's read coroutine has in progress (observedBodyReadiness.reads). Only the coroutine's own goroutine may announce a network wait: the connection is also read by goroutines that net/http owns (the drain of a body closed early, the peek for the next response), and a yield from one of those would resume the caller's next on a goroutine that is not the coroutine.
type bodyReadOperation struct {
	// yield suspends the read coroutine and hands a signal to the goroutine that resumed it.
	yield func(bodyReadSignal) bool
	// owner is the token of the goroutine the read coroutine runs on, set before the first read starts. pending compares it on every
	// read that waits for the network, so it is the goroutine's record address and not its ID, which a stack header costs 20 microseconds to format.
	owner uintptr
	// announced records that this read already reported its network wait; reset for every read.
	announced atomic.Bool
}

// pending is the connection's report that a read is about to wait for the network. It suspends the read at its first network wait, so the goroutine that started the read learns it is pending without waiting for the network; that goroutine then blocks in the read. A report from any goroutine but the coroutine's own is not this read's wait and is ignored: the connection read it belongs to is not the read the consumer is waiting for.
func (operation *bodyReadOperation) pending() {
	if operation.announced.Load() || operation.owner != goroutineid.Token() {
		return
	}
	operation.announce()
}

// announce reports the wait from the coroutine's own goroutine.
func (operation *bodyReadOperation) announce() {
	if operation.announced.Swap(true) {
		return
	}
	operation.yield(bodyReadSignal{pending: true})
}

type bodyReadSignal struct {
	pending bool
	data    []byte
	err     error
}

func (owner *bodyReadOwner) begin(operation *bodyReadOperation) {
	owner.mu.Lock()
	defer owner.mu.Unlock()
	owner.current = operation
}

func (owner *bodyReadOwner) clear(operation *bodyReadOperation) {
	owner.mu.Lock()
	if owner.current == operation {
		owner.current = nil
	}
	owner.mu.Unlock()
}

func (owner *bodyReadOwner) pending() {
	owner.mu.Lock()
	operation := owner.current
	owner.mu.Unlock()
	if operation != nil {
		operation.pending()
	}
}

// dialedConn is the provider connection under conn's TLS and proxy layers, or nil when conn has none.
func dialedConn(conn net.Conn) *idleTimeoutConn {
	var dialed *idleTimeoutConn
	for {
		switch current := conn.(type) {
		case *idleTimeoutConn:
			dialed = current
			conn = current.Conn
		case *tls.Conn:
			conn = current.NetConn()
		case *proxyBufferedConn:
			conn = current.Conn
		default:
			return dialed
		}
	}
}

func httpBodyReadOwner(conn net.Conn) *bodyReadOwner {
	if dialed := dialedConn(conn); dialed != nil {
		return &dialed.bodyRead
	}
	return nil
}

type observedResponseBody struct {
	io.ReadCloser
	owner *bodyReadOwner
	mu    sync.Mutex
	read  *bodyReadOperation
	// alwaysPending announces every read as waiting for input, for bodies whose buffering is unknowable.
	alwaysPending bool
}

func (body *observedResponseBody) begin(operation *bodyReadOperation) {
	body.mu.Lock()
	if body.read != nil {
		body.mu.Unlock()
		panic("HTTP body has overlapping reads")
	}
	body.read = operation
	body.owner.begin(operation)
	body.mu.Unlock()
	if body.alwaysPending {
		operation.announce()
	}
}

func (body *observedResponseBody) clear(operation *bodyReadOperation) {
	body.owner.clear(operation)
	body.mu.Lock()
	if body.read == operation {
		body.read = nil
	}
	body.mu.Unlock()
}

func (body *observedResponseBody) retire() {
	body.mu.Lock()
	operation := body.read
	body.read = nil
	body.mu.Unlock()
	if operation != nil {
		body.owner.clear(operation)
	}
}

func (body *observedResponseBody) Close() error {
	body.retire()
	return body.ReadCloser.Close()
}

// ApplyHTTPProxySettings sets absent HTTP_PROXY and HTTPS_PROXY variables. An explicitly empty environment value remains authoritative.
func ApplyHTTPProxySettings(httpProxy string) error {
	proxy := jsstring.Trim(httpProxy)
	if proxy == "" {
		return nil
	}
	for _, key := range []string{"HTTP_PROXY", "HTTPS_PROXY"} {
		if _, exists := os.LookupEnv(key); !exists {
			if err := os.Setenv(key, proxy); err != nil {
				return err
			}
		}
	}
	return nil
}

func proxyEnv(lower, upper string) string {
	if value, ok := os.LookupEnv(lower); ok {
		return value
	}
	return os.Getenv(upper)
}

// proxyFromEnvironment is the proxy a request uses under undici's EnvHttpProxyAgent: https_proxy then HTTPS_PROXY for https (falling back to the
// http proxy), http_proxy then HTTP_PROXY for http, and none for a host NO_PROXY names. net/http.ProxyFromEnvironment reads the uppercase variable
// first, so a WebSocket dial that needs undici's choice uses this.
func proxyFromEnvironment(request *http.Request) (*url.URL, error) {
	raw := proxyEnv("http_proxy", "HTTP_PROXY")
	if request.URL.Scheme == "https" {
		if secure := proxyEnv("https_proxy", "HTTPS_PROXY"); secure != "" {
			raw = secure
		}
	}
	if raw == "" || proxyBypassed(request.URL) {
		return nil, nil
	}
	return parseProxyURL(raw)
}

// parseProxyURL accepts an http or https proxy URL with a host, as EnvHttpProxyAgent's ProxyAgent does.
func parseProxyURL(raw string) (*url.URL, error) {
	proxy, err := url.Parse(raw)
	if err != nil {
		return nil, err
	}
	if proxy.Hostname() == "" || (proxy.Scheme != "http" && proxy.Scheme != "https") {
		return nil, fmt.Errorf("invalid HTTP proxy URL %q", raw)
	}
	return proxy, nil
}

type proxyRequestContextKey struct{}

type proxyTunnelTransport struct {
	direct                *http.Transport
	httpProxy, httpsProxy *http.Transport
	httpError, httpsError error
}

func newProxyTunnelTransport(direct *http.Transport) *proxyTunnelTransport {
	transport := &proxyTunnelTransport{direct: direct}
	httpProxy := proxyEnv("http_proxy", "HTTP_PROXY")
	httpsProxy := proxyEnv("https_proxy", "HTTPS_PROXY")
	if httpsProxy == "" {
		httpsProxy = httpProxy
	}
	transport.httpProxy, transport.httpError = proxyOriginTransport(direct, httpProxy)
	if httpsProxy == httpProxy {
		transport.httpsProxy, transport.httpsError = transport.httpProxy, transport.httpError
	} else {
		transport.httpsProxy, transport.httpsError = proxyOriginTransport(direct, httpsProxy)
	}
	return transport
}

func (t *proxyTunnelTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	transport, err := t.httpProxy, t.httpError
	if request.URL.Scheme == "https" {
		transport, err = t.httpsProxy, t.httpsError
	}
	if proxyBypassed(request.URL) {
		return t.direct.RoundTrip(request)
	}
	if err != nil {
		return nil, err
	}
	if transport == nil {
		transport = t.direct
	}
	// net/http detaches dial cancellation for connection reuse. Keep the requesting operation's lifetime attached while establishing its CONNECT tunnel.
	ctx := context.WithValue(request.Context(), proxyRequestContextKey{}, request.Context())
	return transport.RoundTrip(request.WithContext(ctx))
}
func (t *proxyTunnelTransport) CloseIdleConnections() {
	t.direct.CloseIdleConnections()
	if t.httpProxy != nil {
		t.httpProxy.CloseIdleConnections()
	}
	if t.httpsProxy != nil && t.httpsProxy != t.httpProxy {
		t.httpsProxy.CloseIdleConnections()
	}
}

// proxyBypassed mirrors EnvHttpProxyAgent's NO_PROXY host/subdomain and optional port matching, including explicit loopback entries. Loopback is not bypassed implicitly.
func proxyBypassed(target *url.URL) bool {
	value := proxyEnv("no_proxy", "NO_PROXY")
	if value == "*" {
		return true
	}
	host := strings.ToLower(strings.TrimSuffix(target.Hostname(), "."))
	port := target.Port()
	if port == "" {
		if target.Scheme == "https" {
			port = "443"
		} else {
			port = "80"
		}
	}
	for _, entry := range strings.FieldsFunc(value, func(r rune) bool { return r == ',' || unicode.IsSpace(r) }) {
		name, entryPort := entry, ""
		if h, p, err := net.SplitHostPort(entry); err == nil {
			name, entryPort = h, p
		} else if strings.Count(entry, ":") == 1 {
			if h, p, ok := strings.Cut(entry, ":"); ok {
				if _, err := strconv.Atoi(p); err == nil {
					name, entryPort = h, p
				}
			}
		}
		name = strings.Trim(name, "[]")
		name = strings.ToLower(strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(name, "*."), "."), "."))
		if entryPort != "" && entryPort != "0" && entryPort != port {
			continue
		}
		if host == name || strings.HasSuffix(host, "."+name) {
			return true
		}
	}
	return false
}

func proxyOriginTransport(direct *http.Transport, raw string) (*http.Transport, error) {
	if raw == "" {
		return nil, nil
	}
	proxy, err := parseProxyURL(raw)
	if err != nil {
		return nil, err
	}
	transport := direct.Clone()
	dial := direct.DialContext
	transport.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		if requestCtx, ok := ctx.Value(proxyRequestContextKey{}).(context.Context); ok {
			var cancel context.CancelFunc
			ctx, cancel = context.WithCancel(ctx)
			stop := compat.AfterFunc(requestCtx, cancel)
			defer func() { stop(); cancel() }()
		}
		port := proxy.Port()
		if port == "" {
			if proxy.Scheme == "https" {
				port = "443"
			} else {
				port = "80"
			}
		}
		var conn net.Conn
		var err error
		proxyAddress := net.JoinHostPort(proxy.Hostname(), port)
		if proxy.Scheme == "https" && direct.DialTLSContext != nil {
			conn, err = direct.DialTLSContext(ctx, network, proxyAddress)
		} else {
			conn, err = dial(ctx, network, proxyAddress)
		}
		if err != nil {
			return nil, err
		}
		success := false
		defer func() {
			if !success {
				_ = conn.Close()
			}
		}()
		rawConn := conn
		stop := compat.AfterFunc(ctx, func() { _ = rawConn.Close() })
		defer stop()
		if proxy.Scheme == "https" && direct.DialTLSContext == nil {
			// pig additive (D191): the proxy's own chain is checked like every other TLS peer's.
			tlsConn := tls.Client(conn, tlsdistrust.Harden(&tls.Config{ServerName: proxy.Hostname(), MinVersion: tls.VersionTLS12}))
			if err := tlsConn.HandshakeContext(ctx); err != nil {
				return nil, err
			}
			conn = tlsConn
		}
		request := &http.Request{Method: http.MethodConnect, URL: &url.URL{Opaque: address}, Host: address, Header: make(http.Header)}
		if proxy.User != nil {
			password, _ := proxy.User.Password()
			request.Header.Set("Proxy-Authorization", "Basic "+base64.StdEncoding.EncodeToString([]byte(proxy.User.Username()+":"+password)))
		}
		if err := request.Write(conn); err != nil {
			return nil, err
		}
		// Undici's Client inherits Node's 16 KiB response-header limit. The limit applies only to CONNECT headers, not to the tunneled response body.
		limited := &io.LimitedReader{R: conn, N: 16_384}
		reader := bufio.NewReader(limited)
		//nolint:bodyclose // A successful CONNECT transfers the live socket to the transport; closing its synthetic body would drain or terminate the tunnel. Error paths close conn above.
		response, err := http.ReadResponse(reader, request)
		if err != nil {
			return nil, err
		}
		if response.StatusCode != http.StatusOK {
			return nil, fmt.Errorf("proxy CONNECT: %s", response.Status)
		}
		limited.N = math.MaxInt64
		success = true
		return &proxyBufferedConn{Conn: conn, reader: reader}, nil
	}
	transport.DialTLSContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		conn, err := transport.DialContext(ctx, network, address)
		if err != nil {
			return nil, err
		}
		// The target TLS upgrade starts after CONNECT and has a distinct connector budget.
		return dialStreamingTLS(ctx, network, address, func(context.Context, string, string) (net.Conn, error) { return conn, nil }, transport.TLSClientConfig, defaultHTTPConnectTimeout)
	}
	return transport, nil
}

type proxyBufferedConn struct {
	net.Conn
	reader *bufio.Reader
}

func (c *proxyBufferedConn) Read(p []byte) (int, error) { return c.reader.Read(p) }

type fetchTransport struct{ client *http.Client }

func (transport fetchTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	client := transport.client
	base := client.Transport
	if base == nil {
		base = http.DefaultTransport
	}
	if _, standard := base.(*http.Transport); standard && request.URL.Opaque != "" {
		copy := *client
		copy.Transport = originFormTransport{base: base}
		client = &copy
	}
	return client.Do(request)
}

type originFormTransport struct{ base http.RoundTripper }

func (transport originFormTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	return transport.base.RoundTrip(originFormRequest(request))
}

// originFormRequest preserves the raw WHATWG path and query, without the fragment, when a standard Go transport serializes a request, without changing the URL observed by a caller-supplied fetch function.
func originFormRequest(request *http.Request) *http.Request {
	prefix := "//" + request.URL.Host
	if !strings.HasPrefix(request.URL.Opaque, prefix+"/") {
		return request
	}
	copy := compat.Ptr(*request)
	url := *request.URL
	// The request target leaves out the fragment, which net/url cannot hold apart from an opaque path.
	url.Opaque, _, _ = strings.Cut(strings.TrimPrefix(url.Opaque, prefix), "#")
	copy.URL = &url
	return copy
}

// providerHTTPClient replaces only HTTP execution, keeping the provider's retry and transport-error policy. The caller-owned client decides redirects. Neither client nor the process default is mutated.
func providerHTTPClient(configured, fetch *http.Client) *http.Client {
	if fetch == nil {
		return configured
	}
	client := *configured
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	transport := &nodeFetchTransport{base: fetchTransport{client: fetch}}
	if retry, ok := configured.Transport.(*retryTransport); ok {
		transport.base = &providerRequestTransport{base: transport.base}
		wrapped := *retry
		wrapped.base = transport
		client.Transport = &wrapped
	} else {
		client.Transport = transport
	}
	return &client
}

const DefaultHTTPIdleTimeoutMs = 300_000

var configuredHTTPIdleTimeoutMs atomic.Int64

func init() {
	configuredHTTPIdleTimeoutMs.Store(DefaultHTTPIdleTimeoutMs)
}

// ConfigureHTTPDispatcher updates the package-global idle timeout used by new
// streaming HTTP clients. Zero disables the per-read/per-write idle deadline.
// Mirrors upstream's configureHttpDispatcher(settingsManager.getHttpIdleTimeoutMs()).
func ConfigureHTTPDispatcher(timeoutMs int) error {
	if timeoutMs < 0 {
		return fmt.Errorf("Invalid HTTP idle timeout: %d", timeoutMs)
	}
	configuredHTTPIdleTimeoutMs.Store(int64(timeoutMs))
	return nil
}

// ConfiguredHTTPIdleTimeoutMs returns the currently configured package-global
// HTTP idle timeout used for new streaming clients.
func ConfiguredHTTPIdleTimeoutMs() int {
	return int(configuredHTTPIdleTimeoutMs.Load())
}

func configuredHTTPIdleTimeout() time.Duration {
	ms := configuredHTTPIdleTimeoutMs.Load()
	// A delay past time.Duration's range (about 292 years) never fires in Undici's timers either; ms*time.Millisecond would wrap to an arbitrary deadline.
	if ms <= 0 || ms > math.MaxInt64/int64(time.Millisecond) {
		return 0
	}
	return time.Duration(ms) * time.Millisecond
}

type idleTimeoutConn struct {
	net.Conn
	timeout func() time.Duration
	// ready is set by the HTTP transport only after connection establishment, including proxy CONNECT and TLS, completes. Nil keeps standalone wrappers active.
	ready    *atomic.Bool
	bodyRead bodyReadOwner
	// socketRead, when set, reads the dialed socket with net.Conn.Read's results but without a blocking system call entry (socketReader).
	socketRead func([]byte) (int, error)
	// failure is how the connection ended, as Node's socket reports it.
	failure socketFailure
}

// newIdleTimeoutConn wraps a connection dialed on network for the provider transports.
func newIdleTimeoutConn(conn net.Conn, network string) *idleTimeoutConn {
	tracked := &idleTimeoutConn{Conn: conn, timeout: configuredHTTPIdleTimeout, ready: new(atomic.Bool), socketRead: newSocketReader(conn, network)}
	_, tracked.failure.socket = conn.(syscall.Conn)
	return tracked
}

func (c *idleTimeoutConn) Read(p []byte) (int, error) {
	c.bodyRead.pending()
	c.setReadDeadline()
	c.failure.reading.Add(1)
	n, err := c.read(p)
	c.failure.readEnded(err)
	return n, err
}

// read reads the dialed socket.
func (c *idleTimeoutConn) read(p []byte) (int, error) {
	connection, observed := bodyreadhook.BeforeRead(c.Conn)
	if !observed {
		if c.socketRead != nil {
			return c.socketRead(p)
		}
		return c.Conn.Read(p)
	}
	n, err := c.Conn.Read(p)
	bodyreadhook.AfterRead(connection, n)
	return n, err
}

func (c *idleTimeoutConn) Write(p []byte) (int, error) {
	c.setWriteDeadline()
	n, err := c.Conn.Write(p)
	c.failure.writeEnded(err, c.established())
	return n, err
}

// established reports whether connection establishment has completed (GotConn), after which net/http's read loop reads the connection.
func (c *idleTimeoutConn) established() bool {
	return c.ready != nil && c.ready.Load()
}

// Close closes the connection, which ends a write's wait for the read side (socketFailure).
func (c *idleTimeoutConn) Close() error {
	err := c.Conn.Close()
	c.failure.connClosed()
	return err
}

// requestWriteBatch bounds the bytes one vectored write of a request body carries, so the write deadline restarts for each batch as it does for each write.
const requestWriteBatch = 1 << 20

// plainWriter hides ReadFrom, so io.Copy through it does not come back to idleTimeoutConn.ReadFrom.
type plainWriter struct{ io.Writer }

// ReadFrom sends what net/http copies from a request body. A requestBody held as segments arrives as an io.LimitedReader over its
// *requestBodyReader (which has a Close of its own, so neither http.NewRequest nor the transport wraps it): its segments go out in vectored
// writes of up to requestWriteBatch bytes instead of through io.Copy's 32 KiB buffer, which copies them and writes each 32 KiB piece
// with a system call of its own. The bytes on the connection are the same. Any other body is copied as io.Copy copies it: a reader's
// WriteTo may reuse its buffer between writes, which the batch would send corrupted.
func (c *idleTimeoutConn) ReadFrom(r io.Reader) (int64, error) {
	lr, ok := r.(*io.LimitedReader)
	if !ok {
		return io.Copy(plainWriter{c}, r)
	}
	body, ok := lr.R.(*requestBodyReader)
	if !ok {
		return io.Copy(plainWriter{c}, r)
	}
	batch := &requestBatchWriter{conn: c, remaining: lr.N}
	_, err := body.WriteTo(batch)
	if err == nil {
		err = batch.flush()
	}
	lr.N = batch.remaining
	return batch.written, err
}

// requestBatchWriter queues the segments a requestBodyReader writes and sends them to its connection in vectored writes. The segments are not copied: a requestBody never modifies them, which is why only its reader may write to a batch (Write keeps its argument until the next flush).
type requestBatchWriter struct {
	conn      *idleTimeoutConn
	queue     net.Buffers
	queued    int
	remaining int64
	written   int64
}

func (w *requestBatchWriter) Write(p []byte) (int, error) {
	total := len(p)
	if int64(total) > w.remaining-int64(w.queued) {
		return 0, io.ErrShortWrite
	}
	for len(p) > 0 {
		piece := p[:compat.Min(len(p), requestWriteBatch-w.queued)]
		w.queue = append(w.queue, piece)
		w.queued += len(piece)
		p = p[len(piece):]
		if w.queued == requestWriteBatch {
			if err := w.flush(); err != nil {
				return total - len(p), err
			}
		}
	}
	return total, nil
}

// flush writes the queued segments, as one writev system call where the connection has one.
func (w *requestBatchWriter) flush() error {
	if w.queued == 0 {
		return nil
	}
	w.conn.setWriteDeadline()
	send := w.queue
	n, err := send.WriteTo(w.conn.Conn)
	w.conn.failure.writeEnded(err, w.conn.established())
	compat.Clear(w.queue)
	w.queue, w.queued = w.queue[:0], 0
	w.written += n
	w.remaining -= n
	return err
}

func (c *idleTimeoutConn) setReadDeadline() {
	if c.ready != nil && !c.ready.Load() {
		return
	}
	timeout := c.timeout()
	if timeout <= 0 {
		_ = c.SetReadDeadline(time.Time{})
		return
	}
	_ = c.SetReadDeadline(time.Now().Add(timeout))
}

func (c *idleTimeoutConn) setWriteDeadline() {
	if c.ready != nil && !c.ready.Load() {
		return
	}
	timeout := c.timeout()
	if timeout <= 0 {
		_ = c.SetWriteDeadline(time.Time{})
		return
	}
	_ = c.SetWriteDeadline(time.Now().Add(timeout))
}

// streamingHTTPClient builds the provider HTTP/1.1 client with environment proxy routing. Connection establishment has the pinned Undici budget; configurable read/write/header idle deadlines apply after GotConn. There is no overall timeout for long-lived SSE requests; the caller context owns cancellation.
func streamingHTTPClient() *http.Client {
	return newStreamingHTTPClient(false)
}

// newStreamingHTTPClient builds the streaming client wrapped with the provider
// retry transport (retry.provider.maxRetries / maxRetryDelayMs). The retry
// policy is inert at the default maxRetries=0. When insecure is true, server
// TLS certificate verification is skipped. Insecure is an opt-in for
// OpenAI-compatible endpoints behind self-signed or internal-CA certificates
// (on-prem gateways); it is never the default and is set only when a provider
// is explicitly configured insecure.
func newStreamingHTTPClient(insecure bool) *http.Client {
	client := baseStreamingHTTPClient(insecure)
	client.Transport = &retryTransport{base: &nodeFetchTransport{base: &providerRequestTransport{base: &sseIdleTransport{base: client.Transport}}, connectionIdle: true}}
	return client
}

// streamingHTTPClientNoRetry builds the streaming client without the provider
// retry transport, for providers upstream does not wrap with
// retryProviderRequest. Only mistral-conversations is excluded: retrying it
// when maxRetries>0 would diverge from upstream, which leaves it on the SDK's
// own (disabled) retries.
func streamingHTTPClientNoRetry() *http.Client {
	client := baseStreamingHTTPClient(false)
	client.Transport = &nodeFetchTransport{base: &sseIdleTransport{base: client.Transport}, connectionIdle: true}
	return client
}

// NodeFetch is Node's global fetch under the configured dispatcher, for code that calls fetch directly (the MCP transports and OAuth requests): a failure before the response headers rejects with TypeError("fetch failed"), an aborted request with "This operation was aborted", a body that drops with "terminated", and the idle timeouts of ConfigureHTTPDispatcher apply. It follows the environment proxy rules of the provider clients.
type NodeFetch struct{}

// NewNodeFetch returns a fetch that sends each request through the dispatcher configured at that time, sharing its connection pool with the provider clients.
func NewNodeFetch() *NodeFetch { return &NodeFetch{} }

// Do sends the request. A rejection is the fetch error itself: http.Client's "Post <url>:" decoration around it is not part of what fetch rejects with.
// The client is resolved per request because fetch uses the global dispatcher current at the call: ConfigureHTTPDispatcher after NewNodeFetch applies, as Pi's
// configureHttpDispatcher reinstalling the dispatcher (interactive-mode.ts applyRuntimeSettings) does.
func (f *NodeFetch) Do(request *http.Request) (*http.Response, error) {
	response, err := streamingHTTPClientNoRetry().Do(request)
	if requestError, ok := err.(*url.Error); ok { //nolint:errorlint // Only the direct client.Do decoration is stripped.
		if _, fetchRejection := requestError.Err.(*nodeTransportError); fetchRejection { //nolint:errorlint // The decoration is stripped only from the fetch rejection.
			err = requestError.Err
		}
	}
	return response, err
}

// upstream: node_modules/undici/lib/core/connect.js:buildConnector
const defaultHTTPConnectTimeout = 10 * time.Second

func activateHTTPIdleTimeout(conn net.Conn) {
	for {
		switch current := conn.(type) {
		case *idleTimeoutConn:
			if current.ready != nil {
				current.ready.Store(true)
			}
			// A pooled connection keeps a read pending while idle, with the deadline set when that read began. Undici's headersTimeout runs from the request, so each request that gets the connection restarts the read deadline; a deadline change applies to the pending read too.
			current.setReadDeadline()
			return
		case *tls.Conn:
			conn = current.NetConn()
		case *proxyBufferedConn:
			conn = current.Conn
		default:
			return
		}
	}
}

// dialStreamingTLS uses one connection budget through DNS, TCP and secureConnect. HTTP idleness starts only when the transport publishes GotConn.
func dialStreamingTLS(ctx context.Context, network, address string, dial func(context.Context, string, string) (net.Conn, error), config *tls.Config, timeout time.Duration) (net.Conn, error) {
	connectCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	conn, err := dial(connectCtx, network, address)
	if err != nil {
		return nil, err
	}
	tracked := newIdleTimeoutConn(conn, network)
	options := config.Clone()
	if options == nil {
		options = tlsdistrust.Harden(nil)
	}
	if options.ServerName == "" {
		host, _, err := net.SplitHostPort(address)
		if err != nil {
			_ = conn.Close()
			return nil, err
		}
		options.ServerName = host
	}
	secure := tls.Client(tracked, options)
	if err := secure.HandshakeContext(connectCtx); err != nil {
		_ = conn.Close()
		return nil, err
	}
	return secure, nil
}

func streamingDialer(dialer net.Dialer) *net.Dialer {
	// upstream: packages/coding-agent/src/core/http-dispatcher.ts:DEFAULT_AUTO_SELECT_FAMILY_ATTEMPT_TIMEOUT_MS
	dialer.FallbackDelay = 2000 * time.Millisecond
	return &dialer
}

// streamingTransportKey is everything a streaming transport is built from.
type streamingTransportKey struct {
	insecure              bool
	idleTimeoutMs         int64
	httpProxy, httpsProxy string
}

// streamingTransports holds the current shared transport for each TLS mode, as Pi holds the one global dispatcher configureHttpDispatcher installed last.
var streamingTransports struct {
	sync.Mutex
	current [2]struct {
		key       streamingTransportKey
		transport http.RoundTripper
	}
}

// baseStreamingHTTPClient returns a client over the shared transport for the current settings. A change of idle timeout or proxy environment replaces it,
// as configureHttpDispatcher replaces the global dispatcher; the replaced transport closes its idle connections and keeps serving requests already in flight.
// upstream: packages/coding-agent/src/core/http-dispatcher.ts:configureHttpDispatcher installs one process-wide dispatcher, so providers reuse connections.
func baseStreamingHTTPClient(insecure bool) *http.Client {
	key := streamingTransportKey{
		insecure: insecure, idleTimeoutMs: configuredHTTPIdleTimeoutMs.Load(),
		httpProxy: proxyEnv("http_proxy", "HTTP_PROXY"), httpsProxy: proxyEnv("https_proxy", "HTTPS_PROXY"),
	}
	mode := 0
	if insecure {
		mode = 1
	}
	streamingTransports.Lock()
	defer streamingTransports.Unlock()
	slot := &streamingTransports.current[mode]
	if slot.transport == nil || slot.key != key {
		if closer, ok := slot.transport.(interface{ CloseIdleConnections() }); ok {
			closer.CloseIdleConnections()
		}
		slot.key, slot.transport = key, newStreamingTransport(insecure)
	}
	return &http.Client{Transport: slot.transport}
}

func newStreamingTransport(insecure bool) http.RoundTripper {
	dialer := streamingDialer(net.Dialer{
		KeepAlive: 15 * time.Second,
	})
	transport := &http.Transport{
		DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
			connectCtx, cancel := context.WithTimeout(ctx, defaultHTTPConnectTimeout)
			defer cancel()
			conn, err := dialer.DialContext(connectCtx, network, address)
			if err != nil {
				return nil, err
			}
			return newIdleTimeoutConn(conn, network), nil
		},
		// pig additive (D191): every verified chain is checked against the compromised and removed eMudhra CAs.
		TLSClientConfig: tlsdistrust.Harden(&tls.Config{
			//nolint:gosec // G402: opt-in per-provider insecure TLS for self-signed/internal-CA endpoints; never the default.
			// pig additive (D36): opt-in TLS-skip for self-signed/internal-CA endpoints.
			InsecureSkipVerify: insecure,
		}),
		// A TLS upgrade after proxy CONNECT has its own connector budget, as in Undici. Direct TLS uses DialTLSContext's shared TCP/TLS budget.
		TLSHandshakeTimeout:   defaultHTTPConnectTimeout,
		ForceAttemptHTTP2:     false,
		MaxIdleConns:          100,
		MaxIdleConnsPerHost:   4,
		IdleConnTimeout:       120 * time.Second,
		ResponseHeaderTimeout: configuredHTTPIdleTimeout(),
		DisableCompression:    false,
	}
	transport.DialTLSContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		return dialStreamingTLS(ctx, network, address, dialer.DialContext, transport.TLSClientConfig, defaultHTTPConnectTimeout)
	}
	return newProxyTunnelTransport(transport)
}

const UnsupportedProxyProtocolMessage = "Unsupported proxy protocol. SOCKS and PAC proxy URLs are not supported; use an HTTP or HTTPS proxy URL."

func getProxyEnv(key string, env ProviderEnv) string {
	lower, upper := strings.ToLower(key), strings.ToUpper(key)
	for _, value := range []string{env[lower], env[upper], os.Getenv(lower), os.Getenv(upper)} {
		if value != "" {
			return value
		}
	}
	return ""
}

func proxyPort(text string) (int, bool) {
	text = jsstring.TrimStart(text)
	n := 0
	if strings.HasPrefix(text, "+") || strings.HasPrefix(text, "-") {
		n++
	}
	start := n
	for n < len(text) && text[n] >= '0' && text[n] <= '9' {
		n++
	}
	if n == start {
		return 0, false
	}
	value, err := strconv.Atoi(text[:n])
	return value, err == nil
}

func parseNoProxyEntry(entry string) (host string, port int) {
	entry = jsstring.ToLower(jsstring.Trim(entry))
	if strings.HasPrefix(entry, "[") {
		if end := strings.IndexByte(entry, ']'); end >= 0 {
			rest := entry[end+1:]
			if strings.HasPrefix(rest, ":") {
				port, _ = proxyPort(rest[1:])
			}
			return entry[1:end], port
		}
	}
	if strings.Count(entry, ":") == 1 {
		host, suffix, _ := strings.Cut(entry, ":")
		if port, ok := proxyPort(suffix); ok {
			return host, port
		}
	}
	return entry, 0
}

// stripProxyBrackets removes one pair of enclosing brackets, and only a complete pair.
func stripProxyBrackets(host string) string {
	if strings.HasPrefix(host, "[") && strings.HasSuffix(host, "]") {
		return host[1 : len(host)-1]
	}
	return host
}

func shouldProxyHostname(hostname string, port int, env ProviderEnv) bool {
	noProxy := jsstring.ToLower(getProxyEnv("no_proxy", env))
	if noProxy == "*" {
		return false
	}
	hostname = stripProxyBrackets(jsstring.ToLower(hostname))
	for _, entry := range strings.FieldsFunc(noProxy, func(r rune) bool { return r == ',' || jsstring.IsSpace(r) }) {
		host, entryPort := parseNoProxyEntry(entry)
		if entryPort != 0 && entryPort != port {
			continue
		}
		host = stripProxyBrackets(host)
		if strings.HasPrefix(host, "*.") {
			host = host[2:]
		} else if strings.HasPrefix(host, ".") || strings.HasPrefix(host, "*") {
			host = host[1:]
		}
		if host != "" && (hostname == host || strings.HasSuffix(hostname, "."+host)) {
			return false
		}
	}
	return true
}

func defaultProxyPort(protocol string) int {
	switch protocol {
	case "ftp":
		return 21
	case "gopher":
		return 70
	case "http", "ws":
		return 80
	case "https", "wss":
		return 443
	default:
		return 0
	}
}

// ResolveHTTPProxyURLForTarget resolves scoped/process proxy aliases and NO_PROXY exclusions. It rejects non-HTTP proxy protocols before a request is sent.
func ResolveHTTPProxyURLForTarget(target string, env ProviderEnv) (*url.URL, error) {
	parsed, err := nodeurl.ParseURL(target)
	if err != nil || parsed.Hostname == "" {
		return nil, nil
	}
	protocol := strings.TrimSuffix(parsed.Protocol, ":")
	port, _ := proxyPort(parsed.Port)
	if port == 0 {
		port = defaultProxyPort(protocol)
	}
	if !shouldProxyHostname(parsed.Hostname, port, env) {
		return nil, nil
	}
	proxy := getProxyEnv(protocol+"_proxy", env)
	if proxy == "" {
		proxy = getProxyEnv("all_proxy", env)
	}
	if proxy == "" {
		return nil, nil
	}
	if !strings.Contains(proxy, "://") {
		proxy = protocol + "://" + proxy
	}
	proxyURL, err := nodeurl.ParseURL(proxy)
	if err != nil {
		quoted, _ := jsstring.MarshalJSON(proxy)
		return nil, fmt.Errorf("Invalid proxy URL %s: Invalid URL", quoted)
	}
	if proxyURL.Protocol != "http:" && proxyURL.Protocol != "https:" {
		return nil, fmt.Errorf("%s Got %s", UnsupportedProxyProtocolMessage, proxyURL.Protocol)
	}
	return url.Parse(proxyURL.Href())
}

// This file models the part of Node 24.19.0 lib/internal/streams/readable.js that a byte-mode Readable's Symbol.asyncIterator exercises, together with the tick and event ordering of its end-of-stream watcher. @smithy/core event streams read the AWS SDK's Node HTTP response (an http.IncomingMessage) through `source[Symbol.asyncIterator]()`, which is createAsyncIterator below. Each function names the Node function it mirrors. node_readable_test.go replays testdata/node-microtasks/readable.mjs against real Node.
//
// Not modeled: object mode, string decoding, pipe, flowing mode (resume, 'data' listeners), unshift, and Duplex streams. The transport is the only writer: push arrives from external reactions, or before the consumer starts when the transport already holds the bytes.

var (
	errNodeStreamPushAfterEOF = errors.New("stream.push() after EOF")
	errNodeStreamPrematureEnd = errors.New("Premature close")
	errNodeStreamAbort        = errors.New("The operation was aborted")
)

// nodeReadAll is Readable.read() without a size: n is NaN.
const nodeReadAll = -1

// nodeReadableOptions selects the http.IncomingMessage flavor of Readable. IncomingMessage starts with readingMore set and its _read clears that flag once (lib/_http_incoming.js).
type nodeReadableOptions struct {
	incomingMessage bool
	highWaterMark   int
	noAutoDestroy   bool
}

type nodeListener struct{ fn func(error) }

// nodeReadable is a byte-mode Readable. Its state flags carry Node's names.
type nodeReadable struct {
	executor      *continuationExecutor
	highWaterMark int
	buffer        [][]byte
	length        int

	ended             bool
	endEmitted        bool
	reading           bool
	sync              bool
	needReadable      bool
	emittedReadable   bool
	readingMore       bool
	destroyed         bool
	closed            bool
	closeEmitted      bool
	errorEmitted      bool
	readableListening bool
	hasFlowing        bool
	flowing           bool
	autoDestroy       bool
	errored           error

	incomingMessage bool
	consuming       bool
	events          map[string][]*nodeListener

	// readSource is Readable._read. It may push synchronously.
	readSource func()
}

func newNodeReadable(executor *continuationExecutor, options nodeReadableOptions) *nodeReadable {
	readable := &nodeReadable{
		executor:        executor,
		highWaterMark:   options.highWaterMark,
		sync:            true,
		autoDestroy:     !options.noAutoDestroy,
		incomingMessage: options.incomingMessage,
		events:          map[string][]*nodeListener{},
	}
	if readable.highWaterMark == 0 {
		readable.highWaterMark = 64 * 1024
	}
	if options.incomingMessage {
		readable.readingMore = true
	}
	return readable
}

func (readable *nodeReadable) nextTick(callback func()) { readable.executor.postTick(callback) }

// on is Readable.prototype.on for the events this model emits.
func (readable *nodeReadable) on(event string, fn func(error)) *nodeListener {
	listener := &nodeListener{fn: fn}
	readable.events[event] = append(readable.events[event], listener)
	if event == "readable" && !readable.endEmitted && !readable.readableListening {
		readable.readableListening = true
		readable.needReadable = true
		readable.hasFlowing = true
		readable.flowing = false
		readable.emittedReadable = false
		if readable.length != 0 {
			readable.emitReadable()
		} else if !readable.reading {
			readable.nextTick(func() { readable.read(0) }) // nReadingNextTick
		}
	}
	return listener
}

// off is Readable.prototype.removeListener.
func (readable *nodeReadable) off(event string, listener *nodeListener) {
	listeners := readable.events[event]
	for i, candidate := range listeners {
		if candidate == listener {
			readable.events[event] = append(listeners[:i:i], listeners[i+1:]...)
			break
		}
	}
	if event == "readable" {
		readable.nextTick(readable.updateReadableListening)
	}
}

func (readable *nodeReadable) updateReadableListening() {
	readable.readableListening = len(readable.events["readable"]) > 0
	if !readable.readableListening {
		readable.hasFlowing = false
		readable.flowing = false
	}
}

func (readable *nodeReadable) emit(event string, err error) {
	listeners := append([]*nodeListener(nil), readable.events[event]...)
	for _, listener := range listeners {
		listener.fn(err)
	}
}

func (readable *nodeReadable) canPushMore() bool {
	return !readable.ended && (readable.length < readable.highWaterMark || readable.length == 0)
}

// push is Readable.prototype.push (readableAddChunkPushByteMode) for a Buffer chunk. A nil chunk with eof set is push(null).
func (readable *nodeReadable) push(chunk []byte, eof bool) bool {
	if eof {
		readable.reading = false
		readable.onEofChunk()
		return false
	}
	if len(chunk) == 0 {
		readable.reading = false
		readable.maybeReadMore()
		return readable.canPushMore()
	}
	if readable.ended {
		readable.errorOrDestroy(errNodeStreamPushAfterEOF)
		return false
	}
	if readable.destroyed || readable.errored != nil {
		return false
	}
	readable.reading = false
	readable.addChunk(chunk)
	return readable.canPushMore()
}

func (readable *nodeReadable) addChunk(chunk []byte) {
	// Flowing mode with a 'data' listener is not modeled, so the chunk always joins the buffer.
	readable.length += len(chunk)
	readable.buffer = append(readable.buffer, chunk)
	if readable.needReadable {
		readable.emitReadable()
	}
	readable.maybeReadMore()
}

func (readable *nodeReadable) onEofChunk() {
	if readable.ended {
		return
	}
	readable.ended = true
	if readable.sync {
		readable.emitReadable()
		return
	}
	readable.needReadable = false
	readable.emittedReadable = true
	readable.emitReadable_()
}

func (readable *nodeReadable) emitReadable() {
	readable.needReadable = false
	if !readable.emittedReadable {
		readable.emittedReadable = true
		readable.nextTick(readable.emitReadable_)
	}
}

func (readable *nodeReadable) emitReadable_() {
	if !readable.destroyed && readable.errored == nil && (readable.length != 0 || readable.ended) {
		readable.emit("readable", nil)
		readable.emittedReadable = false
	}
	if !readable.flowing && !readable.ended && readable.length <= readable.highWaterMark {
		readable.needReadable = true
	}
	readable.flow()
}

func (readable *nodeReadable) maybeReadMore() {
	if !readable.readingMore && !readable.reading {
		readable.readingMore = true
		readable.nextTick(readable.maybeReadMore_)
	}
}

func (readable *nodeReadable) maybeReadMore_() {
	for !readable.reading && !readable.ended && (readable.length < readable.highWaterMark || (readable.flowing && readable.length == 0)) {
		length := readable.length
		readable.read(0)
		if length == readable.length {
			break
		}
	}
	readable.readingMore = false
}

func (readable *nodeReadable) flow() {
	for readable.flowing && readable.read(nodeReadAll) != nil {
	}
}

func (readable *nodeReadable) howMuchToRead(n int) int {
	all := n == nodeReadAll
	if (!all && n <= 0) || (readable.length == 0 && readable.ended) {
		return 0
	}
	if all {
		if readable.flowing && readable.length != 0 {
			return len(readable.buffer[0])
		}
		return readable.length
	}
	if n <= readable.length {
		return n
	}
	if readable.ended {
		return readable.length
	}
	return 0
}

// fromList is fromList for a read of the whole buffer, the only size read(undefined) and read(0) request.
func (readable *nodeReadable) fromList() []byte {
	if readable.length == 0 {
		return nil
	}
	var chunk []byte
	if len(readable.buffer) == 1 {
		chunk = readable.buffer[0]
	} else {
		chunk = make([]byte, 0, readable.length)
		for _, part := range readable.buffer {
			chunk = append(chunk, part...)
		}
	}
	readable.buffer = nil
	return chunk
}

// read is Readable.prototype.read for n = undefined (nodeReadAll) and n = 0. A nil result is null.
func (readable *nodeReadable) read(n int) []byte {
	original := n
	if n != 0 {
		readable.emittedReadable = false
	}
	if n == 0 && readable.needReadable && ((readable.highWaterMark != 0 && readable.length >= readable.highWaterMark) || (readable.highWaterMark == 0 && readable.length > 0) || readable.ended) {
		if readable.length == 0 && readable.ended {
			readable.endReadable()
		} else {
			readable.emitReadable()
		}
		return nil
	}
	n = readable.howMuchToRead(n)
	if n == 0 && readable.ended {
		if readable.length == 0 {
			readable.endReadable()
		}
		return nil
	}
	doRead := readable.needReadable
	if readable.length == 0 || readable.length-n < readable.highWaterMark {
		doRead = true
	}
	if !readable.reading && !readable.ended && !readable.destroyed && readable.errored == nil && doRead {
		readable.reading = true
		readable.sync = true
		if readable.length == 0 {
			readable.needReadable = true
		}
		readable.callRead()
		readable.sync = false
		if !readable.reading {
			n = readable.howMuchToRead(original)
		}
	}
	var ret []byte
	if n > 0 {
		ret = readable.fromList()
	}
	if ret == nil {
		if readable.length <= readable.highWaterMark {
			readable.needReadable = true
		}
		n = 0
	} else {
		readable.length -= n
	}
	if readable.length == 0 {
		if !readable.ended {
			readable.needReadable = true
		}
		if original != n && readable.ended {
			readable.endReadable()
		}
	}
	return ret
}

// callRead is Readable._read. http.IncomingMessage._read only clears readingMore on its first call; the socket resume it requests is the transport's concern.
func (readable *nodeReadable) callRead() {
	if readable.incomingMessage && !readable.consuming {
		readable.readingMore = false
		readable.consuming = true
	}
	if readable.readSource != nil {
		readable.readSource()
	}
}

func (readable *nodeReadable) endReadable() {
	if !readable.endEmitted {
		readable.ended = true
		readable.nextTick(readable.endReadableNT)
	}
}

func (readable *nodeReadable) endReadableNT() {
	if readable.errored == nil && !readable.closeEmitted && !readable.endEmitted && readable.length == 0 {
		readable.endEmitted = true
		readable.emit("end", nil)
		if readable.autoDestroy {
			readable.destroy(nil)
		}
	}
}

// errorOrDestroy is destroyImpl.errorOrDestroy.
func (readable *nodeReadable) errorOrDestroy(err error) {
	if readable.destroyed {
		return
	}
	if readable.autoDestroy {
		readable.destroy(err)
		return
	}
	if err != nil && readable.errored == nil {
		readable.errored = err
	}
	readable.emitErrorNT(err)
}

// destroy is destroyImpl.destroy with the default Readable._destroy, which calls back synchronously.
func (readable *nodeReadable) destroy(err error) {
	if readable.destroyed {
		return
	}
	if err != nil && readable.errored == nil {
		readable.errored = err
	}
	readable.destroyed = true
	readable.closed = true
	if err != nil {
		readable.nextTick(func() {
			readable.emitErrorNT(err)
			readable.emitCloseNT()
		})
		return
	}
	readable.nextTick(readable.emitCloseNT)
}

func (readable *nodeReadable) emitErrorNT(err error) {
	if readable.errorEmitted {
		return
	}
	readable.errorEmitted = true
	readable.emit("error", err)
}

func (readable *nodeReadable) emitCloseNT() {
	readable.closeEmitted = true
	readable.emit("close", nil)
}

// isReadable is streams/utils isReadable for a Readable: readable && !readableFinished.
func (readable *nodeReadable) isReadable() bool {
	return !readable.destroyed && !readable.errorEmitted && !readable.endEmitted && !readable.readableFinished(true)
}

// readableFinished is isReadableFinished; strict false also accepts an ended, empty buffer.
func (readable *nodeReadable) readableFinished(strict bool) bool {
	if readable.errored != nil {
		return false
	}
	return readable.endEmitted || (!strict && readable.ended && readable.length == 0)
}

// destroyer is destroyImpl.destroyer.
func (readable *nodeReadable) destroyer(err error) {
	if readable.destroyed {
		return
	}
	if err == nil && readable.isReadable() {
		err = errNodeStreamAbort
	}
	readable.destroy(err)
}

// nodeEndOfStream is eos(stream, { writable: false }, callback) for a Readable.
func nodeEndOfStream(readable *nodeReadable, callback func(error)) (cleanup func()) {
	called := false
	once := func(err error) {
		if !called {
			called = true
			callback(err)
		}
	}
	willEmitClose := readable.autoDestroy && !readable.closed
	readableFinished := readable.readableFinished(false)
	closed := readable.closed
	onEnd := func(error) {
		readableFinished = true
		if readable.destroyed {
			willEmitClose = false
		}
		if willEmitClose {
			return
		}
		once(nil)
	}
	onError := func(err error) { once(err) }
	onClose := func(error) {
		closed = true
		if readable.errored != nil {
			once(readable.errored)
			return
		}
		if !readableFinished && !readable.readableFinished(false) {
			once(errNodeStreamPrematureEnd)
			return
		}
		once(nil)
	}
	onClosed := func() {
		if readable.errored != nil {
			once(readable.errored)
			return
		}
		once(nil)
	}
	end := readable.on("end", onEnd)
	failure := readable.on("error", onError)
	closeListener := readable.on("close", onClose)
	switch {
	case closed:
		readable.nextTick(func() { onClose(nil) })
	case readable.errorEmitted:
		if !willEmitClose {
			readable.nextTick(onClosed)
		}
	case !willEmitClose && (readableFinished || !readable.isReadable()):
		readable.nextTick(onClosed)
	}
	return func() {
		called = true
		readable.off("end", end)
		readable.off("error", failure)
		readable.off("close", closeListener)
	}
}

// asyncIterator is Readable.prototype[Symbol.asyncIterator] with default options: the native async generator createAsyncIterator (lib/internal/streams/readable.js) on the JsAsyncGenerator model. The generator body resumes synchronously inside next() and inside await continuations, as V8 runs it.
//
// The body mirrors the source statement by statement. `yield chunk` awaits its operand and completes the head request; a return completion delivered to the yield unwinds through the finally block after awaiting its operand; a bare `return;` does not await.
func (readable *nodeReadable) asyncIterator() *JsAsyncGenerator[[]byte] {
	return newJSAsyncGenerator(readable.executor, func(body *jsGeneratorBody[[]byte]) ([]byte, error) {
		callback := func() {}
		// The `error` variable: undefined while streaming, null after a clean end, an Error after a failure.
		var finished nodeIteratorFinish
		var failure error

		readableListener := readable.on("readable", func(error) {
			// next(): the `this === stream` branch runs the pending callback.
			pending := callback
			callback = func() {}
			pending()
		})
		cleanup := nodeEndOfStream(readable, func(err error) {
			if err != nil {
				finished, failure = nodeIteratorFinishedError, err
			} else {
				finished, failure = nodeIteratorFinishedOK, nil
			}
			pending := callback
			callback = func() {}
			pending()
		})

		// The finally block. (error || options?.destroyOnReturn !== false) is always true without options, so the second operand decides.
		finally := func() {
			if finished == nodeIteratorStreaming || readable.autoDestroy {
				readable.destroyer(nil)
				return
			}
			readable.off("readable", readableListener)
			cleanup()
		}

		for {
			var chunk []byte
			if !readable.destroyed {
				chunk = readable.read(nodeReadAll)
			}
			switch {
			case chunk != nil:
				if err := body.yield(jsValue(chunk)); err != nil {
					finally()
					return nil, err
				}
			case finished == nodeIteratorFinishedError:
				// catch (err) { error = aggregateTwoErrors(error, err); throw error }
				finally()
				return nil, failure
			case finished == nodeIteratorFinishedOK:
				finally()
				return nil, nil
			default:
				// await new Promise(next): next(resolve) stores resolve as the callback.
				wake := newJSPromise[struct{}](readable.executor)
				callback = func() { wake.resolve(jsValue(struct{}{})) }
				_, _ = jsAwait(body, jsPromiseOperand(wake))
			}
		}
	})
}

type nodeIteratorFinish uint8

const (
	nodeIteratorStreaming nodeIteratorFinish = iota
	nodeIteratorFinishedOK
	nodeIteratorFinishedError
)

// This file models Node 24.19.0 lib/internal/webstreams/readablestream.js over the jsPromise model. Each function names the Node function it mirrors. A body pipeline written over the model consumes the same number of reactions as Pi's fetch-based providers, whose response.body is an undici byte stream read through ReadableStream.values() or getReader().read(). node_web_stream_test.go replays testdata/node-microtasks/webstreams.mjs against real Node.
//
// Not modeled: BYOB readers, tee, pipeTo, high-water marks above zero, the controller's pulling/pullAgain flags, and the start algorithm's one-reaction delay. None of them changes when a read promise settles for a push-style source whose chunks arrive from the transport.

var (
	errWebReaderDetached = errors.New("The reader is not attached to a stream")
	errWebReaderUnbound  = errors.New("The reader is not bound to a ReadableStream")
	errWebStreamLocked   = errors.New("ReadableStream is locked")
)

type webStreamState uint8

const (
	webStreamReadable webStreamState = iota
	webStreamClosed
	webStreamErrored
)

// webReadResult is the {value, done} object a read() or next() promise fulfills with. A rejection carries its reason instead.
type webReadResult struct {
	value []byte
	done  bool
}

// webReadRequest mirrors the kChunk, kClose and kError steps of Node's read request classes.
type webReadRequest interface {
	chunk(value []byte)
	close()
	fail(err error)
}

// webReadableStream is a ReadableStream whose controller is a byte controller (undici's response body) or a default controller. Only the default controller has the buffered fast paths in read() and values().next().
type webReadableStream struct {
	executor          *continuationExecutor
	defaultController bool
	state             webStreamState
	storedError       error
	reader            *webStreamReader
	queue             [][]byte
	closeRequested    bool

	// pull is the controller's pull algorithm. It runs synchronously while a read request waits on an empty queue and may enqueue in the same call.
	pull func()
	// cancelSource is the source's cancel method wrapped by createPromiseCallback1Param (`async (arg) => cancel(arg)`). A nil result is a plain return value; a promise is adopted like `return promise` from an async function. A nil cancelSource is nonOpCancel.
	cancelSource func(reason error) *jsPromise[struct{}]
}

func newWebReadableStream(executor *continuationExecutor, defaultController bool) *webReadableStream {
	return &webReadableStream{executor: executor, defaultController: defaultController}
}

// enqueue is controller.enqueue. Chunks arrive from the transport, never from the consumer.
func (stream *webReadableStream) enqueue(chunk []byte) {
	if stream.closeRequested || stream.state != webStreamReadable {
		return
	}
	// readable{Default,Byte}StreamControllerEnqueue: a waiting read request takes the chunk, otherwise it joins the queue.
	if reader := stream.reader; reader != nil && len(reader.readRequests) > 0 {
		request := reader.readRequests[0]
		reader.readRequests = reader.readRequests[1:]
		request.chunk(chunk)
	} else {
		stream.queue = append(stream.queue, chunk)
	}
	stream.callPullIfNeeded()
}

// closeController is controller.close.
func (stream *webReadableStream) closeController() {
	if stream.closeRequested || stream.state != webStreamReadable {
		return
	}
	stream.closeRequested = true
	if len(stream.queue) == 0 {
		stream.closeStream()
	}
}

// errorController is controller.error.
func (stream *webReadableStream) errorController(err error) {
	if stream.state != webStreamReadable {
		return
	}
	stream.queue = nil
	stream.cancelSource = nil
	stream.pull = nil
	stream.errorStream(err)
}

// callPullIfNeeded is readable{Byte,Default}StreamControllerCallPullIfNeeded for a zero high-water mark: the source is pulled only while a read request waits.
func (stream *webReadableStream) callPullIfNeeded() {
	if stream.state != webStreamReadable || stream.closeRequested || stream.pull == nil {
		return
	}
	if reader := stream.reader; reader != nil && len(reader.readRequests) > 0 {
		stream.pull()
	}
}

// closeStream is readableStreamClose.
func (stream *webReadableStream) closeStream() {
	stream.state = webStreamClosed
	stream.pull = nil
	reader := stream.reader
	if reader == nil {
		return
	}
	requests := reader.readRequests
	reader.readRequests = nil
	for _, request := range requests {
		request.close()
	}
}

// errorStream is readableStreamError.
func (stream *webReadableStream) errorStream(err error) {
	stream.state = webStreamErrored
	stream.storedError = err
	reader := stream.reader
	if reader == nil {
		return
	}
	requests := reader.readRequests
	reader.readRequests = nil
	for _, request := range requests {
		request.fail(err)
	}
}

// dequeue is the shared tail of readableStreamDefaultControllerPullSteps and readableByteStreamControllerFillReadRequestFromQueue: the stream closes before the chunk is handed over.
func (stream *webReadableStream) dequeue() []byte {
	chunk := stream.queue[0]
	stream.queue[0] = nil
	stream.queue = stream.queue[1:]
	if stream.closeRequested && len(stream.queue) == 0 {
		stream.cancelSource = nil
		stream.closeStream()
	} else {
		stream.callPullIfNeeded()
	}
	return chunk
}

// cancelStream is readableStreamCancel.
func (stream *webReadableStream) cancelStream(reason error) *jsPromise[struct{}] {
	switch stream.state {
	case webStreamClosed:
		return jsResolved(stream.executor, struct{}{})
	case webStreamErrored:
		return jsRejected[struct{}](stream.executor, stream.storedError)
	}
	stream.closeStream()
	// controller[kCancel]: resetQueue, run the cancel algorithm, clear the algorithms.
	stream.queue = nil
	result := jsResolved(stream.executor, struct{}{})
	if source := stream.cancelSource; source != nil {
		if returned := source(reason); returned != nil {
			result = newJSPromise[struct{}](stream.executor)
			result.resolve(jsPromiseOperand(returned))
		}
	}
	stream.cancelSource = nil
	// PromisePrototypeThen(result, () => {})
	return jsThen(result, func(struct{}) (jsOperand[struct{}], error) { return jsValue(struct{}{}), nil }, nil)
}

// webStreamReader is a ReadableStreamDefaultReader.
type webStreamReader struct {
	executor     *continuationExecutor
	stream       *webReadableStream
	readRequests []webReadRequest
}

// getReader is ReadableStream.getReader.
func (stream *webReadableStream) getReader() (*webStreamReader, error) {
	if stream.reader != nil {
		return nil, errWebStreamLocked
	}
	reader := &webStreamReader{executor: stream.executor, stream: stream}
	stream.reader = reader
	return reader, nil
}

// releaseGeneric is readableStreamReaderGenericRelease.
func (reader *webStreamReader) releaseGeneric() {
	reader.stream.reader = nil
	reader.stream = nil
}

// read is ReadableStreamDefaultReader.prototype.read.
func (reader *webStreamReader) read() *jsPromise[webReadResult] {
	stream := reader.stream
	if stream == nil {
		return jsRejected[webReadResult](reader.executor, errWebReaderDetached)
	}
	if stream.state == webStreamReadable && stream.defaultController && len(stream.queue) > 0 {
		// Buffered fast path: a settled promise without a read request.
		return jsResolved(stream.executor, webReadResult{value: stream.dequeue()})
	}
	request := &webDefaultReadRequest{promise: newJSPromise[webReadResult](stream.executor)}
	reader.readRequest(request)
	return request.promise
}

// cancel is ReadableStreamDefaultReader.prototype.cancel.
func (reader *webStreamReader) cancel(reason error) *jsPromise[struct{}] {
	if reader.stream == nil {
		return jsRejected[struct{}](reader.executor, errWebReaderDetached)
	}
	return reader.stream.cancelStream(reason)
}

// readRequest is readableStreamDefaultReaderRead followed by the controller's pull steps.
func (reader *webStreamReader) readRequest(request webReadRequest) {
	stream := reader.stream
	switch stream.state {
	case webStreamClosed:
		request.close()
	case webStreamErrored:
		request.fail(stream.storedError)
	case webStreamReadable:
		if len(stream.queue) > 0 {
			request.chunk(stream.dequeue())
			return
		}
		reader.readRequests = append(reader.readRequests, request)
		stream.callPullIfNeeded()
	}
}

// webDefaultReadRequest is DefaultReadRequest.
type webDefaultReadRequest struct {
	promise *jsPromise[webReadResult]
}

func (request *webDefaultReadRequest) chunk(value []byte) {
	request.promise.resolve(jsValue(webReadResult{value: value}))
}

func (request *webDefaultReadRequest) close() {
	request.promise.resolve(jsValue(webReadResult{done: true}))
}

func (request *webDefaultReadRequest) fail(err error) { request.promise.reject(err) }

// webStreamValues is the object returned by ReadableStream.prototype.values. Its next and return are plain functions that return Promises, not async functions, exactly as in Node.
type webStreamValues struct {
	stream  *webReadableStream
	reader  *webStreamReader
	done    bool
	current *jsPromise[webReadResult]
	started bool
}

// values is ReadableStream.prototype.values without preventCancel.
func (stream *webReadableStream) values() (*webStreamValues, error) {
	reader, err := stream.getReader()
	if err != nil {
		return nil, err
	}
	return &webStreamValues{stream: stream, reader: reader}, nil
}

// nextSteps is the nextSteps closure in values().
func (iterator *webStreamValues) nextSteps() *jsPromise[webReadResult] {
	executor := iterator.stream.executor
	if iterator.done {
		return jsResolved(executor, webReadResult{done: true})
	}
	if iterator.reader.stream == nil {
		return jsRejected[webReadResult](executor, errWebReaderUnbound)
	}
	promise := newJSPromise[webReadResult](executor)
	iterator.reader.readRequest(&webIteratorReadRequest{iterator: iterator, promise: promise})
	return promise
}

// chain is PromisePrototypeThen(current, handler, handler), the chaining next() and return() use while a read is in flight.
func (iterator *webStreamValues) chain(handler func() *jsPromise[webReadResult]) *jsPromise[webReadResult] {
	return jsThen(iterator.current,
		func(webReadResult) (jsOperand[webReadResult], error) { return jsPromiseOperand(handler()), nil },
		func(error) (jsOperand[webReadResult], error) { return jsPromiseOperand(handler()), nil })
}

// next is values().next.
func (iterator *webStreamValues) next() *jsPromise[webReadResult] {
	executor := iterator.stream.executor
	if !iterator.started {
		// PromiseResolve() delays the first read one reaction so the controller can start.
		iterator.current = jsResolved(executor, webReadResult{})
		iterator.started = true
	}
	if iterator.current != nil {
		iterator.current = iterator.chain(iterator.nextSteps)
		return iterator.current
	}
	stream := iterator.reader.stream
	if !iterator.done && stream != nil && stream.state == webStreamReadable && stream.defaultController && len(stream.queue) > 0 {
		return jsResolved(executor, webReadResult{value: stream.dequeue()})
	}
	// The read request's chunk step clears iterator.current before this assignment, so a synchronously buffered read leaves its settled promise in current.
	promise := iterator.nextSteps()
	iterator.current = promise
	return promise
}

// returnSteps is values().return.
func (iterator *webStreamValues) returnSteps(reason error) *jsPromise[webReadResult] {
	iterator.started = true
	returnAsync := func() *jsPromise[webReadResult] { return iterator.returnAsync(reason) }
	if iterator.current != nil {
		iterator.current = iterator.chain(returnAsync)
	} else {
		iterator.current = returnAsync()
	}
	return iterator.current
}

// returnAsync is the async function returnSteps in values(). It awaits the cancellation result before it returns.
func (iterator *webStreamValues) returnAsync(reason error) *jsPromise[webReadResult] {
	return runJSAsync(iterator.stream.executor, func(co *jsCoroutine) (jsOperand[webReadResult], error) {
		if iterator.done {
			return jsValue(webReadResult{done: true}), nil
		}
		iterator.done = true
		if iterator.reader.stream == nil {
			return jsOperand[webReadResult]{}, errWebReaderUnbound
		}
		result := iterator.reader.cancel(reason)
		iterator.reader.releaseGeneric()
		if _, err := jsAwait(co, jsPromiseOperand(result)); err != nil {
			return jsOperand[webReadResult]{}, err
		}
		return jsValue(webReadResult{done: true}), nil
	})
}

// webIteratorReadRequest is ReadableStreamAsyncIteratorReadRequest.
type webIteratorReadRequest struct {
	iterator *webStreamValues
	promise  *jsPromise[webReadResult]
}

func (request *webIteratorReadRequest) chunk(value []byte) {
	request.iterator.current = nil
	request.promise.resolve(jsValue(webReadResult{value: value}))
}

func (request *webIteratorReadRequest) close() {
	request.iterator.current = nil
	request.iterator.done = true
	request.iterator.reader.releaseGeneric()
	request.promise.resolve(jsValue(webReadResult{done: true}))
}

func (request *webIteratorReadRequest) fail(err error) {
	request.iterator.current = nil
	request.iterator.done = true
	request.iterator.reader.releaseGeneric()
	request.promise.reject(err)
}

// socketFailure is how a dialed connection ended, kept so that a failed request reports what Node's socket reports.
//
// Node serves a socket on one thread: libuv reads a ready socket before it writes to it (uv__stream_io), and undici keeps every socket
// reading. A peer's reset or close therefore reaches Node as the read's result, whatever the request is doing: `read ECONNRESET` for a
// reset and the end of the stream (SocketError `other side closed`) for a close, also while megabytes of the request body are still
// being written. Go reads and writes a connection on two goroutines, and net/http returns the result it receives first and drops the
// other (persistConn.roundTrip selects on the write's result, the read's and the connection's close). The write of the request body
// then reported the peer's reset as well: ECONNRESET when the write met the reset, after which the read sees the end of the stream, and
// EPIPE when the read met it first.
//
// The one write Node issues before its loop has polled the socket is the connection's first, on connect: there the reset is the write's
// in Node too (`write ECONNRESET` for a peer that resets on accept).
type socketFailure struct {
	// socket is whether the connection is a kernel socket, the only kind on which a pending read is known to return once a write has
	// failed with EPIPE. It is set when the connection is wrapped and not changed after.
	socket bool
	// reading counts the reads in flight, ended the reads that have ended and waiting the writes that wait for one to end; wrote is set
	// once a write succeeded.
	reading atomic.Int32
	ended   atomic.Uint32
	waiting atomic.Int32
	wrote   atomic.Bool

	mu sync.Mutex
	// read is the first result that ended the read side: the socket's error, or io.EOF for the peer's close.
	read error
	// reset is the first write error that carried the peer's reset (ECONNRESET), and firstWrite whether no write had succeeded before it.
	reset      error
	firstWrite bool
	// closed is set when this side closes the connection.
	closed bool
	// wake is closed when a read ends or the connection is closed while a write waits.
	wake chan struct{}
}

// readEnded records the result of a read that was counted in reading.
func (failure *socketFailure) readEnded(err error) {
	if err != nil {
		failure.readFailed(err)
	}
	failure.ended.Add(1)
	failure.reading.Add(-1)
	if failure.waiting.Load() != 0 {
		failure.wakeWaiting(false)
	}
}

// connClosed records that this side closed the connection, which ends every wait for the read side.
func (failure *socketFailure) connClosed() {
	failure.wakeWaiting(true)
}

func (failure *socketFailure) wakeWaiting(closed bool) {
	failure.mu.Lock()
	if closed {
		failure.closed = true
	}
	if failure.wake != nil {
		close(failure.wake)
		failure.wake = nil
	}
	failure.mu.Unlock()
}

func (failure *socketFailure) readFailed(err error) {
	// A passed deadline does not end the socket, and a closed connection is this side's doing.
	if errors.Is(err, net.ErrClosed) {
		return
	}
	if timeout, ok := compat.AsType[net.Error](err); ok && timeout.Timeout() {
		return
	}
	failure.mu.Lock()
	if failure.read == nil {
		failure.read = err
	}
	failure.mu.Unlock()
}

// writeEnded records the result of a write. established is whether connection establishment has completed, after which net/http's read
// loop reads the connection.
func (failure *socketFailure) writeEnded(err error, established bool) {
	if err == nil {
		if !failure.wrote.Load() {
			failure.wrote.Store(true)
		}
		return
	}
	switch nodeerrno.ErrorCode(err) {
	case "ECONNRESET":
		failure.mu.Lock()
		if failure.reset == nil {
			failure.reset, failure.firstWrite = err, !failure.wrote.Load()
		}
		failure.mu.Unlock()
	case "EPIPE":
		// The socket was shut down before this write, by a reset the read met first or by one that followed the peer's close. The read
		// says which of the two; its result is recorded before this write's error reaches net/http.
		if failure.socket {
			failure.awaitRead(established)
		}
	}
}

// awaitRead returns once the read side's result is recorded, a read has ended without one, or this side has closed the connection. With
// no read in flight it waits for the next one only on an established connection, where net/http's read loop is about to read (under
// load the request's write can fail before that loop's first read has begun); before that, in a TLS handshake or a proxy CONNECT, the
// writer itself reads next. It is called for a kernel socket that is shut down, on which a read returns at once. Every end of the wait is
// an event of the connection: a read's return or its close, which is also how net/http ends the connection of a cancelled request. No
// timer is involved.
func (failure *socketFailure) awaitRead(established bool) {
	failure.waiting.Add(1)
	defer failure.waiting.Add(-1)
	ended := failure.ended.Load()
	for {
		failure.mu.Lock()
		if failure.read != nil || failure.closed || failure.ended.Load() != ended || (failure.reading.Load() == 0 && !established) {
			failure.mu.Unlock()
			return
		}
		if failure.wake == nil {
			failure.wake = make(chan struct{})
		}
		wake := failure.wake
		failure.mu.Unlock()
		<-wake
	}
}

// reported is the error Node's socket reports for a connection whose request failed with err.
func (failure *socketFailure) reported(err error) error {
	failure.mu.Lock()
	defer failure.mu.Unlock()
	switch {
	case failure.read != nil && !errors.Is(failure.read, io.EOF):
		return failure.read
	case failure.reset != nil && failure.firstWrite:
		return failure.reset
	case failure.reset != nil:
		// The write took the reset that Node's read reports.
		read := &net.OpError{Op: "read", Err: failure.reset}
		if op, ok := compat.AsType[*net.OpError](failure.reset); ok {
			read.Net, read.Source, read.Addr, read.Err = op.Net, op.Source, op.Addr, op.Err
		}
		return read
	case failure.read != nil:
		return failure.read
	}
	return err
}

// nodeSocketFailure is the cause of "fetch failed" for a request that failed with err on conn, the provider connection it was sent on
// (nil when it had none): for a socket failure, the one Node's socket reports for the connection (socketFailure), otherwise err.
func nodeSocketFailure(conn *idleTimeoutConn, err error) error {
	if conn == nil {
		return err
	}
	switch _, code := nodeConnectionFailure(err); code {
	case "ECONNRESET", "EPIPE", "UND_ERR_SOCKET":
		return conn.failure.reported(err)
	}
	return err
}

// serverSentEvent is one event dispatched by an SSE stream. Data contains all
// data fields joined with newlines, as required by the event-stream format.
type serverSentEvent struct {
	Event string
	Data  string
	Raw   []string
}

type providerSSEDecoder interface {
	Next() bool
	Event() serverSentEvent
	Err() error
}

type sseDecoder struct {
	beforeNext func()
	scanner    *bufio.Scanner
	event      string
	data       []string
	raw        []string
	current    serverSentEvent
	flushed    bool
}

func newSSEDecoder(reader io.Reader) *sseDecoder {
	scanner := bufio.NewScanner(reader)
	scanner.Split(newSSELineSplitter().split)
	scanner.Buffer(make([]byte, 0, compat.Min(64*1024, sseLineLimit)), sseLineLimit)
	return &sseDecoder{scanner: scanner}
}

// sseLineLimit bounds one SSE line. Pi's readers have no cap of their own, but every one of them holds the line in a JavaScript string, which Node
// cannot make longer than buffer.constants.MAX_STRING_LENGTH (2^29-24 on 64-bit V8): the OpenAI SDK's LineDecoder then throws "Cannot create a string
// longer than 0x1fffffe8 characters" and a string buffer throws "RangeError: Invalid string length", ending the stream. Go strings have no such limit.
// pig divergence (D134): a longer line ends the stream with bufio.ErrTooLong at the same bound, so a server that never ends a line cannot exhaust memory.
var sseLineLimit = 1<<29 - 24

func (decoder *sseDecoder) Next() bool {
	if decoder.beforeNext != nil {
		decoder.beforeNext()
	}
	for decoder.scanner.Scan() {
		line := decoder.scanner.Text()
		if line == "" {
			if decoder.flush() {
				return true
			}
			continue
		}

		decoder.raw = append(decoder.raw, line)
		if strings.HasPrefix(line, ":") {
			continue
		}
		field, value, found := strings.Cut(line, ":")
		if !found {
			value = ""
		} else {
			value = strings.TrimPrefix(value, " ")
		}
		switch field {
		case "event":
			decoder.event = value
		case "data":
			decoder.data = append(decoder.data, value)
		}
	}
	if decoder.flushed {
		return false
	}
	decoder.flushed = true
	if decoder.scanner.Err() != nil {
		return false
	}
	return decoder.flush()
}

func (decoder *sseDecoder) Event() serverSentEvent {
	return decoder.current
}

func (decoder *sseDecoder) Err() error {
	return decoder.scanner.Err()
}

func (decoder *sseDecoder) flush() bool {
	if decoder.event == "" && len(decoder.data) == 0 {
		return false
	}
	decoder.current = serverSentEvent{
		Event: decoder.event,
		Data:  strings.Join(decoder.data, "\n"),
		Raw:   append([]string(nil), decoder.raw...),
	}
	decoder.event = ""
	decoder.data = decoder.data[:0]
	decoder.raw = decoder.raw[:0]
	return true
}

func openAIStreamErrorMessage(raw json.RawMessage) (string, bool) {
	if !jsonValueTruthy(raw) {
		return "", false
	}
	var object map[string]json.RawMessage
	if json.Unmarshal(raw, &object) == nil {
		if message, ok := object["message"]; ok && jsonValueTruthy(message) {
			var text string
			if json.Unmarshal(message, &text) == nil {
				return text, true
			}
			return compactJSON(message), true
		}
	}
	return compactJSON(raw), true
}

func jsonValueTruthy(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) || bytes.Equal(trimmed, []byte("false")) {
		return false
	}
	switch trimmed[0] {
	case '"':
		var value string
		return json.Unmarshal(trimmed, &value) == nil && value != ""
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		var value float64
		return json.Unmarshal(trimmed, &value) == nil && value != 0
	default:
		return true
	}
}

func compactJSON(raw []byte) string {
	var compact bytes.Buffer
	if json.Compact(&compact, raw) == nil {
		return compact.String()
	}
	return string(raw)
}

// sseLineSplitter is the bufio.SplitFunc of an SSE stream. It accepts LF, CRLF, and lone CR line endings, and waiting for the byte after a trailing CR avoids turning a split CRLF into two line breaks.
// bufio.Scanner calls the function again with the same unconsumed bytes plus whatever the last read added, so it remembers how much of them it has already searched: a line that arrives in many reads is
// searched once, not from its start after every read. A line ending is found with one IndexByte for LF and one for CR in the bytes before it, which is much faster than a search for either of two bytes.
type sseLineSplitter struct {
	// scanned is how many leading bytes of the pending data hold no line ending.
	scanned int
}

func newSSELineSplitter() *sseLineSplitter { return &sseLineSplitter{} }

func (s *sseLineSplitter) split(data []byte, atEOF bool) (advance int, token []byte, err error) {
	start := compat.Min(s.scanned, len(data))
	end := len(data)
	index := -1
	if newline := bytes.IndexByte(data[start:], '\n'); newline >= 0 {
		end = start + newline
		index = end
	}
	if carriage := bytes.IndexByte(data[start:end], '\r'); carriage >= 0 {
		index = start + carriage
	}
	if index >= 0 {
		if data[index] == '\r' && index+1 == len(data) && !atEOF {
			s.scanned = index
			return 0, nil, nil
		}
		s.scanned = 0
		advance = index + 1
		if data[index] == '\r' && index+1 < len(data) && data[index+1] == '\n' {
			advance++
		}
		return advance, data[:index], nil
	}
	if atEOF && len(data) > 0 {
		s.scanned = 0
		return len(data), data, nil
	}
	s.scanned = len(data)
	return 0, nil, nil
}

// sseIdleTransport ends a text/event-stream response that makes no semantic progress for the configured HTTP idle timeout. The byte-level idle
// deadline (idleTimeoutConn) never fires while a gateway keeps sending comment lines or pings, so a stalled generation hung forever.
// pig divergence (D131): Pi measures idleness on bytes only (pi-mono #10761, #10762); reasoning events keep keepalives counting.
type sseIdleTransport struct{ base http.RoundTripper }

func (t *sseIdleTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	response, err := t.base.RoundTrip(request)
	if err != nil || response.Body == nil {
		return response, err
	}
	timeout := configuredHTTPIdleTimeout()
	if timeout <= 0 {
		return response, nil
	}
	if mediaType, _, _ := mime.ParseMediaType(response.Header.Get("Content-Type")); mediaType != "text/event-stream" {
		return response, nil
	}
	body := &sseIdleBody{ReadCloser: response.Body, timeout: timeout}
	body.timer = time.AfterFunc(timeout, body.expire)
	response.Body = body
	return response, nil
}

func (t *sseIdleTransport) CloseIdleConnections() {
	if closer, ok := t.base.(interface{ CloseIdleConnections() }); ok {
		closer.CloseIdleConnections()
	}
}

// sseIdleBody restarts its timer whenever a data line of an event other than ping arrives. Comment lines and ping events are keepalives, except while the
// stream is reasoning: a model that thinks silently behind a gateway's keepalives has not stalled, so after a reasoning or thinking event the keepalives
// count as progress until an event that is not about reasoning arrives (owner sign-off 2026-10-10).
type sseIdleBody struct {
	io.ReadCloser
	timeout time.Duration
	timer   *time.Timer

	mu      sync.Mutex
	expired bool

	line []byte
	ping bool
	// eventReasoning reports that the current event's name says reasoning, as OpenAI's response.reasoning_summary_text.delta does.
	eventReasoning bool
	// reasoning reports that the last event with data was a reasoning or thinking event. While unsniffed is set it is not known yet: isReasoning answers.
	reasoning bool
	// unsniffed reports that the last data line belongs to no event named reasoning and its reasoning markers have not been searched for. Only a keepalive
	// asks whether the stream is reasoning, and the next data line answers anew, so the search waits for a keepalive (isReasoning). tail is what the
	// search reads, the line's last sniff window; while tailBorrowed is set it is part of the read being scanned or of line, afterwards tailKept, a copy
	// (keepTail).
	unsniffed    bool
	tailBorrowed bool
	tail         []byte
	tailKept     []byte
	// markerScans counts the searches for reasoning markers; tests read it.
	markerScans int
	// afterCR reports that the previous byte was a CR, so a LF right after it ends no further line (CRLF is one line end).
	afterCR bool
	// A line longer than the sniff window is classified when the window first fills; kind holds that, payload is where a data line's data starts in the
	// window, and lineReasoning reports that an earlier window of the data line held a reasoning marker.
	kind          sseLineKind
	payload       int
	lineReasoning bool
}

type sseLineKind uint8

const (
	sseLineUnknown sseLineKind = iota
	sseLineComment
	sseLineEvent
	sseLineData
	sseLineOther
)

type sseIdleError struct{ timeout time.Duration }

func (e *sseIdleError) Error() string {
	return fmt.Sprintf("SSE Event Timeout Error: no event for %dms", e.timeout.Milliseconds())
}

func (b *sseIdleBody) expire() {
	b.mu.Lock()
	b.expired = true
	b.mu.Unlock()
	_ = b.ReadCloser.Close()
}

func (b *sseIdleBody) Read(buffer []byte) (int, error) {
	count, err := b.ReadCloser.Read(buffer)
	b.mu.Lock()
	expired := b.expired
	b.mu.Unlock()
	if expired && err != nil {
		return count, &sseIdleError{timeout: b.timeout}
	}
	if count > 0 && b.scan(buffer[:count]) {
		b.timer.Reset(b.timeout)
	}
	if err != nil {
		b.timer.Stop()
	}
	return count, err
}

func (b *sseIdleBody) Close() error {
	b.timer.Stop()
	return b.ReadCloser.Close()
}

// scan feeds bytes through a line tracker and reports whether a data line of a non-ping event completed. Line ends are found with a byte search, and a line that starts and ends in data is sniffed in place; only the part of a line that continues into the next read is kept.
func (b *sseIdleBody) scan(data []byte) (progress bool) {
	// cr and lf are the next CR and LF at or after i, len(data) when none is left; each is searched again only once passed.
	cr, lf := -1, -1
	for i := 0; i < len(data); {
		if b.afterCR {
			// CRLF is one line end.
			b.afterCR = false
			if data[i] == '\n' {
				i++
				continue
			}
		}
		if cr < i {
			cr = nextByte(data, i, '\r')
		}
		if lf < i {
			lf = nextByte(data, i, '\n')
		}
		end := compat.Min(cr, lf)
		window, kept := b.extend(data[i:end])
		if end == len(data) {
			if !kept {
				// The unsniffed line may be what line held before.
				b.keepTail()
				b.line = append(b.line[:0], window...)
			}
			break
		}
		b.afterCR = data[end] == '\r'
		if b.endLine(window) {
			progress = true
		}
		i = end + 1
	}
	// The read is the caller's again once scan returns.
	b.keepTail()
	return progress
}

// keepTail copies the unsniffed line out of the buffer it borrows, the read or line, before that buffer is reused.
func (b *sseIdleBody) keepTail() {
	if b.unsniffed && b.tailBorrowed {
		b.tailKept = append(b.tailKept[:0], b.tail...)
		b.tail, b.tailBorrowed = b.tailKept, false
	}
}

// isReasoning reports whether the last event with data was a reasoning or thinking event, searching its data line for reasoning markers if that is still to do.
func (b *sseIdleBody) isReasoning() bool {
	if b.unsniffed {
		b.unsniffed = false
		b.markerScans++
		b.reasoning = isReasoningEventData(b.tail, len(b.tail))
		b.tail = nil
	}
	return b.reasoning
}

// extend adds span, the next bytes of the current line, to the sniff window, sniffing each window that fills. It returns the window that is still open: b.line when the line began in an earlier read (kept), otherwise the tail of span itself.
func (b *sseIdleBody) extend(span []byte) (window []byte, kept bool) {
	if len(b.line) > 0 {
		for len(span) > 0 {
			n := compat.Min(sseLineSniffBytes-len(b.line), len(span))
			b.line = append(b.line, span[:n]...)
			span = span[n:]
			if len(b.line) == sseLineSniffBytes {
				b.slide(b.line)
				b.line = append(b.line[:0], b.line[len(b.line)-sseSniffOverlap:]...)
			}
		}
		return b.line, true
	}
	for len(span) >= sseLineSniffBytes {
		b.slide(span[:sseLineSniffBytes])
		span = span[sseLineSniffBytes-sseSniffOverlap:]
	}
	return span, false
}

// classify sets the kind of the line from its start; an event line also sets the event's ping and reasoning state.
func (b *sseIdleBody) classify(line []byte) {
	switch {
	case line[0] == ':':
		b.kind = sseLineComment
	case hasSSEField(line, "event:"):
		b.kind = sseLineEvent
		name := bytes.TrimPrefix(line[len("event:"):], []byte(" "))
		b.ping = string(name) == "ping"
		b.eventReasoning = bytes.Contains(name, []byte("reasoning")) || bytes.Contains(name, []byte("thinking"))
	case hasSSEField(line, "data:"):
		b.kind, b.payload = sseLineData, len("data:")
	default:
		b.kind = sseLineOther
	}
}

// slide sniffs a full window of a long line; the next window starts sseSniffOverlap bytes before this one ends, so a marker that crosses the cut is found in it.
func (b *sseIdleBody) slide(window []byte) {
	if b.kind == sseLineUnknown {
		b.classify(window)
	}
	if b.kind == sseLineData && !b.lineReasoning {
		data := window[b.payload:]
		b.markerScans++
		b.lineReasoning = isReasoningEventData(data, len(data)-sseSniffOverlap)
	}
	b.payload = 0
}

// endLine handles a completed line, of which window is the last sniff window, and reports whether it was a data line of a non-ping event, or a keepalive while the stream is reasoning.
func (b *sseIdleBody) endLine(window []byte) bool {
	if b.kind == sseLineUnknown {
		if len(window) == 0 {
			b.ping, b.eventReasoning = false, false
			return false
		}
		b.classify(window)
	}
	kind, data, lineReasoning := b.kind, window[b.payload:], b.lineReasoning
	b.line, b.kind, b.payload, b.lineReasoning = b.line[:0], sseLineUnknown, 0, false
	switch kind {
	case sseLineComment:
		return b.isReasoning()
	case sseLineData:
		if b.ping {
			return b.isReasoning()
		}
		// The event's name or an earlier window of the line may already say reasoning; otherwise the line's markers decide, once a keepalive asks.
		if b.reasoning = b.eventReasoning || lineReasoning; b.reasoning {
			b.unsniffed, b.tailBorrowed, b.tail = false, false, nil
		} else {
			b.unsniffed, b.tailBorrowed, b.tail = true, true, data
		}
		return true
	}
	return false
}

// sseLineSniffBytes is how much of a line the idle tracker keeps at once. A longer line is sniffed window by window, so a marker after a long value, as
// Gemini writes "thought": true after the thought's text, is still found.
// pig divergence (D131): the reasoning sniff window is PiG's; Pi measures idleness on bytes only.
const sseLineSniffBytes = 1024

// sseSniffOverlap is how many bytes of a full window the next one keeps: more than the longest marker with its colon, spaces, value prefix and the byte
// that tells an empty value.
// pig divergence (D131): the reasoning sniff window is PiG's; Pi measures idleness on bytes only.
const sseSniffOverlap = 64

func hasSSEField(line []byte, field string) bool {
	return len(line) >= len(field) && string(line[:len(field)]) == field
}

// reasoningEventMarkers are the JSON members that mark a streamed event as reasoning or thinking: Anthropic's thinking blocks and deltas, OpenAI's reasoning
// items, OpenRouter, DeepSeek and Mistral reasoning text, and Gemini thought parts. Each is a key with the starts of its value that mark reasoning. A
// reasoning text or detail member counts only when it is not empty: Pi takes the first non-empty reasoning string and each reasoning detail
// (openai-completions.ts:611-619, 670-680), and an endpoint may send "reasoning_content":"" or "reasoning_details":[] with every text delta.
var reasoningEventMarkers = [...]struct {
	key    []byte
	values [][]byte
}{
	{[]byte(`"type"`), [][]byte{[]byte(`"thinking`), []byte(`"signature_delta"`), []byte(`"redacted_thinking"`), []byte(`"reasoning`)}},
	{[]byte(`"reasoning"`), [][]byte{[]byte(`"`)}},
	{[]byte(`"reasoning_content"`), [][]byte{[]byte(`"`)}},
	{[]byte(`"reasoning_text"`), [][]byte{[]byte(`"`)}},
	{[]byte(`"reasoning_details"`), [][]byte{[]byte(`[`)}},
	{[]byte(`"thought"`), [][]byte{[]byte(`true`)}},
}

// reasoningKeySuffixes holds the last four bytes of each marker's key. They are distinct, so one comparison per marker rules out a colon that no key
// precedes.
var reasoningKeySuffixes = func() (suffixes [len(reasoningEventMarkers)]uint32) {
	for k, marker := range reasoningEventMarkers {
		suffixes[k] = binary.LittleEndian.Uint32(marker.key[len(marker.key)-4:])
	}
	return suffixes
}()

// isReasoningEventData reports whether data holds, with its key starting before limit, a marker's quoted key followed by optional spaces, a colon, optional
// spaces and one of the marker's value starts, as a JSON writer with or without spaces emits it. One pass visits each colon and matches the keys that end
// before its spaces. An occurrence of a key counts as a left-to-right search for that key takes it: a search resumes after the occurrence it took, so of
// occurrences that overlap (a key's closing quote opening the next) only every other one is taken.
func isReasoningEventData(data []byte, limit int) bool {
	limit = compat.Min(limit, len(data))
	for colon := 0; colon < len(data); colon++ {
		next := bytes.IndexByte(data[colon:], ':')
		if next < 0 {
			return false
		}
		colon += next
		end := colon
		for end > 0 && data[end-1] == ' ' {
			end--
		}
		if end < 4 {
			continue
		}
		suffix := binary.LittleEndian.Uint32(data[end-4 : end])
		for k := range reasoningEventMarkers {
			marker := &reasoningEventMarkers[k]
			start := end - len(marker.key)
			if reasoningKeySuffixes[k] != suffix || start < 0 || start >= limit || !bytes.Equal(data[start:end], marker.key) || !takenOccurrence(data, start, marker.key) {
				continue
			}
			for _, value := range marker.values {
				if jsonMemberValueStarts(data[end:], value) {
					return true
				}
			}
		}
	}
	return false
}

// takenOccurrence reports whether a left-to-right search for key, resuming after each occurrence it takes, takes the occurrence at start. Only an occurrence
// that ends where this one starts (sharing its quote) is skipped over: walking back the chain of such occurrences, this one is taken when the chain before
// it is even.
func takenOccurrence(data []byte, start int, key []byte) bool {
	taken := true
	for at := start - (len(key) - 1); at >= 0 && bytes.Equal(data[at:at+len(key)], key); at -= len(key) - 1 {
		taken = !taken
	}
	return taken
}

// jsonMemberValueStarts reports whether rest, the bytes after a member's key, holds a colon, optional spaces and valuePrefix, and the value is not empty.
func jsonMemberValueStarts(rest, valuePrefix []byte) bool {
	rest = bytes.TrimLeft(rest, " ")
	if len(rest) == 0 || rest[0] != ':' {
		return false
	}
	value, ok := bytes.CutPrefix(bytes.TrimLeft(rest[1:], " "), valuePrefix)
	return ok && !emptyJSONValueStart(valuePrefix, value)
}

// emptyJSONValueStart reports whether the rest of a value whose prefix opened a string or an array closes it at once, as "" and [] do. A value the line cut
// off is not known to be empty.
func emptyJSONValueStart(valuePrefix, rest []byte) bool {
	var closing byte
	switch string(valuePrefix) {
	case `"`:
		closing = '"'
	case `[`:
		closing = ']'
	default:
		return false
	}
	rest = bytes.TrimLeft(rest, " ")
	return len(rest) > 0 && rest[0] == closing
}

// ServerSentEvent is one decoded server-sent event: its optional event name,
// its data lines joined by "\n", and its raw lines for diagnostics.
// Ports packages/ai/src/utils/sse.ts ServerSentEvent.
type ServerSentEvent struct {
	Event *string
	Data  string
	Raw   []string
}

// SseDecoder decodes server-sent events incrementally from a UTF-8 byte stream.
// Lines end with LF, CRLF (including split across chunks), or lone CR; a blank
// line terminates an event. Only newly arrived text is scanned so large events
// split across many chunks cost time linear in their size.
// Ports packages/ai/src/utils/sse.ts SseDecoder.
type SseDecoder struct {
	decoder       webTextDecoder
	pendingLine   string
	skipLeadingLF bool
	event         *string
	data          []string
	raw           []string
}

// NewSseDecoder constructs a streaming SseDecoder.
func NewSseDecoder() *SseDecoder {
	return &SseDecoder{}
}

// Push feeds the next UTF-8 bytes and returns every event they complete.
func (d *SseDecoder) Push(bytes []byte) []ServerSentEvent {
	text := string(d.decoder.decodeTo(nil, bytes, true))
	return d.decodeText(text)
}

// End flushes the decoder at EOF and returns any remaining events, including a
// trailing event not followed by a blank line.
func (d *SseDecoder) End() []ServerSentEvent {
	text := string(d.decoder.decodeTo(nil, nil, false))
	events := d.decodeText(text)
	if d.pendingLine != "" {
		if ev, ok := d.decodeLine(d.pendingLine); ok {
			events = append(events, ev)
		}
	}
	d.pendingLine = ""
	d.skipLeadingLF = false
	if last, ok := d.flush(); ok {
		events = append(events, last)
	}
	return events
}

func (d *SseDecoder) decodeText(text string) []ServerSentEvent {
	var events []ServerSentEvent
	start := 0
	if d.skipLeadingLF && strings.HasPrefix(text, "\n") {
		start = 1
	}
	if len(text) > 0 {
		d.skipLeadingLF = false
	}
	for i := start; i < len(text); i++ {
		ch := text[i]
		if ch != '\r' && ch != '\n' {
			continue
		}
		if ev, ok := d.decodeLine(d.pendingLine + text[start:i]); ok {
			events = append(events, ev)
		}
		d.pendingLine = ""
		if ch == '\r' {
			if i+1 == len(text) {
				d.skipLeadingLF = true
			} else if text[i+1] == '\n' {
				i++
			}
		}
		start = i + 1
	}
	d.pendingLine += text[start:]
	return events
}

func (d *SseDecoder) decodeLine(line string) (ServerSentEvent, bool) {
	if line == "" {
		return d.flush()
	}
	d.raw = append(d.raw, line)
	if strings.HasPrefix(line, ":") {
		return ServerSentEvent{}, false
	}
	field, value, found := strings.Cut(line, ":")
	if !found {
		value = ""
	} else {
		value = strings.TrimPrefix(value, " ")
	}
	switch field {
	case "event":
		v := value
		d.event = &v
	case "data":
		d.data = append(d.data, value)
	}
	return ServerSentEvent{}, false
}

func (d *SseDecoder) flush() (ServerSentEvent, bool) {
	if (d.event == nil || *d.event == "") && len(d.data) == 0 {
		d.event = nil
		d.raw = nil
		return ServerSentEvent{}, false
	}
	ev := ServerSentEvent{
		Event: d.event,
		Data:  strings.Join(d.data, "\n"),
		Raw:   append([]string(nil), d.raw...),
	}
	d.event = nil
	d.data = nil
	d.raw = nil
	return ev, true
}

// transportCause is a Go transport failure described the way Node reports error.cause: a name, the Go message and a Node-style code.
type transportCause struct {
	name    string
	message string
	code    string
}

func (cause *transportCause) Error() string { return cause.message }
func (cause *transportCause) Name() string  { return cause.name }
func (cause *transportCause) DiagnosticCode() any {
	if cause.code == "" {
		return nil
	}
	return cause.code
}

// classifyTransportCause names the Go cause with the Node code a user would see for the same failure (ECONNRESET, ETIMEDOUT, ENOTFOUND, UND_ERR_HEADERS_TIMEOUT, CERT_*).
func classifyTransportCause(transport *nodeTransportError) *transportCause {
	cause := transport.cause
	out := &transportCause{name: "Error", message: cause.Error()}
	if code := nodeerrno.ErrorCode(cause); code != "" {
		out.code = code
		return out
	}
	if dns, ok := compat.AsType[*net.DNSError](cause); ok {
		switch {
		case dns.IsNotFound:
			out.code = "ENOTFOUND"
		case dns.IsTimeout || dns.IsTemporary:
			out.code = "EAI_AGAIN"
		}
		return out
	}
	if transport.headersTimeout {
		out.name, out.code = "HeadersTimeoutError", "UND_ERR_HEADERS_TIMEOUT"
		return out
	}
	if _, ok := compat.AsType[x509.UnknownAuthorityError](cause); ok {
		out.code = "UNABLE_TO_VERIFY_LEAF_SIGNATURE"
		return out
	}
	if invalid, ok := compat.AsType[x509.CertificateInvalidError](cause); ok {
		out.code = "CERT_UNTRUSTED"
		if invalid.Reason == x509.Expired {
			out.code = "CERT_HAS_EXPIRED"
		}
		return out
	}
	if _, ok := compat.AsType[x509.HostnameError](cause); ok {
		out.code = "ERR_TLS_CERT_ALTNAME_INVALID"
		return out
	}
	if errors.Is(cause, context.DeadlineExceeded) {
		out.code = "ETIMEDOUT"
		return out
	}
	if netErr, ok := compat.AsType[net.Error](cause); ok && netErr.Timeout() {
		out.code = "ETIMEDOUT"
		return out
	}
	if errors.Is(cause, io.ErrUnexpectedEOF) || errors.Is(cause, io.EOF) {
		out.name, out.code = "SocketError", "UND_ERR_SOCKET"
	}
	return out
}

// transportFailureDiagnostic is the provider_transport_failure diagnostic for err, or false when err is not a transport failure with a Go cause or is a caller abort. pig divergence (D180): Pi records this diagnostic only for the Codex WebSocket path; PiG records it for every transport failure so the cause is not lost.
func transportFailureDiagnostic(err error, eventsEmitted bool) (AssistantMessageDiagnostic, bool) {
	transport, ok := compat.AsType[*nodeTransportError](err)
	if !ok || transport.cause == nil || errors.Is(transport.cause, context.Canceled) {
		return AssistantMessageDiagnostic{}, false
	}
	if _, retryDelay := compat.AsType[*providerRetryDelayError](err); retryDelay {
		return AssistantMessageDiagnostic{}, false
	}
	phase := "before_message_stream_start"
	if eventsEmitted {
		phase = "after_message_stream_start"
	}
	return CreateAssistantMessageDiagnostic("provider_transport_failure", classifyTransportCause(transport), JsonObject{
		"eventsEmitted": eventsEmitted,
		"phase":         phase,
	}), true
}

// nodeTransportError gives Go transport failures the message emitted by the equivalent Node fetch boundary while retaining the Go cause for diagnostics.
type nodeTransportError struct {
	message string
	cause   error
	// headersTimeout marks a "fetch failed" whose undici cause is HeadersTimeoutError (code UND_ERR_HEADERS_TIMEOUT): the idle deadline passed on an established connection before the response headers arrived.
	headersTimeout bool
}

func (err *nodeTransportError) Error() string { return err.message }
func (err *nodeTransportError) Unwrap() error { return err.cause }

func contextTransportError(ctx context.Context) error {
	if ctx == nil || ctx.Err() == nil {
		return nil
	}
	if cause := context.Cause(ctx); cause != nil {
		return cause
	}
	return ctx.Err()
}

// fetchAbortError is what undici rejects fetch() and a pending Web Streams read with when the request signal aborts: the signal's reason. A plain controller.abort() gives DOMException AbortError, whose message is "This operation was aborted". A timeout or a caller-supplied cause keeps its own error, so provider-specific timeout mapping still sees it.
func fetchAbortError(ctx context.Context) error {
	cause := contextTransportError(ctx)
	if cause == nil {
		return nil
	}
	if errors.Is(cause, context.Canceled) {
		return &nodeTransportError{message: "This operation was aborted", cause: cause}
	}
	return cause
}

// nodeFetchTransport maps failures before response headers to the "fetch failed" rejection used by Node/undici. HTTP responses, including error statuses, remain responses. Body read failures are mapped separately because undici reports a dropped response stream as "terminated".
type nodeFetchTransport struct {
	base           http.RoundTripper
	connectionIdle bool
}

func (transport *nodeFetchTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	// Only the owned transport is Node's fetch; a caller-supplied fetch client does its own port policy.
	if transport.connectionIdle && isFetchBadPort(request.URL) {
		return nil, &nodeTransportError{message: "fetch failed", cause: errFetchBadPort}
	}
	prepared := request
	var responseMu sync.Mutex
	var dialed *idleTimeoutConn
	var observed *observedResponseBody
	gotConn := false
	if transport.connectionIdle {
		// Only the owned transport needs idle activation. Caller-provided fetch clients retain the original request context identity.
		trace := &httptrace.ClientTrace{
			GotConn: func(info httptrace.GotConnInfo) {
				activateHTTPIdleTimeout(info.Conn)
				responseMu.Lock()
				dialed = dialedConn(info.Conn)
				gotConn = true
				responseMu.Unlock()
			},
			PutIdleConn: func(error) {
				responseMu.Lock()
				body := observed
				responseMu.Unlock()
				if body != nil {
					body.retire()
				}
			},
		}
		prepared = request.WithContext(httptrace.WithClientTrace(request.Context(), trace))
		prepared = originFormRequest(prepared)
	}
	response, err := transport.base.RoundTrip(prepared)
	if err != nil {
		if contextErr := fetchAbortError(request.Context()); contextErr != nil {
			return response, contextErr
		}
		responseMu.Lock()
		headersTimeout := gotConn && isHeadersTimeout(err)
		failed := dialed
		responseMu.Unlock()
		return response, &nodeTransportError{message: "fetch failed", cause: nodeSocketFailure(failed, err), headersTimeout: headersTimeout}
	}
	if response.Body != nil {
		response.Body = &nodeFetchBody{ReadCloser: response.Body, ctx: request.Context()}
		responseMu.Lock()
		if dialed != nil && response.ProtoMajor == 1 {
			observed = &observedResponseBody{ReadCloser: response.Body, owner: &dialed.bodyRead}
			response.Body = observed
		} else {
			// A caller-supplied fetch or HTTP/2 body does not expose whether bytes are buffered. Treating every read as awaiting the network keeps the observation deterministic: the consumer never sees data the producer has not yet been resumed for.
			response.Body = &observedResponseBody{ReadCloser: response.Body, owner: &bodyReadOwner{}, alwaysPending: true}
		}
		responseMu.Unlock()
	}
	return response, nil
}

// errFetchBadPort is the cause undici gives "fetch failed" for a URL whose port the Fetch standard blocks: the request is refused without a connection.
var errFetchBadPort = errors.New("bad port")

// fetchBadPorts are the ports Fetch's "bad port" list blocks (https://fetch.spec.whatwg.org/#port-blocking), sorted. Node 24.19's fetch refuses each of them, measured by connecting to every port.
var fetchBadPorts = [...]int{1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532, 540, 548, 554, 556, 563, 587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080}

// isFetchBadPort reports whether Node's fetch refuses an http(s) URL because of its explicit port.
func isFetchBadPort(u *url.URL) bool {
	if u == nil || (u.Scheme != "http" && u.Scheme != "https") {
		return false
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		return false
	}
	_, found := slices.BinarySearch(fetchBadPorts[:], port)
	return found
}

// isHeadersTimeout reports whether a failure on an established connection is the idle deadline passing before the response headers: net/http's ResponseHeaderTimeout or the connection read/write deadline. A request-context failure never reaches it: RoundTrip returns fetchAbortError first.
func isHeadersTimeout(err error) bool {
	timeout, ok := compat.AsType[net.Error](err)
	return ok && timeout.Timeout()
}

type nodeFetchBody struct {
	io.ReadCloser
	ctx context.Context
}

func (body *nodeFetchBody) Read(buffer []byte) (int, error) {
	count, err := body.ReadCloser.Read(buffer)
	if err == nil || errors.Is(err, io.EOF) {
		return count, err
	}
	if contextErr := fetchAbortError(body.ctx); contextErr != nil {
		return count, contextErr
	}
	return count, &nodeTransportError{message: "terminated", cause: err}
}

// openAISDKTransportError reports the OpenAI SDK rejection for a request that failed before response headers. Abort and caller cancellation are left to the caller, which owns those messages.
//
// upstream: openai@7.19.0 client.js:makeRequest (lines 793-794, 820-841) throws APIConnectionTimeoutError when the fetch rejection is an AbortError or /timed? ?out/i matches String(rejection) + String(rejection.cause), and APIConnectionError ("Connection error.") otherwise (core/error.js:78-92). The timeout message is "Request timed out." unless the rejection's cause has code UND_ERR_HEADERS_TIMEOUT, which gets the SDK's headers-timeout message. Returns nil when err is not such a failure.
func openAISDKTransportError(ctx context.Context, err error) error {
	if err == nil || contextTransportError(ctx) != nil {
		return nil
	}
	rejection, cause, transport := openAISDKFetchRejection(err)
	if !transport {
		return nil
	}
	message := "Connection error."
	if isOpenAISDKTimeout(rejection, cause) {
		message = "Request timed out."
		if node, ok := rejection.(*nodeTransportError); ok && node.headersTimeout { //nolint:errorlint // The SDK reads the rejection's own cause code, not a wrapped one.
			message = openAISDKHeadersTimeoutMessage
		}
	}
	return &nodeTransportError{message: message, cause: err}
}

// openAISDKFetchRejection returns the error the SDK sees fetch reject with, and that error's immediate cause.
//
// The owned transport rejects with the Node "fetch failed" TypeError whose cause is the Go transport error. A caller-supplied fetch client is run through http.Client, which adds a *url.Error carrying the request URL; the caller's own error is the rejection and the URL decoration is not part of the SDK's text. The per-attempt timer (providerRequestTransport) aborts the request with a bare context.DeadlineExceeded, which is the SDK's AbortError; it is the cause of the "fetch failed" rejection, or the bare *url.Error error where no Node fetch layer wraps the client.
func openAISDKFetchRejection(err error) (rejection, cause error, transport bool) {
	node, ok := compat.AsType[*nodeTransportError](err)
	if !ok {
		if requestError, isURL := err.(*url.Error); isURL && requestError.Err == context.DeadlineExceeded { //nolint:errorlint // Only the bare timer abort is the SDK's AbortError.
			return requestError.Err, nil, true
		}
		return nil, nil, false
	}
	if node.cause == context.DeadlineExceeded { //nolint:errorlint // Only the bare timer abort is the SDK's AbortError.
		return node.cause, nil, true
	}
	if fetched, ok := node.cause.(*url.Error); ok { //nolint:errorlint // Only the direct client.Do decoration is stripped.
		return fetched.Err, errors.Unwrap(fetched.Err), true
	}
	return node, node.cause, true
}

// upstream: openai@7.19.0 client.js:makeRequest
const openAISDKHeadersTimeoutMessage = "Request timed out. Node.js fetch timed out waiting for response headers; configure a matching undici fetch and fetchOptions.dispatcher with an Agent whose headersTimeout is at least the SDK timeout."

var openAISDKTimeoutPattern = lazyregexp.New(`(?i)timed? ?out`)

// isOpenAISDKTimeout applies openai@7.19.0 client.js:793-794 to the fetch rejection: the SDK's own timer abort (context.DeadlineExceeded, the AbortError analog), or timeout wording in the rejection text or its immediate cause text. It does not search deeper causes and does not consult net.Error.Timeout().
func isOpenAISDKTimeout(rejection, cause error) bool {
	if rejection == context.DeadlineExceeded { //nolint:errorlint // The SDK abort is the bare deadline error, not a wrapped one.
		return true
	}
	text := rejection.Error()
	if cause != nil {
		text += cause.Error()
	}
	return openAISDKTimeoutPattern.MatchString(text)
}

type connectionError interface {
	ConnectionError() bool
}

func isGoTransportError(err error) bool {
	var connection connectionError
	if errors.As(err, &connection) && connection.ConnectionError() {
		return true
	}
	if _, ok := compat.AsType[net.Error](err); ok {
		return true
	}
	if errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, net.ErrClosed) {
		return true
	}

	// HTTP/2 errors in net/http are intentionally unexported and can reach an SDK stream without a net.Error in their chain. Keep this fallback limited to Go transport messages rather than broad provider text.
	text := strings.ToLower(err.Error())
	for _, fragment := range []string{
		"connection reset by peer",
		"use of closed network connection",
		"http2: server sent goaway",
		"http2: client connection lost",
		"http2 stream closed",
		"tls handshake timeout",
	} {
		if strings.Contains(text, fragment) {
			return true
		}
	}
	return false
}

// nodeNetErrorMessage returns the message Node's net and dns modules give a failed TCP connect or host lookup, which an SDK
// built on Node's http module (the AWS SDK's NodeHttpHandler, google-auth-library's gaxios) reports unchanged: "connect
// ECONNREFUSED 127.0.0.1:9" (net.js exceptionWithHostPort: syscall, code, address:port) and "getaddrinfo ENOTFOUND host"
// (dns.js). ok is false for any other failure, whose Node text Go's error cannot determine.
func nodeNetErrorMessage(err error) (message string, ok bool) {
	if dnsError, isDNS := compat.AsType[*net.DNSError](err); isDNS {
		switch {
		case dnsError.IsNotFound:
			return "getaddrinfo ENOTFOUND " + dnsError.Name, true
		case dnsError.IsTemporary || dnsError.IsTimeout:
			return "getaddrinfo EAI_AGAIN " + dnsError.Name, true
		}
		return "", false
	}
	// A proxy failure is a "proxyconnect" OpError around the dial to the proxy.
	for op, isOp := compat.AsType[*net.OpError](err); isOp; op, isOp = compat.AsType[*net.OpError](op.Err) {
		if op.Op != "dial" {
			continue
		}
		syscallError, isSyscall := compat.AsType[*os.SyscallError](op.Err)
		address, isTCP := op.Addr.(*net.TCPAddr)
		// Go names the Windows connect call ConnectEx ("connectex"); libuv reports it as connect there too.
		if !isSyscall || (syscallError.Syscall != "connect" && syscallError.Syscall != "connectex") || !isTCP {
			return "", false
		}
		code := nodeerrno.ErrorCode(syscallError)
		if code == "" {
			return "", false
		}
		// Node joins the address and port without IPv6 brackets.
		return "connect " + code + " " + address.IP.String() + ":" + strconv.Itoa(address.Port), true
	}
	return "", false
}
