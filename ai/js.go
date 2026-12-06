package ai

import (
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"github.com/MichaelKinsy/PiG/internal/chord/chordjson"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
	"github.com/MichaelKinsy/PiG/internal/goroutineid"
	"github.com/MichaelKinsy/PiG/internal/jsstring"
	"github.com/MichaelKinsy/PiG/schema"
	"math"
	"sync"
	"time"
)

// currentGoroutineID identifies the calling goroutine (goroutineid.Current); tests count its calls. A stream observation
// records its consumer's identity because Result cannot otherwise tell the goroutine that runs the consumer callback,
// which yields it as `await stream.result()` does, from a goroutine that only waits.
//
// A call formats the goroutine's stack header, so a goroutine that runs many callbacks asks once (CurrentStreamOwner).
var currentGoroutineID = goroutineid.Current

// JsAsyncGenerator models a native async generator object: the AsyncGenerator request queue, `yield`, `return` and `throw`. The body is straight-line Go code on a jsCoroutine. tslib's __asyncGenerator, compiled into some SDKs, costs different reactions and is modeled separately.
//
// Ports (ECMA-262 2025):
//   - 27.6.3.2 AsyncGenerator.prototype.next, .return, .throw
//   - 27.6.3.4 AsyncGeneratorCompleteStep, 27.6.3.5 AsyncGeneratorResume, 27.6.3.6 AsyncGeneratorUnwrapYieldResumption
//   - 27.6.3.7 AsyncGeneratorYield, 27.6.3.8 AsyncGeneratorAwaitReturn, 27.6.3.9 AsyncGeneratorDrainQueue
//   - 15.6.2 evaluation of `yield` and `return` in an async generator body: each awaits its operand first.

type jsGeneratorState uint8

const (
	jsGeneratorSuspendedStart jsGeneratorState = iota
	jsGeneratorSuspendedYield
	jsGeneratorExecuting
	jsGeneratorAwaitingReturn
	jsGeneratorCompleted
)

type jsGeneratorRequestKind uint8

const (
	jsGeneratorNext jsGeneratorRequestKind = iota
	jsGeneratorReturn
	jsGeneratorThrow
)

// jsIterResult is the {value, done} object a generator request resolves with.
type jsIterResult[T any] struct {
	value T
	done  bool
}

type jsGeneratorRequest[T any] struct {
	kind    jsGeneratorRequestKind
	value   jsOperand[T]
	err     error
	promise *jsPromise[jsIterResult[T]]
}

// jsGeneratorReturnCompletion is the error a body's yield returns when the generator resumes with a return completion. A body propagates it like any error, running its own finally logic first; the generator completes with its value.
type jsGeneratorReturnCompletion[T any] struct{ value T }

func (*jsGeneratorReturnCompletion[T]) Error() string { return "async generator return completion" }

type JsAsyncGenerator[T any] struct {
	executor   *continuationExecutor
	body       func(*jsGeneratorBody[T]) (T, error)
	co         *jsCoroutine
	state      jsGeneratorState
	queue      []*jsGeneratorRequest[T]
	resumption *jsGeneratorRequest[T]
}

// jsGeneratorBody is the body's view of its generator. It awaits like a coroutine.
type jsGeneratorBody[T any] struct {
	*jsCoroutine
	generator *JsAsyncGenerator[T]
}

// newJSAsyncGenerator creates a suspended-start generator. No body code runs until the first request.
func newJSAsyncGenerator[T any](executor *continuationExecutor, body func(*jsGeneratorBody[T]) (T, error)) *JsAsyncGenerator[T] {
	return &JsAsyncGenerator[T]{executor: executor, body: body}
}

// next is generator.next(). The body starts or resumes synchronously in the caller's stack when the generator is suspended; otherwise the request queues.
func (generator *JsAsyncGenerator[T]) next() *jsPromise[jsIterResult[T]] {
	promise := newJSPromise[jsIterResult[T]](generator.executor)
	if generator.state == jsGeneratorCompleted {
		promise.resolve(jsValue(jsIterResult[T]{done: true}))
		return promise
	}
	request := &jsGeneratorRequest[T]{kind: jsGeneratorNext, promise: promise}
	generator.queue = append(generator.queue, request)
	if generator.state == jsGeneratorSuspendedStart || generator.state == jsGeneratorSuspendedYield {
		generator.resume(request)
	}
	return promise
}

// return is generator.return(value). A suspended-start or completed generator awaits the value and completes; a suspended-yield generator resumes its body with a return completion.
func (generator *JsAsyncGenerator[T]) returnWith(value jsOperand[T]) *jsPromise[jsIterResult[T]] {
	promise := newJSPromise[jsIterResult[T]](generator.executor)
	request := &jsGeneratorRequest[T]{kind: jsGeneratorReturn, value: value, promise: promise}
	generator.queue = append(generator.queue, request)
	switch generator.state {
	case jsGeneratorSuspendedStart, jsGeneratorCompleted:
		generator.state = jsGeneratorAwaitingReturn
		generator.awaitReturn()
	case jsGeneratorSuspendedYield:
		generator.resume(request)
	}
	return promise
}

// throw is generator.throw(err). A suspended-start generator completes without running its body.
func (generator *JsAsyncGenerator[T]) throw(err error) *jsPromise[jsIterResult[T]] {
	promise := newJSPromise[jsIterResult[T]](generator.executor)
	if generator.state == jsGeneratorSuspendedStart {
		generator.state = jsGeneratorCompleted
	}
	if generator.state == jsGeneratorCompleted {
		promise.reject(err)
		return promise
	}
	request := &jsGeneratorRequest[T]{kind: jsGeneratorThrow, err: err, promise: promise}
	generator.queue = append(generator.queue, request)
	if generator.state == jsGeneratorSuspendedYield {
		generator.resume(request)
	}
	return promise
}

// dispose abandons a suspended body without running further reactions.
func (generator *JsAsyncGenerator[T]) dispose() {
	if generator.co != nil {
		generator.co.dispose()
	}
}

func (generator *JsAsyncGenerator[T]) resume(request *jsGeneratorRequest[T]) {
	generator.executor.assertJSRunning()
	generator.state = jsGeneratorExecuting
	generator.resumption = request
	if generator.co == nil {
		var result T
		var failure error
		generator.co = newJSCoroutine(generator.executor, func(co *jsCoroutine) {
			result, failure = generator.body(&jsGeneratorBody[T]{jsCoroutine: co, generator: generator})
		}, func() {
			generator.state = jsGeneratorCompleted
			var completion *jsGeneratorReturnCompletion[T]
			switch {
			case failure == nil:
				generator.completeStep(result, nil, true)
			case errors.As(failure, &completion):
				generator.completeStep(completion.value, nil, true)
			default:
				generator.completeStep(result, failure, true)
			}
			generator.drainQueue()
		})
	}
	generator.co.advance()
}

// completeStep resolves the oldest request's promise with a plain {value, done} result, or rejects it.
func (generator *JsAsyncGenerator[T]) completeStep(value T, err error, done bool) {
	request := generator.queue[0]
	generator.queue[0] = nil
	generator.queue = generator.queue[1:]
	if len(generator.queue) == 0 {
		generator.queue = nil
	}
	if err != nil {
		request.promise.reject(err)
		return
	}
	request.promise.resolve(jsValue(jsIterResult[T]{value: value, done: done}))
}

func (generator *JsAsyncGenerator[T]) drainQueue() {
	var zero T
	for len(generator.queue) != 0 {
		request := generator.queue[0]
		switch request.kind {
		case jsGeneratorReturn:
			generator.state = jsGeneratorAwaitingReturn
			generator.awaitReturn()
			return
		case jsGeneratorThrow:
			generator.completeStep(zero, request.err, true)
		default:
			generator.completeStep(zero, nil, true)
		}
	}
}

func (generator *JsAsyncGenerator[T]) awaitReturn() {
	request := generator.queue[0]
	var zero T
	jsPromiseResolve(generator.executor, request.value).react(func(value T) {
		generator.state = jsGeneratorCompleted
		generator.completeStep(value, nil, true)
		generator.drainQueue()
	}, func(reason error) {
		generator.state = jsGeneratorCompleted
		generator.completeStep(zero, reason, true)
		generator.drainQueue()
	})
}

// yield is `yield operand`. It awaits the operand, resolves the oldest request with it, and then either continues at once when another request is queued or suspends. It returns nil for next, the thrown error for throw, and a *jsGeneratorReturnCompletion for return, after awaiting the returned value. An awaiting failure at the yield returns the rejection.
func (body *jsGeneratorBody[T]) yield(operand jsOperand[T]) error {
	value, err := jsAwait(body, operand)
	if err != nil {
		return err
	}
	generator := body.generator
	body.suspend(func() bool {
		generator.completeStep(value, nil, false)
		if len(generator.queue) != 0 {
			generator.resumption = generator.queue[0]
			return true
		}
		generator.state = jsGeneratorSuspendedYield
		return false
	})
	switch request := generator.resumption; request.kind {
	case jsGeneratorThrow:
		return request.err
	case jsGeneratorReturn:
		awaited, err := jsAwait(body, request.value)
		if err != nil {
			return err
		}
		return &jsGeneratorReturnCompletion[T]{value: awaited}
	}
	return nil
}

// returnValue is `return operand`, which awaits the operand.
func (body *jsGeneratorBody[T]) returnValue(operand jsOperand[T]) (T, error) {
	return jsAwait(body, operand)
}

const (
	dateNone = math.MinInt32
	// dateSignificantDigits is the number of digits V8's DateParser reads from a number token (DateParser::kMaxSignificantDigits); later digits are skipped.
	dateSignificantDigits = 9
	// timeClipMs is ECMAScript's TimeClip range (ECMA-262 21.4.1.31, 100,000,000 days in milliseconds) that V8's MakeDate applies. Both constants belong to the JavaScript Date.parse that Node runs, not to PiG or Pi.
	timeClipMs          = 8.64e15
	timeClipBeforeUTCMs = timeClipMs + 864e5
)

type dateTokenKind int

const (
	dateInvalid dateTokenKind = iota
	dateUnknown
	dateNumber
	dateSymbol
	dateWhiteSpace
	dateKeyword
	dateEnd
)

type dateKeywordType int

const (
	keywordInvalid dateKeywordType = iota
	keywordMonthName
	keywordAMPM
	keywordTimeZoneName
	keywordTimeSeparator
)

type dateToken struct {
	kind   dateTokenKind
	value  int
	length int
	kw     dateKeywordType
}

func (t dateToken) isNumber() bool           { return t.kind == dateNumber }
func (t dateToken) isFixedLength(n int) bool { return t.kind == dateNumber && t.length == n }
func (t dateToken) isSymbol(c rune) bool     { return t.kind == dateSymbol && t.value == int(c) }
func (t dateToken) isAsciiSign() bool {
	return t.kind == dateSymbol && (t.value == '+' || t.value == '-')
}
func (t dateToken) asciiSign() int { return 44 - t.value }
func (t dateToken) isKeywordType(k dateKeywordType) bool {
	return t.kind == dateKeyword && t.kw == k
}
func (t dateToken) isKeywordZ() bool {
	return t.isKeywordType(keywordTimeZoneName) && t.length == 1
}

var dateKeywords = []struct {
	prefix string
	kind   dateKeywordType
	value  int
}{
	{"jan", keywordMonthName, 1}, {"feb", keywordMonthName, 2}, {"mar", keywordMonthName, 3},
	{"apr", keywordMonthName, 4}, {"may", keywordMonthName, 5}, {"jun", keywordMonthName, 6},
	{"jul", keywordMonthName, 7}, {"aug", keywordMonthName, 8}, {"sep", keywordMonthName, 9},
	{"oct", keywordMonthName, 10}, {"nov", keywordMonthName, 11}, {"dec", keywordMonthName, 12},
	{"am", keywordAMPM, 0}, {"pm", keywordAMPM, 12},
	{"ut", keywordTimeZoneName, 0}, {"utc", keywordTimeZoneName, 0}, {"z", keywordTimeZoneName, 0}, {"gmt", keywordTimeZoneName, 0},
	{"cdt", keywordTimeZoneName, -5}, {"cst", keywordTimeZoneName, -6},
	{"edt", keywordTimeZoneName, -4}, {"est", keywordTimeZoneName, -5},
	{"mdt", keywordTimeZoneName, -6}, {"mst", keywordTimeZoneName, -7},
	{"pdt", keywordTimeZoneName, -7}, {"pst", keywordTimeZoneName, -8},
	{"t", keywordTimeSeparator, 0},
}

// dateScanner is V8's InputReader plus DateStringTokenizer over the string's UTF-16 code units.
type dateScanner struct {
	in   []uint16
	pos  int
	peek dateToken
}

func newDateScanner(units []uint16) *dateScanner {
	sc := &dateScanner{in: units}
	sc.peek = sc.scan()
	return sc
}

func (s *dateScanner) ch() int {
	if s.pos >= len(s.in) {
		return -1
	}
	return int(s.in[s.pos])
}

// isJSWhiteSpace is V8's IsWhiteSpaceOrLineTerminator.
func isJSWhiteSpace(c int) bool { return jsstring.IsSpace(rune(c)) }

// isJSWhiteSpaceChar is V8's IsWhiteSpace, which the keyword scan uses: U+2028 and U+2029 are line terminators, so a letter run does not end at one.
func isJSWhiteSpaceChar(c int) bool { return isJSWhiteSpace(c) && c != 0x2028 && c != 0x2029 }

func (s *dateScanner) next() dateToken {
	t := s.peek
	s.peek = s.scan()
	return t
}

func (s *dateScanner) skipSymbol(c rune) bool {
	if s.peek.isSymbol(c) {
		s.next()
		return true
	}
	return false
}

func (s *dateScanner) scan() dateToken {
	start := s.pos
	c := s.ch()
	switch {
	case c < 0:
		return dateToken{kind: dateEnd}
	case c >= '0' && c <= '9':
		n, digits := 0, 0
		for s.ch() == '0' {
			s.pos++
		}
		for c := s.ch(); c >= '0' && c <= '9'; c = s.ch() {
			if digits < dateSignificantDigits {
				n = n*10 + c - '0'
			}
			digits++
			s.pos++
		}
		return dateToken{kind: dateNumber, value: n, length: s.pos - start}
	case c == ':' || c == '-' || c == '+' || c == '.' || c == ')':
		s.pos++
		return dateToken{kind: dateSymbol, value: c}
	case c >= 'A' && !isJSWhiteSpaceChar(c):
		var buf [3]uint16
		length := 0
		for c := s.ch(); c >= 'A' && !isJSWhiteSpaceChar(c); c = s.ch() {
			if length < 3 {
				u := uint16(c)
				if u >= 'A' && u <= 'Z' {
					u += 'a' - 'A'
				}
				buf[length] = u
			}
			length++
			s.pos++
		}
		for _, k := range dateKeywords {
			matched := true
			for j, port120N2 := 0, 3; j < port120N2; j++ {
				var want uint16
				if j < len(k.prefix) {
					want = uint16(k.prefix[j])
				}
				if buf[j] != want {
					matched = false
					break
				}
			}
			if matched && (length <= 3 || k.kind == keywordMonthName) {
				return dateToken{kind: dateKeyword, kw: k.kind, value: k.value, length: length}
			}
		}
		return dateToken{kind: dateKeyword, kw: keywordInvalid, length: length}
	case isJSWhiteSpace(c):
		s.pos++
		return dateToken{kind: dateWhiteSpace, length: 1}
	case c == '(':
		depth := 0
		for s.pos < len(s.in) {
			switch s.in[s.pos] {
			case '(':
				depth++
			case ')':
				depth--
			}
			s.pos++
			if depth == 0 {
				break
			}
		}
		return dateToken{kind: dateUnknown}
	}
	s.pos++
	return dateToken{kind: dateUnknown}
}

func readMilliseconds(t dateToken) int {
	number, length := t.value, t.length
	if length < 3 {
		switch length {
		case 1:
			number *= 100
		case 2:
			number *= 10
		}
	} else if length > 3 {
		length = compat.Min(length, dateSignificantDigits)
		factor := 1
		for {
			factor *= 10
			length--
			if length <= 3 {
				break
			}
		}
		number /= factor
	}
	return number
}

func between(x, lo, hi int) bool { return x >= lo && x <= hi }

type dayComposer struct {
	comp       [3]int
	index      int
	namedMonth int
	isISO      bool
}

func (d *dayComposer) add(n int) bool {
	if d.index < 3 {
		d.comp[d.index] = n
		d.index++
		return true
	}
	return false
}

func isMonth(x int) bool { return between(x, 1, 12) }
func isDay(x int) bool   { return between(x, 1, 31) }

func (d *dayComposer) write() (year, month, day int, ok bool) {
	if d.index < 1 {
		return 0, 0, 0, false
	}
	for d.index < 3 {
		d.comp[d.index] = 1
		d.index++
	}
	if d.namedMonth == dateNone {
		if d.isISO || (d.index == 3 && !isDay(d.comp[0])) {
			year, month, day = d.comp[0], d.comp[1], d.comp[2]
		} else {
			month, day = d.comp[0], d.comp[1]
			if d.index == 3 {
				year = d.comp[2]
			}
		}
	} else {
		month = d.namedMonth
		switch {
		case d.index == 1:
			day = d.comp[0]
		case !isDay(d.comp[0]):
			year, day = d.comp[0], d.comp[1]
		default:
			day, year = d.comp[0], d.comp[1]
		}
	}
	if !d.isISO {
		if between(year, 0, 49) {
			year += 2000
		} else if between(year, 50, 99) {
			year += 1900
		}
	}
	if year < -(1<<30) || year >= 1<<30 || !isMonth(month) || !isDay(day) {
		return 0, 0, 0, false
	}
	return year, month - 1, day, true
}

type timeComposer struct {
	comp       [4]int
	index      int
	hourOffset int
}

func (t *timeComposer) add(n int) bool {
	if t.index < 4 {
		t.comp[t.index] = n
		t.index++
		return true
	}
	return false
}

func (t *timeComposer) addFinal(n int) bool {
	if !t.add(n) {
		return false
	}
	for t.index < 4 {
		t.comp[t.index] = 0
		t.index++
	}
	return true
}

func isHour(x int) bool        { return between(x, 0, 23) }
func isMinute(x int) bool      { return between(x, 0, 59) }
func isSecond(x int) bool      { return between(x, 0, 59) }
func isMillisecond(x int) bool { return between(x, 0, 999) }

func (t *timeComposer) isExpecting(n int) bool {
	return t.index == 1 && isMinute(n) || t.index == 2 && isSecond(n) || t.index == 3 && isMillisecond(n)
}

func (t *timeComposer) write() (hour, minute, second, ms int, ok bool) {
	for t.index < 4 {
		t.comp[t.index] = 0
		t.index++
	}
	hour, minute, second, ms = t.comp[0], t.comp[1], t.comp[2], t.comp[3]
	if t.hourOffset != dateNone {
		if !between(hour, 0, 12) {
			return 0, 0, 0, 0, false
		}
		hour %= 12
		hour += t.hourOffset
	}
	if !isHour(hour) || !isMinute(minute) || !isSecond(second) || !isMillisecond(ms) {
		if hour != 24 || minute != 0 || second != 0 || ms != 0 {
			return 0, 0, 0, 0, false
		}
	}
	return hour, minute, second, ms, true
}

type zoneComposer struct{ sign, hour, minute int }

func (z *zoneComposer) set(offsetHours int) {
	z.sign = 1
	if offsetHours < 0 {
		z.sign = -1
	}
	z.hour = offsetHours * z.sign
	z.minute = 0
}

func (z *zoneComposer) setSign(sign int) {
	z.sign = 1
	if sign < 0 {
		z.sign = -1
	}
}

func (z *zoneComposer) isExpecting(n int) bool {
	return z.hour != dateNone && z.minute == dateNone && isMinute(n)
}
func (z *zoneComposer) isUTC() bool   { return z.hour == 0 && z.minute == 0 }
func (z *zoneComposer) isEmpty() bool { return z.hour == dateNone }

// parseES5DateTime is DateParser::ParseES5DateTime. It returns the first token it did not consume, which the legacy loop continues from.
func parseES5DateTime(sc *dateScanner, day *dayComposer, tm *timeComposer, tz *zoneComposer) dateToken {
	invalid := dateToken{kind: dateInvalid}
	switch {
	case sc.peek.isAsciiSign():
		sign := sc.next()
		if !sc.peek.isFixedLength(6) {
			return sign
		}
		year := sc.next().value
		if sign.asciiSign() < 0 && year == 0 {
			return sign
		}
		day.add(sign.asciiSign() * year)
	case sc.peek.isFixedLength(4):
		day.add(sc.next().value)
	default:
		return sc.next()
	}
	if sc.skipSymbol('-') {
		if !sc.peek.isFixedLength(2) || !isMonth(sc.peek.value) {
			return sc.next()
		}
		day.add(sc.next().value)
		if sc.skipSymbol('-') {
			if !sc.peek.isFixedLength(2) || !isDay(sc.peek.value) {
				return sc.next()
			}
			day.add(sc.next().value)
		}
	}
	if !sc.peek.isKeywordType(keywordTimeSeparator) {
		if sc.peek.kind != dateEnd {
			return sc.next()
		}
	} else {
		sc.next()
		if !sc.peek.isFixedLength(2) || !between(sc.peek.value, 0, 24) {
			return invalid
		}
		hourIs24 := sc.peek.value == 24
		tm.add(sc.next().value)
		if !sc.skipSymbol(':') {
			return invalid
		}
		if !sc.peek.isFixedLength(2) || !isMinute(sc.peek.value) || hourIs24 && sc.peek.value > 0 {
			return invalid
		}
		tm.add(sc.next().value)
		if sc.skipSymbol(':') {
			if !sc.peek.isFixedLength(2) || !isSecond(sc.peek.value) || hourIs24 && sc.peek.value > 0 {
				return invalid
			}
			tm.add(sc.next().value)
			if sc.skipSymbol('.') {
				if !sc.peek.isNumber() || hourIs24 && sc.peek.value > 0 {
					return invalid
				}
				tm.add(readMilliseconds(sc.next()))
			}
		}
		if sc.peek.isKeywordZ() {
			sc.next()
			tz.set(0)
		} else if sc.peek.isSymbol('+') || sc.peek.isSymbol('-') {
			sign := 1
			if sc.next().value == '-' {
				sign = -1
			}
			tz.setSign(sign)
			if sc.peek.isFixedLength(4) {
				hourMin := sc.next().value
				hour, minute := hourMin/100, hourMin%100
				if !isHour(hour) || !isMinute(minute) {
					return invalid
				}
				tz.hour, tz.minute = hour, minute
			} else {
				if !sc.peek.isFixedLength(2) || !isHour(sc.peek.value) {
					return invalid
				}
				tz.hour = sc.next().value
				if !sc.skipSymbol(':') {
					return invalid
				}
				if !sc.peek.isFixedLength(2) || !isMinute(sc.peek.value) {
					return invalid
				}
				tz.minute = sc.next().value
			}
		}
		if sc.peek.kind != dateEnd {
			return invalid
		}
	}
	if tz.isEmpty() && tm.index == 0 {
		tz.set(0)
	}
	day.isISO = true
	return dateToken{kind: dateEnd}
}

// jsDateParse is Date.parse for the process's local time zone: milliseconds since the epoch, or NaN when V8 does not recognise the string.
func jsDateParse(s string) float64 { return jsDateParseIn(s, time.Local) }

// DateParse is JavaScript's Date.parse of a JavaScript string: milliseconds since the epoch, or NaN when V8 does not recognise the string. A string that names no zone is local time. The Go string is UTF-8, so U+00A0 and U+FEFF are single white space code units as in V8.
func DateParse(s string) float64 { return DateParseIn(s, time.Local) }

// DateParseIn is DateParse with the zone V8 applies to a string that names none: the zone of a caller that does not use the process's local one.
func DateParseIn(s string, local *time.Location) float64 {
	// An ASCII string of the length of a timestamp converts into a buffer on the stack: its code units are its bytes.
	var buf [dateParseStackUnits]uint16
	if len(s) <= len(buf) {
		ascii := true
		for i := 0; i < len(s); i++ {
			if s[i] >= 0x80 {
				ascii = false
				break
			}
			buf[i] = uint16(s[i])
		}
		if ascii {
			return jsDateParseUnits(buf[:len(s)], local)
		}
	}
	return jsDateParseUnits(jsstring.ToUTF16(s), local)
}

// dateParseStackUnits is the longest ASCII string DateParseIn converts without allocating.
const dateParseStackUnits = 48

// DateParseHeader is Date.parse of an HTTP header value, which Node holds as a ByteString: each byte is one code unit.
func DateParseHeader(s string) float64 { return jsDateParse(s) }

// jsDateParseIn is jsDateParse with the zone V8 applies to a string that names none.
func jsDateParseIn(s string, local *time.Location) float64 {
	units := make([]uint16, len(s))
	for i := 0; i < len(s); i++ {
		units[i] = uint16(s[i])
	}
	return jsDateParseUnits(units, local)
}

// jsDateParseUnits is Date.parse of a string given as its UTF-16 code units.
func jsDateParseUnits(units []uint16, local *time.Location) float64 {
	sc := newDateScanner(units)
	day := dayComposer{namedMonth: dateNone}
	tm := timeComposer{hourOffset: dateNone}
	tz := zoneComposer{sign: dateNone, hour: dateNone, minute: dateNone}

	next := parseES5DateTime(sc, &day, &tm, &tz)
	if next.kind == dateInvalid {
		return math.NaN()
	}
	hasReadNumber := day.index != 0
	for token := next; token.kind != dateEnd; token = sc.next() {
		switch {
		case token.isNumber():
			hasReadNumber = true
			n := token.value
			switch {
			case sc.skipSymbol(':'):
				if sc.skipSymbol(':') {
					if tm.index != 0 {
						return math.NaN()
					}
					tm.add(n)
					tm.add(0)
				} else {
					if !tm.add(n) {
						return math.NaN()
					}
					if sc.peek.isSymbol('.') {
						sc.next()
					}
				}
			case sc.skipSymbol('.') && tm.isExpecting(n):
				tm.add(n)
				if !sc.peek.isNumber() {
					return math.NaN()
				}
				ms := readMilliseconds(sc.next())
				if ms < 0 {
					return math.NaN()
				}
				tm.addFinal(ms)
			case tz.isExpecting(n):
				tz.minute = n
			case tm.isExpecting(n):
				tm.addFinal(n)
				if p := sc.peek; p.kind != dateEnd && p.kind != dateWhiteSpace && !p.isKeywordZ() && !p.isAsciiSign() {
					return math.NaN()
				}
			default:
				if !day.add(n) {
					return math.NaN()
				}
				sc.skipSymbol('-')
			}
		case token.kind == dateKeyword:
			switch {
			case token.kw == keywordAMPM && tm.index != 0:
				tm.hourOffset = token.value
			case token.kw == keywordMonthName:
				day.namedMonth = token.value
				sc.skipSymbol('-')
			case token.kw == keywordTimeZoneName && hasReadNumber:
				tz.set(token.value)
			default:
				if hasReadNumber {
					return math.NaN()
				}
				if sc.peek.isNumber() {
					return math.NaN()
				}
			}
		case token.isAsciiSign() && (tz.isUTC() || tm.index != 0):
			tz.setSign(token.asciiSign())
			n, length := 0, 0
			if sc.peek.isNumber() {
				t := sc.next()
				length, n = t.length, t.value
			}
			hasReadNumber = true
			switch {
			case sc.peek.isSymbol(':'):
				tz.hour = n
				tz.minute = dateNone
			case length == 2 || length == 1:
				tz.hour, tz.minute = n, 0
			case length == 4 || length == 3:
				tz.hour, tz.minute = n/100, n%100
			default:
				return math.NaN()
			}
		case (token.isAsciiSign() || token.isSymbol(')')) && hasReadNumber:
			return math.NaN()
		}
	}

	year, month, dayOfMonth, ok := day.write()
	if !ok {
		return math.NaN()
	}
	hour, minute, second, ms, ok := tm.write()
	if !ok {
		return math.NaN()
	}
	var offsetSeconds int64
	hasOffset := tz.sign != dateNone
	if hasOffset {
		if tz.hour == dateNone {
			tz.hour = 0
		}
		if tz.minute == dateNone {
			tz.minute = 0
		}
		// TimeZoneComposer::Write sums in unsigned 32-bit arithmetic and rejects a total above Smi::kMaxValue, which is 2^31-1 in Node's V8 (built without pointer compression, so Smis are 32-bit).
		total := uint32(tz.hour)*3600 + uint32(tz.minute)*60
		if total > math.MaxInt32 {
			return math.NaN()
		}
		offsetSeconds = int64(total) * int64(tz.sign)
	}

	// MakeDay, MakeTime and MakeDate (ES MakeDay over a proleptic Gregorian calendar; a day past the month's end rolls over).
	days := daysFromCivil(int64(year), int64(month)) + int64(dayOfMonth-1)
	//portlint:allow fusedmuladd every product is an integer below 2^53 (TimeClip turns anything past 8.64e15 into NaN), so it is exact and fusion cannot change the sum
	date := float64(days)*86400000 + float64(hour)*3600000 + float64(minute)*60000 + float64(second)*1000 + float64(ms)
	if !hasOffset {
		if date < -timeClipBeforeUTCMs || date > timeClipBeforeUTCMs {
			return math.NaN()
		}
		date = localToUTC(date, local)
	} else {
		date -= float64(offsetSeconds * 1000)
	}
	if math.Abs(date) > timeClipMs {
		return math.NaN()
	}
	return date
}

// daysFromCivil is the number of days from 1970-01-01 to the first-of-month (year, month0) in the proleptic Gregorian calendar; month0 is zero-based.
func daysFromCivil(year, month0 int64) int64 {
	y := year
	m := month0 + 1
	if m <= 2 {
		y--
	}
	era := floorDiv(y, 400)
	yoe := y - era*400
	mp := (m + 9) % 12
	doy := (153*mp + 2) / 5
	doe := yoe*365 + yoe/4 - yoe/100 + doy
	return era*146097 + doe - 719468
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if a%b != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}

// localToUTC is DateCache::ToUTC: the instant whose wall clock in loc reads t (milliseconds, as if UTC). A wall time that occurs twice resolves to its first occurrence and one that never occurs resolves with the offset in effect before the transition, as ICU's former-offset rule gives V8.
func localToUTC(t float64, loc *time.Location) float64 {
	offsetAt := func(instantMs float64) float64 {
		_, offset := time.UnixMilli(int64(instantMs)).In(loc).Zone()
		return float64(offset * 1000)
	}
	before, after := offsetAt(t-864e5), offsetAt(t+864e5)
	if before == after {
		return t - before
	}
	first, second := t-before, t-after
	firstValid, secondValid := offsetAt(first) == before, offsetAt(second) == after
	switch {
	case firstValid && secondValid:
		return compat.Min(first, second)
	case secondValid:
		return second
	}
	return first
}

// This file models the ECMAScript Promise, async function and await constructs that Pi's provider, stream and agent code awaits. A provider or stream loop written on it spends the microtask reactions V8 spends at every await.
//
// The model is single threaded. Every jsPromise, jsResolvers and jsCoroutine must be used only by code that runs on its executor: a turn body, a reaction, or a coroutine body that a reaction or turn resumed. The executor serializes those, and its FIFO ready queue is the microtask queue. Reactions never run inline; a reaction posted while another runs joins the tail.
//
// Ports (ECMA-262 2025):
//   - 27.2.1.3 CreateResolvingFunctions, 27.2.1.4 FulfillPromise, 27.2.1.7 RejectPromise, 27.2.1.8 TriggerPromiseReactions
//   - 27.2.2.1 NewPromiseReactionJob, 27.2.2.2 NewPromiseResolveThenableJob
//   - 27.2.5.4.1 PerformPromiseThen, 27.2.4.7.1 PromiseResolve
//   - 6.2.3.1 Await, 27.7.5.1 AsyncFunctionStart
//
// Await consumes one reaction for a native promise and for a plain value, and three (a thenable job, the thenable's own reaction, then the await reaction) for a non-native thenable; V8 has skipped the extra wrapper promise for native promises since 7.2, which the specification adopted in 2018.

type jsPromiseState uint8

const (
	jsStatePending jsPromiseState = iota
	jsStateFulfilled
	jsStateRejected
)

// jsThenable is an object with a callable then property. then reports a thrown exception as its error.
type jsThenable[T any] interface {
	then(resolve func(jsOperand[T]), reject func(error)) error
}

// jsFuncThenable adapts a function to jsThenable for foreign thenables such as SDK helper objects.
type jsFuncThenable[T any] func(resolve func(jsOperand[T]), reject func(error)) error

func (f jsFuncThenable[T]) then(resolve func(jsOperand[T]), reject func(error)) error {
	return f(resolve, reject)
}

// jsOperand is a JavaScript value in a position that treats promises and thenables specially: an argument to resolve, an await operand, a return operand or a yield operand. Exactly one of value, promise or thenable applies. A native promise is also its own thenable.
type jsOperand[T any] struct {
	value    T
	thenable jsThenable[T]
	promise  *jsPromise[T]
}

func jsValue[T any](value T) jsOperand[T] { return jsOperand[T]{value: value} }

func jsPromiseOperand[T any](promise *jsPromise[T]) jsOperand[T] {
	return jsOperand[T]{promise: promise, thenable: promise}
}

func jsThenableOperand[T any](thenable jsThenable[T]) jsOperand[T] {
	return jsOperand[T]{thenable: thenable}
}

type jsReaction[T any] struct {
	fulfilled func(T)
	rejected  func(error)
}

// jsPromise is a native Promise whose reaction jobs run on its executor.
type jsPromise[T any] struct {
	executor  *continuationExecutor
	state     jsPromiseState
	value     T
	reason    error
	reactions []jsReaction[T]
	resolvers *jsResolvers[T]
}

func newJSPromise[T any](executor *continuationExecutor) *jsPromise[T] {
	promise := &jsPromise[T]{executor: executor}
	promise.resolvers = promise.newResolvers()
	return promise
}

// jsResolved is Promise.resolve(value) for a non-promise value.
func jsResolved[T any](executor *continuationExecutor, value T) *jsPromise[T] {
	promise := newJSPromise[T](executor)
	promise.resolve(jsValue(value))
	return promise
}

// jsRejected is Promise.reject(reason).
func jsRejected[T any](executor *continuationExecutor, reason error) *jsPromise[T] {
	promise := newJSPromise[T](executor)
	promise.reject(reason)
	return promise
}

// resolve is the resolve function passed to a new Promise's executor. Only the first call to resolve or reject has an effect.
func (promise *jsPromise[T]) resolve(operand jsOperand[T]) { promise.resolvers.resolve(operand) }

// reject is the reject function passed to a new Promise's executor.
func (promise *jsPromise[T]) reject(reason error) { promise.resolvers.reject(reason) }

// jsResolvers is one pair of resolving functions with its shared alreadyResolved flag.
type jsResolvers[T any] struct {
	promise *jsPromise[T]
	already bool
}

func (promise *jsPromise[T]) newResolvers() *jsResolvers[T] {
	return &jsResolvers[T]{promise: promise}
}

// errJSChainingCycle is the TypeError for resolving a promise with itself.
var errJSChainingCycle = errors.New("Chaining cycle detected for promise #<Promise>")

func (resolvers *jsResolvers[T]) resolve(operand jsOperand[T]) {
	if resolvers.already {
		return
	}
	resolvers.already = true
	promise := resolvers.promise
	if operand.promise == promise {
		promise.settleRejected(errJSChainingCycle)
		return
	}
	if operand.thenable == nil {
		promise.settleFulfilled(operand.value)
		return
	}
	thenable := operand.thenable
	promise.executor.post(func() {
		pair := promise.newResolvers()
		if err := thenable.then(pair.resolve, pair.reject); err != nil {
			pair.reject(err)
		}
	})
}

func (resolvers *jsResolvers[T]) reject(reason error) {
	if resolvers.already {
		return
	}
	resolvers.already = true
	resolvers.promise.settleRejected(reason)
}

func (promise *jsPromise[T]) settleFulfilled(value T) {
	reactions := promise.reactions
	promise.reactions = nil
	promise.state = jsStateFulfilled
	promise.value = value
	for _, reaction := range reactions {
		reaction := reaction
		promise.executor.post(func() { reaction.fulfilled(value) })
	}
}

func (promise *jsPromise[T]) settleRejected(reason error) {
	reactions := promise.reactions
	promise.reactions = nil
	promise.state = jsStateRejected
	promise.reason = reason
	for _, reaction := range reactions {
		reaction := reaction
		promise.executor.post(func() { reaction.rejected(reason) })
	}
}

// react is PerformPromiseThen without a derived promise: it registers a reaction, or queues its job at once when the promise has settled.
func (promise *jsPromise[T]) react(fulfilled func(T), rejected func(error)) {
	switch promise.state {
	case jsStatePending:
		promise.reactions = append(promise.reactions, jsReaction[T]{fulfilled: fulfilled, rejected: rejected})
	case jsStateFulfilled:
		value := promise.value
		promise.executor.post(func() { fulfilled(value) })
	case jsStateRejected:
		reason := promise.reason
		promise.executor.post(func() { rejected(reason) })
	}
}

// then makes a native promise a thenable: the resolving functions become the reactions.
func (promise *jsPromise[T]) then(resolve func(jsOperand[T]), reject func(error)) error {
	promise.react(func(value T) { resolve(jsValue(value)) }, reject)
	return nil
}

// jsThen is promise.then(onFulfilled, onRejected). A nil handler passes the outcome through. A handler returns the derived promise's resolution, which may be a promise or thenable, or throws by returning an error.
func jsThen[T, U any](promise *jsPromise[T], onFulfilled func(T) (jsOperand[U], error), onRejected func(error) (jsOperand[U], error)) *jsPromise[U] {
	derived := newJSPromise[U](promise.executor)
	settle := func(operand jsOperand[U], err error) {
		if err != nil {
			derived.reject(err)
			return
		}
		derived.resolve(operand)
	}
	promise.react(func(value T) {
		if onFulfilled == nil {
			derived.resolve(jsValue(any(value).(U)))
			return
		}
		settle(onFulfilled(value))
	}, func(reason error) {
		if onRejected == nil {
			derived.reject(reason)
			return
		}
		settle(onRejected(reason))
	})
	return derived
}

// jsPromiseResolve is PromiseResolve(%Promise%, operand): a native promise is returned as is, any other value becomes a promise resolved with it, which for a thenable queues its adoption job.
func jsPromiseResolve[T any](executor *continuationExecutor, operand jsOperand[T]) *jsPromise[T] {
	if operand.promise != nil {
		return operand.promise
	}
	promise := newJSPromise[T](executor)
	promise.resolve(operand)
	return promise
}

// jsAwaiter is a place that can await: a coroutine that suspends the body, or a turn that suspends until a grant resumes it. register runs after the awaiter has stopped executing and must arrange for resume to be called from a reaction.
type jsAwaiter interface {
	jsExecutor() *continuationExecutor
	jsSuspend(register func(resume func()))
}

// jsAwait is Await(operand). The continuation runs in the reaction the settled promise queues. The error is the rejection reason.
func jsAwait[T any](awaiter jsAwaiter, operand jsOperand[T]) (T, error) {
	if turn, ok := awaiter.(*continuationTurn); ok {
		// The awaits the turn deferred come before the operand's promise is resolved and its reaction registered.
		turn.settleDeferred()
	}
	promise := jsPromiseResolve(awaiter.jsExecutor(), operand)
	var value T
	var err error
	awaiter.jsSuspend(func(resume func()) {
		promise.react(func(fulfilled T) {
			value = fulfilled
			resume()
		}, func(reason error) {
			err = reason
			resume()
		})
	})
	return value, err
}

func (turn *continuationTurn) jsExecutor() *continuationExecutor { return turn.executor }

// jsSuspend suspends the turn like awaitContinuation: the reaction registered by register grants the turn again.
func (turn *continuationTurn) jsSuspend(register func(resume func())) {
	register(turn.grant)
	turn.suspend()
}

// assertJSRunning rejects starting a coroutine from a goroutine that owns neither a turn nor a drain, where posting would run reactions inline.
func (executor *continuationExecutor) assertJSRunning() {
	executor.mu.Lock()
	running := executor.active != nil || executor.draining
	executor.mu.Unlock()
	if !running {
		panic("async function started outside its executor")
	}
}

type jsCoroutineStopped struct{}

// jsCoroutine runs straight-line Go code as JavaScript function body that suspends at await and yield. Each suspension hands a step back to the driver; the driver runs the step, and the coroutine resumes when a reaction calls advance. An abandoned suspended coroutine holds a goroutine until dispose.
type jsCoroutine struct {
	executor *continuationExecutor
	next     func() (func() bool, bool)
	stop     func()
	yield    func(func() bool) bool
	finish   func()
	finished bool
	stopped  bool
}

func newJSCoroutine(executor *continuationExecutor, body func(*jsCoroutine), finish func()) *jsCoroutine {
	co := &jsCoroutine{executor: executor, finish: finish}
	co.next, co.stop = pull(func(yield func(func() bool) bool) {
		co.yield = yield
		defer func() {
			if r := recover(); r != nil {
				if _, ok := r.(jsCoroutineStopped); !ok {
					panic(r)
				}
			}
		}()
		body(co)
	})
	return co
}

// advance resumes the body until its next suspension, running each suspension step. A step returns true to resume at once, as an async generator does at a yield with queued requests.
func (co *jsCoroutine) advance() {
	for {
		step, ok := co.next()
		if !ok {
			co.finished = true
			co.finish()
			return
		}
		if !step() {
			return
		}
	}
}

func (co *jsCoroutine) suspend(step func() bool) {
	if co.stopped || !co.yield(step) {
		co.stopped = true
		panic(jsCoroutineStopped{})
	}
}

func (co *jsCoroutine) jsExecutor() *continuationExecutor { return co.executor }

func (co *jsCoroutine) jsSuspend(register func(resume func())) {
	co.suspend(func() bool {
		register(co.advance)
		return false
	})
}

// dispose abandons a suspended body. Deferred calls run, but a deferred await does not resume.
func (co *jsCoroutine) dispose() {
	if co.finished {
		return
	}
	co.finished = true
	co.stopped = true
	co.stop()
}

// runJSAsync is calling an async function: body runs synchronously up to its first await, and the returned promise resolves with the body's return operand. Returning a promise or thenable resolves the async function's promise with it, which costs the adoption reactions of resolve(promise). A returned error rejects.
func runJSAsync[T any](executor *continuationExecutor, body func(*jsCoroutine) (jsOperand[T], error)) *jsPromise[T] {
	executor.assertJSRunning()
	promise := newJSPromise[T](executor)
	var result jsOperand[T]
	var failure error
	co := newJSCoroutine(executor, func(co *jsCoroutine) { result, failure = body(co) }, func() {
		if failure != nil {
			promise.reject(failure)
			return
		}
		promise.resolve(result)
	})
	co.advance()
	return promise
}

// firstNonEmptyString returns the first value that is not blank after trimming.
func firstNonEmptyString(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

// StringEnumOptions are the optional description and default of StringEnum.
type StringEnumOptions struct {
	Description string
	Default     string
}

// StringEnum creates a string enum schema compatible with Google's API and other providers that don't support anyOf/const patterns:
// {"type":"string","enum":[...]}, plus the description and the default when they are non-empty (string-enum.ts:14-24).
// The schema is an ordered object, so it serializes in the member order Pi writes, and its enum is the caller's slice, as Pi's is the caller's array.
//
//	operation := StringEnum([]string{"add", "subtract", "multiply", "divide"}, &StringEnumOptions{Description: "The operation to perform"})
func StringEnum(values []string, options *StringEnumOptions) schema.Schema {
	if values == nil {
		values = []string{}
	}
	result := chordjson.ObjectOf("type", "string", "enum", values)
	if options != nil {
		if options.Description != "" {
			result.Set("description", options.Description)
		}
		if options.Default != "" {
			result.Set("default", options.Default)
		}
	}
	return result
}

// The types and functions here reproduce tslib's __await, __asyncGenerator and __asyncValues exactly as compiled into @google/genai 2.21.0 (dist/node/index.mjs:7430-7452). Their microtask counts differ from native async generators: a plain `yield` resolves the consumer's promise without awaiting the value, and `yield __await(x)` awaits x with Promise.resolve(x).then(fulfill, reject).

// tslibAwaited is the __await wrapper (index.mjs:7430). A generator body yields it to ask the driver to await v.
type tslibAwaited struct{ v any }

// tslibIterResult is an iterator result object.
type tslibIterResult struct {
	value any
	done  bool
}

// tslibAsyncIterator is a JavaScript async iterator. ret is nil when the iterator has no return method; throw is nil when it has no throw method.
type tslibAsyncIterator struct {
	next      func(value any) *tslibPromise
	throw     func(err error) *tslibPromise
	ret       func(value any) *tslibPromise
	generator *tslibAsyncGenerator
}

// tslibSyncIterator is a JavaScript sync iterator for the __asyncValues fallback. ret is nil when the iterator has no return method.
type tslibSyncIterator struct {
	next func(value any) tslibIterResult
	ret  func(value any) tslibIterResult
}

type tslibResumeKind int

const (
	tslibResumeNext tslibResumeKind = iota
	tslibResumeThrow
	tslibResumeReturn
)

type tslibResume struct {
	kind  tslibResumeKind
	value any
	err   error
}

// tslibRequest is one queued next, throw or return call; promise is what the call returned.
type tslibRequest struct {
	kind    tslibResumeKind
	value   any
	err     error
	promise *tslibPromise
}

// tslibRequestCell is a request and the promise it settles in one allocation.
type tslibRequestCell struct {
	tslibPromiseCell
	request tslibRequest
}

// tslibReturnSignal unwinds a generator body for gen.return(value) so its deferred finally blocks run.
type tslibReturnSignal struct{ value any }

// tslibThrowSignal replaces the pending completion with a thrown error from inside a finally block.
type tslibThrowSignal struct{ err error }

// tslibAbortSignal unwinds a body when its coroutine is closed without finishing.
type tslibAbortSignal struct{}

// tslibYield is the generator body's view of its own suspension points.
type tslibYield struct {
	yield   func(any) bool
	in      tslibResume
	aborted bool
	// awaited is the __await wrapper of the one await the body has outstanding: the driver reads it before it resumes the body.
	awaited tslibAwaited
}

type tslibGeneratorState int

const (
	tslibSuspendedStart tslibGeneratorState = iota
	tslibSuspendedYield
	tslibCompleted
)

// tslibAsyncGenerator is the queue, iterator object and inner JavaScript generator that __asyncGenerator builds (index.mjs:7434-7445). The body plays the inner generator: each y.Await is `yield __await(v)` and each y.Yield is a plain `yield v`.
type tslibAsyncGenerator struct {
	executor *continuationExecutor
	body     func(*tslibYield) (any, error)
	queue    []*tslibRequest
	y        *tslibYield
	pull     func() (any, bool)
	stop     func()
	state    tslibGeneratorState
	retValue any
	retErr   error
	// awaiting is the already fulfilled promise of Promise.resolve(v) for the generator's outstanding await of a value that is not a promise. A generator has at most one await outstanding: the queue holds its requests until the body yields a value, so the cell is free again when the awaiting reaction runs.
	awaiting continuationPromise[tslibSettled]
	// onAwaited is the fulfill and reject reactions of that await, bound once.
	onAwaited func(tslibSettled)
}

// newTslibAsyncGenerator is `__asyncGenerator(this, arguments, function* () { body })`. Like the inner generator, body does not start until the first next() request.
func newTslibAsyncGenerator(executor *continuationExecutor, body func(*tslibYield) (any, error)) *tslibAsyncIterator {
	g := &tslibAsyncGenerator{executor: executor, body: body}
	g.onAwaited = func(settled tslibSettled) {
		if settled.err != nil {
			_ = g.resume(tslibResumeThrow, nil, settled.err)
			return
		}
		_ = g.resume(tslibResumeNext, settled.value, nil)
	}
	i := &tslibAsyncIterator{generator: g}
	i.next = g.verb(tslibResumeNext)
	throwVerb := g.verb(tslibResumeThrow)
	i.throw = func(err error) *tslibPromise { return throwVerb(err) }
	returnVerb := g.verb(tslibResumeReturn)
	// awaitReturn (index.mjs:7438): Promise.resolve(v).then(f, reject). The promise returned by f is adopted, which costs the two extra reactions.
	i.ret = func(value any) *tslibPromise {
		return tslibPromiseResolve(executor, value).then(func(v any) (any, error) { return returnVerb(v), nil }, func(err error) (any, error) {
			return nil, g.resume(tslibResumeThrow, nil, err)
		})
	}
	return i
}

// verb is tslib's verb(n) (index.mjs:7439): the returned function queues a request and starts it when the queue was empty.
func (g *tslibAsyncGenerator) verb(kind tslibResumeKind) func(any) *tslibPromise {
	return func(value any) *tslibPromise {
		cell := &tslibRequestCell{}
		cell.settled.executor = g.executor
		cell.promise.settled = &cell.settled
		request := &cell.request
		request.kind, request.promise = kind, &cell.promise
		if kind == tslibResumeThrow {
			request.err, _ = value.(error)
		} else {
			request.value = value
		}
		g.queue = append(g.queue, request)
		if len(g.queue) == 1 {
			_ = g.resume(kind, request.value, request.err)
		}
		return request.promise
	}
}

var errTslibEmptyQueue = errors.New("tslib generator queue is empty")

// resume is tslib's resume(n, v) (index.mjs:7440): run the inner generator and step its result; a thrown error settles the head request.
func (g *tslibAsyncGenerator) resume(kind tslibResumeKind, value any, err error) error {
	if len(g.queue) == 0 {
		return errTslibEmptyQueue
	}
	result, thrown := g.call(tslibResume{kind: kind, value: value, err: err})
	if thrown != nil {
		g.settle(tslibIterResult{}, thrown)
		return nil
	}
	g.step(result)
	return nil
}

// step is tslib's step(r) (index.mjs:7441): an __await result is awaited with Promise.resolve(v).then(fulfill, reject); anything else settles the head request.
func (g *tslibAsyncGenerator) step(result tslibIterResult) {
	if awaited, ok := result.value.(*tslibAwaited); ok {
		// Promise.resolve(v).then(fulfill, reject): a promise is awaited as it is, any other value as an already fulfilled one. The derived promise of then is never observed, so it is not made.
		if promise, ok := awaited.v.(*tslibPromise); ok {
			promise.settled.onResolved(g.onAwaited)
			return
		}
		g.awaiting = continuationPromise[tslibSettled]{executor: g.executor, resolved: true, value: tslibSettled{value: awaited.v}}
		g.awaiting.onResolved(g.onAwaited)
		return
	}
	g.settle(result, nil)
}

// settle is tslib's settle(f, v) (index.mjs:7444): settle the head request, drop it, and synchronously resume the next queued request.
func (g *tslibAsyncGenerator) settle(result tslibIterResult, thrown error) {
	request := g.queue[0]
	if thrown != nil {
		request.promise.reject(thrown)
	} else {
		request.promise.resolve(result)
	}
	// The queue shifts down in place, so the next request appends into the array this one left.
	last := len(g.queue) - 1
	copy(g.queue, g.queue[1:])
	g.queue[last] = nil
	g.queue = g.queue[:last]
	if len(g.queue) > 0 {
		next := g.queue[0]
		_ = g.resume(next.kind, next.value, next.err)
	}
}

// call is the inner generator's next, throw or return method.
func (g *tslibAsyncGenerator) call(resume tslibResume) (tslibIterResult, error) {
	switch g.state {
	case tslibCompleted:
		switch resume.kind {
		case tslibResumeReturn:
			return tslibIterResult{value: resume.value, done: true}, nil
		case tslibResumeThrow:
			return tslibIterResult{}, resume.err
		}
		return tslibIterResult{done: true}, nil
	case tslibSuspendedStart:
		switch resume.kind {
		case tslibResumeReturn:
			g.state = tslibCompleted
			return tslibIterResult{value: resume.value, done: true}, nil
		case tslibResumeThrow:
			g.state = tslibCompleted
			return tslibIterResult{}, resume.err
		}
		g.y = &tslibYield{}
		g.pull, g.stop = pull(g.run)
	}
	g.y.in = resume
	out, suspended := g.pull()
	if suspended {
		g.state = tslibSuspendedYield
		return tslibIterResult{value: out}, nil
	}
	value, err := g.retValue, g.retErr
	g.state = tslibCompleted
	g.stop()
	if err != nil {
		return tslibIterResult{}, err
	}
	return tslibIterResult{value: value, done: true}, nil
}

// run is the coroutine that hosts the body. Unwinding signals end it with the completion they carry.
func (g *tslibAsyncGenerator) run(yield func(any) bool) {
	g.y.yield = yield
	defer func() {
		switch signal := recover().(type) {
		case nil:
		case tslibReturnSignal:
			g.retValue, g.retErr = signal.value, nil
		case tslibThrowSignal:
			g.retValue, g.retErr = nil, signal.err
		case tslibAbortSignal:
			g.retValue, g.retErr = nil, nil
		default:
			panic(signal)
		}
	}()
	g.retValue, g.retErr = g.body(g.y)
}

// close releases the body's coroutine when a stream is abandoned without running the generator to completion. Deferred finally blocks in the body run without suspending again.
func (i *tslibAsyncIterator) close() {
	g := i.generator
	if g == nil || g.state == tslibCompleted {
		return
	}
	g.state = tslibCompleted
	if g.stop != nil {
		g.y.aborted = true
		g.stop()
	}
}

func (y *tslibYield) suspend(out any) (any, error) {
	if y.aborted || !y.yield(out) {
		y.aborted = true
		panic(tslibAbortSignal{})
	}
	switch y.in.kind {
	case tslibResumeThrow:
		return nil, y.in.err
	case tslibResumeReturn:
		panic(tslibReturnSignal{value: y.in.value})
	}
	return y.in.value, nil
}

// Await is `yield __await(v)`. It returns the fulfilled value, or the rejection as an error thrown at the yield.
func (y *tslibYield) Await(v any) (any, error) {
	y.awaited.v = v
	return y.suspend(&y.awaited)
}

// Yield is a plain `yield v`. It returns the next() argument, or the error a throw() request injects. A return() request unwinds the body so deferred finally blocks run.
func (y *tslibYield) Yield(v any) (any, error) { return y.suspend(v) }

// YieldAwaited is `yield yield __await(v)`: await v, then yield the result to the consumer.
func (y *tslibYield) YieldAwaited(v any) (any, error) {
	awaited, err := y.Await(v)
	if err != nil {
		return nil, err
	}
	return y.Yield(awaited)
}

// Throw replaces the completion being unwound with a thrown error, as `throw` inside a finally block does.
func (y *tslibYield) Throw(err error) { panic(tslibThrowSignal{err: err}) }

// tslibAsyncValues is __asyncValues(o) for an async iterable: `m.call(o)` returns the iterator itself (index.mjs:7449).
func tslibAsyncValues(iterator *tslibAsyncIterator) *tslibAsyncIterator { return iterator }

// tslibAsyncValuesFromSync is __asyncValues(o) for a sync iterable: each method wraps the sync result in Promise.resolve(value).then(...) (index.mjs:7449-7451).
func tslibAsyncValuesFromSync(executor *continuationExecutor, source *tslibSyncIterator) *tslibAsyncIterator {
	verb := func(method func(any) tslibIterResult) func(any) *tslibPromise {
		return func(value any) *tslibPromise {
			promise := newTslibPromise(executor)
			result := method(value)
			tslibPromiseResolve(executor, result.value).then(func(v any) (any, error) {
				promise.resolve(tslibIterResult{value: v, done: result.done})
				return nil, nil
			}, func(err error) (any, error) {
				promise.reject(err)
				return nil, nil
			})
			return promise
		}
	}
	iterator := &tslibAsyncIterator{next: verb(source.next)}
	if source.ret != nil {
		iterator.ret = verb(source.ret)
	}
	return iterator
}

var errTslibIterResult = errors.New("iterator result is not an object")

// ForAwait is the `for await` loop tsc emits inside a generator body (index.mjs:7735-7752):
//
//	for (var _f = true, it = __asyncValues(src), r; r = yield __await(it.next()), _a = r.done, !_a; _f = true) { ... }
//	catch (e_1_1) { e_1 = { error: e_1_1 } }
//	finally { try { if (!_f && !_a && (_b = it.return)) yield __await(_b.call(it)); } finally { if (e_1) throw e_1.error; } }
//
// each receives every value and returns stop=true for `break` or `return`, or an error for a throw. A next() rejection, an each error and an error thrown by a nested finally all reach the catch. The iterator's return() runs only when the loop exits early, including when a generator return() request unwinds each. The finally block rethrows the caught error, which replaces an error from return().
func (y *tslibYield) ForAwait(source *tslibAsyncIterator, each func(value any) (stop bool, err error)) (loopErr error) {
	first, done := true, false
	normal := false
	var caught error
	defer func() {
		var closeErr error
		if !first && !done && source.ret != nil {
			_, closeErr = y.Await(source.ret(nil))
		}
		thrown := closeErr
		if caught != nil {
			thrown = caught
		}
		switch {
		case thrown == nil:
		case normal:
			loopErr = thrown
		default:
			y.Throw(thrown)
		}
	}()
	caught = func() error {
		for ; ; first = true {
			result, err := y.Await(source.next(nil))
			if err != nil {
				return err
			}
			iterResult, ok := result.(tslibIterResult)
			if !ok {
				return errTslibIterResult
			}
			done = iterResult.done
			if done {
				return nil
			}
			first = false
			stop, err := tslibCatchThrown(func() (bool, error) { return each(iterResult.value) })
			if err != nil {
				return err
			}
			if stop {
				return nil
			}
		}
	}()
	normal = true
	return nil
}

// tslibCatchThrown converts a tslibThrowSignal raised by a nested finally block into the error a JavaScript catch clause would see. Return and abort signals pass through untouched.
func tslibCatchThrown(run func() (bool, error)) (stop bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			signal, ok := r.(tslibThrowSignal)
			if !ok {
				panic(r)
			}
			stop, err = false, signal.err
		}
	}()
	return run()
}

// tslibForAwait is a native `for await` in an async function turn. It awaits each next() result, and on an early exit runs AsyncIteratorClose: return() is called and awaited, and a throw completion from each wins over an error from return() (ECMA-262 7.4.13).
func tslibForAwait(turn *continuationTurn, source *tslibAsyncIterator, each func(value any) (stop bool, err error)) error {
	for {
		settled := awaitContinuation(turn, source.next(nil).settled)
		if settled.err != nil {
			return settled.err
		}
		result, ok := settled.value.(tslibIterResult)
		if !ok {
			return errTslibIterResult
		}
		if result.done {
			return nil
		}
		stop, err := each(result.value)
		if err == nil && !stop {
			continue
		}
		if source.ret == nil {
			return err
		}
		closed := awaitContinuation(turn, source.ret(nil).settled)
		switch {
		case err != nil:
			return err
		case closed.err != nil:
			return closed.err
		}
		if _, ok := closed.value.(tslibIterResult); !ok {
			return errTslibIterResult
		}
		return nil
	}
}

// tslibSettled is a settled JavaScript Promise: fulfilled with value, or rejected with err.
type tslibSettled struct {
	value any
	err   error
}

// tslibPromise is a JavaScript Promise whose reactions run on a continuationExecutor. Every reaction costs one executor reaction after the promise settles, and resolving with another tslibPromise costs the two extra reactions of NewPromiseResolveThenableJob (ECMA-262 27.2.1.3.2 and 27.2.2.2).
type tslibPromise struct {
	settled *continuationPromise[tslibSettled]
	locked  bool
}

// tslibPromiseCell is a promise and its settlement state in one allocation.
type tslibPromiseCell struct {
	promise tslibPromise
	settled continuationPromise[tslibSettled]
}

func newTslibPromise(executor *continuationExecutor) *tslibPromise {
	cell := &tslibPromiseCell{}
	cell.settled.executor = executor
	cell.promise.settled = &cell.settled
	return &cell.promise
}

func (promise *tslibPromise) executor() *continuationExecutor { return promise.settled.executor }

// resolve is the resolve function handed to a Promise executor. The first resolve or reject locks the promise even while it adopts a pending promise.
func (promise *tslibPromise) resolve(value any) {
	if promise.locked {
		return
	}
	promise.locked = true
	thenable, ok := value.(*tslibPromise)
	if !ok {
		promise.settled.resolve(tslibSettled{value: value})
		return
	}
	promise.executor().post(func() { thenable.settled.onResolved(promise.settled.resolve) })
}

func (promise *tslibPromise) reject(err error) {
	if promise.locked {
		return
	}
	promise.locked = true
	promise.settled.resolve(tslibSettled{err: err})
}

// then is Promise.prototype.then. A handler's returned tslibPromise is adopted; a returned error rejects the derived promise; a nil handler passes the settled state through.
func (promise *tslibPromise) then(onFulfilled func(any) (any, error), onRejected func(error) (any, error)) *tslibPromise {
	derived := newTslibPromise(promise.executor())
	promise.settled.onResolved(func(settled tslibSettled) {
		value, err := settled.value, settled.err
		switch {
		case err == nil && onFulfilled != nil:
			value, err = onFulfilled(value)
		case err != nil && onRejected != nil:
			value, err = onRejected(err)
		}
		if err != nil {
			derived.reject(err)
			return
		}
		derived.resolve(value)
	})
	return derived
}

// tslibPromiseResolve is Promise.resolve: a tslibPromise is returned as is, any other value becomes an already fulfilled promise.
func tslibPromiseResolve(executor *continuationExecutor, value any) *tslibPromise {
	if promise, ok := value.(*tslibPromise); ok {
		return promise
	}
	promise := newTslibPromise(executor)
	promise.resolve(value)
	return promise
}

// Union and record aliases for packages/ai/src/types.ts and api/google-shared.ts.

// OpenRouterRouting is OpenRouter's provider-routing preferences, sent verbatim as the request's `provider` field (types.ts:977).
type OpenRouterRouting = map[string]any

// VercelGatewayRouting is the Vercel AI Gateway routing preference: which upstream providers the gateway may use and in which order (types.ts VercelGatewayRouting).
type VercelGatewayRouting struct {
	// Only lists provider slugs to exclusively use for a request, for example ["bedrock", "anthropic"]. An empty list is set.
	Only []string `json:"only,omitzero"`
	// Order lists provider slugs to try in order, for example ["anthropic", "openai"]. An empty list is set.
	Order []string `json:"order,omitzero"`
}

// ImagesInputContent is one block of an image-generation request: text or an image (types.ts:614).
type ImagesInputContent = ContentBlock

// ImagesOutputContent is one block of an image-generation result: text or an image (types.ts:615).
type ImagesOutputContent = ContentBlock

// RoleMessage is upstream's `{ role: string }`: anything with a role, including an agent message type the transcript helpers do not know.
type RoleMessage interface{ MessageRole() string }

// TranscriptMessages is any message list: `readonly { role: string }[]` (utils/transcript.ts:40). The replay helpers read only the entries whose role is "system".
type TranscriptMessages[M RoleMessage] []M

// ChatTemplateKwargValue is one chat-template keyword value: a string, number, boolean or null, or a `{ "$var": ... }` placeholder resolved per request (types.ts:90).
type ChatTemplateKwargValue = any

const (
	maxUUIDv7Timestamp = 0xffffffffffff
	maxUUIDv7Sequence  = 1<<41 - 1
)

// uuidv7Generator holds the process-wide ordering state of uuid.ts: the last ordinary timestamp and a 41-bit sequence seeded from randomness. The clock and the random source are injected so tests control both.
type uuidv7Generator struct {
	mu                    sync.Mutex
	now                   func() int64
	readRandom            func([]byte) error
	lastOrdinaryTimestamp int64
	sequence              uint64
	seeded                bool
}

// newUUIDv7Generator returns a generator over the given clock (Unix milliseconds) and random source. A nil random source reads crypto/rand.
func newUUIDv7Generator(now func() int64, readRandom func([]byte) error) *uuidv7Generator {
	if readRandom == nil {
		readRandom = func(bytes []byte) error { _, err := rand.Read(bytes); return err }
	}
	return &uuidv7Generator{now: now, readRandom: readRandom, lastOrdinaryTimestamp: -1}
}

var defaultUUIDv7Generator = newUUIDv7Generator(func() int64 { return time.Now().UnixMilli() }, nil)

// UUIDv7 returns a time-ordered UUIDv7. A nil timestamp uses the wall clock and never moves backwards; a supplied timestamp is preserved exactly for follower ids. A process-wide 41-bit sequence seeded from randomness keeps ids unique and ordered within one millisecond.
func UUIDv7(timestampMs *int64) (string, error) {
	return defaultUUIDv7Generator.next(timestampMs)
}

func (generator *uuidv7Generator) next(timestampMs *int64) (string, error) {
	requested := generator.now()
	if timestampMs != nil {
		requested = *timestampMs
	}
	if requested < 0 || requested > maxUUIDv7Timestamp {
		return "", fmt.Errorf("UUIDv7 timestamp must be an integer between 0 and %d", int64(maxUUIDv7Timestamp))
	}
	var bytes [16]byte
	if err := generator.readRandom(bytes[:]); err != nil {
		return "", err
	}
	effective, sequence, err := generator.advance(requested, timestampMs == nil, bytes)
	if err != nil {
		return "", err
	}
	for index := 5; index >= 0; index-- {
		bytes[index] = byte(effective >> uint((5-index)*8))
	}
	bytes[6] = 0x70 | byte((sequence>>37)&0x0f)
	bytes[7] = byte(sequence >> 29)
	bytes[8] = 0x80 | byte((sequence>>23)&0x3f)
	bytes[9] = byte(sequence >> 15)
	bytes[10] = byte(sequence >> 7)
	bytes[11] = byte((sequence&0x7f)<<1) | (bytes[11] & 0x01)
	encoded := hex.EncodeToString(bytes[:])
	return encoded[0:8] + "-" + encoded[8:12] + "-" + encoded[12:16] + "-" + encoded[16:20] + "-" + encoded[20:32], nil
}

func (generator *uuidv7Generator) advance(requested int64, ordinary bool, random [16]byte) (int64, uint64, error) {
	generator.mu.Lock()
	defer generator.mu.Unlock()
	effective := requested
	if ordinary {
		effective = compat.Max(requested, generator.lastOrdinaryTimestamp)
		generator.lastOrdinaryTimestamp = effective
	}
	if !generator.seeded {
		var seed [8]byte
		copy(seed[3:], random[1:6])
		generator.sequence = binary.BigEndian.Uint64(seed[:])
		generator.seeded = true
		return effective, generator.sequence, nil
	}
	if generator.sequence == maxUUIDv7Sequence {
		return 0, 0, errors.New("UUIDv7 generator sequence exhausted")
	}
	generator.sequence++
	return effective, generator.sequence, nil
}
