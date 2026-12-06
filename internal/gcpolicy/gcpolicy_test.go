// SPDX-License-Identifier: MIT

package gcpolicy

import (
	"os"
	"runtime"
	"runtime/debug"
	"runtime/metrics"
	"strings"
	"testing"
)

// TestMetricSelectionMatchesTheRuntime checks that the live-heap metric this
// build reads is published as a uint64 sample. Go 1.20 has no
// /gc/heap/live:bytes, so the Win7 build must select the heap-objects
// fallback instead of reading a missing metric and panicking.
func TestMetricSelectionMatchesTheRuntime(t *testing.T) {
	if liveMetric == "" {
		t.Fatal("no live-heap metric selected")
	}
	available := map[string]metrics.ValueKind{}
	for _, description := range metrics.All() {
		available[description.Name] = description.Kind
	}
	kind, ok := available[liveMetric]
	if !ok || kind != metrics.KindUint64 {
		t.Fatalf("live metric %q kind = %v, published = %t", liveMetric, kind, ok)
	}
	if strings.HasPrefix(runtime.Version(), "go1.20") {
		if liveMetric != "/memory/classes/heap/objects:bytes" {
			t.Fatalf("Go 1.20 selected %q, want the heap-objects fallback", liveMetric)
		}
		sample := []metrics.Sample{{Name: liveMetric}}
		metrics.Read(sample)
		if readUint64(sample[0]) == 0 {
			t.Fatalf("live fallback %q read zero", liveMetric)
		}
	}
	if stackMetric == "" {
		t.Fatal("no stack metric selected")
	}
	if strings.HasPrefix(runtime.Version(), "go1.20") && stackMetric != "/memory/classes/heap/stacks:bytes" {
		t.Fatalf("Go 1.20 selected stack metric %q", stackMetric)
	}
}

// TestReadUint64RejectsOtherKinds checks the guard that replaced a direct
// Uint64 call: a float-histogram sample reads as zero instead of panicking.
func TestReadUint64RejectsOtherKinds(t *testing.T) {
	sample := []metrics.Sample{{Name: "/sched/latencies:seconds"}}
	metrics.Read(sample)
	if got := readUint64(sample[0]); got != 0 {
		t.Fatalf("histogram read as %d", got)
	}
}

func TestPercentForKeepsTheGoalAtTheFloor(t *testing.T) {
	policy := Policy{Percent: 100, GoalFloor: 16 << 20}
	cases := []struct {
		name      string
		base      int
		live      uint64
		scan      uint64
		wantAtMin int
	}{
		{"live at the floor keeps the base", 100, 16 << 20, 0, 100},
		{"empty heap uses the ceiling", 100, 0, 0, 400},
		{"half the floor with equal scan", 100, 8 << 20, 8 << 20, 100},
		{"small live and scan raises the percent", 50, 4 << 20, 4 << 20, 150},
	}
	for _, tc := range cases {
		if got := policy.percentFor(tc.base, tc.live, tc.scan); got != tc.wantAtMin {
			t.Errorf("%s: percentFor(%d, %d, %d) = %d, want %d", tc.name, tc.base, tc.live, tc.scan, got, tc.wantAtMin)
		}
	}
}

func TestApplyYieldsToAnExplicitGOGC(t *testing.T) {
	t.Setenv("GOGC", "250")
	before := debug.SetGCPercent(-1)
	debug.SetGCPercent(before)
	stop := Policy{Percent: TargetPercent, FallbackLive: FallbackLiveBytes}.Apply()
	stop()
	if after := debug.SetGCPercent(-1); after != before {
		debug.SetGCPercent(after)
		t.Fatalf("Apply changed GC percent from %d to %d with GOGC set", before, after)
	}
	debug.SetGCPercent(before)
	if _, set := os.LookupEnv("GOGC"); !set {
		t.Fatal("GOGC was not set for the test")
	}
}
