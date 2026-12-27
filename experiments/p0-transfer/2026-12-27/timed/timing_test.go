package main

import (
	"math"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anacrolix/torrent"
)

func TestFetchTimingAndConcurrency(t *testing.T) {
	mi, _, err := fixture("")
	if err != nil {
		t.Fatal(err)
	}
	infohash := mi.HashInfoBytes().HexString()
	if len(infohash) != 40 {
		t.Fatalf("unexpected infohash %q", infohash)
	}

	empty := newEvidence(func(string, ...any) {})
	if _, err := empty.timing(time.Now(), time.Now()); err == nil {
		t.Fatal("expected error without useful data callbacks")
	}

	start := time.Now()
	ev := newEvidence(func(string, ...any) {})
	// Out-of-order timestamps to verify monotonic min/max tracking.
	ev.recordUseful(torrent.PeerSourceTracker, 32*piece, start.Add(400*time.Millisecond))
	ev.recordUseful(torrent.PeerSourceTracker, 16*piece, start.Add(250*time.Millisecond))
	ev.recordUseful(torrent.PeerSourceTracker, 16*piece, start.Add(750*time.Millisecond))
	tm, err := ev.timing(start, start.Add(1000*time.Millisecond))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(tm.discoverySeconds-0.25) > 1e-9 ||
		math.Abs(tm.transferSeconds-0.5) > 1e-9 ||
		math.Abs(tm.elapsedSeconds-1.0) > 1e-9 ||
		math.Abs(tm.throughputMiBS-64.0) > 1e-9 ||
		math.Abs(tm.transferMiBS-128.0) > 1e-9 {
		t.Fatalf("unexpected timing values: %+v", tm)
	}

	want := "discovery_seconds=0.250000 transfer_seconds=0.500000 elapsed_seconds=1.000000 throughput_mib_s=64.000000 transfer_mib_s=128.000000 infohash=" + infohash
	if got := tm.format(infohash); got != want {
		t.Fatalf("format mismatch:\n got: %s\nwant: %s", got, want)
	}

	dec6 := regexp.MustCompile(`^\d+\.\d{6}$`)
	cev := newEvidence(func(string, ...any) {})
	cStart := time.Now()
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 4; i++ {
				cev.recordUseful(torrent.PeerSourcePex, piece, time.Now())
			}
		}()
	}
	wg.Wait()
	ctm, err := cev.timing(cStart, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if total, _ := cev.summary(); total != targetSize {
		t.Fatalf("concurrent total = %d, want %d", total, targetSize)
	}
	fields := strings.Fields(ctm.format(infohash))
	if len(fields) != 6 {
		t.Fatalf("expected 6 appended fields, got %v", fields)
	}
	for _, f := range fields[:5] {
		_, val, ok := strings.Cut(f, "=")
		if !ok || !dec6.MatchString(val) {
			t.Fatalf("field %q is not a six-place plain decimal", f)
		}
	}
	if fields[5] != "infohash="+infohash {
		t.Fatalf("unexpected infohash field %q", fields[5])
	}
}
