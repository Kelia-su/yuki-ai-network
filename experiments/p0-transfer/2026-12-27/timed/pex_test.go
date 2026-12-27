package main

import (
	"context"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anacrolix/torrent"
)

func TestPEXDiscovery(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 95*time.Second)
	defer cancel()

	const lo = "127.0.0.1"
	pol := localOnly{}
	seedDir, bridgeDir, fetchDir := t.TempDir(), t.TempDir(), t.TempDir()

	mi, _, err := fixture(seedDir)
	if err != nil {
		t.Fatal(err)
	}
	hash := mi.HashInfoBytes()

	// Seed only accepts connections (dial=false), so fetcher cannot receive an incoming seed conn
	// and must dial seed itself after learning seed's listen address via BEP 11 PEX.
	seedEv := newEvidence(t.Logf)
	seed, err := newClient(seedDir, netOpts{pol: pol, listen: lo, pex: true, dial: false, cb: seedEv.callbacks()})
	if err != nil {
		t.Fatal(err)
	}
	defer seed.Close()

	bridgeEv := newEvidence(t.Logf)
	bridge, err := newClient(bridgeDir, netOpts{pol: pol, listen: lo, pex: true, dial: true, cb: bridgeEv.callbacks()})
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()

	seedAddr := net.JoinHostPort(lo, strconv.Itoa(seed.LocalPort()))
	bridgeAddr := net.JoinHostPort(lo, strconv.Itoa(bridge.LocalPort()))

	fetchEv := newEvidence(t.Logf)
	fetchCB := fetchEv.callbacks()
	var nonSeedBytes atomic.Int64
	fetchCB.ReceivedUsefulData = append(fetchCB.ReceivedUsefulData, func(ev torrent.ReceivedUsefulDataEvent) {
		pc, ok := ev.Source.TryAsPeerConn()
		if !ok || pc.RemoteAddr.String() != seedAddr || pc.Discovery != torrent.PeerSourcePex {
			nonSeedBytes.Add(int64(len(ev.Message.Piece)))
		}
	})
	fetch, err := newClient(fetchDir, netOpts{pol: pol, listen: lo, pex: true, dial: true, cb: fetchCB})
	if err != nil {
		t.Fatal(err)
	}
	defer fetch.Close()
	fetchAddr := net.JoinHostPort(lo, strconv.Itoa(fetch.LocalPort()))

	for name, cl := range map[string]*torrent.Client{"seed": seed, "bridge": bridge, "fetch": fetch} {
		if len(cl.DhtServers()) != 0 {
			t.Fatalf("%s: expected DHT disabled", name)
		}
	}

	// Tracker 1 bootstraps seed <-> bridge only.
	lnSB, err := net.Listen("tcp4", lo+":0")
	if err != nil {
		t.Fatal(err)
	}
	trSB := newTracker(pol, hash, seedAddr, t.Logf)
	srvSB := &http.Server{Handler: trSB, ReadHeaderTimeout: 3 * time.Second, WriteTimeout: 3 * time.Second}
	defer srvSB.Close()
	go srvSB.Serve(lnSB)
	urlSB := "http://" + lnSB.Addr().String() + "/announce"

	// Tracker 2 bootstraps bridge <-> fetch only; seed never announces here.
	lnFB, err := net.Listen("tcp4", lo+":0")
	if err != nil {
		t.Fatal(err)
	}
	trFB := newTracker(pol, hash, bridgeAddr, t.Logf)
	srvFB := &http.Server{Handler: trFB, ReadHeaderTimeout: 3 * time.Second, WriteTimeout: 3 * time.Second}
	defer srvFB.Close()
	go srvFB.Serve(lnFB)
	urlFB := "http://" + lnFB.Addr().String() + "/announce"

	miSeed := *mi
	miSeed.Announce = urlSB
	if _, err := addSeed(ctx, seed, &miSeed); err != nil {
		t.Fatal(err)
	}
	select {
	case <-trSB.ready:
	case <-ctx.Done():
		t.Fatalf("seed announce: %v", ctx.Err())
	}

	// Stage only unused.bin (piece 64, never selected by fetcher) in bridgeDir without target.bin.
	// Bridge dials seed for BEP 9 metadata, verifies unused.bin to stay active in the swarm for
	// incoming connections and PEX, and has piece downloads disabled so it holds 0 target bytes.
	unusedData, err := os.ReadFile(filepath.Join(seedDir, "probe", "unused.bin"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(bridgeDir, "probe"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bridgeDir, "probe", "unused.bin"), unusedData, 0600); err != nil {
		t.Fatal(err)
	}
	bt, _ := bridge.AddTorrentInfoHash(hash)
	bt.DisallowDataDownload()
	bt.AddTrackers([][]string{{urlSB}})

	select {
	case <-bt.GotInfo():
	case <-ctx.Done():
		t.Fatalf("bridge metadata from seed (%s): %v", seedAddr, ctx.Err())
	}
	if err := bt.VerifyDataContext(ctx); err != nil {
		t.Fatal(err)
	}
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for !hasPeer(bridgeEv, seedAddr) {
		select {
		case <-ctx.Done():
			t.Fatalf("bridge did not connect to seed (%s): %v", seedAddr, ctx.Err())
		case <-tick.C:
		}
	}

	bt.AddTrackers([][]string{{urlFB}})
	select {
	case <-trFB.ready:
	case <-ctx.Done():
		t.Fatalf("bridge announce: %v", ctx.Err())
	}

	miFetch, _, err := fixture("")
	if err != nil {
		t.Fatal(err)
	}
	miFetch.Announce = urlFB
	ft, err := fetch.AddTorrent(miFetch)
	if err != nil {
		t.Fatal(err)
	}

	res, err := verifyTarget(ctx, ft, filepath.Join(fetchDir, "probe"), fetchEv, func() bool {
		return pexBytes(fetchEv) == targetSize && fetchEv.found([]string{bridgeAddr}, true, torrent.PeerSourcePex)
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("PASS pex %s", res)

	bStats := bt.Stats()
	if got := bt.Files()[0].BytesCompleted(); got != 0 {
		t.Fatalf("bridge target.bin completed %d bytes, want 0", got)
	}
	if r, w := bStats.BytesReadData.Int64(), bStats.BytesWrittenData.Int64(); r != 0 || w != 0 {
		t.Fatalf("bridge data transfer read=%d written=%d, want 0/0", r, w)
	}
	if bridgeUseful, bridgeSrc := bridgeEv.summary(); bridgeUseful != 0 {
		t.Fatalf("bridge received %d useful bytes [%s], want 0", bridgeUseful, bridgeSrc)
	}
	if got := nonSeedBytes.Load(); got != 0 {
		t.Fatalf("fetcher received %d useful bytes not from PEX seed", got)
	}
	if got := pexBytes(fetchEv); got != targetSize {
		t.Fatalf("pex useful bytes = %d, want %d", got, targetSize)
	}
	total, src := fetchEv.summary()
	if total != targetSize || src != string(torrent.PeerSourcePex)+":"+strconv.Itoa(targetSize) {
		t.Fatalf("unexpected fetch useful summary: total=%d sources=%q", total, src)
	}
	if !hasConnSource(fetchEv, seedAddr, torrent.PeerSourcePex) {
		t.Fatalf("missing PEX connection to seed %s", seedAddr)
	}

	trSB.Lock()
	_, fetchOnSB := trSB.peers[fetchAddr]
	trSB.Unlock()
	trFB.Lock()
	_, seedOnFB := trFB.peers[seedAddr]
	trFB.Unlock()
	if fetchOnSB || seedOnFB {
		t.Fatalf("tracker isolation violated: fetchOnSB=%t seedOnFB=%t", fetchOnSB, seedOnFB)
	}
}

func hasPeer(ev *evidence, addr string) bool {
	ev.mu.Lock()
	defer ev.mu.Unlock()
	return slices.ContainsFunc(ev.conns, func(c [2]string) bool { return c[0] == addr })
}

func hasConnSource(ev *evidence, addr string, src torrent.PeerSource) bool {
	ev.mu.Lock()
	defer ev.mu.Unlock()
	return slices.Contains(ev.conns, [2]string{addr, string(src)})
}

func pexBytes(ev *evidence) int64 {
	ev.mu.Lock()
	defer ev.mu.Unlock()
	return ev.bytes[torrent.PeerSourcePex]
}
