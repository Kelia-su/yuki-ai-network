package main

import (
	"bufio"
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/anacrolix/dht/v2/krpc"
	peer_store "github.com/anacrolix/dht/v2/peer-store"
	"github.com/anacrolix/torrent/metainfo"
)

func TestIsolatedPeerStore(t *testing.T) {
	var fixed, other metainfo.Hash
	fixed[0], other[0] = 0xaa, 0xbb
	ihFixed := peer_store.InfoHash(fixed)
	ihOther := peer_store.InfoHash(other)

	loStore := newIsolatedPeerStore(localOnly{private: false}, fixed)
	loStore.AddPeer(ihOther, krpc.NodeAddr{IP: net.IPv4(127, 0, 0, 1), Port: 5000})
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(192, 168, 1, 10), Port: 5000})
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(127, 0, 0, 2), Port: 5000})
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(203, 0, 113, 1), Port: 5000})
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.ParseIP("::1"), Port: 5000})
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(127, 0, 0, 1), Port: 70000})
	if got := loStore.GetPeers(ihFixed); len(got) != 0 {
		t.Fatalf("expected 0 peers after rejected entries, got %v", got)
	}
	loStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(127, 0, 0, 1), Port: 5001})
	if !loStore.has(netip.MustParseAddrPort("127.0.0.1:5001")) || len(loStore.GetPeers(ihOther)) != 0 {
		t.Fatal("expected only fixed infohash loopback peer stored")
	}

	lanStore := newIsolatedPeerStore(localOnly{private: true}, fixed)
	for i := 1; i <= maxStoredPeers+10; i++ {
		lanStore.AddPeer(ihFixed, krpc.NodeAddr{IP: net.IPv4(10, 0, byte(i>>8), byte(i)), Port: 6000})
	}
	if got := len(lanStore.GetPeers(ihFixed)); got != maxStoredPeers {
		t.Fatalf("peer store size = %d, want %d", got, maxStoredPeers)
	}
}

func TestGuardTrackerIsolation(t *testing.T) {
	var h metainfo.Hash
	h[0] = 0x42
	seedAddr := "192.168.1.10:40001"
	bridgeAddr := "192.168.1.10:40002"
	pol := localOnly{private: true}

	trSB := guardTracker(newTracker(pol, h, seedAddr, nil), []string{seedAddr, bridgeAddr}, nil)
	trFB := guardTracker(newTracker(pol, h, bridgeAddr, nil), nil, []string{seedAddr})

	req := func(remoteIP, port string) *http.Request {
		q := url.Values{"info_hash": {string(h[:])}, "port": {port}}
		r := httptest.NewRequest(http.MethodGet, "http://192.168.1.10/announce?"+q.Encode(), nil)
		r.RemoteAddr = remoteIP + ":55000"
		return r
	}

	rec := httptest.NewRecorder()
	trSB.ServeHTTP(rec, req("192.168.1.11", "40003"))
	if rec.Code != http.StatusForbidden {
		t.Fatalf("trSB should forbid fetch announce, got %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	trSB.ServeHTTP(rec, req("192.168.1.10", "40001"))
	if rec.Code != http.StatusOK {
		t.Fatalf("trSB should accept seed announce, got %d", rec.Code)
	}

	rec = httptest.NewRecorder()
	trFB.ServeHTTP(rec, req("192.168.1.10", "40001"))
	if rec.Code != http.StatusForbidden {
		t.Fatalf("trFB should forbid seed announce, got %d", rec.Code)
	}
	rec = httptest.NewRecorder()
	trFB.ServeHTTP(rec, req("192.168.1.11", "40003"))
	if rec.Code != http.StatusOK {
		t.Fatalf("trFB should accept fetch announce, got %d", rec.Code)
	}
}

func TestDiscoveryResolveAndNegative(t *testing.T) {
	validDir := t.TempDir()
	base := func(extra ...string) []string {
		return append([]string{"--allow-lan-peers", "--cache-dir", validDir}, extra...)
	}

	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "selftest_rejects_discovery_dht", args: base("-discovery", "dht"), wantErr: "--mode"},
		{name: "selftest_rejects_discovery_pex", args: base("-discovery", "pex"), wantErr: "--mode"},
		{name: "invalid_discovery_empty", args: base("-mode", "seed", "-discovery", ""), wantErr: "--discovery"},
		{name: "invalid_discovery_tracker", args: base("-mode", "seed", "-discovery", "tracker"), wantErr: "--discovery"},
		{name: "invalid_discovery_lpd", args: base("-mode", "fetch", "-discovery", "lpd"), wantErr: "--discovery"},

		{name: "dht_seed_rejects_tracker", args: base("-mode", "seed", "-discovery", "dht", "-tracker", "127.0.0.1:8080"), wantErr: "--tracker"},
		{name: "dht_seed_rejects_dht", args: base("-mode", "seed", "-discovery", "dht", "-dht", "127.0.0.1:6881"), wantErr: "--dht"},
		{name: "dht_fetch_requires_dht", args: base("-mode", "fetch", "-discovery", "dht"), wantErr: "--dht"},
		{name: "dht_fetch_rejects_tracker", args: base("-mode", "fetch", "-discovery", "dht", "-dht", "127.0.0.1:6881", "-tracker", "127.0.0.1:8080"), wantErr: "--tracker"},
		{name: "dht_fetch_scope_mismatch", args: base("-mode", "fetch", "-discovery", "dht", "-dht", "192.168.1.10:6881"), wantErr: "scope"},
		{name: "dht_fetch_public_ip", args: base("-mode", "fetch", "-discovery", "dht", "-dht", "8.8.8.8:6881"), wantErr: "--dht"},

		{name: "pex_seed_rejects_dht", args: base("-mode", "seed", "-discovery", "pex", "-dht", "127.0.0.1:6881"), wantErr: "--dht"},
		{name: "pex_seed_rejects_tracker", args: base("-mode", "seed", "-discovery", "pex", "-tracker", "127.0.0.1:8080"), wantErr: "--tracker"},
		{name: "pex_fetch_requires_tracker", args: base("-mode", "fetch", "-discovery", "pex"), wantErr: "--tracker"},
		{name: "pex_fetch_rejects_dht", args: base("-mode", "fetch", "-discovery", "pex", "-tracker", "127.0.0.1:8080", "-dht", "127.0.0.1:6881"), wantErr: "--dht"},
		{name: "pex_fetch_scope_mismatch", args: base("-mode", "fetch", "-discovery", "pex", "-tracker", "192.168.1.10:8080"), wantErr: "scope"},
		{name: "pex_fetch_public_ip", args: base("-mode", "fetch", "-discovery", "pex", "-tracker", "203.0.113.1:8080"), wantErr: "--tracker"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			code := cli(tc.args, &out, &errBuf)
			if code == 0 {
				t.Fatalf("expected non-zero exit code for %v, stdout=%q stderr=%q", tc.args, out.String(), errBuf.String())
			}
			if out.Len() != 0 {
				t.Fatalf("expected empty stdout, got %q", out.String())
			}
			if !strings.Contains(errBuf.String(), tc.wantErr) {
				t.Fatalf("stderr %q does not contain %q", errBuf.String(), tc.wantErr)
			}
		})
	}

	dhtSeed, err := resolvePair(pairOpts{mode: "seed", discovery: "dht", discoverySet: true, listen: "192.168.1.10", listenSet: true, timeout: 60 * time.Second})
	if err != nil || !dhtSeed.pol.private || dhtSeed.discovery != "dht" || dhtSeed.trackerAddr != "" || dhtSeed.dht != nil {
		t.Fatalf("unexpected dht seed cfg: %+v err=%v", dhtSeed, err)
	}
	dhtFetch, err := resolvePair(pairOpts{mode: "fetch", discovery: "dht", discoverySet: true, listen: "192.168.1.11", listenSet: true, dht: "192.168.1.10:41234", timeout: 60 * time.Second})
	if err != nil || !dhtFetch.pol.private || len(dhtFetch.dht) != 1 || dhtFetch.dhtUDP == nil || dhtFetch.trackerAddr != "" {
		t.Fatalf("unexpected dht fetch cfg: %+v err=%v", dhtFetch, err)
	}
	pexSeed, err := resolvePair(pairOpts{mode: "seed", discovery: "pex", discoverySet: true, listen: "10.0.0.5", listenSet: true, timeout: 60 * time.Second})
	if err != nil || !pexSeed.pol.private || pexSeed.discovery != "pex" || pexSeed.dht != nil {
		t.Fatalf("unexpected pex seed cfg: %+v err=%v", pexSeed, err)
	}
	pexFetch, err := resolvePair(pairOpts{mode: "fetch", discovery: "pex", discoverySet: true, listen: "10.0.0.6", listenSet: true, tracker: "10.0.0.5:51234", timeout: 60 * time.Second})
	if err != nil || !pexFetch.pol.private || pexFetch.trackerAddr != "10.0.0.5:51234" || pexFetch.dht != nil {
		t.Fatalf("unexpected pex fetch cfg: %+v err=%v", pexFetch, err)
	}
}

func TestPairDiscoveryDHTLoopback(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	root := t.TempDir()
	seedCfg, err := resolvePair(pairOpts{mode: "seed", discovery: "dht", discoverySet: true, cacheDir: root, listen: "127.0.0.1", timeout: 90 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	seedCtx, stopSeed := context.WithCancel(context.Background())
	defer stopSeed()

	pr, pw := io.Pipe()
	seedErr := make(chan error, 1)
	go func() {
		defer pw.Close()
		seedErr <- runPair(seedCtx, seedCfg, pw)
	}()

	var bootAddr string
	sc := bufio.NewScanner(pr)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "READY ") {
			for _, field := range strings.Fields(line) {
				if v, ok := strings.CutPrefix(field, "bootstrap="); ok {
					bootAddr = v
				}
			}
			break
		}
	}
	go io.Copy(io.Discard, pr)
	if bootAddr == "" {
		stopSeed()
		t.Fatalf("missing READY bootstrap line (seed err=%v)", <-seedErr)
	}

	fetchCfg, err := resolvePair(pairOpts{mode: "fetch", discovery: "dht", discoverySet: true, cacheDir: root, listen: "127.0.0.1", dht: bootAddr, timeout: 60 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	var fetchOut bytes.Buffer
	if err := runPair(context.Background(), fetchCfg, &fetchOut); err != nil {
		t.Fatalf("dht fetch failed: %v\nstdout:\n%s", err, fetchOut.String())
	}
	out := fetchOut.String()
	if !strings.Contains(out, "PASS fetch discovery=dht ") || (!strings.Contains(out, "sources=Hg:") && !strings.Contains(out, "sources=Ha:")) {
		t.Fatalf("unexpected dht fetch output:\n%s", out)
	}

	stopSeed()
	if err := <-seedErr; err != nil {
		t.Fatalf("dht seed exit: %v", err)
	}
	if items, err := os.ReadDir(root); err != nil || len(items) != 0 {
		t.Fatalf("expected clean cacheRoot, got %v (err=%v)", items, err)
	}
}

func TestPairDiscoveryPEXLoopback(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	root := t.TempDir()
	seedCfg, err := resolvePair(pairOpts{mode: "seed", discovery: "pex", discoverySet: true, cacheDir: root, listen: "127.0.0.1", timeout: 95 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	seedCtx, stopSeed := context.WithCancel(context.Background())
	defer stopSeed()

	pr, pw := io.Pipe()
	seedErr := make(chan error, 1)
	go func() {
		defer pw.Close()
		seedErr <- runPair(seedCtx, seedCfg, pw)
	}()

	var trackerAddr string
	sc := bufio.NewScanner(pr)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "READY ") {
			for _, field := range strings.Fields(line) {
				if v, ok := strings.CutPrefix(field, "tracker="); ok {
					trackerAddr = v
				}
			}
			break
		}
	}
	go io.Copy(io.Discard, pr)
	if trackerAddr == "" {
		stopSeed()
		t.Fatalf("missing READY tracker line (seed err=%v)", <-seedErr)
	}

	fetchCfg, err := resolvePair(pairOpts{mode: "fetch", discovery: "pex", discoverySet: true, cacheDir: root, listen: "127.0.0.1", tracker: trackerAddr, timeout: 90 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	var fetchOut bytes.Buffer
	if err := runPair(context.Background(), fetchCfg, &fetchOut); err != nil {
		t.Fatalf("pex fetch failed: %v\nstdout:\n%s", err, fetchOut.String())
	}
	out := fetchOut.String()
	if !strings.Contains(out, "PASS fetch discovery=pex ") || !strings.Contains(out, "sources=X:67108864 ") {
		t.Fatalf("unexpected pex fetch output:\n%s", out)
	}

	stopSeed()
	if err := <-seedErr; err != nil {
		t.Fatalf("pex seed exit: %v", err)
	}
	if items, err := os.ReadDir(root); err != nil || len(items) != 0 {
		t.Fatalf("expected clean cacheRoot, got %v (err=%v)", items, err)
	}
}
