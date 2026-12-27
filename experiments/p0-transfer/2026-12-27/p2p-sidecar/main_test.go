package main

import (
	"bufio"
	"bytes"
	"context"
	"debug/elf"
	"debug/pe"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestIsolation(t *testing.T) {
	for _, s := range []string{"127.0.0.1", "127.0.0.2", "::1", "192.168.0.1", "203.0.113.1"} {
		_, blocked := localOnly{}.Lookup(net.ParseIP(s))
		if blocked == (s == "127.0.0.1") {
			t.Fatal(s)
		}
	}
	if run(context.Background(), "relative") == nil {
		t.Fatal("relative cache root")
	}
}

func TestTransfer(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	root := t.TempDir()
	if err := run(ctx, root); err != nil {
		t.Fatal(err)
	}
	items, err := os.ReadDir(root)
	if err != nil || len(items) != 0 {
		t.Fatal(items, err)
	}
}

func TestBinaries(t *testing.T) {
	dir := os.Getenv("YUKI_PROBE_BIN")
	if dir == "" {
		t.Skip("set YUKI_PROBE_BIN to the build output directory")
	}
	win, linux := filepath.Join(dir, "yuki-p2p.exe"), filepath.Join(dir, "yuki-p2p")
	for _, p := range []string{win, linux} {
		info, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		if info.Size() > 15000000 {
			t.Errorf("%s: %d bytes", p, info.Size())
		}
	}
	l, err := elf.Open(linux)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if l.Machine != elf.EM_X86_64 {
		t.Fatal(l.Machine)
	}
	for _, p := range l.Progs {
		if p.Type == elf.PT_INTERP || p.Type == elf.PT_DYNAMIC {
			t.Fatal(p.Type)
		}
	}
	w, err := pe.Open(win)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	if w.Machine != pe.IMAGE_FILE_MACHINE_AMD64 {
		t.Fatal(w.Machine)
	}
	imports, err := w.ImportedSymbols()
	if err != nil {
		t.Fatal(err)
	}
	if len(imports) == 0 {
		t.Fatal("missing PE imports")
	}
	for _, s := range imports {
		if filepath.Ext(s) != ".dll" || len(s) < 13 || s[len(s)-13:] != ":kernel32.dll" {
			t.Errorf("unexpected import %s", s)
			break
		}
	}
}

func TestCLINegative(t *testing.T) {
	validDir := t.TempDir()
	filePath := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(filePath, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	missingDir := filepath.Join(t.TempDir(), "missing")

	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "no_args", args: nil, wantErr: "--allow-lan-peers"},
		{name: "missing_allow_lan_peers", args: []string{"--cache-dir", validDir}, wantErr: "--allow-lan-peers"},
		{name: "false_allow_lan_peers", args: []string{"--allow-lan-peers=false", "--cache-dir", validDir}, wantErr: "--allow-lan-peers"},
		{name: "missing_cache_dir", args: []string{"--allow-lan-peers"}, wantErr: "--cache-dir"},
		{name: "relative_cache_dir", args: []string{"--allow-lan-peers", "--cache-dir", "relative"}, wantErr: "--cache-dir"},
		{name: "dot_relative_cache_dir", args: []string{"--allow-lan-peers", "--cache-dir", "./cache"}, wantErr: "--cache-dir"},
		{name: "missing_dir_path", args: []string{"--allow-lan-peers", "--cache-dir", missingDir}, wantErr: ""},
		{name: "file_as_cache_dir", args: []string{"--allow-lan-peers", "--cache-dir", filePath}, wantErr: ""},
		{name: "trailing_positional_arg", args: []string{"--allow-lan-peers", "--cache-dir", validDir, "extra"}, wantErr: "positional"},
		{name: "leading_positional_arg", args: []string{"extra", "--allow-lan-peers", "--cache-dir", validDir}, wantErr: "positional"},
		{name: "unknown_flag", args: []string{"--allow-lan-peers", "--cache-dir", validDir, "--unknown"}, wantErr: "unknown"},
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
			if errBuf.Len() == 0 {
				t.Fatal("expected error message on stderr")
			}
			if tc.wantErr != "" && !strings.Contains(errBuf.String(), tc.wantErr) {
				t.Fatalf("stderr %q does not contain %q", errBuf.String(), tc.wantErr)
			}
		})
	}

	items, err := os.ReadDir(validDir)
	if err != nil || len(items) != 0 {
		t.Fatalf("expected untouched cache dir, got %v (err=%v)", items, err)
	}
}

func TestPairNegative(t *testing.T) {
	validDir := t.TempDir()
	filePath := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(filePath, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	missingDir := filepath.Join(t.TempDir(), "missing")

	base := func(extra ...string) []string {
		return append([]string{"--allow-lan-peers", "--cache-dir", validDir}, extra...)
	}

	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "invalid_mode", args: base("-mode", "leech"), wantErr: "--mode"},
		{name: "selftest_rejects_listen", args: base("-listen", "127.0.0.1"), wantErr: "--mode"},
		{name: "selftest_rejects_tracker", args: base("-tracker", "127.0.0.1:8080"), wantErr: "--mode"},
		{name: "selftest_rejects_dht", args: base("-dht", "127.0.0.1:6881"), wantErr: "--mode"},

		{name: "seed_missing_allow_lan_peers", args: []string{"--cache-dir", validDir, "-mode", "seed"}, wantErr: "--allow-lan-peers"},
		{name: "fetch_missing_allow_lan_peers", args: []string{"--cache-dir", validDir, "-mode", "fetch", "-tracker", "127.0.0.1:8080"}, wantErr: "--allow-lan-peers"},
		{name: "seed_relative_cache_dir", args: []string{"--allow-lan-peers", "--cache-dir", "rel", "-mode", "seed"}, wantErr: "--cache-dir"},
		{name: "fetch_missing_cache_dir_path", args: []string{"--allow-lan-peers", "--cache-dir", missingDir, "-mode", "fetch", "-tracker", "127.0.0.1:8080"}, wantErr: ""},
		{name: "seed_file_cache_dir", args: []string{"--allow-lan-peers", "--cache-dir", filePath, "-mode", "seed"}, wantErr: ""},

		{name: "timeout_zero", args: base("-mode", "seed", "-timeout", "0s"), wantErr: "--timeout"},
		{name: "timeout_negative", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-timeout", "-5s"), wantErr: "--timeout"},
		{name: "timeout_excessive", args: base("-mode", "seed", "-timeout", "15m"), wantErr: "--timeout"},

		{name: "listen_wildcard", args: base("-mode", "seed", "-listen", "0.0.0.0"), wantErr: "--listen"},
		{name: "listen_other_loopback", args: base("-mode", "seed", "-listen", "127.0.0.2"), wantErr: "--listen"},
		{name: "listen_link_local", args: base("-mode", "seed", "-listen", "169.254.1.10"), wantErr: "--listen"},
		{name: "listen_cgnat", args: base("-mode", "seed", "-listen", "100.64.0.1"), wantErr: "--listen"},
		{name: "listen_public", args: base("-mode", "fetch", "-listen", "203.0.113.5", "-tracker", "192.168.1.10:8080"), wantErr: "--listen"},
		{name: "listen_hostname", args: base("-mode", "seed", "-listen", "localhost"), wantErr: "--listen"},
		{name: "listen_ipv6", args: base("-mode", "seed", "-listen", "::1"), wantErr: "--listen"},
		{name: "listen_ula_ipv6", args: base("-mode", "seed", "-listen", "fd00::1"), wantErr: "--listen"},
		{name: "listen_v4mapped_ipv6", args: base("-mode", "seed", "-listen", "::ffff:127.0.0.1"), wantErr: "--listen"},

		{name: "seed_tracker_public_ip", args: base("-mode", "seed", "-tracker", "8.8.8.8:8080"), wantErr: "--tracker"},
		{name: "seed_tracker_public_bare", args: base("-mode", "seed", "-tracker", "1.1.1.1"), wantErr: "--tracker"},
		{name: "seed_tracker_hostname", args: base("-mode", "seed", "-tracker", "localhost:8080"), wantErr: "--tracker"},
		{name: "seed_tracker_wildcard", args: base("-mode", "seed", "-tracker", "0.0.0.0:8080"), wantErr: "--tracker"},
		{name: "seed_tracker_url", args: base("-mode", "seed", "-tracker", "http://127.0.0.1:8080/announce"), wantErr: "--tracker"},
		{name: "seed_tracker_ipv6", args: base("-mode", "seed", "-tracker", "[::1]:8080"), wantErr: "--tracker"},
		{name: "seed_tracker_bad_port", args: base("-mode", "seed", "-tracker", "127.0.0.1:70000"), wantErr: "--tracker"},
		{name: "seed_tracker_leading_zero_port", args: base("-mode", "seed", "-tracker", "127.0.0.1:080"), wantErr: "--tracker"},
		{name: "seed_listen_tracker_mismatch", args: base("-mode", "seed", "-listen", "127.0.0.1", "-tracker", "192.168.1.10:8080"), wantErr: "match"},
		{name: "seed_rfc1918_mismatch", args: base("-mode", "seed", "-listen", "192.168.1.10", "-tracker", "192.168.1.11:8080"), wantErr: "match"},

		{name: "fetch_missing_tracker", args: base("-mode", "fetch"), wantErr: "--tracker"},
		{name: "fetch_tracker_no_port_loopback", args: base("-mode", "fetch", "-tracker", "127.0.0.1"), wantErr: "--tracker"},
		{name: "fetch_tracker_no_port_private", args: base("-mode", "fetch", "-tracker", "192.168.1.10"), wantErr: "--tracker"},
		{name: "fetch_tracker_zero_port", args: base("-mode", "fetch", "-tracker", "127.0.0.1:0"), wantErr: "--tracker"},
		{name: "fetch_tracker_url", args: base("-mode", "fetch", "-tracker", "http://127.0.0.1:8080/announce"), wantErr: "--tracker"},
		{name: "fetch_tracker_hostname", args: base("-mode", "fetch", "-tracker", "localhost:8080"), wantErr: "--tracker"},
		{name: "fetch_tracker_external_host", args: base("-mode", "fetch", "-tracker", "tracker.opentrackr.org:1337"), wantErr: "--tracker"},
		{name: "fetch_tracker_public_ip", args: base("-mode", "fetch", "-tracker", "203.0.113.10:6969"), wantErr: "--tracker"},
		{name: "fetch_tracker_wildcard", args: base("-mode", "fetch", "-tracker", "0.0.0.0:8080"), wantErr: "--tracker"},
		{name: "fetch_tracker_other_loopback", args: base("-mode", "fetch", "-tracker", "127.0.0.2:8080"), wantErr: "--tracker"},
		{name: "fetch_tracker_link_local", args: base("-mode", "fetch", "-tracker", "169.254.1.1:8080"), wantErr: "--tracker"},
		{name: "fetch_tracker_cgnat", args: base("-mode", "fetch", "-tracker", "100.64.0.1:8080"), wantErr: "--tracker"},
		{name: "fetch_tracker_ipv6", args: base("-mode", "fetch", "-tracker", "[::1]:8080"), wantErr: "--tracker"},
		{name: "fetch_scope_mismatch", args: base("-mode", "fetch", "-listen", "192.168.1.11", "-tracker", "127.0.0.1:8080"), wantErr: "scope"},

		{name: "dht_public_hostname", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "router.bittorrent.com:6881"), wantErr: "--dht"},
		{name: "dht_localhost", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "localhost:6881"), wantErr: "--dht"},
		{name: "dht_public_ip", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "8.8.8.8:6881"), wantErr: "--dht"},
		{name: "dht_no_port", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "127.0.0.1"), wantErr: "--dht"},
		{name: "dht_zero_port", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "127.0.0.1:0"), wantErr: "--dht"},
		{name: "dht_wildcard", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "0.0.0.0:6881"), wantErr: "--dht"},
		{name: "dht_link_local", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "169.254.1.1:6881"), wantErr: "--dht"},
		{name: "dht_cgnat", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "100.64.0.1:6881"), wantErr: "--dht"},
		{name: "dht_ipv6", args: base("-mode", "fetch", "-tracker", "127.0.0.1:8080", "-dht", "[::1]:6881"), wantErr: "--dht"},
		{name: "dht_scope_mismatch_lo_to_lan", args: base("-mode", "fetch", "-tracker", "192.168.1.10:8080", "-dht", "192.168.1.10:6881"), wantErr: "scope"},
		{name: "dht_scope_mismatch_lan_to_lo", args: base("-mode", "seed", "-listen", "192.168.1.10", "-dht", "127.0.0.1:6881"), wantErr: "scope"},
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
			if errBuf.Len() == 0 {
				t.Fatal("expected error message on stderr")
			}
			if tc.wantErr != "" && !strings.Contains(errBuf.String(), tc.wantErr) {
				t.Fatalf("stderr %q does not contain %q", errBuf.String(), tc.wantErr)
			}
		})
	}

	items, err := os.ReadDir(validDir)
	if err != nil || len(items) != 0 {
		t.Fatalf("expected untouched cache dir, got %v (err=%v)", items, err)
	}
}

func TestPairResolveAndMetadata(t *testing.T) {
	seedCfg, err := resolvePair(pairOpts{mode: "seed", listen: "127.0.0.1", timeout: 30 * time.Second})
	if err != nil || seedCfg.pol.private || seedCfg.listen != "127.0.0.1" || seedCfg.trackerAddr != "127.0.0.1:0" || seedCfg.dht != nil {
		t.Fatalf("unexpected default seed config: %+v err=%v", seedCfg, err)
	}
	lanSeed, err := resolvePair(pairOpts{mode: "seed", listen: "127.0.0.1", tracker: "192.168.10.5", timeout: 30 * time.Second})
	if err != nil || !lanSeed.pol.private || lanSeed.listen != "192.168.10.5" || lanSeed.trackerAddr != "192.168.10.5:0" {
		t.Fatalf("unexpected LAN seed config: %+v err=%v", lanSeed, err)
	}
	lanFetch, err := resolvePair(pairOpts{mode: "fetch", listen: "172.16.0.3", listenSet: true, tracker: "172.16.0.2:9000", dht: "172.16.0.2:6881", timeout: 30 * time.Second})
	if err != nil || !lanFetch.pol.private || len(lanFetch.dht) != 1 || lanFetch.trackerAddr != "172.16.0.2:9000" {
		t.Fatalf("unexpected LAN fetch config: %+v err=%v", lanFetch, err)
	}
	mi, _, err := fixture("")
	if err != nil || mi == nil || len(mi.InfoBytes) == 0 {
		t.Fatalf("fixture metadata only failed: %v", err)
	}
}

func TestPairLoopback(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	root := t.TempDir()
	seedCfg, err := resolvePair(pairOpts{mode: "seed", cacheDir: root, listen: "127.0.0.1", timeout: 90 * time.Second})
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

	fetchCfg, err := resolvePair(pairOpts{mode: "fetch", cacheDir: root, listen: "127.0.0.1", tracker: trackerAddr, timeout: 60 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	var fetchOut bytes.Buffer
	if err := runPair(context.Background(), fetchCfg, &fetchOut); err != nil {
		t.Fatalf("fetch failed: %v\nstdout:\n%s", err, fetchOut.String())
	}
	if !strings.Contains(fetchOut.String(), "PASS fetch ") || !strings.Contains(fetchOut.String(), "sources=Tr:") {
		t.Fatalf("unexpected fetch output:\n%s", fetchOut.String())
	}

	stopSeed()
	if err := <-seedErr; err != nil {
		t.Fatalf("seed exit: %v", err)
	}
	items, err := os.ReadDir(root)
	if err != nil || len(items) != 0 {
		t.Fatalf("expected clean cacheRoot, got %v (err=%v)", items, err)
	}
}
