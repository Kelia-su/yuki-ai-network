// P0.0 offline admission probe. One fixed deterministic fixture, 127.0.0.1 by default, private
// IPv4 only on explicit opt-in. No external torrents, endpoints, bootstrap nodes or private data.
package main

import (
	"bytes"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anacrolix/dht/v2"
	"github.com/anacrolix/torrent"
	"github.com/anacrolix/torrent/bencode"
	"github.com/anacrolix/torrent/iplist"
	"github.com/anacrolix/torrent/metainfo"
	"github.com/anacrolix/torrent/storage"
)

const (
	piece        = 1 << 20
	targetSize   = 64 * piece
	unusedPiece  = 64 // index of the single 1 MiB piece of unused.bin
	targetSHA256 = "355cff2b05f48202f37d7c32f380927a67526783f44b30ae40c76621e13ab956"
)

// localOnly is the single address policy for peers, trackers and DHT packets: 127.0.0.1 always,
// RFC 1918 IPv4 only when private is set. IPv6, public, link-local and multicast are refused.
type localOnly struct{ private bool }

func (localOnly) NumRanges() int { return 2 }

func (p localOnly) allowed(ip net.IP) bool {
	ip4 := ip.To4()
	return ip4 != nil && (ip4.Equal(net.IPv4(127, 0, 0, 1)) || p.private && ip4.IsPrivate())
}

func (p localOnly) Lookup(ip net.IP) (iplist.Range, bool) {
	return iplist.Range{Description: "yuki isolation"}, !p.allowed(ip)
}

// dial is used for every HTTP request the client makes (trackers); hostnames are never resolved.
func (p localOnly) dial(ctx context.Context, _, addr string) (net.Conn, error) {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, err
	}
	if ip := net.ParseIP(host); ip == nil || !p.allowed(ip) {
		return nil, fmt.Errorf("dial %s refused by isolation policy", addr)
	}
	var d net.Dialer
	return d.DialContext(ctx, "tcp4", addr)
}

type netOpts struct {
	pol    localOnly
	listen string     // IPv4 literal
	dht    []dht.Addr // nil disables DHT; otherwise the only starting nodes
	pex    bool
	dial   bool // make outgoing peer connections (seeds only accept)
	cb     torrent.Callbacks
}

func newClient(dir string, o netOpts) (*torrent.Client, error) {
	cfg := torrent.NewDefaultClientConfig()
	cfg.SetListenAddr(net.JoinHostPort(o.listen, "0"))
	cfg.DataDir = dir
	cfg.DefaultStorage = storage.NewFileOpts(storage.NewFileClientOpts{ClientBaseDir: dir, PieceCompletion: storage.NewMapPieceCompletion()})
	cfg.Seed = true
	nodes := o.dht
	starting := func() ([]dht.Addr, error) { return nodes, nil } // never the global bootstrap list
	cfg.NoDHT = nodes == nil
	cfg.DhtStartingNodes = func(string) dht.StartingNodesGetter { return starting }
	cfg.ConfigureAnacrolixDhtServer = func(c *dht.ServerConfig) {
		c.StartingNodes, c.NoSecurity, c.IPBlocklist = starting, true, o.pol
	}
	cfg.PeriodicallyAnnounceTorrentsToDht = nodes != nil
	cfg.DisablePEX = !o.pex
	cfg.DialForPeerConns = o.dial
	cfg.DisableIPv6 = true
	cfg.DisableUTP = true
	cfg.DisableWebtorrent = true
	cfg.DisableWebseeds = true
	cfg.NoDefaultPortForwarding = true
	cfg.LocalServiceDiscovery = nil
	cfg.DropMutuallyCompletePeers = false
	cfg.IPBlocklist = o.pol
	cfg.HTTPProxy = func(*http.Request) (*url.URL, error) { return nil, nil } // ignore proxy env
	cfg.HTTPDialContext = o.pol.dial
	cfg.TrackerDialContext = o.pol.dial
	cfg.TrackerListenPacket = func(string, string) (net.PacketConn, error) { return nil, errors.New("udp trackers disabled") }
	cfg.FailedAnnounceMinInterval, cfg.FailedAnnounceMaxInterval = 2*time.Second, 10*time.Second
	cfg.Callbacks = o.cb
	return torrent.NewClient(cfg)
}

// tracker is a closed HTTP tracker for exactly one infohash. It records announcers by their real
// source IP (policy checked) and returns the other live announcers.
type tracker struct {
	sync.Mutex
	hash  string
	pol   localOnly
	seed  string // ip:port of the local seed client
	once  sync.Once
	ready chan struct{}
	peers map[string]time.Time
	logf  func(string, ...any)
}

func newTracker(pol localOnly, hash metainfo.Hash, seed string, logf func(string, ...any)) *tracker {
	return &tracker{hash: string(hash[:]), pol: pol, seed: seed, ready: make(chan struct{}), peers: map[string]time.Time{}, logf: logf}
}

func (t *tracker) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	port, err := strconv.Atoi(q.Get("port"))
	host, _, _ := net.SplitHostPort(r.RemoteAddr)
	ip := net.ParseIP(host).To4()
	if r.URL.Path != "/announce" || err != nil || port < 1 || port > 65535 || q.Get("info_hash") != t.hash || ip == nil || !t.pol.allowed(ip) {
		http.Error(w, "invalid announce", http.StatusBadRequest)
		return
	}
	key := net.JoinHostPort(ip.String(), strconv.Itoa(port))
	t.Lock()
	now := time.Now()
	_, known := t.peers[key]
	if q.Get("event") == "stopped" {
		delete(t.peers, key)
	} else if known || len(t.peers) < 256 {
		t.peers[key] = now
	}
	var peers []byte
	for k, seen := range t.peers {
		if k == key || now.Sub(seen) > 2*time.Minute || len(peers) >= 50*6 {
			continue
		}
		ap := netip.MustParseAddrPort(k)
		a4 := ap.Addr().As4()
		peers = binary.BigEndian.AppendUint16(append(peers, a4[:]...), ap.Port())
	}
	t.Unlock()
	if key == t.seed {
		t.once.Do(func() { close(t.ready) })
	}
	if !known && t.logf != nil {
		t.logf("EVIDENCE tracker announce peer=%s event=%q returned=%d", key, q.Get("event"), len(peers)/6)
	}
	data, _ := bencode.Marshal(map[string]any{"interval": 5, "peers": string(peers)})
	w.Write(data)
}

// fixture builds the fixed info dict: probe/target.bin (64 x 1 MiB, piece j filled with byte j+1)
// and probe/unused.bin (1 MiB of byte 65). With dir != "" the data is also written there. The
// target SHA-256 is always checked against the pinned constant.
func fixture(dir string) (*metainfo.MetaInfo, []byte, error) {
	info := metainfo.Info{Name: "probe", PieceLength: piece}
	root := filepath.Join(dir, info.Name)
	if dir != "" {
		if err := os.MkdirAll(root, 0700); err != nil {
			return nil, nil, err
		}
	}
	h := sha256.New()
	for i, name := range []string{"target.bin", "unused.bin"} {
		count := []int{64, 1}[i]
		info.Files = append(info.Files, metainfo.FileInfo{Path: []string{name}, Length: int64(count * piece)})
		var f *os.File
		if dir != "" {
			var err error
			if f, err = os.Create(filepath.Join(root, name)); err != nil {
				return nil, nil, err
			}
		}
		for j := 0; j < count; j++ {
			block := bytes.Repeat([]byte{byte(j + 1 + i*64)}, piece)
			if f != nil {
				if _, err := f.Write(block); err != nil {
					f.Close()
					return nil, nil, err
				}
			}
			if i == 0 {
				h.Write(block)
			}
			sum := sha1.Sum(block) // BEP 3 piece identifier; final file checked independently.
			info.Pieces = append(info.Pieces, sum[:]...)
		}
		if f != nil {
			if err := f.Close(); err != nil {
				return nil, nil, err
			}
		}
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != targetSHA256 {
		return nil, nil, fmt.Errorf("fixture generator drift: sha256 %s", got)
	}
	raw, err := bencode.Marshal(info)
	return &metainfo.MetaInfo{InfoBytes: raw}, h.Sum(nil), err
}

// cacheRoot accepts only an existing, absolute, non-redirected local directory.
func cacheRoot(dir string) (string, error) {
	if dir == "" || !filepath.IsAbs(dir) {
		return "", errors.New("absolute --cache-dir required")
	}
	if runtime.GOOS == "windows" && len(filepath.VolumeName(dir)) != 2 {
		return "", errors.New("--cache-dir must be on a local drive letter, not a UNC/device path")
	}
	resolved, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return "", err
	}
	if filepath.Clean(dir) != resolved {
		return "", errors.New("redirected cache directory")
	}
	if st, err := os.Stat(resolved); err != nil || !st.IsDir() {
		return "", errors.New("--cache-dir must be an existing directory")
	}
	return resolved, nil
}

func addSeed(ctx context.Context, cl *torrent.Client, mi *metainfo.MetaInfo) (*torrent.Torrent, error) {
	st, err := cl.AddTorrent(mi)
	if err != nil {
		return nil, err
	}
	st.DisallowDataDownload()
	if err = st.VerifyDataContext(ctx); err != nil {
		return nil, err
	}
	if n := st.BytesMissing(); n != 0 {
		return nil, fmt.Errorf("seed fixture failed verification: %d bytes missing", n)
	}
	return st, nil
}

func printer(w io.Writer) func(string, ...any) {
	var mu sync.Mutex
	return func(f string, a ...any) {
		mu.Lock()
		defer mu.Unlock()
		fmt.Fprintf(w, f+"\n", a...)
	}
}

const targetMiB = float64(targetSize) / float64(piece)

type fetchTiming struct {
	discoverySeconds float64
	transferSeconds  float64
	elapsedSeconds   float64
	throughputMiBS   float64
	transferMiBS     float64
}

func (ft fetchTiming) format(infohash string) string {
	return fmt.Sprintf(
		"discovery_seconds=%.6f transfer_seconds=%.6f elapsed_seconds=%.6f throughput_mib_s=%.6f transfer_mib_s=%.6f infohash=%s",
		ft.discoverySeconds,
		ft.transferSeconds,
		ft.elapsedSeconds,
		ft.throughputMiBS,
		ft.transferMiBS,
		infohash,
	)
}

// evidence records what the library actually did: established connections with their discovery
// source, useful payload bytes per source, and first/last useful data callback timestamps.
type evidence struct {
	logf        func(string, ...any)
	mu          sync.Mutex
	conns       [][2]string // remote addr, source
	bytes       map[torrent.PeerSource]int64
	hasUseful   bool
	firstUseful time.Time
	lastUseful  time.Time
}

func newEvidence(logf func(string, ...any)) *evidence {
	return &evidence{logf: logf, bytes: map[torrent.PeerSource]int64{}}
}

func (e *evidence) recordUseful(src torrent.PeerSource, n int64, at time.Time) {
	e.mu.Lock()
	if !e.hasUseful || at.Before(e.firstUseful) {
		e.firstUseful = at
	}
	if !e.hasUseful || at.After(e.lastUseful) {
		e.lastUseful = at
	}
	e.hasUseful = true
	e.bytes[src] += n
	e.mu.Unlock()
}

func (e *evidence) timing(start, end time.Time) (fetchTiming, error) {
	e.mu.Lock()
	hasUseful := e.hasUseful
	first := e.firstUseful
	last := e.lastUseful
	e.mu.Unlock()
	if !hasUseful {
		return fetchTiming{}, errors.New("missing useful data callback")
	}
	discovery := first.Sub(start).Seconds()
	transfer := last.Sub(first).Seconds()
	elapsed := end.Sub(start).Seconds()
	if discovery < 0 || transfer < 0 || elapsed < 0 {
		return fetchTiming{}, fmt.Errorf("non-monotonic timing: discovery=%.6f transfer=%.6f elapsed=%.6f", discovery, transfer, elapsed)
	}
	var throughputMiBS, transferMiBS float64
	if elapsed > 0 {
		throughputMiBS = targetMiB / elapsed
	}
	if transfer > 0 {
		transferMiBS = targetMiB / transfer
	}
	return fetchTiming{
		discoverySeconds: discovery,
		transferSeconds:  transfer,
		elapsedSeconds:   elapsed,
		throughputMiBS:   throughputMiBS,
		transferMiBS:     transferMiBS,
	}, nil
}

func (e *evidence) callbacks() torrent.Callbacks {
	return torrent.Callbacks{
		// After all handshakes and self-connection rejection, so these are real peers.
		PeerConnAdded: []func(*torrent.PeerConn){func(pc *torrent.PeerConn) {
			c := [2]string{pc.RemoteAddr.String(), string(pc.Discovery)}
			e.mu.Lock()
			e.conns = append(e.conns, c)
			e.mu.Unlock()
			e.logf("EVIDENCE conn peer=%s source=%s", c[0], c[1])
		}},
		ReceivedUsefulData: []func(torrent.ReceivedUsefulDataEvent){func(ev torrent.ReceivedUsefulDataEvent) {
			at := time.Now()
			src := torrent.PeerSource("webseed")
			if pc, ok := ev.Source.TryAsPeerConn(); ok {
				src = pc.Discovery
			}
			e.recordUseful(src, int64(len(ev.Message.Piece)), at)
		}},
	}
}

// found reports an established connection from one of srcs, not to an excluded address, and
// optionally with useful payload received from that source.
func (e *evidence) found(exclude []string, needBytes bool, srcs ...torrent.PeerSource) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, c := range e.conns {
		src := torrent.PeerSource(c[1])
		if slices.Contains(srcs, src) && !slices.Contains(exclude, c[0]) && (!needBytes || e.bytes[src] > 0) {
			return true
		}
	}
	return false
}

func (e *evidence) summary() (total int64, s string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	var parts []string
	for src, n := range e.bytes {
		total += n
		parts = append(parts, fmt.Sprintf("%s:%d", src, n))
	}
	slices.Sort(parts)
	return total, strings.Join(parts, ",")
}

// verifyTarget selects only target.bin, waits for it and the required discovery evidence, then
// verifies target.bin via a context-bound torrent reader with an independent SHA-256 check.
func verifyTarget(ctx context.Context, t *torrent.Torrent, root string, ev *evidence, need func() bool) (string, error) {
	files := t.Files()
	if len(files) != 2 || t.NumPieces() != unusedPiece+1 {
		return "", errors.New("unexpected torrent layout")
	}
	files[0].Download()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	for files[0].BytesCompleted() != targetSize || !need() {
		select {
		case <-ctx.Done():
			_, src := ev.summary()
			return "", fmt.Errorf("target %d/%d bytes, discovery evidence %t, sources [%s]: %w", files[0].BytesCompleted(), targetSize, need(), src, ctx.Err())
		case <-tick.C:
		}
	}
	if n := files[1].BytesCompleted(); n != 0 {
		return "", fmt.Errorf("unselected file has %d completed bytes", n)
	}
	if ps := t.PieceState(unusedPiece); ps.Complete || ps.Partial {
		return "", errors.New("unselected piece was downloaded")
	}
	useful, src := ev.summary()
	if useful != targetSize {
		return "", fmt.Errorf("useful payload %d bytes, want exactly %d [%s]", useful, targetSize, src)
	}
	f := files[0].NewReader()
	f.SetContext(ctx)
	h := sha256.New()
	n, err := io.Copy(h, f)
	closeErr := f.Close()
	if err != nil {
		return "", err
	}
	if closeErr != nil {
		return "", closeErr
	}
	if sum := hex.EncodeToString(h.Sum(nil)); n != targetSize || sum != targetSHA256 {
		return "", fmt.Errorf("integrity mismatch: %d bytes sha256 %s", n, sum)
	}
	unused := "absent"
	for _, name := range []string{"unused.bin", "unused.bin.part"} {
		if data, err := os.ReadFile(filepath.Join(root, name)); err == nil {
			if len(data) > piece || bytes.Count(data, []byte{0}) != len(data) {
				return "", errors.New("unused.bin contains non-zero data")
			}
			unused = fmt.Sprintf("zero(%d)", len(data))
		} else if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
	}
	return fmt.Sprintf("selected=%d unused=%s useful=%d sources=%s sha256=%s", n, unused, useful, src, targetSHA256), nil
}

// run is the single-process self-test: two clients in one process through the closed tracker.
func run(ctx context.Context, dir string) error {
	return runLoopback(ctx, dir, os.Stdout)
}

func runLoopback(ctx context.Context, dir string, stdout io.Writer) error {
	root, err := cacheRoot(dir)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(root, "yuki-probe-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	const lo = "127.0.0.1"
	pol := localOnly{}
	src, dst := filepath.Join(tmp, "seed"), filepath.Join(tmp, "fetch")
	mi, _, err := fixture(src)
	if err != nil {
		return err
	}
	seed, err := newClient(src, netOpts{pol: pol, listen: lo})
	if err != nil {
		return err
	}
	defer seed.Close()
	ln, err := net.Listen("tcp4", lo+":0")
	if err != nil {
		return err
	}
	tr := newTracker(pol, mi.HashInfoBytes(), net.JoinHostPort(lo, strconv.Itoa(seed.LocalPort())), nil)
	srv := &http.Server{Handler: tr, ReadHeaderTimeout: 3 * time.Second, WriteTimeout: 3 * time.Second}
	defer srv.Close()
	go srv.Serve(ln)
	mi.Announce = "http://" + ln.Addr().String() + "/announce"
	if _, err = addSeed(ctx, seed, mi); err != nil {
		return err
	}
	select {
	case <-tr.ready:
	case <-ctx.Done():
		return fmt.Errorf("seed announce: %w", ctx.Err())
	}
	ev := newEvidence(func(string, ...any) {})
	fetch, err := newClient(dst, netOpts{pol: pol, listen: lo, dial: true, cb: ev.callbacks()})
	if err != nil {
		return err
	}
	defer fetch.Close()
	ft, err := fetch.AddTorrent(mi)
	if err != nil {
		return err
	}
	res, err := verifyTarget(ctx, ft, filepath.Join(dst, "probe"), ev, func() bool { return ev.found(nil, true, torrent.PeerSourceTracker) })
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "PASS loopback tracker %s\n", res)
	return nil
}

func cli(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("yuki-p2p", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("cache-dir", "", "absolute existing scratch directory")
	allow := fs.Bool("allow-lan-peers", false, "permit loopback or private RFC1918 operation")
	mode := fs.String("mode", "", "operation mode: empty (self-test), seed, or fetch")
	discovery := fs.String("discovery", "", "optional pair discovery mode: dht or pex")
	listen := fs.String("listen", "127.0.0.1", "listen IPv4 literal (127.0.0.1 or RFC1918)")
	trackerAddr := fs.String("tracker", "", "TCP tracker IP[:port] on seed, IP:port on fetch")
	dhtAddr := fs.String("dht", "", "optional isolated DHT bootstrap IP:port")
	timeout := fs.Duration("timeout", 90*time.Second, "bounded runtime (max 10m)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintf(stderr, "unexpected positional arguments: %v\n", fs.Args())
		return 2
	}
	if !*allow {
		fmt.Fprintln(stderr, "test requires --allow-lan-peers")
		return 2
	}
	if *dir == "" || !filepath.IsAbs(*dir) {
		fmt.Fprintln(stderr, "absolute --cache-dir required")
		return 2
	}
	if *timeout <= 0 || *timeout > maxPairTimeout {
		fmt.Fprintf(stderr, "--timeout must be in (0, %s]\n", maxPairTimeout)
		return 2
	}
	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	if *mode == "" {
		if setFlags["listen"] || setFlags["tracker"] || setFlags["dht"] || setFlags["discovery"] {
			fmt.Fprintln(stderr, "--listen, --tracker, --dht, and --discovery require --mode seed or fetch")
			return 2
		}
		ctx, cancel := context.WithTimeout(context.Background(), *timeout)
		defer cancel()
		if err := runLoopback(ctx, *dir, stdout); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
		return 0
	}
	cfg, err := resolvePair(pairOpts{
		mode:         *mode,
		discovery:    *discovery,
		discoverySet: setFlags["discovery"],
		cacheDir:     *dir,
		listen:       *listen,
		listenSet:    setFlags["listen"],
		tracker:      *trackerAddr,
		dht:          *dhtAddr,
		timeout:      *timeout,
	})
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	sigCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	ctx, cancel := context.WithTimeout(sigCtx, cfg.timeout)
	defer cancel()
	if err := runPair(ctx, cfg, stdout); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}

func main() { os.Exit(cli(os.Args[1:], os.Stdout, os.Stderr)) }
