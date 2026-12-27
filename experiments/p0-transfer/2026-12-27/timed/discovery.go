package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anacrolix/dht/v2"
	"github.com/anacrolix/dht/v2/krpc"
	peer_store "github.com/anacrolix/dht/v2/peer-store"
	"github.com/anacrolix/torrent"
	"github.com/anacrolix/torrent/metainfo"
)

const (
	maxStoredPeers   = 256
	pairSetupTimeout = 30 * time.Second
)

// isolatedPeerStore implements peer_store.Interface for the embedded isolated DHT bootstrap node,
// enforcing localOnly policy, the single fixture infohash, and a 256-peer cap while avoiding
// peer_store.InMemory's 4-byte IPv4 key truncation bug.
type isolatedPeerStore struct {
	pol   localOnly
	hash  peer_store.InfoHash
	mu    sync.Mutex
	peers map[netip.AddrPort]struct{}
}

func newIsolatedPeerStore(pol localOnly, hash metainfo.Hash) *isolatedPeerStore {
	return &isolatedPeerStore{
		pol:   pol,
		hash:  peer_store.InfoHash(hash),
		peers: make(map[netip.AddrPort]struct{}),
	}
}

func (s *isolatedPeerStore) AddPeer(ih peer_store.InfoHash, addr krpc.NodeAddr) {
	if ih != s.hash || addr.Port <= 0 || addr.Port > 65535 {
		return
	}
	ip4 := addr.IP.To4()
	if ip4 == nil || !s.pol.allowed(ip4) {
		return
	}
	var raw [4]byte
	copy(raw[:], ip4)
	ap := netip.AddrPortFrom(netip.AddrFrom4(raw), uint16(addr.Port))
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.peers[ap]; !ok && len(s.peers) >= maxStoredPeers {
		return
	}
	s.peers[ap] = struct{}{}
}

func (s *isolatedPeerStore) GetPeers(ih peer_store.InfoHash) []krpc.NodeAddr {
	if ih != s.hash {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]krpc.NodeAddr, 0, len(s.peers))
	for ap := range s.peers {
		a4 := ap.Addr().As4()
		ip := make(net.IP, net.IPv4len)
		copy(ip, a4[:])
		out = append(out, krpc.NodeAddr{IP: ip, Port: int(ap.Port())})
	}
	return out
}

func (s *isolatedPeerStore) has(ap netip.AddrPort) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.peers[ap]
	return ok
}

func awaitDHTReady(ctx context.Context, cl *torrent.Client, boot *net.UDPAddr) (torrent.DhtServer, error) {
	ds := cl.DhtServers()
	if len(ds) == 0 {
		return nil, errors.New("missing client DHT server")
	}
	ds[0].Ping(boot)
	tick := time.NewTicker(20 * time.Millisecond)
	defer tick.Stop()
	ticks := 0
	for {
		if st, ok := ds[0].Stats().(dht.ServerStats); ok && st.GoodNodes > 0 {
			return ds[0], nil
		}
		select {
		case <-tick.C:
			ticks++
			if ticks%12 == 0 {
				ds[0].Ping(boot)
			}
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

func drainDHTAnnounce(ctx context.Context, ann torrent.DhtAnnounce) error {
	defer ann.Close()
	attemptCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	ch := ann.Peers()
	for {
		select {
		case _, ok := <-ch:
			if !ok {
				return nil
			}
		case <-attemptCtx.Done():
			return ctx.Err()
		}
	}
}

func announceSeedDHT(ctx context.Context, sds torrent.DhtServer, hash metainfo.Hash, port int, store *isolatedPeerStore, seedAP netip.AddrPort) error {
	for !store.has(seedAP) {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("seed DHT announce timed out (stats=%+v): %w", sds.Stats(), err)
		}
		ann, err := sds.Announce(hash, port, false)
		if err != nil {
			return err
		}
		if err := drainDHTAnnounce(ctx, ann); err != nil {
			return fmt.Errorf("seed DHT announce timed out (stats=%+v): %w", sds.Stats(), err)
		}
		wait := time.NewTimer(500 * time.Millisecond)
		poll := time.NewTicker(20 * time.Millisecond)
		waiting := true
		for !store.has(seedAP) && waiting {
			select {
			case <-poll.C:
			case <-wait.C:
				waiting = false
			case <-ctx.Done():
				poll.Stop()
				wait.Stop()
				return fmt.Errorf("seed DHT announce timed out (stats=%+v): %w", sds.Stats(), ctx.Err())
			}
		}
		poll.Stop()
		wait.Stop()
	}
	return nil
}

func dhtUsefulBytes(ev *evidence) int64 {
	ev.mu.Lock()
	defer ev.mu.Unlock()
	return ev.bytes[torrent.PeerSourceDhtGetPeers] + ev.bytes[torrent.PeerSourceDhtAnnouncePeer]
}

func runSeedDHT(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
	root, err := cacheRoot(cfg.cacheDir)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(root, "yuki-seed-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	src := filepath.Join(tmp, "seed")
	mi, _, err := fixture(src)
	if err != nil {
		return err
	}
	if mi.Announce != "" || len(mi.AnnounceList) != 0 {
		return fmt.Errorf("expected trackerless metainfo, got announce=%q list=%v", mi.Announce, mi.AnnounceList)
	}
	hash := mi.HashInfoBytes()

	listenAddr, err := netip.ParseAddr(cfg.listen)
	if err != nil {
		return err
	}
	pc, err := net.ListenPacket("udp4", net.JoinHostPort(cfg.listen, "0"))
	if err != nil {
		return err
	}
	defer pc.Close()

	store := newIsolatedPeerStore(cfg.pol, hash)
	sc := dht.NewDefaultServerConfig()
	sc.Conn = pc
	sc.NoSecurity = true
	sc.IPBlocklist = cfg.pol
	sc.PeerStore = store
	sc.StartingNodes = func() ([]dht.Addr, error) { return nil, nil }
	boot, err := dht.NewServer(sc)
	if err != nil {
		return err
	}
	defer boot.Close()

	ap, err := netip.ParseAddrPort(boot.Addr().String())
	if err != nil || ap.Addr() != listenAddr || ap.Port() == 0 {
		return fmt.Errorf("unexpected bootstrap DHT addr %q: %v", boot.Addr().String(), err)
	}
	bootUDP := net.UDPAddrFromAddrPort(ap)
	bootNodes := []dht.Addr{dht.NewAddr(bootUDP)}

	logf := printer(stdout)
	ev := newEvidence(logf)
	seed, err := newClient(src, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		dht:    bootNodes,
		pex:    false,
		dial:   false,
		cb:     ev.callbacks(),
	})
	if err != nil {
		return err
	}
	defer seed.Close()

	port := seed.LocalPort()
	if port <= 0 || port > 65535 {
		return fmt.Errorf("invalid seed local port %d", port)
	}
	seedAP := netip.AddrPortFrom(listenAddr, uint16(port))

	setupCtx, cancelSetup := context.WithTimeout(ctx, pairSetupTimeout)
	defer cancelSetup()

	sds, err := awaitDHTReady(setupCtx, seed, bootUDP)
	if err != nil {
		return fmt.Errorf("seed DHT ready: %w", err)
	}
	if _, err := addSeed(setupCtx, seed, mi); err != nil {
		return err
	}
	if err := announceSeedDHT(setupCtx, sds, hash, port, store, seedAP); err != nil {
		return err
	}
	if !store.has(seedAP) || len(boot.PeerStore().GetPeers(peer_store.InfoHash(hash))) == 0 {
		return errors.New("seed missing from isolated DHT peer store")
	}

	logf("READY bootstrap=%s discovery=dht peer=%s dht=%s infohash=%s", bootUDP.String(), seedAP.String(), sds.Addr().String(), hash.HexString())

	<-ctx.Done()
	return nil
}

func runFetchDHT(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
	start := time.Now()
	root, err := cacheRoot(cfg.cacheDir)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(root, "yuki-fetch-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	dst := filepath.Join(tmp, "fetch")
	if err := os.MkdirAll(dst, 0700); err != nil {
		return err
	}
	mi, _, err := fixture("")
	if err != nil {
		return err
	}
	if mi.Announce != "" || len(mi.AnnounceList) != 0 {
		return fmt.Errorf("expected trackerless metainfo, got announce=%q list=%v", mi.Announce, mi.AnnounceList)
	}

	logf := printer(stdout)
	ev := newEvidence(logf)
	fetch, err := newClient(dst, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		dht:    cfg.dht,
		pex:    false,
		dial:   true,
		cb:     ev.callbacks(),
	})
	if err != nil {
		return err
	}
	defer fetch.Close()

	if _, err := awaitDHTReady(ctx, fetch, cfg.dhtUDP); err != nil {
		return fmt.Errorf("fetch DHT ready: %w", err)
	}
	ft, err := fetch.AddTorrent(mi)
	if err != nil {
		return err
	}
	res, err := verifyTarget(ctx, ft, filepath.Join(dst, "probe"), ev, func() bool {
		return dhtUsefulBytes(ev) == targetSize &&
			ev.found(nil, true, torrent.PeerSourceDhtGetPeers, torrent.PeerSourceDhtAnnouncePeer)
	})
	if err != nil {
		return err
	}
	tm, err := ev.timing(start, time.Now())
	if err != nil {
		return err
	}
	logf("PASS fetch discovery=dht tracker=off dht=%s %s %s", cfg.dhtLabel, res, tm.format(mi.HashInfoBytes().HexString()))
	return nil
}

func evHasPeer(ev *evidence, addr string) bool {
	ev.mu.Lock()
	defer ev.mu.Unlock()
	return slices.ContainsFunc(ev.conns, func(c [2]string) bool { return c[0] == addr })
}

func pexUsefulAndIsolated(ev *evidence) bool {
	ev.mu.Lock()
	defer ev.mu.Unlock()
	if ev.bytes[torrent.PeerSourcePex] != targetSize || len(ev.bytes) != 1 {
		return false
	}
	var trackerPeers []string
	for _, c := range ev.conns {
		if torrent.PeerSource(c[1]) == torrent.PeerSourceTracker {
			trackerPeers = append(trackerPeers, c[0])
		}
	}
	if len(trackerPeers) == 0 {
		return false
	}
	for _, c := range ev.conns {
		if torrent.PeerSource(c[1]) == torrent.PeerSourcePex && !slices.Contains(trackerPeers, c[0]) {
			return true
		}
	}
	return false
}

func guardTracker(next http.Handler, allowOnly, deny []string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host, _, _ := net.SplitHostPort(r.RemoteAddr)
		ip := net.ParseIP(host).To4()
		port, err := strconv.Atoi(r.URL.Query().Get("port"))
		if ip == nil || err != nil || port < 1 || port > 65535 {
			http.Error(w, "invalid announce", http.StatusBadRequest)
			return
		}
		peer := net.JoinHostPort(ip.String(), strconv.Itoa(port))
		if (len(allowOnly) > 0 && !slices.Contains(allowOnly, peer)) || slices.Contains(deny, peer) {
			http.Error(w, "tracker isolation policy", http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func checkZeroBridge(bt *torrent.Torrent, ev *evidence) error {
	if got := bt.Files()[0].BytesCompleted(); got != 0 {
		return fmt.Errorf("bridge target.bin completed %d bytes, want 0", got)
	}
	st := bt.Stats()
	if r, w := st.BytesReadData.Int64(), st.BytesWrittenData.Int64(); r != 0 || w != 0 {
		return fmt.Errorf("bridge data transfer read=%d written=%d, want 0/0", r, w)
	}
	if useful, src := ev.summary(); useful != 0 {
		return fmt.Errorf("bridge received %d useful bytes [%s], want 0", useful, src)
	}
	return nil
}

func runSeedPEX(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
	root, err := cacheRoot(cfg.cacheDir)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(root, "yuki-seed-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	seedDir := filepath.Join(tmp, "seed")
	bridgeDir := filepath.Join(tmp, "bridge")
	mi, _, err := fixture(seedDir)
	if err != nil {
		return err
	}
	hash := mi.HashInfoBytes()

	logf := printer(stdout)
	seedEv := newEvidence(logf)
	seed, err := newClient(seedDir, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		pex:    true,
		dial:   false,
		cb:     seedEv.callbacks(),
	})
	if err != nil {
		return err
	}
	defer seed.Close()

	bridgeEv := newEvidence(logf)
	bridge, err := newClient(bridgeDir, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		pex:    true,
		dial:   true,
		cb:     bridgeEv.callbacks(),
	})
	if err != nil {
		return err
	}
	defer bridge.Close()

	if len(seed.DhtServers()) != 0 || len(bridge.DhtServers()) != 0 {
		return errors.New("expected DHT disabled in PEX mode")
	}
	seedPort, bridgePort := seed.LocalPort(), bridge.LocalPort()
	if seedPort <= 0 || seedPort > 65535 || bridgePort <= 0 || bridgePort > 65535 {
		return fmt.Errorf("invalid local ports seed=%d bridge=%d", seedPort, bridgePort)
	}
	seedAddr := net.JoinHostPort(cfg.listen, strconv.Itoa(seedPort))
	bridgeAddr := net.JoinHostPort(cfg.listen, strconv.Itoa(bridgePort))

	// Tracker 1 bootstraps seed <-> bridge only.
	lnSB, err := net.Listen("tcp4", net.JoinHostPort(cfg.listen, "0"))
	if err != nil {
		return err
	}
	trSB := newTracker(cfg.pol, hash, seedAddr, logf)
	srvSB := &http.Server{
		Handler:           guardTracker(trSB, []string{seedAddr, bridgeAddr}, nil),
		ReadHeaderTimeout: 3 * time.Second,
		WriteTimeout:      3 * time.Second,
	}
	defer srvSB.Close()
	go srvSB.Serve(lnSB)
	urlSB := "http://" + lnSB.Addr().String() + "/announce"

	// Tracker 2 bootstraps bridge <-> fetch only; seed never announces here.
	lnFB, err := net.Listen("tcp4", net.JoinHostPort(cfg.listen, "0"))
	if err != nil {
		return err
	}
	trFB := newTracker(cfg.pol, hash, bridgeAddr, logf)
	srvFB := &http.Server{
		Handler:           guardTracker(trFB, nil, []string{seedAddr}),
		ReadHeaderTimeout: 3 * time.Second,
		WriteTimeout:      3 * time.Second,
	}
	defer srvFB.Close()
	go srvFB.Serve(lnFB)
	urlFB := "http://" + lnFB.Addr().String() + "/announce"

	setupCtx, cancelSetup := context.WithTimeout(ctx, pairSetupTimeout)
	defer cancelSetup()

	miSeed := *mi
	miSeed.Announce = urlSB
	if _, err := addSeed(setupCtx, seed, &miSeed); err != nil {
		return err
	}
	select {
	case <-trSB.ready:
	case <-setupCtx.Done():
		return fmt.Errorf("seed announce: %w", setupCtx.Err())
	}

	unusedData, err := os.ReadFile(filepath.Join(seedDir, "probe", "unused.bin"))
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(bridgeDir, "probe"), 0700); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(bridgeDir, "probe", "unused.bin"), unusedData, 0600); err != nil {
		return err
	}
	bt, _ := bridge.AddTorrentInfoHash(hash)
	bt.DisallowDataDownload()
	bt.AddTrackers([][]string{{urlSB}})

	select {
	case <-bt.GotInfo():
	case <-setupCtx.Done():
		return fmt.Errorf("bridge metadata from seed (%s): %w", seedAddr, setupCtx.Err())
	}
	if err := bt.VerifyDataContext(setupCtx); err != nil {
		return err
	}
	tick := time.NewTicker(50 * time.Millisecond)
	for !evHasPeer(bridgeEv, seedAddr) {
		select {
		case <-setupCtx.Done():
			tick.Stop()
			return fmt.Errorf("bridge did not connect to seed (%s): %w", seedAddr, setupCtx.Err())
		case <-tick.C:
		}
	}
	tick.Stop()

	bt.AddTrackers([][]string{{urlFB}})
	select {
	case <-trFB.ready:
	case <-setupCtx.Done():
		return fmt.Errorf("bridge announce: %w", setupCtx.Err())
	}
	if err := checkZeroBridge(bt, bridgeEv); err != nil {
		return err
	}

	logf("READY tracker=%s discovery=pex bridge=%s peer=%s dht=off infohash=%s", lnFB.Addr().String(), bridgeAddr, seedAddr, hash.HexString())

	<-ctx.Done()

	if err := checkZeroBridge(bt, bridgeEv); err != nil {
		return err
	}
	trFB.Lock()
	_, seedOnFB := trFB.peers[seedAddr]
	trFB.Unlock()
	if seedOnFB {
		return errors.New("tracker isolation violated: seed present on bridge-only tracker")
	}
	return nil
}

func runFetchPEX(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
	start := time.Now()
	root, err := cacheRoot(cfg.cacheDir)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(root, "yuki-fetch-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	dst := filepath.Join(tmp, "fetch")
	if err := os.MkdirAll(dst, 0700); err != nil {
		return err
	}
	mi, _, err := fixture("")
	if err != nil {
		return err
	}
	mi.Announce = "http://" + cfg.trackerAddr + "/announce"

	logf := printer(stdout)
	ev := newEvidence(logf)
	cb := ev.callbacks()
	var nonPexBytes atomic.Int64
	cb.ReceivedUsefulData = append(cb.ReceivedUsefulData, func(evData torrent.ReceivedUsefulDataEvent) {
		pc, ok := evData.Source.TryAsPeerConn()
		if !ok || pc.Discovery != torrent.PeerSourcePex {
			nonPexBytes.Add(int64(len(evData.Message.Piece)))
		}
	})
	fetch, err := newClient(dst, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		pex:    true,
		dial:   true,
		cb:     cb,
	})
	if err != nil {
		return err
	}
	defer fetch.Close()

	if len(fetch.DhtServers()) != 0 {
		return errors.New("expected DHT disabled in PEX mode")
	}
	ft, err := fetch.AddTorrent(mi)
	if err != nil {
		return err
	}

	res, err := verifyTarget(ctx, ft, filepath.Join(dst, "probe"), ev, func() bool {
		return nonPexBytes.Load() == 0 && pexUsefulAndIsolated(ev)
	})
	if err != nil {
		return err
	}
	if got := nonPexBytes.Load(); got != 0 {
		return fmt.Errorf("fetcher received %d useful bytes not from PEX", got)
	}
	wantSrc := string(torrent.PeerSourcePex) + ":" + strconv.Itoa(targetSize)
	if total, src := ev.summary(); total != targetSize || src != wantSrc {
		return fmt.Errorf("unexpected fetch useful summary: total=%d sources=%q, want %s", total, src, wantSrc)
	}
	tm, err := ev.timing(start, time.Now())
	if err != nil {
		return err
	}
	logf("PASS fetch discovery=pex tracker=%s dht=off %s %s", cfg.trackerAddr, res, tm.format(mi.HashInfoBytes().HexString()))
	return nil
}
