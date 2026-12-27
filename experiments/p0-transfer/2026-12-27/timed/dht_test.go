package main

import (
	"context"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/anacrolix/dht/v2"
	"github.com/anacrolix/dht/v2/krpc"
	peer_store "github.com/anacrolix/dht/v2/peer-store"
	"github.com/anacrolix/torrent"
)

// localPeerStore implements peer_store.Interface for the isolated 127.0.0.1 bootstrap DHT node,
// avoiding peer_store.InMemory's 4-byte IPv4 key truncation bug while storing only real KRPC
// announce_peer entries accepted by dht.Server.
type localPeerStore struct {
	mu    sync.Mutex
	peers map[peer_store.InfoHash]map[netip.AddrPort]struct{}
}

func (s *localPeerStore) AddPeer(ih peer_store.InfoHash, addr krpc.NodeAddr) {
	ip4 := addr.IP.To4()
	if ip4 == nil || !ip4.Equal(net.IPv4(127, 0, 0, 1)) || addr.Port <= 0 || addr.Port > 65535 {
		return
	}
	var raw [4]byte
	copy(raw[:], ip4)
	ap := netip.AddrPortFrom(netip.AddrFrom4(raw), uint16(addr.Port))
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.peers == nil {
		s.peers = map[peer_store.InfoHash]map[netip.AddrPort]struct{}{}
	}
	if s.peers[ih] == nil {
		s.peers[ih] = map[netip.AddrPort]struct{}{}
	}
	s.peers[ih][ap] = struct{}{}
}

func (s *localPeerStore) GetPeers(ih peer_store.InfoHash) []krpc.NodeAddr {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []krpc.NodeAddr
	for ap := range s.peers[ih] {
		a4 := ap.Addr().As4()
		ip := make(net.IP, net.IPv4len)
		copy(ip, a4[:])
		out = append(out, krpc.NodeAddr{IP: ip, Port: int(ap.Port())})
	}
	return out
}

func waitDHTReady(ctx context.Context, cl *torrent.Client, boot *net.UDPAddr) (torrent.DhtServer, error) {
	ds := cl.DhtServers()
	if len(ds) == 0 {
		return nil, net.InvalidAddrError("missing client DHT server")
	}
	ds[0].Ping(boot)
	for {
		if st, ok := ds[0].Stats().(dht.ServerStats); ok && st.GoodNodes > 0 {
			return ds[0], nil
		}
		select {
		case <-time.After(20 * time.Millisecond):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

func TestDHTDiscovery(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 35*time.Second)
	defer cancel()

	tmp := t.TempDir()
	seedDir := filepath.Join(tmp, "seed")
	fetchDir := filepath.Join(tmp, "fetch")
	if err := os.MkdirAll(fetchDir, 0700); err != nil {
		t.Fatal(err)
	}

	const lo = "127.0.0.1"
	pol := localOnly{}

	pc, err := net.ListenPacket("udp4", lo+":0")
	if err != nil {
		t.Fatal(err)
	}
	defer pc.Close()

	sc := dht.NewDefaultServerConfig()
	sc.Conn = pc
	sc.NoSecurity = true
	sc.IPBlocklist = pol
	sc.PeerStore = &localPeerStore{}
	sc.StartingNodes = func() ([]dht.Addr, error) { return nil, nil }
	boot, err := dht.NewServer(sc)
	if err != nil {
		t.Fatal(err)
	}
	defer boot.Close()

	ap, err := netip.ParseAddrPort(boot.Addr().String())
	if err != nil || ap.Addr() != netip.AddrFrom4([4]byte{127, 0, 0, 1}) || ap.Port() == 0 {
		t.Fatalf("unexpected bootstrap DHT addr %q: %v", boot.Addr().String(), err)
	}
	bootUDP := net.UDPAddrFromAddrPort(ap)
	bootNodes := []dht.Addr{dht.NewAddr(bootUDP)}

	mi, _, err := fixture(seedDir)
	if err != nil {
		t.Fatal(err)
	}
	if mi.Announce != "" || len(mi.AnnounceList) != 0 {
		t.Fatalf("expected trackerless metainfo, got announce=%q list=%v", mi.Announce, mi.AnnounceList)
	}

	seedEv := newEvidence(t.Logf)
	seed, err := newClient(seedDir, netOpts{
		pol:    pol,
		listen: lo,
		dht:    bootNodes,
		pex:    false,
		dial:   false,
		cb:     seedEv.callbacks(),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer seed.Close()

	sds, err := waitDHTReady(ctx, seed, bootUDP)
	if err != nil {
		t.Fatalf("seed DHT ready: %v", err)
	}
	if _, err := addSeed(ctx, seed, mi); err != nil {
		t.Fatal(err)
	}

	ih := peer_store.InfoHash(mi.HashInfoBytes())
	for len(boot.PeerStore().GetPeers(ih)) == 0 {
		ann, err := sds.Announce(mi.HashInfoBytes(), seed.LocalPort(), false)
		if err != nil {
			t.Fatal(err)
		}
		defer ann.Close()
		for range ann.Peers() {
		}
		deadline := time.Now().Add(500 * time.Millisecond)
		for len(boot.PeerStore().GetPeers(ih)) == 0 && time.Now().Before(deadline) {
			select {
			case <-time.After(20 * time.Millisecond):
			case <-ctx.Done():
				t.Fatalf("seed DHT announce timed out (stats=%+v): %v", sds.Stats(), ctx.Err())
			}
		}
		if ctx.Err() != nil {
			t.Fatalf("seed DHT announce timed out: %v", ctx.Err())
		}
	}

	fetchMI, _, err := fixture("")
	if err != nil {
		t.Fatal(err)
	}
	ev := newEvidence(t.Logf)
	fetch, err := newClient(fetchDir, netOpts{
		pol:    pol,
		listen: lo,
		dht:    bootNodes,
		pex:    false,
		dial:   true,
		cb:     ev.callbacks(),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer fetch.Close()

	if _, err := waitDHTReady(ctx, fetch, bootUDP); err != nil {
		t.Fatalf("fetch DHT ready: %v", err)
	}
	ft, err := fetch.AddTorrent(fetchMI)
	if err != nil {
		t.Fatal(err)
	}

	res, err := verifyTarget(ctx, ft, filepath.Join(fetchDir, "probe"), ev, func() bool {
		return ev.found(nil, true, torrent.PeerSourceDhtGetPeers, torrent.PeerSourceDhtAnnouncePeer)
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("PASS loopback dht %s", res)
}
