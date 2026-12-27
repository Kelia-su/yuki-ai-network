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
	"strconv"
	"time"

	"github.com/anacrolix/dht/v2"
	"github.com/anacrolix/torrent"
)

const maxPairTimeout = 10 * time.Minute

type pairOpts struct {
	mode         string
	discovery    string
	discoverySet bool
	cacheDir     string
	listen       string
	listenSet    bool
	tracker      string
	dht          string
	timeout      time.Duration
}

type pairConfig struct {
	mode        string
	discovery   string
	cacheDir    string
	pol         localOnly
	listen      string
	trackerAddr string
	dht         []dht.Addr
	dhtUDP      *net.UDPAddr
	dhtLabel    string
	timeout     time.Duration
}

func parseAllowedIPv4(s string) (netip.Addr, error) {
	addr, err := netip.ParseAddr(s)
	if err != nil || !addr.Is4() {
		return netip.Addr{}, errors.New("want IPv4 literal")
	}
	if addr != netip.AddrFrom4([4]byte{127, 0, 0, 1}) && !addr.IsPrivate() {
		return netip.Addr{}, errors.New("only 127.0.0.1 or RFC1918 IPv4 allowed")
	}
	return addr, nil
}

func parseAllowedEndpoint(s string, allowZeroPort bool) (netip.Addr, int, error) {
	host, portStr, err := net.SplitHostPort(s)
	if err != nil {
		return netip.Addr{}, 0, errors.New("want IP:port")
	}
	addr, err := parseAllowedIPv4(host)
	if err != nil {
		return netip.Addr{}, 0, err
	}
	if len(portStr) > 1 && portStr[0] == '0' {
		return netip.Addr{}, 0, errors.New("invalid port")
	}
	p, err := strconv.ParseUint(portStr, 10, 16)
	if err != nil || (!allowZeroPort && p == 0) {
		return netip.Addr{}, 0, errors.New("invalid port")
	}
	return addr, int(p), nil
}

func resolvePair(o pairOpts) (pairConfig, error) {
	if o.timeout <= 0 || o.timeout > maxPairTimeout {
		return pairConfig{}, fmt.Errorf("--timeout must be in (0, %s]", maxPairTimeout)
	}
	listenIP, err := parseAllowedIPv4(o.listen)
	if err != nil {
		return pairConfig{}, fmt.Errorf("invalid --listen %q: %w", o.listen, err)
	}
	if o.discoverySet || o.discovery != "" {
		return resolveDiscoveryPair(o, listenIP)
	}

	var trackerAddr string
	private := listenIP.IsPrivate()

	switch o.mode {
	case "seed":
		trIP := listenIP
		trPort := 0
		if o.tracker != "" {
			if ip, ipErr := parseAllowedIPv4(o.tracker); ipErr == nil {
				trIP = ip
			} else {
				ip, port, epErr := parseAllowedEndpoint(o.tracker, true)
				if epErr != nil {
					return pairConfig{}, fmt.Errorf("invalid seed --tracker %q: %w", o.tracker, epErr)
				}
				trIP, trPort = ip, port
			}
			if !o.listenSet {
				listenIP = trIP
			} else if listenIP != trIP {
				return pairConfig{}, fmt.Errorf("seed --listen (%s) and --tracker (%s) IP must match", listenIP, trIP)
			}
		}
		trackerAddr = net.JoinHostPort(trIP.String(), strconv.Itoa(trPort))
		private = listenIP.IsPrivate() || trIP.IsPrivate()
	case "fetch":
		if o.tracker == "" {
			return pairConfig{}, errors.New("fetch mode requires --tracker IP:port")
		}
		trIP, trPort, err := parseAllowedEndpoint(o.tracker, false)
		if err != nil {
			return pairConfig{}, fmt.Errorf("invalid fetch --tracker %q: %w", o.tracker, err)
		}
		if o.listenSet && listenIP.IsPrivate() != trIP.IsPrivate() {
			return pairConfig{}, fmt.Errorf("fetch --listen (%s) and --tracker (%s) must use the same address scope", listenIP, trIP)
		}
		trackerAddr = net.JoinHostPort(trIP.String(), strconv.Itoa(trPort))
		private = listenIP.IsPrivate() || trIP.IsPrivate()
	default:
		return pairConfig{}, fmt.Errorf("invalid --mode %q: want seed or fetch", o.mode)
	}

	var dhtNodes []dht.Addr
	dhtLabel := "off"
	if o.dht != "" {
		dIP, dPort, err := parseAllowedEndpoint(o.dht, false)
		if err != nil {
			return pairConfig{}, fmt.Errorf("invalid --dht %q: %w", o.dht, err)
		}
		if dIP.IsPrivate() != listenIP.IsPrivate() {
			return pairConfig{}, fmt.Errorf("--dht (%s) and --listen (%s) must use the same address scope", dIP, listenIP)
		}
		ua := net.UDPAddrFromAddrPort(netip.AddrPortFrom(dIP, uint16(dPort)))
		dhtNodes = []dht.Addr{dht.NewAddr(ua)}
		dhtLabel = ua.String()
		private = private || dIP.IsPrivate()
	}

	return pairConfig{
		mode:        o.mode,
		cacheDir:    o.cacheDir,
		pol:         localOnly{private: private},
		listen:      listenIP.String(),
		trackerAddr: trackerAddr,
		dht:         dhtNodes,
		dhtLabel:    dhtLabel,
		timeout:     o.timeout,
	}, nil
}

func resolveDiscoveryPair(o pairOpts, listenIP netip.Addr) (pairConfig, error) {
	if o.mode != "seed" && o.mode != "fetch" {
		return pairConfig{}, fmt.Errorf("invalid --mode %q: want seed or fetch", o.mode)
	}
	private := listenIP.IsPrivate()
	cfg := pairConfig{
		mode:      o.mode,
		discovery: o.discovery,
		cacheDir:  o.cacheDir,
		listen:    listenIP.String(),
		dhtLabel:  "off",
		timeout:   o.timeout,
	}
	switch o.discovery {
	case "dht":
		if o.tracker != "" {
			return pairConfig{}, errors.New("--tracker cannot be used with --discovery dht")
		}
		if o.mode == "seed" {
			if o.dht != "" {
				return pairConfig{}, errors.New("seed --discovery dht uses embedded bootstrap on --listen; omit --dht")
			}
		} else {
			if o.dht == "" {
				return pairConfig{}, errors.New("fetch --discovery dht requires --dht IP:port")
			}
			dIP, dPort, err := parseAllowedEndpoint(o.dht, false)
			if err != nil {
				return pairConfig{}, fmt.Errorf("invalid --dht %q: %w", o.dht, err)
			}
			if dIP.IsPrivate() != listenIP.IsPrivate() {
				return pairConfig{}, fmt.Errorf("--dht (%s) and --listen (%s) must use the same address scope", dIP, listenIP)
			}
			ua := net.UDPAddrFromAddrPort(netip.AddrPortFrom(dIP, uint16(dPort)))
			cfg.dht = []dht.Addr{dht.NewAddr(ua)}
			cfg.dhtUDP = ua
			cfg.dhtLabel = ua.String()
			private = private || dIP.IsPrivate()
		}
	case "pex":
		if o.dht != "" {
			return pairConfig{}, errors.New("--dht cannot be used with --discovery pex")
		}
		if o.mode == "seed" {
			if o.tracker != "" {
				return pairConfig{}, errors.New("seed --discovery pex binds isolated trackers to --listen; omit --tracker")
			}
		} else {
			if o.tracker == "" {
				return pairConfig{}, errors.New("fetch --discovery pex requires --tracker IP:port")
			}
			trIP, trPort, err := parseAllowedEndpoint(o.tracker, false)
			if err != nil {
				return pairConfig{}, fmt.Errorf("invalid fetch --tracker %q: %w", o.tracker, err)
			}
			if trIP.IsPrivate() != listenIP.IsPrivate() {
				return pairConfig{}, fmt.Errorf("fetch --listen (%s) and --tracker (%s) must use the same address scope", listenIP, trIP)
			}
			cfg.trackerAddr = net.JoinHostPort(trIP.String(), strconv.Itoa(trPort))
			private = private || trIP.IsPrivate()
		}
	default:
		return pairConfig{}, fmt.Errorf("invalid --discovery %q: want dht or pex", o.discovery)
	}
	cfg.pol = localOnly{private: private}
	return cfg, nil
}

func runPair(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
	timeout := cfg.timeout
	if timeout <= 0 || timeout > maxPairTimeout {
		timeout = maxPairTimeout
	}
	var cancel context.CancelFunc
	ctx, cancel = context.WithTimeout(ctx, timeout)
	defer cancel()
	switch cfg.discovery {
	case "dht":
		if cfg.mode == "seed" {
			return runSeedDHT(ctx, cfg, stdout)
		}
		return runFetchDHT(ctx, cfg, stdout)
	case "pex":
		if cfg.mode == "seed" {
			return runSeedPEX(ctx, cfg, stdout)
		}
		return runFetchPEX(ctx, cfg, stdout)
	}
	if cfg.mode == "seed" {
		return runSeed(ctx, cfg, stdout)
	}
	return runFetch(ctx, cfg, stdout)
}

func runSeed(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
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
	logf := printer(stdout)
	ev := newEvidence(logf)
	seed, err := newClient(src, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		dht:    cfg.dht,
		pex:    true,
		dial:   false,
		cb:     ev.callbacks(),
	})
	if err != nil {
		return err
	}
	defer seed.Close()

	ln, err := net.Listen("tcp4", cfg.trackerAddr)
	if err != nil {
		return err
	}
	seedAddr := net.JoinHostPort(cfg.listen, strconv.Itoa(seed.LocalPort()))
	tr := newTracker(cfg.pol, mi.HashInfoBytes(), seedAddr, logf)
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

	dhtListen := "off"
	if ds := seed.DhtServers(); len(ds) > 0 {
		dhtListen = ds[0].Addr().String()
	}
	logf("READY tracker=%s peer=%s dht=%s bootstrap=%s infohash=%s", ln.Addr().String(), seedAddr, dhtListen, cfg.dhtLabel, mi.HashInfoBytes().HexString())

	<-ctx.Done()
	return nil
}

func runFetch(ctx context.Context, cfg pairConfig, stdout io.Writer) error {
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
	fetch, err := newClient(dst, netOpts{
		pol:    cfg.pol,
		listen: cfg.listen,
		dht:    cfg.dht,
		pex:    true,
		dial:   true,
		cb:     ev.callbacks(),
	})
	if err != nil {
		return err
	}
	defer fetch.Close()

	ft, err := fetch.AddTorrent(mi)
	if err != nil {
		return err
	}
	res, err := verifyTarget(ctx, ft, filepath.Join(dst, "probe"), ev, func() bool {
		return ev.found(nil, true, torrent.PeerSourceTracker)
	})
	if err != nil {
		return err
	}
	tm, err := ev.timing(start, time.Now())
	if err != nil {
		return err
	}
	logf("PASS fetch tracker=%s dht=%s %s %s", cfg.trackerAddr, cfg.dhtLabel, res, tm.format(mi.HashInfoBytes().HexString()))
	return nil
}
