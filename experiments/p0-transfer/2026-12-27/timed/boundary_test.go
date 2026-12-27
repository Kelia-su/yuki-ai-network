package main

import (
	"bytes"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/anacrolix/torrent"
	"github.com/anacrolix/torrent/bencode"
	"github.com/anacrolix/torrent/metainfo"
)

const (
	boundaryTargetTail          = 12345
	boundaryTargetSize          = 2*piece + boundaryTargetTail
	boundarySharedPiece         = 2
	boundarySharedPrefix        = piece - boundaryTargetTail
	boundaryExclusiveUnusedSize = 2*piece + 54321
	boundaryUnusedSize          = boundarySharedPrefix + boundaryExclusiveUnusedSize
	boundaryTotalSize           = boundaryTargetSize + boundaryUnusedSize
	boundaryWantedPieces        = 3
	boundaryWantedPieceBytes    = boundaryWantedPieces * piece
	boundaryTotalPieces         = (boundaryTotalSize + piece - 1) / piece
)

type boundarySpec struct {
	mi              *metainfo.MetaInfo
	targetData      []byte
	unusedData      []byte
	targetSHA256    string
	unusedSHA256    string
	sharedPreSHA256 string
	pieceSHA1       [][sha1.Size]byte
}

// boundaryFixture builds a deterministic non-aligned BitTorrent v1 two-file torrent:
// probe/target.bin (2*piece + 12345 bytes, all nonzero in 0x01..0x7f) and adjacent
// probe/unused.bin ((piece - 12345) + 2*piece + 54321 bytes > 3 pieces total and > 2 exclusive
// pieces, all nonzero in 0x80..0xff). When dir != "", seed files are written under dir/probe.
func boundaryFixture(dir string) (*boundarySpec, error) {
	targetData := make([]byte, boundaryTargetSize)
	for i := range targetData {
		targetData[i] = byte((uint64(i)*131+uint64(i/piece)*17+7)%127 + 1)
	}
	unusedData := make([]byte, boundaryUnusedSize)
	for i := range unusedData {
		unusedData[i] = byte(128 + (uint64(i)*137+uint64(i/piece)*29+11)%128)
	}
	if bytes.IndexByte(targetData, 0) != -1 || bytes.IndexByte(unusedData, 0) != -1 {
		return nil, fmt.Errorf("fixture generated zero byte")
	}

	info := metainfo.Info{
		Name:        "probe",
		PieceLength: piece,
		Files: []metainfo.FileInfo{
			{Path: []string{"target.bin"}, Length: boundaryTargetSize},
			{Path: []string{"unused.bin"}, Length: boundaryUnusedSize},
		},
	}

	stream := make([]byte, 0, boundaryTotalSize)
	stream = append(stream, targetData...)
	stream = append(stream, unusedData...)

	pieceHashes := make([][sha1.Size]byte, 0, boundaryTotalPieces)
	for off := 0; off < len(stream); off += piece {
		end := min(off+piece, len(stream))
		sum := sha1.Sum(stream[off:end])
		pieceHashes = append(pieceHashes, sum)
		info.Pieces = append(info.Pieces, sum[:]...)
	}

	if dir != "" {
		root := filepath.Join(dir, info.Name)
		if err := os.MkdirAll(root, 0700); err != nil {
			return nil, err
		}
		if err := os.WriteFile(filepath.Join(root, "target.bin"), targetData, 0600); err != nil {
			return nil, err
		}
		if err := os.WriteFile(filepath.Join(root, "unused.bin"), unusedData, 0600); err != nil {
			return nil, err
		}
	}

	raw, err := bencode.Marshal(info)
	if err != nil {
		return nil, err
	}
	tSum := sha256.Sum256(targetData)
	uSum := sha256.Sum256(unusedData)
	pSum := sha256.Sum256(unusedData[:boundarySharedPrefix])
	return &boundarySpec{
		mi:              &metainfo.MetaInfo{InfoBytes: raw},
		targetData:      targetData,
		unusedData:      unusedData,
		targetSHA256:    hex.EncodeToString(tSum[:]),
		unusedSHA256:    hex.EncodeToString(uSum[:]),
		sharedPreSHA256: hex.EncodeToString(pSum[:]),
		pieceSHA1:       pieceHashes,
	}, nil
}

type diskAllocStat struct {
	logicalSize   int64
	sparseAttr    bool
	hasSparseAttr bool
	allocBytes    int64
	hasAllocBytes bool
}

func inspectDiskAlloc(fi os.FileInfo) diskAllocStat {
	st := diskAllocStat{logicalSize: fi.Size()}
	sys := fi.Sys()
	if sys == nil {
		return st
	}
	v := reflect.ValueOf(sys)
	if v.Kind() == reflect.Pointer && !v.IsNil() {
		v = v.Elem()
	}
	if v.Kind() != reflect.Struct {
		return st
	}
	// Windows *syscall.Win32FileAttributeData exposes FileAttributes (FILE_ATTRIBUTE_SPARSE_FILE = 0x200).
	if fa := v.FieldByName("FileAttributes"); fa.IsValid() && fa.CanUint() {
		st.hasSparseAttr = true
		st.sparseAttr = (fa.Uint() & 0x00000200) != 0
	}
	// Unix *syscall.Stat_t exposes 512-byte allocated Blocks.
	if blks := v.FieldByName("Blocks"); blks.IsValid() && blks.CanInt() {
		st.hasAllocBytes = true
		st.allocBytes = blks.Int() * 512
	}
	return st
}

func TestFixtureMetadata(t *testing.T) {
	mi, targetHash, err := fixture("")
	if err != nil {
		t.Fatalf("fixture metadata failed: %v", err)
	}
	if got := hex.EncodeToString(targetHash); got != targetSHA256 {
		t.Fatalf("fixture target sha256 = %s, want %s", got, targetSHA256)
	}

	info, err := mi.UnmarshalInfo()
	if err != nil {
		t.Fatalf("unmarshal info: %v", err)
	}

	var rawDict map[string]any
	if err := bencode.Unmarshal(mi.InfoBytes, &rawDict); err != nil {
		t.Fatalf("bencode unmarshal raw info dict: %v", err)
	}

	ih := mi.HashInfoBytes()
	wantIH := sha1.Sum(mi.InfoBytes)
	if ih != metainfo.Hash(wantIH) || len(ih) != sha1.Size || len(ih.HexString()) != 2*sha1.Size {
		t.Fatalf("unexpected v1 infohash %s (want sha1 %x)", ih.HexString(), wantIH)
	}

	if !info.HasV1() || info.HasV2() || info.MetaVersion != 0 {
		t.Fatalf("expected pure BitTorrent v1 info: HasV1=%t HasV2=%t MetaVersion=%d", info.HasV1(), info.HasV2(), info.MetaVersion)
	}
	if _, ok := rawDict["meta version"]; ok {
		t.Fatal("unexpected BEP 52 'meta version' key in v1 info dict")
	}
	if _, ok := rawDict["file tree"]; ok {
		t.Fatal("unexpected BEP 52 'file tree' key in v1 info dict")
	}
	if len(mi.PieceLayers) != 0 {
		t.Fatalf("unexpected BEP 52 piece layers: %d", len(mi.PieceLayers))
	}

	const wantNumPieces = unusedPiece + 1
	if info.PieceLength != piece {
		t.Fatalf("piece length = %d, want %d", info.PieceLength, piece)
	}
	if info.NumPieces() != wantNumPieces || len(info.Pieces) != wantNumPieces*sha1.Size {
		t.Fatalf("pieces = %d (%d hash bytes), want %d (%d bytes)", info.NumPieces(), len(info.Pieces), wantNumPieces, wantNumPieces*sha1.Size)
	}
	if len(info.Files) != 2 || info.Files[0].Length != targetSize || info.Files[1].Length != piece {
		t.Fatalf("unexpected files layout: %+v", info.Files)
	}
	// FilesArePieceAligned reports v2 semantics, not actual v1 file offsets.
	aligned := info.Files[0].Length%info.PieceLength == 0
	if !aligned {
		t.Fatal("expected original fixture files to be piece-aligned")
	}

	protocol := "BitTorrent v1 (BEP 3)"
	t.Logf("fixture metadata: protocol=%q v1=%t v2=%t piece_size=%d num_pieces=%d total_bytes=%d aligned=%t infohash=%s target_sha256=%s",
		protocol, info.HasV1(), info.HasV2(), info.PieceLength, info.NumPieces(), info.TotalLength(), aligned, ih.HexString(), targetSHA256)
}

type chunkAudit struct {
	mu                  sync.Mutex
	sentReqs            int
	unwantedReqs        int
	maxReqEndOffset     int64
	usefulChunks        int
	unwantedChunks      int
	maxChunkEndOffset   int64
	usefulBytesPerPiece map[int]int64
}

func TestUnalignedBoundary(t *testing.T) {
	if os.Getenv("YUKI_PROBE_TEST") != "1" {
		t.Skip("opt-in loopback integration")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	baseRoot := t.TempDir()
	root, err := cacheRoot(baseRoot)
	if err != nil {
		t.Fatal(err)
	}
	tmp, err := os.MkdirTemp(root, "yuki-boundary-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(tmp)

	const lo = "127.0.0.1"
	pol := localOnly{}
	src, dst := filepath.Join(tmp, "seed"), filepath.Join(tmp, "fetch")

	seedSpec, err := boundaryFixture(src)
	if err != nil {
		t.Fatal(err)
	}
	seedInfo, err := seedSpec.mi.UnmarshalInfo()
	if err != nil {
		t.Fatal(err)
	}
	if !seedInfo.HasV1() || seedInfo.HasV2() || seedInfo.MetaVersion != 0 {
		t.Fatalf("expected BitTorrent v1 fixture: HasV1=%t HasV2=%t MetaVersion=%d", seedInfo.HasV1(), seedInfo.HasV2(), seedInfo.MetaVersion)
	}
	if len(seedInfo.Files) != 2 || seedInfo.PieceLength <= 0 {
		t.Fatal("invalid fixture")
	}
	aligned := seedInfo.Files[0].Length%seedInfo.PieceLength == 0
	if aligned {
		t.Fatal("expected unaligned boundary fixture")
	}
	if seedInfo.PieceLength != piece || seedInfo.NumPieces() != boundaryTotalPieces || seedInfo.TotalLength() != boundaryTotalSize {
		t.Fatalf("unexpected fixture geometry: piece=%d numPieces=%d total=%d", seedInfo.PieceLength, seedInfo.NumPieces(), seedInfo.TotalLength())
	}

	ih := seedSpec.mi.HashInfoBytes()
	if ih != metainfo.Hash(sha1.Sum(seedSpec.mi.InfoBytes)) {
		t.Fatalf("infohash mismatch: %s", ih.HexString())
	}

	seed, err := newClient(src, netOpts{pol: pol, listen: lo})
	if err != nil {
		t.Fatal(err)
	}
	seedClosed := false
	defer func() {
		if !seedClosed {
			seed.Close()
		}
	}()

	ln, err := net.Listen("tcp4", lo+":0")
	if err != nil {
		t.Fatal(err)
	}
	seedAddr := net.JoinHostPort(lo, strconv.Itoa(seed.LocalPort()))
	tr := newTracker(pol, ih, seedAddr, t.Logf)
	srv := &http.Server{Handler: tr, ReadHeaderTimeout: 3 * time.Second, WriteTimeout: 3 * time.Second}
	defer srv.Close()
	go srv.Serve(ln)

	announceURL := "http://" + ln.Addr().String() + "/announce"
	miSeed := *seedSpec.mi
	miSeed.Announce = announceURL
	if _, err := addSeed(ctx, seed, &miSeed); err != nil {
		t.Fatal(err)
	}
	select {
	case <-tr.ready:
	case <-ctx.Done():
		t.Fatalf("seed announce: %v", ctx.Err())
	}

	ev := newEvidence(t.Logf)
	audit := &chunkAudit{usefulBytesPerPiece: map[int]int64{}}
	cb := ev.callbacks()
	cb.SentRequest = append(cb.SentRequest, func(reqEv torrent.PeerRequestEvent) {
		idx := int(reqEv.Index)
		endOff := int64(idx)*piece + int64(reqEv.Begin) + int64(reqEv.Length)
		audit.mu.Lock()
		audit.sentReqs++
		if idx >= boundaryWantedPieces {
			audit.unwantedReqs++
		}
		if endOff > audit.maxReqEndOffset {
			audit.maxReqEndOffset = endOff
		}
		audit.mu.Unlock()
	})
	cb.ReceivedUsefulData = append(cb.ReceivedUsefulData, func(dataEv torrent.ReceivedUsefulDataEvent) {
		idx := int(dataEv.Message.Index)
		n := int64(len(dataEv.Message.Piece))
		endOff := int64(idx)*piece + int64(dataEv.Message.Begin) + n
		audit.mu.Lock()
		audit.usefulChunks++
		audit.usefulBytesPerPiece[idx] += n
		if idx >= boundaryWantedPieces {
			audit.unwantedChunks++
		}
		if endOff > audit.maxChunkEndOffset {
			audit.maxChunkEndOffset = endOff
		}
		audit.mu.Unlock()
	})

	fetch, err := newClient(dst, netOpts{pol: pol, listen: lo, dial: true, cb: cb})
	if err != nil {
		t.Fatal(err)
	}
	fetchClosed := false
	defer func() {
		if !fetchClosed {
			fetch.Close()
		}
	}()

	fetchSpec, err := boundaryFixture("")
	if err != nil {
		t.Fatal(err)
	}
	miFetch := *fetchSpec.mi
	miFetch.Announce = announceURL
	ft, err := fetch.AddTorrent(&miFetch)
	if err != nil {
		t.Fatal(err)
	}

	files := ft.Files()
	if len(files) != 2 {
		t.Fatalf("files count = %d, want 2", len(files))
	}
	targetFile, unusedFile := files[0], files[1]
	if targetFile.Offset() != 0 || targetFile.Length() != boundaryTargetSize || targetFile.BeginPieceIndex() != 0 || targetFile.EndPieceIndex() != boundaryWantedPieces {
		t.Fatalf("unexpected target file span: off=%d len=%d pieces=[%d,%d)", targetFile.Offset(), targetFile.Length(), targetFile.BeginPieceIndex(), targetFile.EndPieceIndex())
	}
	if unusedFile.Offset() != boundaryTargetSize || unusedFile.Length() != boundaryUnusedSize || unusedFile.BeginPieceIndex() != boundarySharedPiece || unusedFile.EndPieceIndex() != boundaryTotalPieces {
		t.Fatalf("unexpected adjacent file span: off=%d len=%d pieces=[%d,%d)", unusedFile.Offset(), unusedFile.Length(), unusedFile.BeginPieceIndex(), unusedFile.EndPieceIndex())
	}
	if targetFile.Priority() != torrent.PiecePriorityNone || unusedFile.Priority() != torrent.PiecePriorityNone {
		t.Fatalf("expected initial file priorities None/None, got %v/%v", targetFile.Priority(), unusedFile.Priority())
	}

	// Download first file only via closed loopback HTTP tracker.
	targetFile.Download()

	if targetFile.Priority() == torrent.PiecePriorityNone {
		t.Fatalf("expected target file priority active after Download(), got %v", targetFile.Priority())
	}
	if unusedFile.Priority() != torrent.PiecePriorityNone {
		t.Fatalf("expected adjacent unused file priority PiecePriorityNone, got %v", unusedFile.Priority())
	}

	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for targetFile.BytesCompleted() != boundaryTargetSize ||
		!ft.PieceState(0).Complete || !ft.PieceState(1).Complete || !ft.PieceState(boundarySharedPiece).Complete ||
		!ev.found(nil, true, torrent.PeerSourceTracker) {
		select {
		case <-ctx.Done():
			_, src := ev.summary()
			t.Fatalf("timeout waiting for target download: target=%d/%d pieces=[%t,%t,%t] sources=[%s]: %v",
				targetFile.BytesCompleted(), boundaryTargetSize,
				ft.PieceState(0).Complete, ft.PieceState(1).Complete, ft.PieceState(boundarySharedPiece).Complete,
				src, ctx.Err())
		case <-tick.C:
		}
	}

	// Hold connection briefly after target completion to confirm zero trailing requests/chunks for pieces >= 3.
	time.Sleep(150 * time.Millisecond)

	// Check file priorities and wanted bytes.
	targetPrio, unusedPrio := targetFile.Priority(), unusedFile.Priority()
	if targetPrio == torrent.PiecePriorityNone || unusedPrio != torrent.PiecePriorityNone {
		t.Fatalf("unexpected post-download file priorities: target=%v unused=%v", targetPrio, unusedPrio)
	}

	var wantedPieceBytes, wantedBytesMissing int64
	var completedPieces []int
	for p := 0; p < ft.NumPieces(); p++ {
		ps := ft.PieceState(p)
		pLen := ft.Piece(p).Info().Length()
		pMissing := ft.PieceBytesMissing(p)
		if p < boundaryWantedPieces {
			wantedPieceBytes += pLen
			wantedBytesMissing += pMissing
			if !ps.Complete || !ps.Ok || ps.Partial || pMissing != 0 {
				t.Fatalf("wanted piece %d incomplete: state=%+v missing=%d", p, ps, pMissing)
			}
			completedPieces = append(completedPieces, p)
		} else {
			if ps.Priority != torrent.PiecePriorityNone || ps.Complete || ps.Partial || pMissing != pLen {
				t.Fatalf("unwanted piece %d touched: state=%+v missing=%d wantMissing=%d", p, ps, pMissing, pLen)
			}
		}
	}
	if wantedPieceBytes != boundaryWantedPieceBytes || wantedBytesMissing != 0 {
		t.Fatalf("wanted piece bytes=%d (want %d), wanted missing=%d (want 0)", wantedPieceBytes, boundaryWantedPieceBytes, wantedBytesMissing)
	}
	if !slices.Equal(completedPieces, []int{0, 1, 2}) {
		t.Fatalf("completed pieces = %v, want [0 1 2]", completedPieces)
	}

	if got := targetFile.BytesCompleted(); got != boundaryTargetSize {
		t.Fatalf("target BytesCompleted = %d, want %d", got, boundaryTargetSize)
	}
	// BitTorrent v1 requires the shared piece 2 prefix of unused.bin to verify target.bin's tail.
	if got := unusedFile.BytesCompleted(); got != boundarySharedPrefix {
		t.Fatalf("adjacent unused BytesCompleted = %d, want exact shared prefix %d", got, boundarySharedPrefix)
	}
	if got := ft.BytesCompleted(); got != boundaryWantedPieceBytes {
		t.Fatalf("torrent BytesCompleted = %d, want %d", got, boundaryWantedPieceBytes)
	}
	if got := ft.BytesMissing(); got != boundaryExclusiveUnusedSize {
		t.Fatalf("torrent BytesMissing = %d, want %d (unselected pieces 3..5)", got, boundaryExclusiveUnusedSize)
	}

	targetStates := targetFile.State()
	if len(targetStates) != 3 || targetStates[0].Bytes != piece || targetStates[1].Bytes != piece || targetStates[2].Bytes != boundaryTargetTail {
		t.Fatalf("unexpected target FilePieceState layout: %+v", targetStates)
	}
	for i, fps := range targetStates {
		if !fps.Complete || fps.Partial {
			t.Fatalf("target piece state[%d] not complete: %+v", i, fps)
		}
	}
	unusedStates := unusedFile.State()
	if len(unusedStates) != boundaryTotalPieces-boundarySharedPiece || unusedStates[0].Bytes != boundarySharedPrefix {
		t.Fatalf("unexpected adjacent FilePieceState layout: %+v", unusedStates)
	}
	if !unusedStates[0].Complete || unusedStates[0].Partial {
		t.Fatalf("adjacent shared piece 2 state expected complete: %+v", unusedStates[0])
	}
	for i := 1; i < len(unusedStates); i++ {
		if unusedStates[i].Complete || unusedStates[i].Partial || unusedStates[i].Priority != torrent.PiecePriorityNone {
			t.Fatalf("adjacent exclusive piece state[%d] touched: %+v", i, unusedStates[i])
		}
	}

	// Verify tracker-only useful payload and wire chunk stats.
	useful, src := ev.summary()
	wantSrc := fmt.Sprintf("%s:%d", torrent.PeerSourceTracker, boundaryWantedPieceBytes)
	if useful != boundaryWantedPieceBytes || src != wantSrc {
		t.Fatalf("useful payload = %d [%s], want %d [%s]", useful, src, boundaryWantedPieceBytes, wantSrc)
	}
	st := ft.Stats()
	if st.PiecesComplete != boundaryWantedPieces || st.PiecesDirtiedGood.Int64() != boundaryWantedPieces || st.PiecesDirtiedBad.Int64() != 0 {
		t.Fatalf("unexpected piece stats: complete=%d good=%d bad=%d", st.PiecesComplete, st.PiecesDirtiedGood.Int64(), st.PiecesDirtiedBad.Int64())
	}
	if st.BytesReadUsefulData.Int64() != boundaryWantedPieceBytes || st.BytesReadData.Int64() != boundaryWantedPieceBytes || st.ChunksReadWasted.Int64() != 0 {
		t.Fatalf("unexpected wire data stats: usefulData=%d totalData=%d wastedChunks=%d",
			st.BytesReadUsefulData.Int64(), st.BytesReadData.Int64(), st.ChunksReadWasted.Int64())
	}
	if st.ChunksRead.Int64() != st.ChunksReadUseful.Int64() {
		t.Fatalf("chunks read = %d, useful = %d", st.ChunksRead.Int64(), st.ChunksReadUseful.Int64())
	}

	audit.mu.Lock()
	if audit.unwantedReqs != 0 || audit.unwantedChunks != 0 {
		audit.mu.Unlock()
		t.Fatalf("unwanted wire traffic: unwantedReqs=%d unwantedChunks=%d", audit.unwantedReqs, audit.unwantedChunks)
	}
	if audit.maxReqEndOffset != boundaryWantedPieceBytes || audit.maxChunkEndOffset != boundaryWantedPieceBytes {
		audit.mu.Unlock()
		t.Fatalf("wire offsets exceeded shared piece boundary (%d): maxReqEnd=%d maxChunkEnd=%d",
			boundaryWantedPieceBytes, audit.maxReqEndOffset, audit.maxChunkEndOffset)
	}
	for p := 0; p < boundaryWantedPieces; p++ {
		if audit.usefulBytesPerPiece[p] != piece {
			got := audit.usefulBytesPerPiece[p]
			audit.mu.Unlock()
			t.Fatalf("piece %d useful bytes = %d, want %d", p, got, piece)
		}
	}
	for p := boundaryWantedPieces; p < boundaryTotalPieces; p++ {
		if audit.usefulBytesPerPiece[p] != 0 {
			got := audit.usefulBytesPerPiece[p]
			audit.mu.Unlock()
			t.Fatalf("unwanted piece %d useful bytes = %d, want 0", p, got)
		}
	}
	sentReqs, usefulChunks := audit.sentReqs, audit.usefulChunks
	audit.mu.Unlock()

	// Verify target.bin via torrent Reader before closing client.
	rd := targetFile.NewReader()
	rd.SetContext(ctx)
	th := sha256.New()
	rn, err := io.Copy(th, rd)
	closeErr := rd.Close()
	if err != nil || closeErr != nil {
		t.Fatalf("target reader err=%v closeErr=%v", err, closeErr)
	}
	readerSHA := hex.EncodeToString(th.Sum(nil))
	if rn != boundaryTargetSize || readerSHA != seedSpec.targetSHA256 {
		t.Fatalf("target reader mismatch: n=%d sha256=%s want=%s", rn, readerSHA, seedSpec.targetSHA256)
	}

	// Close fetch and seed so all mmaps/file handles are flushed and closed before on-disk inspection.
	fetch.Close()
	fetchClosed = true
	seed.Close()
	seedClosed = true

	probeDir := filepath.Join(dst, "probe")
	entries, err := os.ReadDir(probeDir)
	if err != nil {
		t.Fatalf("readdir %s: %v", probeDir, err)
	}
	var entryNames []string
	for _, e := range entries {
		entryNames = append(entryNames, e.Name())
	}
	slices.Sort(entryNames)

	// target.bin must be promoted from .part and exact on disk.
	if _, err := os.Stat(filepath.Join(probeDir, "target.bin.part")); !os.IsNotExist(err) {
		t.Fatalf("expected target.bin.part absent after completion, stat err=%v", err)
	}
	targetPath := filepath.Join(probeDir, "target.bin")
	targetFI, err := os.Stat(targetPath)
	if err != nil {
		t.Fatalf("stat target.bin: %v", err)
	}
	targetDisk, err := os.ReadFile(targetPath)
	if err != nil {
		t.Fatalf("read target.bin: %v", err)
	}
	targetDiskSum := sha256.Sum256(targetDisk)
	targetDiskSHA := hex.EncodeToString(targetDiskSum[:])
	if len(targetDisk) != boundaryTargetSize || targetDiskSHA != seedSpec.targetSHA256 {
		t.Fatalf("on-disk target.bin mismatch: size=%d sha256=%s want=%s", len(targetDisk), targetDiskSHA, seedSpec.targetSHA256)
	}

	// Adjacent unused file is incomplete (pieces 3..5 not downloaded), so it must NOT exist as
	// finalized unused.bin, or if part files are used it must reside at unused.bin.part containing
	// the exact v1 shared piece 2 prefix [0:boundarySharedPrefix] and zero non-zero bytes beyond it.
	if _, err := os.Stat(filepath.Join(probeDir, "unused.bin")); !os.IsNotExist(err) {
		t.Fatalf("expected finalized unused.bin absent for incomplete unselected file, stat err=%v", err)
	}
	partPath := filepath.Join(probeDir, "unused.bin.part")
	partFI, err := os.Stat(partPath)
	if err != nil {
		t.Fatalf("expected unused.bin.part present with v1 shared piece prefix: %v (entries=%v)", err, entryNames)
	}
	if !slices.Equal(entryNames, []string{"target.bin", "unused.bin.part"}) {
		t.Fatalf("unexpected probe directory entries: %v", entryNames)
	}

	partAlloc := inspectDiskAlloc(partFI)
	partDisk, err := os.ReadFile(partPath)
	if err != nil {
		t.Fatalf("read unused.bin.part: %v", err)
	}
	if len(partDisk) < boundarySharedPrefix || len(partDisk) > boundaryUnusedSize {
		t.Fatalf("unexpected unused.bin.part size %d (want in [%d, %d])", len(partDisk), boundarySharedPrefix, boundaryUnusedSize)
	}

	// 1. Exact shared piece prefix check on unused.bin.part [0 : boundarySharedPrefix].
	gotPrefix := partDisk[:boundarySharedPrefix]
	prefixSum := sha256.Sum256(gotPrefix)
	gotPrefixSHA := hex.EncodeToString(prefixSum[:])
	if gotPrefixSHA != seedSpec.sharedPreSHA256 || !bytes.Equal(gotPrefix, seedSpec.unusedData[:boundarySharedPrefix]) {
		t.Fatalf("unused.bin.part shared prefix mismatch: sha256=%s want=%s", gotPrefixSHA, seedSpec.sharedPreSHA256)
	}
	if bytes.IndexByte(gotPrefix, 0) != -1 {
		t.Fatal("unused.bin.part shared prefix unexpectedly contains zero byte")
	}

	// 2. Verify all 3 completed v1 piece SHA-1 hashes directly from on-disk bytes, including
	// shared piece 2 across target.bin[2*piece : 2*piece+12345] + unused.bin.part[0 : piece-12345].
	for p := 0; p < boundaryWantedPieces; p++ {
		var pieceBytes []byte
		if p < boundarySharedPiece {
			pieceBytes = targetDisk[p*piece : (p+1)*piece]
		} else {
			pieceBytes = make([]byte, 0, piece)
			pieceBytes = append(pieceBytes, targetDisk[2*piece:]...)
			pieceBytes = append(pieceBytes, gotPrefix...)
		}
		gotSHA1 := sha1.Sum(pieceBytes)
		wantV1 := seedInfo.Piece(p).V1Hash().Unwrap()
		if gotSHA1 != seedSpec.pieceSHA1[p] || metainfo.Hash(gotSHA1) != wantV1 {
			t.Fatalf("piece %d on-disk SHA-1 = %x, want %x", p, gotSHA1, seedSpec.pieceSHA1[p])
		}
	}

	// 3. Prove no further chunks exist in unused.bin.part beyond boundarySharedPrefix, even if
	// storage extended/preallocated unused.bin.part sparsely up to boundaryUnusedSize.
	tail := partDisk[boundarySharedPrefix:]
	if zeroCount := bytes.Count(tail, []byte{0}); zeroCount != len(tail) {
		firstNonZero := slices.IndexFunc(tail, func(b byte) bool { return b != 0 })
		t.Fatalf("unused.bin.part contains %d non-zero bytes past shared prefix (first at +%d = 0x%02x)",
			len(tail)-zeroCount, firstNonZero, tail[firstNonZero])
	}
	if partAlloc.hasAllocBytes && partAlloc.allocBytes > int64(boundarySharedPrefix)+64*1024 {
		t.Fatalf("unused.bin.part allocated %d physical bytes, exceeds shared prefix %d", partAlloc.allocBytes, boundarySharedPrefix)
	}

	t.Logf("boundary metadata: protocol=%q infohash=%s piece_size=%d num_pieces=%d total_bytes=%d aligned=%t",
		"BitTorrent v1 (BEP 3)", ih.HexString(), seedInfo.PieceLength, seedInfo.NumPieces(), seedInfo.TotalLength(), aligned)
	t.Logf("boundary priorities & wanted: target_prio=%v unused_prio=%v wanted_file_bytes=%d wanted_piece_bytes=%d wanted_missing=%d completed_pieces=%v",
		targetPrio, unusedPrio, targetFile.Length(), wantedPieceBytes, wantedBytesMissing, completedPieces)
	t.Logf("boundary wire & useful: sources=%s useful_bytes=%d chunks_useful=%d/%d sent_requests=%d max_chunk_offset=%d wasted_chunks=%d",
		src, useful, usefulChunks, st.ChunksRead.Int64(), sentReqs, boundaryWantedPieceBytes, st.ChunksReadWasted.Int64())
	t.Logf("boundary target.bin stats: length=%d completed=%d disk_size=%d sha256=%s",
		targetFile.Length(), boundaryTargetSize, targetFI.Size(), targetDiskSHA)
	t.Logf("boundary adjacent unused.bin.part stats: file_length=%d completed_prefix=%d disk_logical_size=%d zero_tail_bytes=%d sparse_attr=%t(known=%t) alloc_bytes=%d(known=%t) entries=%v prefix_sha256=%s shared_piece2_sha1=%x",
		unusedFile.Length(), boundarySharedPrefix, partAlloc.logicalSize, len(tail),
		partAlloc.sparseAttr, partAlloc.hasSparseAttr, partAlloc.allocBytes, partAlloc.hasAllocBytes,
		entryNames, gotPrefixSHA, seedSpec.pieceSHA1[boundarySharedPiece])

	if err := os.RemoveAll(tmp); err != nil {
		t.Fatalf("cleanup temp dir: %v", err)
	}
	if items, err := os.ReadDir(root); err != nil || len(items) != 0 {
		t.Fatalf("expected clean cache root, got %v (err=%v)", items, err)
	}
}
