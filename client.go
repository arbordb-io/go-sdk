// Package arbor is the Go client for ArborDB.
//
// ArborDB stores references to your own things (a type and an id) with their features, and does
// four things with them:
//
//   - Search finds references by likeness: keyword, vector, or both combined.
//   - Recall returns references related to all of your cues together, in context, based on what
//     the engine has learned from use.
//   - Learn teaches the engine, through episodes, which results were actually useful.
//   - PredictShare estimates which references are likely to come next given cue references.
//
// A client connects to one namespace for its whole life (Config.Namespace); requests carry no
// namespace, so connect again to use another. Results are references: fetch content from your own
// store. Search and Recall carry term ids made by Tokenize / QueryTerms, never text.
//
// Learning is opt-in per request through an episode id (SearchRequest.Episode,
// RecallRequest.Episode, UpsertRequest.Episode, or RecallRequest.NewEpisode for a server-minted
// one): a Search or Recall with an episode opens it on the returned hits (a Search's first 4), an
// Upsert on the written reference, and Learn teaches on the same id. Leaving the episode at
// EpisodeNone (0) means nothing is learned.
package arbor

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
)

// Op codes of the ArborDB wire protocol, for custom transports and tests.
const (
	OpHello     byte = 0x01
	OpAuth      byte = 0x02
	OpCapab     byte = 0x03
	OpUse       byte = 0x04
	OpPing      byte = 0x05
	OpUpsert    byte = 0x10
	OpDelete    byte = 0x11
	OpLearn     byte = 0x12
	OpFlush     byte = 0x13
	OpSearch    byte = 0x20
	OpRecall    byte = 0x24
	OpAck       byte = 0x30
	OpError     byte = 0x31
	OpReady     byte = 0x32
	OpPong      byte = 0x33
	OpResult    byte = 0x35
	OpResultEnd byte = 0x36
)

const (
	frameMagic      uint32 = 0x41524252 // "ARBR"
	protocolVersion uint16 = 1
	headerSize             = 28
)

// EpisodeNone is the episode id meaning "no episode". A Search or Recall with it is a pure read
// that teaches nothing; Learn requires a real episode.
const EpisodeNone uint64 = 0

// SearchMode selects how a Search matches: keyword, vector, or both combined. Its zero value,
// ModeAuto, picks from what the request carries. Ranking by what the engine has learned is not a
// Search mode: it is Recall.
type SearchMode byte

const (
	// ModeAuto resolves at encode time: Hybrid with terms and a vector, Dense with a vector
	// only, Sparse with terms only.
	ModeAuto   SearchMode = 0
	ModeSparse SearchMode = 1 // keyword: matches the query's terms
	ModeDense  SearchMode = 2 // vector: matches the query's embedding
	ModeHybrid SearchMode = 3 // both combined (keyword only when there is no vector)
)

// Wire returns the on-the-wire value for m (ModeAuto must be resolved first).
func (m SearchMode) Wire() byte {
	return byte(m) - 1
}

// Request body flag bits.
const (
	sfISO        byte = 0x01 // Search: u64 isolation key follows the flags byte
	sfModeShift       = 1
	sfModeMask   byte = 0x07
	sfDVec       byte = 0x10 // Search: {u32 dim, dim x f32} follows the iso key
	sfTypes      byte = 0x20 // Search: reference-type filter follows iso/dvec
	rfISO        byte = 0x01 // Recall: u64 isolation key follows the flags byte
	rfTypes      byte = 0x02 // Recall: reference-type filter follows the iso key
	rfNewEpisode byte = 0x04 // Recall: the server mints the episode (header episode must be 0)
	lfActed      byte = 0x01
	lfReward     byte = 0x02 // Learn: f32 reward follows the flags byte
	lfClose      byte = 0x04
	lfDrew       byte = 0x08 // Learn: {u8 n, n x ref} follows the reward
	lfScoped     byte = 0x20 // Learn: binds the reward to the call's reference list (needs reward and a list)
	dfIso        byte = 0x01 // Delete trailer: u64 isolation key follows the flags byte
)

// Upsert body flag bits.
const (
	ufDense      byte = 0x01
	ufSparse     byte = 0x02
	ufIso        byte = 0x04
	ufProvenance byte = 0x20
	pfGenerated  byte = 0x20 // provenance block: the atom is the caller's own output
)

// DefaultRefType is the reference type the [16]byte-id convenience methods (Upsert, Delete,
// UpsertRequest without RefType) address.
const DefaultRefType = "uuid"

// TokenWeightPair is one sparse feature entry: a u64 term id (see TermID / Tokenize) and its
// term frequency. Upsert sends the run sorted ascending and deduplicated (the SDK normalizes it).
type TokenWeightPair struct {
	ID     uint64
	Weight float32
}

// UpsertRequest indexes one reference under {RefType, RefID}. One reference is one atom:
// re-upserting it updates it, and Delete removes it.
type UpsertRequest struct {
	// RefType is the reference type; empty means DefaultRefType ("uuid").
	RefType string
	// RefID is the opaque reference id (1..65535 bytes). When empty, ID is sent instead.
	RefID []byte
	// ID is the 16-byte reference id used when RefID is empty.
	ID     [16]byte
	Dense  []float32
	Sparse []TokenWeightPair
	// IsolationKey partitions atoms (0 = none). See HashIsolationKey.
	IsolationKey uint64
	// Generated marks the atom as written from the caller's own output (a thought, a summary), not
	// from the world. The engine stores it and reports it on Search, Recall and Learn; learning
	// does not read it.
	Generated bool
	// Episode is the header episode_id. Non-zero fires the atom into that episode once the write
	// is durable, opening the episode on first touch. EpisodeNone (0) fires nothing.
	Episode uint64
}

// UpsertResult is what an Upsert reports.
type UpsertResult struct {
	// Fired is true when the atom was added to the request's Episode; always false without an
	// episode.
	Fired bool
}

// SearchRequest is one Search: a lookup by likeness (keyword, vector, or both combined).
type SearchRequest struct {
	Mode SearchMode
	// Limit caps the results; 0 = server default (20).
	Limit uint32
	// Terms are query term ids (QueryTerms / TermID). Sorted and deduplicated by the SDK; at
	// most MaxQueryTerms. May be empty only with an Embedding.
	Terms     []uint64
	Embedding []float32
	// IsolationKey restricts the search to one partition (0 = none).
	IsolationKey uint64
	// Types filters hits by reference type, before the limit cut (at most MaxTypes).
	Types []string
	// Episode is the episode id. Non-zero opens (or extends) that episode on the first 4 returned
	// hits, for Learn to teach on. EpisodeNone (0) is a pure read.
	Episode uint64
}

// SearchHit is one Search result: the best atom of one distinct reference.
type SearchHit struct {
	// Score orders hits within one Search. Do not compare it across searches or modes, and do not
	// read it as relevance learned from use.
	Score float32
	// Fired is true when the hit was added to the request's Episode; always false without an
	// episode.
	Fired   bool
	RefType string
	RefID   []byte
	// ID is RefID copied into 16 bytes when it is exactly 16 bytes long (e.g. RefType "uuid").
	ID [16]byte
}

// SearchResult is the complete Search output.
type SearchResult struct {
	Hits []SearchHit
	// EpisodeID echoes the request's header episode id (0 when the search opened no episode).
	EpisodeID uint64
	// Generated is the number of Hits whose atom was upserted Generated.
	Generated uint8
}

// Config holds client connection settings. Connections use TLS unless Plaintext is set.
type Config struct {
	Addr      string
	Token     string // the API key; never printed by Config's String, GoString or LogValue
	Namespace string // the connection's namespace, pinned at Auth on every pooled connection for its life
	// Plaintext sends the API key unencrypted; only for local development or a trusted private
	// network. Without it the client dials TLS and refuses to talk to a server that does not.
	Plaintext bool
	// InsecureSkipVerify disables verification of the server's certificate chain and host name, so
	// anyone on the network path can impersonate the server and read the API key. Do not use it in
	// production; prefer TLSConfig with RootCAs. It is an error together with Plaintext.
	InsecureSkipVerify bool
	// TLSConfig is an optional base TLS configuration (for example custom RootCAs or a client
	// certificate). It is cloned before use; MinVersion is raised to TLS 1.2 if lower, and ServerName
	// defaults to the host of Addr. It is an error together with Plaintext.
	TLSConfig *tls.Config
	MaxConns  int // maximum idle pooled connections (default 10)
}

const redactedToken = "arb_…redacted"

func (c Config) redacted() string {
	tok := ""
	if c.Token != "" {
		tok = redactedToken
	}
	return fmt.Sprintf("arbor.Config{Addr:%q Token:%q Namespace:%q Plaintext:%t InsecureSkipVerify:%t MaxConns:%d}",
		c.Addr, tok, c.Namespace, c.Plaintext, c.InsecureSkipVerify, c.MaxConns)
}

// String returns the config with the Token redacted.
func (c Config) String() string { return c.redacted() }

// GoString returns the config with the Token redacted (the %#v form).
func (c Config) GoString() string { return c.redacted() }

// LogValue implements slog.LogValuer with the Token redacted.
func (c Config) LogValue() slog.Value {
	tok := ""
	if c.Token != "" {
		tok = redactedToken
	}
	return slog.GroupValue(
		slog.String("addr", c.Addr),
		slog.String("token", tok),
		slog.String("namespace", c.Namespace),
		slog.Bool("plaintext", c.Plaintext),
		slog.Bool("insecure_skip_verify", c.InsecureSkipVerify),
		slog.Int("max_conns", c.MaxConns),
	)
}

// validate rejects contradictory TLS settings.
func (c Config) validate() error {
	if c.Plaintext && c.InsecureSkipVerify {
		return errors.New("arbor: Config.Plaintext and Config.InsecureSkipVerify are contradictory: plaintext has no certificate to verify")
	}
	if c.Plaintext && c.TLSConfig != nil {
		return errors.New("arbor: Config.Plaintext and Config.TLSConfig are contradictory: plaintext does not use TLS")
	}
	return nil
}

// tlsConfig builds the TLS configuration for dialing c.Addr.
func (c Config) tlsConfig() *tls.Config {
	var cfg *tls.Config
	if c.TLSConfig != nil {
		cfg = c.TLSConfig.Clone()
	} else {
		cfg = &tls.Config{}
	}
	if cfg.MinVersion < tls.VersionTLS12 {
		cfg.MinVersion = tls.VersionTLS12
	}
	if cfg.ServerName == "" {
		if host, _, err := net.SplitHostPort(c.Addr); err == nil {
			cfg.ServerName = host
		} else {
			cfg.ServerName = c.Addr
		}
	}
	if c.InsecureSkipVerify {
		cfg.InsecureSkipVerify = true
	}
	return cfg
}

// Binding represents an ARQL query parameter binding.
type Binding struct {
	Name  string
	Value interface{}
}

// Bind returns an ARQL variable binding.
func Bind(name string, value interface{}) Binding {
	return Binding{Name: name, Value: value}
}

// Client is the interface for interacting with Arbor.
type Client interface {
	Ping(ctx context.Context) error
	Flush(ctx context.Context) error
	// Upsert indexes features under reference {DefaultRefType, id}.
	// It fires into no episode; use UpsertAtom with UpsertRequest.Episode for that.
	Upsert(ctx context.Context, id [16]byte, dense []float32, sparse []TokenWeightPair, isoKey uint64) (*UpsertResult, error)
	// UpsertAtom indexes one atom under req's reference, firing it into req.Episode if set.
	UpsertAtom(ctx context.Context, req *UpsertRequest) (*UpsertResult, error)
	// Delete tombstones reference {DefaultRefType, id}. Idempotent.
	Delete(ctx context.Context, id [16]byte) error
	// DeleteRef tombstones reference {refType, refID}. Idempotent.
	DeleteRef(ctx context.Context, refType string, refID []byte) error
	// DeleteIso / DeleteRefIso are Delete / DeleteRef for the reference in isolation partition
	// isoKey (0 = none). A namespace that requires isolation refuses 0.
	DeleteIso(ctx context.Context, id [16]byte, isoKey uint64) error
	DeleteRefIso(ctx context.Context, refType string, refID []byte, isoKey uint64) error
	// Search looks up references by likeness: keyword, vector, or both combined.
	Search(ctx context.Context, req *SearchRequest) (*SearchResult, error)
	// Recall returns references related to all of the cues together, in context, based on what
	// the engine has learned from use.
	Recall(ctx context.Context, req *RecallRequest) (*RecallResult, error)
	// Learn teaches through an episode opened by a Search, Recall or Upsert: what was used, how it
	// went, and when the episode is over.
	Learn(ctx context.Context, req *LearnRequest) (*LearnReport, error)
	// PredictShare estimates which references are likely to come next given cue references. It is
	// a pure read and costs more than Recall. Servers without it fail with
	// ErrPredictShareUnsupported.
	PredictShare(ctx context.Context, req *PredictShareRequest) (*PredictShareResult, error)
	// ObserveStatus reports whether an isolation key has learned state, and its generation.
	ObserveStatus(ctx context.Context, isoKey uint64) (*KeyStatus, error)
	// ARQL compiles an ARQL query and runs it as a Search.
	ARQL(ctx context.Context, queryStr string, bindings ...Binding) (*SearchResult, error)
	Close() error
}

// ServerError is an Error (0x31) reply; its payload is the message bytes.
type ServerError struct {
	Op      byte // the request op that failed
	Message string
}

// maxServerMessage bounds ServerError.Message.
const maxServerMessage = 512

// sanitizeServerMessage truncates a server-supplied message to maxServerMessage bytes and replaces
// control characters and invalid UTF-8 with '?', so it is safe to log or show.
func sanitizeServerMessage(p []byte) string {
	if len(p) > maxServerMessage {
		p = p[:maxServerMessage]
	}
	var b strings.Builder
	b.Grow(len(p))
	for _, r := range string(p) {
		if unicode.IsControl(r) || r == unicode.ReplacementChar {
			b.WriteByte('?')
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func (e *ServerError) Error() string {
	return fmt.Sprintf("arbor: server error (op 0x%02x): %s", e.Op, e.Message)
}

// ErrNoEpisode is returned by Learn when called with EpisodeNone.
var ErrNoEpisode = errors.New("arbor: an episode id is required (EpisodeNone was given)")

// Frame is one wire frame.
type Frame struct {
	Op        byte
	Flags     byte
	StreamID  uint64
	EpisodeID uint64
	Payload   []byte
}

// Encode serializes the frame (28-byte LE header + payload).
func (f *Frame) Encode() []byte {
	buf := make([]byte, headerSize+len(f.Payload))
	binary.LittleEndian.PutUint32(buf[0:4], frameMagic)
	binary.LittleEndian.PutUint16(buf[4:6], protocolVersion)
	buf[6] = f.Op
	buf[7] = f.Flags
	binary.LittleEndian.PutUint64(buf[8:16], f.StreamID)
	binary.LittleEndian.PutUint64(buf[16:24], f.EpisodeID)
	binary.LittleEndian.PutUint32(buf[24:28], uint32(len(f.Payload)))
	copy(buf[headerSize:], f.Payload)
	return buf
}

// maxFramePayload caps one frame's payload before it is allocated. The largest legitimate payloads
// are a request or response carrying a dense vector (at most 65535 dims x 4 bytes = 256 KiB) plus
// dense and sparse features; the protocol states no tighter bound, so this is a generous 16 MiB. A frame
// that claims more is a protocol error and the connection is dropped.
const maxFramePayload = 16 << 20

// maxResponseBytes caps the total payload bytes of all frames of one streamed response.
var maxResponseBytes = 64 << 20 // a var only so tests can lower it

// maxResultHits is the hard maximum of Result frames in one response when the request states no
// smaller limit. A server returns at most 64 Recall hits and 20 Search hits by default, so this
// leaves ample headroom while stopping a hostile server from streaming without end.
const maxResultHits = 4096

// ErrFrameTooLarge is returned (wrapped) when a frame's declared payload exceeds maxFramePayload.
var ErrFrameTooLarge = errors.New("arbor: frame payload exceeds the maximum")

func readFrame(r io.Reader) (Frame, error) {
	var header [headerSize]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return Frame{}, err
	}
	if magic := binary.LittleEndian.Uint32(header[0:4]); magic != frameMagic {
		return Frame{}, fmt.Errorf("bad magic: expected 0x%08x, got 0x%08x", frameMagic, magic)
	}
	if version := binary.LittleEndian.Uint16(header[4:6]); version != protocolVersion {
		return Frame{}, fmt.Errorf("unsupported protocol version: %d", version)
	}
	f := Frame{
		Op:        header[6],
		Flags:     header[7],
		StreamID:  binary.LittleEndian.Uint64(header[8:16]),
		EpisodeID: binary.LittleEndian.Uint64(header[16:24]),
	}
	n := binary.LittleEndian.Uint32(header[24:28])
	if n > maxFramePayload {
		return Frame{}, fmt.Errorf("%w: %d bytes (limit %d)", ErrFrameTooLarge, n, maxFramePayload)
	}
	f.Payload = make([]byte, n)
	if _, err := io.ReadFull(r, f.Payload); err != nil {
		return Frame{}, fmt.Errorf("failed to read payload: %w", err)
	}
	return f, nil
}

// --- body encoding helpers (all little-endian) ---

func putU16(b *bytes.Buffer, v uint16) {
	var a [2]byte
	binary.LittleEndian.PutUint16(a[:], v)
	b.Write(a[:])
}
func putU32(b *bytes.Buffer, v uint32) {
	var a [4]byte
	binary.LittleEndian.PutUint32(a[:], v)
	b.Write(a[:])
}
func putU64(b *bytes.Buffer, v uint64) {
	var a [8]byte
	binary.LittleEndian.PutUint64(a[:], v)
	b.Write(a[:])
}
func putF32(b *bytes.Buffer, v float32) { putU32(b, math.Float32bits(v)) }

func putStr16(b *bytes.Buffer, s []byte) error {
	if len(s) > math.MaxUint16 {
		return fmt.Errorf("arbor: field of %d bytes exceeds the u16 length prefix", len(s))
	}
	putU16(b, uint16(len(s)))
	b.Write(s)
	return nil
}

func putRef(b *bytes.Buffer, refType string, refID []byte) error {
	if refType == "" || len(refID) == 0 {
		return errors.New("arbor: a reference needs a non-empty type and id")
	}
	if err := putStr16(b, []byte(refType)); err != nil {
		return err
	}
	return putStr16(b, refID)
}

func putDense(b *bytes.Buffer, v []float32) {
	putU32(b, uint32(len(v)))
	b.Grow(4 * len(v))
	w := b.AvailableBuffer()
	for _, f := range v {
		w = binary.LittleEndian.AppendUint32(w, math.Float32bits(f))
	}
	b.Write(w)
}

func putTypes(b *bytes.Buffer, types []string) error {
	if len(types) == 0 || len(types) > MaxTypes {
		return fmt.Errorf("arbor: a type filter names 1..%d types, got %d", MaxTypes, len(types))
	}
	b.WriteByte(byte(len(types)))
	for _, t := range types {
		if err := putStr16(b, []byte(t)); err != nil {
			return err
		}
	}
	return nil
}

// Response cursor: any over-read latches ok=false.
type cursor struct {
	p  []byte
	ok bool
}

func (c *cursor) need(n int) bool {
	if !c.ok || len(c.p) < n {
		c.ok = false
		return false
	}
	return true
}
func (c *cursor) u8() byte {
	if !c.need(1) {
		return 0
	}
	v := c.p[0]
	c.p = c.p[1:]
	return v
}
func (c *cursor) u16() uint16 {
	if !c.need(2) {
		return 0
	}
	v := binary.LittleEndian.Uint16(c.p)
	c.p = c.p[2:]
	return v
}
func (c *cursor) u32() uint32 {
	if !c.need(4) {
		return 0
	}
	v := binary.LittleEndian.Uint32(c.p)
	c.p = c.p[4:]
	return v
}
func (c *cursor) u64() uint64 {
	if !c.need(8) {
		return 0
	}
	v := binary.LittleEndian.Uint64(c.p)
	c.p = c.p[8:]
	return v
}
func (c *cursor) f32() float32 { return math.Float32frombits(c.u32()) }
func (c *cursor) skip(n int) {
	if c.need(n) {
		c.p = c.p[n:]
	}
}
func (c *cursor) bytes(n int) []byte {
	if !c.need(n) {
		return nil
	}
	v := append([]byte(nil), c.p[:n]...)
	c.p = c.p[n:]
	return v
}
func (c *cursor) ref() (string, []byte) {
	t := c.bytes(int(c.u16()))
	id := c.bytes(int(c.u16()))
	return string(t), id
}

// --- request encoders (exported for tests and custom transports) ---

func resolveMode(m SearchMode, terms int, dim int) SearchMode {
	if m != ModeAuto {
		return m
	}
	switch {
	case terms > 0 && dim > 0:
		return ModeHybrid
	case dim > 0:
		return ModeDense
	default:
		return ModeSparse
	}
}

// checkFeatures normalizes one feature set (a Search's, or a Recall feature cue's).
func checkFeatures(terms []uint64, dim int) ([]uint64, error) {
	t := normalizeTerms(terms)
	if len(t) > MaxQueryTerms {
		return nil, fmt.Errorf("arbor: %d query terms, at most %d", len(t), MaxQueryTerms)
	}
	if len(t) == 0 && dim == 0 {
		return nil, errors.New("arbor: a query needs terms or a dense embedding")
	}
	if dim > math.MaxUint16 {
		return nil, fmt.Errorf("arbor: embedding of %d dims exceeds 65535", dim)
	}
	return t, nil
}

func checkSearchShape(mode SearchMode, terms []uint64, dim int) ([]uint64, error) {
	if mode > ModeHybrid {
		return nil, fmt.Errorf("arbor: unknown search mode %d (learned ranking is Recall)", mode)
	}
	return checkFeatures(terms, dim)
}

// Validate checks the request against what the server's Search accepts.
func (q *SearchRequest) Validate() error {
	if _, err := checkSearchShape(q.Mode, q.Terms, len(q.Embedding)); err != nil {
		return err
	}
	if len(q.Types) > MaxTypes {
		return fmt.Errorf("arbor: a type filter names at most %d types, got %d", MaxTypes, len(q.Types))
	}
	return nil
}

// Encode builds the Search body:
// {u16 n, n x u64 term (sorted asc), u32 limit, u8 flags, [u64 iso], [u32 dim, dim x f32],
// [u8 n_types, n_types x (u16 len, type)]}. flags: bit0 iso, bits1..3 search kind, bit4 dense, bit5 types.
func (q *SearchRequest) Encode() ([]byte, error) {
	if len(q.Types) > MaxTypes {
		return nil, fmt.Errorf("arbor: a type filter names at most %d types, got %d", MaxTypes, len(q.Types))
	}
	terms, err := checkSearchShape(q.Mode, q.Terms, len(q.Embedding))
	if err != nil {
		return nil, err
	}
	mode := resolveMode(q.Mode, len(terms), len(q.Embedding))
	return encodeSearchBody(mode, terms, q.Embedding, q.Limit, q.IsolationKey, q.Types)
}

// Frame is the wire frame of this Search (StreamID left for the transport).
func (q *SearchRequest) Frame() (Frame, error) {
	body, err := q.Encode()
	if err != nil {
		return Frame{}, err
	}
	return Frame{Op: OpSearch, EpisodeID: q.Episode, Payload: body}, nil
}

// encodeSearchBody writes the Search body for a resolved mode and normalized terms, sized once.
func encodeSearchBody(mode SearchMode, terms []uint64, emb []float32, limit uint32, iso uint64, types []string) ([]byte, error) {
	size := 2 + 8*len(terms) + 4 + 1
	flags := (mode.Wire() & sfModeMask) << sfModeShift
	if iso != 0 {
		flags |= sfISO
		size += 8
	}
	if len(emb) > 0 {
		flags |= sfDVec
		size += 4 + 4*len(emb)
	}
	if len(types) > 0 {
		flags |= sfTypes
		size++
		for _, t := range types {
			size += 2 + len(t)
		}
	}
	var b bytes.Buffer
	b.Grow(size)
	putU16(&b, uint16(len(terms)))
	w := b.AvailableBuffer()
	for _, id := range terms {
		w = binary.LittleEndian.AppendUint64(w, id)
	}
	b.Write(w)
	putU32(&b, limit)
	b.WriteByte(flags)
	if flags&sfISO != 0 {
		putU64(&b, iso)
	}
	if flags&sfDVec != 0 {
		putDense(&b, emb)
	}
	if flags&sfTypes != 0 {
		if err := putTypes(&b, types); err != nil {
			return nil, err
		}
	}
	return b.Bytes(), nil
}

// Encode builds the Upsert body:
// {ref_type(u16+bytes), ref_id(u16+bytes), u8 flags, u32 text_len + text,
// [0x01 u32 dim + dim x f32], [0x02 u16 n + n x u64 id + n x f32 tf], [0x04 u64 iso],
// [0x08 u32 len + meta], [0x20 provenance]}.
func (r *UpsertRequest) Encode() ([]byte, error) {
	refType := r.RefType
	if refType == "" {
		refType = DefaultRefType
	}
	refID := r.RefID
	if len(refID) == 0 {
		refID = r.ID[:]
	}
	sparse := normalizeSparse(r.Sparse)
	if len(sparse) > math.MaxUint16 {
		return nil, fmt.Errorf("arbor: %d sparse terms exceeds 65535", len(sparse))
	}
	if len(r.Dense) > math.MaxUint16 {
		return nil, fmt.Errorf("arbor: embedding of %d dims exceeds 65535", len(r.Dense))
	}

	var b bytes.Buffer
	if err := putRef(&b, refType, refID); err != nil {
		return nil, err
	}
	var flags byte
	if len(r.Dense) > 0 {
		flags |= ufDense
	}
	if len(sparse) > 0 {
		flags |= ufSparse
	}
	if r.IsolationKey != 0 {
		flags |= ufIso
	}
	if r.Generated {
		flags |= ufProvenance
	}
	b.WriteByte(flags)
	putU32(&b, 0)
	if flags&ufDense != 0 {
		putDense(&b, r.Dense)
	}
	if flags&ufSparse != 0 {
		putU16(&b, uint16(len(sparse)))
		for _, p := range sparse {
			putU64(&b, p.ID)
		}
		for _, p := range sparse {
			putF32(&b, p.Weight)
		}
	}
	if flags&ufIso != 0 {
		putU64(&b, r.IsolationKey)
	}
	if r.Generated {
		b.WriteByte(pfGenerated)
	}
	return b.Bytes(), nil
}

// --- response decoders ---

// decodeSearchHit reads a Search Result frame: {u64 reserved, f32 score, u8 flags, u16 len, type, u16
// len, id}.
func decodeSearchHit(p []byte) (SearchHit, error) {
	c := cursor{p: p, ok: true}
	c.u64()
	h := SearchHit{Score: c.f32()}
	h.Fired = c.u8()&hitFired != 0
	h.RefType, h.RefID = c.ref()
	if !c.ok {
		return SearchHit{}, errors.New("arbor: truncated search result frame")
	}
	if len(h.RefID) == 16 {
		copy(h.ID[:], h.RefID)
	}
	return h, nil
}

// upsertAckLen is the length of an Upsert Ack: {u64 reserved}{u8 flags}.
const upsertAckLen = 9

func decodeUpsertAck(p []byte) (*UpsertResult, error) {
	if len(p) != upsertAckLen {
		return nil, fmt.Errorf("arbor: upsert Ack payload of %d bytes (want %d)", len(p), upsertAckLen)
	}
	return &UpsertResult{Fired: p[8]&hitFired != 0}, nil
}

// searchEndLen is the length of a Search ResultEnd: {u64 episode_id}{u8 returned}{u8 generated}.
const searchEndLen = 10

// decodeSearchEnd reads a Search ResultEnd payload into its episode id and generated count.
func decodeSearchEnd(p []byte) (uint64, uint8, error) {
	if len(p) != searchEndLen {
		return 0, 0, fmt.Errorf("arbor: search ResultEnd payload of %d bytes (want %d)", len(p), searchEndLen)
	}
	return binary.LittleEndian.Uint64(p), p[9], nil
}

// --- connection pool ---

type concreteClient struct {
	cfg      Config
	conns    chan net.Conn
	mu       sync.Mutex
	closed   bool
	streamID uint64
}

// NewClient dials and handshakes one connection to validate the config, then returns a pooled
// client. Each call borrows one connection for exactly one request/response.
func NewClient(cfg Config) (Client, error) {
	return NewClientContext(context.Background(), cfg)
}

// NewClientContext is NewClient with the first dial and handshake bounded by
// ctx. Without a ctx deadline, they are bounded by a 10 s timeout.
func NewClientContext(ctx context.Context, cfg Config) (Client, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	maxConns := cfg.MaxConns
	if maxConns <= 0 {
		maxConns = 10
	}
	c := &concreteClient{cfg: cfg, conns: make(chan net.Conn, maxConns)}
	conn, err := c.dialAndHandshake(ctx)
	if err != nil {
		return nil, err
	}
	c.putConn(conn)
	return c, nil
}

// String describes the client without its credentials.
func (c *concreteClient) String() string { return "arbor.Client{" + c.cfg.redacted() + "}" }

// GoString is String for the %#v form.
func (c *concreteClient) GoString() string { return c.String() }

func (c *concreteClient) getConn(ctx context.Context) (net.Conn, error) {
	c.mu.Lock()
	closed := c.closed
	c.mu.Unlock()
	if closed {
		return nil, errors.New("arbor: client is closed")
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case conn, ok := <-c.conns:
		if !ok {
			return nil, errors.New("arbor: client is closed")
		}
		return conn, nil
	default:
		return c.dialAndHandshake(ctx)
	}
}

func (c *concreteClient) putConn(conn net.Conn) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		conn.Close()
		return
	}
	select {
	case c.conns <- conn:
	default:
		conn.Close()
	}
}

// connectTimeout bounds a dial plus handshake when the caller's ctx has no deadline.
const connectTimeout = 10 * time.Second

func (c *concreteClient) dialAndHandshake(ctx context.Context) (net.Conn, error) {
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, connectTimeout)
		defer cancel()
	}
	if err := c.cfg.validate(); err != nil {
		return nil, err
	}
	netDialer := &net.Dialer{}
	var conn net.Conn
	var err error
	if c.cfg.Plaintext {
		conn, err = netDialer.DialContext(ctx, "tcp", c.cfg.Addr)
	} else {
		d := &tls.Dialer{NetDialer: netDialer, Config: c.cfg.tlsConfig()}
		conn, err = d.DialContext(ctx, "tcp", c.cfg.Addr)
		if err != nil {
			err = fmt.Errorf("%w (TLS is the default; set Config.Plaintext only for a local or trusted-network server without TLS)", err)
		}
	}
	if err != nil {
		return nil, fmt.Errorf("failed to connect to %s: %w", c.cfg.Addr, err)
	}
	// The handshake is bounded by the same deadline as the dial, so a peer that
	// accepts TCP but never answers can't hang the caller.
	setDeadline(conn, ctx)
	done := watch(ctx, conn)
	err = c.performHandshake(conn)
	done()
	if err != nil {
		conn.Close()
		if ctx.Err() != nil {
			return nil, fmt.Errorf("handshake failed: %w", ctx.Err())
		}
		return nil, fmt.Errorf("handshake failed: %w", err)
	}
	return conn, nil
}

// watch makes the request in flight on conn honor ctx cancellation even without a deadline: when
// ctx is done the conn's deadline is set in the past, which fails the blocked read or write. Call
// the returned func when the request is over; it reports whether the conn is still clean (ctx did
// not interrupt it). A conn for which it reports false must be closed, never pooled.
func watch(ctx context.Context, conn net.Conn) (done func() bool) {
	return context.AfterFunc(ctx, func() { _ = conn.SetDeadline(time.Unix(1, 0)) })
}

// finish ends a request on conn: it pools conn when reuse is true and ctx did not interrupt it,
// otherwise closes it, and returns ctx.Err() when cancellation caused err.
func (c *concreteClient) finish(ctx context.Context, conn net.Conn, done func() bool, reuse bool, err error) error {
	clean := done()
	if reuse && clean {
		c.putConn(conn)
	} else {
		conn.Close()
	}
	if err != nil && !reuse && ctx.Err() != nil {
		return ctx.Err()
	}
	return err
}

func setDeadline(conn net.Conn, ctx context.Context) {
	if dl, ok := ctx.Deadline(); ok {
		_ = conn.SetDeadline(dl)
	} else {
		_ = conn.SetDeadline(time.Time{})
	}
}

func (c *concreteClient) write(conn net.Conn, op byte, episode uint64, payload []byte) error {
	f := Frame{Op: op, StreamID: atomic.AddUint64(&c.streamID, 1), EpisodeID: episode, Payload: payload}
	_, err := conn.Write(f.Encode())
	return err
}

func readExpected(conn net.Conn, reqOp, want byte) (Frame, error) {
	f, err := readFrame(conn)
	if err != nil {
		return Frame{}, err
	}
	if f.Op == OpError {
		return Frame{}, &ServerError{Op: reqOp, Message: sanitizeServerMessage(f.Payload)}
	}
	if f.Op != want {
		return Frame{}, fmt.Errorf("arbor: expected op 0x%02x, got 0x%02x", want, f.Op)
	}
	return f, nil
}

// performHandshake: Hello{version u32, sdk_version u32} (no reply) -> Auth{u16+token, u16+ns}
// -> server Capab (read and ignored) -> client Capab{u8 caps} -> Ready.
func (c *concreteClient) performHandshake(conn net.Conn) error {
	hello := make([]byte, 8)
	binary.LittleEndian.PutUint32(hello[0:4], uint32(protocolVersion))
	binary.LittleEndian.PutUint32(hello[4:8], 1)
	if err := c.write(conn, OpHello, EpisodeNone, hello); err != nil {
		return err
	}
	var auth bytes.Buffer
	if err := putStr16(&auth, []byte(c.cfg.Token)); err != nil {
		return err
	}
	if err := putStr16(&auth, []byte(c.cfg.Namespace)); err != nil {
		return err
	}
	if err := c.write(conn, OpAuth, EpisodeNone, auth.Bytes()); err != nil {
		return err
	}
	if _, err := readExpected(conn, OpAuth, OpCapab); err != nil {
		return fmt.Errorf("failed to receive server CAPAB: %w", err)
	}
	if err := c.write(conn, OpCapab, EpisodeNone, []byte{0x07}); err != nil {
		return err
	}
	if _, err := readExpected(conn, OpCapab, OpReady); err != nil {
		return fmt.Errorf("failed to receive READY: %w", err)
	}
	return nil
}

// roundTrip sends one request and expects a single reply frame of op want.
func (c *concreteClient) roundTrip(ctx context.Context, op byte, episode uint64, payload []byte, want byte) (Frame, error) {
	conn, err := c.getConn(ctx)
	if err != nil {
		return Frame{}, err
	}
	setDeadline(conn, ctx)
	done := watch(ctx, conn)
	if err := c.write(conn, op, episode, payload); err != nil {
		return Frame{}, c.finish(ctx, conn, done, false, err)
	}
	f, err := readExpected(conn, op, want)
	if err != nil {
		var se *ServerError
		// An Error reply leaves the connection in sync; any other failure may not.
		return Frame{}, c.finish(ctx, conn, done, errors.As(err, &se), err)
	}
	return f, c.finish(ctx, conn, done, true, nil)
}

// hitCap is the most Result frames a response to a request with the given limit may carry: the
// limit when it is set and sane, else maxResultHits.
func hitCap(limit uint32) int {
	if limit == 0 || limit > maxResultHits {
		return maxResultHits
	}
	return int(limit)
}

// stream sends one request and calls onResult for each Result frame until ResultEnd, whose
// payload it returns. At most maxHits Result frames are accepted, and the response is bounded to
// maxResponseBytes of payload in total. Exceeding either bound, or any other op, drops the
// connection.
func (c *concreteClient) stream(ctx context.Context, op byte, episode uint64, payload []byte, maxHits int, onResult func([]byte) error) ([]byte, error) {
	conn, err := c.getConn(ctx)
	if err != nil {
		return nil, err
	}
	setDeadline(conn, ctx)
	done := watch(ctx, conn)
	if err := c.write(conn, op, episode, payload); err != nil {
		return nil, c.finish(ctx, conn, done, false, err)
	}
	fail := func(err error) ([]byte, error) { return nil, c.finish(ctx, conn, done, false, err) }
	var hits, total int
	for {
		f, err := readFrame(conn)
		if err != nil {
			return fail(err)
		}
		if total += len(f.Payload); total > maxResponseBytes {
			return fail(fmt.Errorf("arbor: response to op 0x%02x exceeds %d bytes", op, maxResponseBytes))
		}
		switch f.Op {
		case OpResult:
			if hits++; hits > maxHits {
				return fail(fmt.Errorf("arbor: server sent more than the %d results allowed for op 0x%02x", maxHits, op))
			}
			if err := onResult(f.Payload); err != nil {
				return fail(err)
			}
		case OpResultEnd:
			return f.Payload, c.finish(ctx, conn, done, true, nil)
		case OpError:
			return nil, c.finish(ctx, conn, done, true, &ServerError{Op: op, Message: sanitizeServerMessage(f.Payload)})
		default:
			return fail(fmt.Errorf("arbor: unexpected response op 0x%02x to op 0x%02x", f.Op, op))
		}
	}
}

// --- ops ---

func (c *concreteClient) Ping(ctx context.Context) error {
	_, err := c.roundTrip(ctx, OpPing, EpisodeNone, nil, OpPong)
	return err
}

func (c *concreteClient) Flush(ctx context.Context) error {
	_, err := c.roundTrip(ctx, OpFlush, EpisodeNone, nil, OpAck)
	return err
}

func (c *concreteClient) Upsert(ctx context.Context, id [16]byte, dense []float32, sparse []TokenWeightPair, isoKey uint64) (*UpsertResult, error) {
	return c.UpsertAtom(ctx, &UpsertRequest{ID: id, Dense: dense, Sparse: sparse, IsolationKey: isoKey})
}

func (c *concreteClient) UpsertAtom(ctx context.Context, req *UpsertRequest) (*UpsertResult, error) {
	body, err := req.Encode()
	if err != nil {
		return nil, err
	}
	ack, err := c.roundTrip(ctx, OpUpsert, req.Episode, body, OpAck)
	if err != nil {
		return nil, err
	}
	return decodeUpsertAck(ack.Payload)
}

func (c *concreteClient) Delete(ctx context.Context, id [16]byte) error {
	return c.DeleteIso(ctx, id, 0)
}

func (c *concreteClient) DeleteIso(ctx context.Context, id [16]byte, isoKey uint64) error {
	return c.DeleteRefIso(ctx, DefaultRefType, id[:], isoKey)
}

func (c *concreteClient) DeleteRef(ctx context.Context, refType string, refID []byte) error {
	return c.DeleteRefIso(ctx, refType, refID, 0)
}

// DeleteRefIso body: {ref_type, ref_id}[u8 flags=dfIso, u64 iso]; no trailer when isoKey is 0.
func (c *concreteClient) DeleteRefIso(ctx context.Context, refType string, refID []byte, isoKey uint64) error {
	var b bytes.Buffer
	if err := putRef(&b, refType, refID); err != nil {
		return err
	}
	if isoKey != 0 {
		b.WriteByte(dfIso)
		putU64(&b, isoKey)
	}
	_, err := c.roundTrip(ctx, OpDelete, EpisodeNone, b.Bytes(), OpAck)
	return err
}

// Search sends req.Frame() and collects one SearchHit per Result frame.
func (c *concreteClient) Search(ctx context.Context, req *SearchRequest) (*SearchResult, error) {
	f, err := req.Frame()
	if err != nil {
		return nil, err
	}
	res := &SearchResult{}
	end, err := c.stream(ctx, f.Op, f.EpisodeID, f.Payload, hitCap(req.Limit), func(p []byte) error {
		h, err := decodeSearchHit(p)
		if err == nil {
			res.Hits = append(res.Hits, h)
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	if res.EpisodeID, res.Generated, err = decodeSearchEnd(end); err != nil {
		return nil, err
	}
	return res, nil
}

func (c *concreteClient) Close() error {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil
	}
	c.closed = true
	close(c.conns)
	c.mu.Unlock()
	for conn := range c.conns {
		conn.Close()
	}
	return nil
}

// DefaultClient is the global fallback client.
//
// Deprecated: assigning it directly is not safe for concurrent use. Use SetGlobalClient and
// GlobalClient (or Current), which are. A value assigned here is seen only while no client has
// been set with SetGlobalClient.
var DefaultClient Client

type clientHolder struct{ c Client }

var globalClient atomic.Pointer[clientHolder]

// SetGlobalClient sets the global fallback client instance. It is safe for concurrent use.
func SetGlobalClient(c Client) {
	globalClient.Store(&clientHolder{c})
}

// GlobalClient returns the global client instance. It is safe for concurrent use.
func GlobalClient() Client {
	if h := globalClient.Load(); h != nil {
		return h.c
	}
	return DefaultClient
}

type contextKey struct{}

// WithClient returns a context carrying the Client.
func WithClient(ctx context.Context, c Client) context.Context {
	return context.WithValue(ctx, contextKey{}, c)
}

// Current retrieves the Client from the context, falling back to GlobalClient.
func Current(ctx context.Context) Client {
	if c, ok := ctx.Value(contextKey{}).(Client); ok && c != nil {
		return c
	}
	return GlobalClient()
}
