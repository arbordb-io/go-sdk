package arbor

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"net"
	"reflect"
	"strings"
	"testing"
	"time"
)

// ---- ARQL ----

func TestParseARQL_Basic(t *testing.T) {
	req, err := ParseARQL(`
		find
		text "Apple apple pie"
		top 10
	`)
	if err != nil {
		t.Fatalf("unexpected error parsing ARQL: %v", err)
	}
	if req.Limit != 10 {
		t.Errorf("Limit = %d, want 10", req.Limit)
	}
	if req.Episode != EpisodeNone {
		t.Errorf("no episode clause must leave Episode 0, got %d", req.Episode)
	}
	want := []uint64{TermID("apple"), TermID("pie")}
	if !reflect.DeepEqual(normalizeTerms(req.Terms), normalizeTerms(want)) {
		t.Errorf("terms = %v, want %v", req.Terms, want)
	}
}

func TestParseARQL_Bindings(t *testing.T) {
	req, err := ParseARQL(`
		find
		dense $my_vec
		sparse $my_terms
		iso $my_iso
		types $my_types
		episode $ep
	`,
		Bind("my_vec", []float32{0.1, 0.2, 0.3}),
		Bind("my_terms", []uint64{42, 7}),
		Bind("my_iso", HashIsolationKey([]byte("tenant-99"))),
		Bind("my_types", []string{"doc", "msg"}),
		Bind("ep", uint64(77)),
	)
	if err != nil {
		t.Fatalf("unexpected error parsing ARQL: %v", err)
	}
	if !reflect.DeepEqual(req.Embedding, []float32{0.1, 0.2, 0.3}) {
		t.Errorf("embedding = %v", req.Embedding)
	}
	if !reflect.DeepEqual(req.Terms, []uint64{42, 7}) {
		t.Errorf("terms = %v", req.Terms)
	}
	if req.IsolationKey != HashIsolationKey([]byte("tenant-99")) {
		t.Errorf("iso = %d", req.IsolationKey)
	}
	if !reflect.DeepEqual(req.Types, []string{"doc", "msg"}) {
		t.Errorf("types = %v", req.Types)
	}
	if req.Episode != 77 {
		t.Errorf("episode = %d", req.Episode)
	}
	if req.Mode != ModeAuto {
		t.Errorf("mode = %v, want auto", req.Mode)
	}
}

func TestParseARQL_LiteralsAndModes(t *testing.T) {
	req, err := ParseARQL(`search mode sparse sparse "3, 1 2" iso 12345 types doc,msg top 5 episode 9`)
	if err != nil {
		t.Fatal(err)
	}
	if req.Mode != ModeSparse || !reflect.DeepEqual(req.Terms, []uint64{3, 1, 2}) || req.IsolationKey != 12345 ||
		!reflect.DeepEqual(req.Types, []string{"doc", "msg"}) || req.Limit != 5 || req.Episode != 9 {
		t.Errorf("unexpected request %+v", req)
	}
}

func TestParseARQL_EpisodeNewOpensEpisode(t *testing.T) {
	req, err := ParseARQL(`find text hello episode new`)
	if err != nil {
		t.Fatal(err)
	}
	if req.Episode == EpisodeNone {
		t.Error("episode new must open a non-zero episode")
	}
}

func TestParseARQL_FallbackMock(t *testing.T) {
	req, err := ParseARQL("find dense $vec sparse $tokens")
	if err != nil {
		t.Fatalf("unexpected error parsing ARQL: %v", err)
	}
	if len(req.Embedding) != 1536 {
		t.Errorf("expected default embedding of size 1536, got %d", len(req.Embedding))
	}
	if !reflect.DeepEqual(req.Terms, []uint64{1, 2}) {
		t.Errorf("expected placeholder terms, got %v", req.Terms)
	}
}

func TestParseARQL_ValidationErrors(t *testing.T) {
	tests := []struct {
		name     string
		query    string
		bindings []Binding
		contains string
	}{
		{"missing find", "top 10", nil, "start with 'search' or 'find'"},
		{"mode learned is Recall", "find text hi mode learned", nil, "Recall"},
		{"namespace token", "find ns text hi", nil, "unknown ARQL keyword"},
		{"no terms or vector", "find", nil, "terms or a dense"},
		{"unknown keyword", "find unknown_keyword 10", nil, "unknown ARQL keyword"},
		{"mode dense without dense clause", "find text hi mode dense", nil, "requires a 'dense'"},
		{"mode hybrid without vector", "find text hi mode hybrid", nil, "hybrid requires"},
		{"unbound variable", "find dense $my_vec", nil, "not bound"},
		{"unknown keyword", "find text hi ef 120", nil, "unknown ARQL keyword"},
		{"expand removed", "find text hi expand 2", nil, "not supported"},
		{"hops removed", "find text hi hops 2", nil, "not supported"},
		{"hop_min removed", "find text hi hop_min 0.5", nil, "not supported"},
		{"weighted literal", "find sparse 1:0.5", nil, "carry no weights"},
		{"weighted binding", "find sparse $t", []Binding{Bind("t", []TokenWeightPair{{ID: 1, Weight: 1}})}, "carry no weights"},
		{"too many types", "find text hi types a,b,c,d,e,f,g,h,i", nil, "types names"},
		{"learn removed", "find text hi learn on", nil, "use `episode new`"},
		{"bad episode", "find text hi episode x", nil, "invalid episode"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ParseARQL(tt.query, tt.bindings...)
			if err == nil {
				t.Fatalf("expected parsing error for: %s", tt.query)
			}
			if !strings.Contains(err.Error(), tt.contains) {
				t.Errorf("error %q does not mention %q", err, tt.contains)
			}
		})
	}
}

// ---- tokenizer ----

func TestTermIDIsFNV1a64(t *testing.T) {
	// Published FNV-1a 64 vectors.
	if got := TermID(""); got != 0xcbf29ce484222325 {
		t.Errorf("TermID(\"\") = %#x", got)
	}
	if got := TermID("a"); got != 0xaf63dc4c8601ec8c {
		t.Errorf("TermID(\"a\") = %#x", got)
	}
}

func TestTokenizeMatchesEngineReference(t *testing.T) {
	// Mirrors the engine's reference tokenizer checks.
	pairs := Tokenize("Apple apple, APPLE pie")
	if len(pairs) != 2 {
		t.Fatalf("got %d terms, want 2", len(pairs))
	}
	for _, p := range pairs {
		want := float32(1)
		if p.ID == TermID("apple") {
			want = 3
		}
		if p.Weight != want {
			t.Errorf("tf(%d) = %v, want %v", p.ID, p.Weight, want)
		}
	}
	if pairs[0].ID >= pairs[1].ID {
		t.Error("terms must be sorted ascending")
	}

	l1 := strings.Repeat("x", 64) + "aaaaaa"
	l2 := strings.Repeat("x", 64) + "bbbbbb"
	long := Tokenize(l1 + " " + l2)
	if len(long) != 1 || long[0].Weight != 2 || long[0].ID != TermID(strings.Repeat("x", 64)) {
		t.Errorf("64-byte truncation mismatch: %+v", long)
	}

	if n := len(Tokenize("  ,.;  ")); n != 0 {
		t.Errorf("separators only: %d terms", n)
	}
	// Single characters are kept; non-ASCII bytes separate.
	got := TermIDs(Tokenize("a café"))
	want := normalizeTerms([]uint64{TermID("a"), TermID("caf")})
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

// ---- wire encoders ----

func le16(v uint16) []byte   { return binary.LittleEndian.AppendUint16(nil, v) }
func le32(v uint32) []byte   { return binary.LittleEndian.AppendUint32(nil, v) }
func le64(v uint64) []byte   { return binary.LittleEndian.AppendUint64(nil, v) }
func lef32(v float32) []byte { return le32(math.Float32bits(v)) }
func cat(parts ...[]byte) []byte {
	return bytes.Join(parts, nil)
}

func TestFrameHeaderLayout(t *testing.T) {
	f := Frame{Op: OpSearch, Flags: 0x02, StreamID: 0x0102030405060708, EpisodeID: 0x1112131415161718, Payload: []byte{0xAA}}
	b := f.Encode()
	want := cat([]byte("RBRA"), le16(1), []byte{0x20, 0x02}, le64(0x0102030405060708), le64(0x1112131415161718), le32(1), []byte{0xAA})
	if !bytes.Equal(b, want) {
		t.Fatalf("header\n got %x\nwant %x", b, want)
	}
	back, err := readFrame(bytes.NewReader(b))
	if err != nil || back.EpisodeID != f.EpisodeID || back.StreamID != f.StreamID || back.Op != f.Op {
		t.Fatalf("round trip: %+v %v", back, err)
	}
}

func TestSearchEncode(t *testing.T) {
	q := &SearchRequest{Terms: []uint64{9, 3, 9}, Limit: 7, Embedding: []float32{0.5, -1}, IsolationKey: 0xABCD, Types: []string{"doc"}}
	b, err := q.Encode()
	if err != nil {
		t.Fatal(err)
	}
	// Auto with terms and a vector is Hybrid, wire 2.
	flags := byte(0x01 | 2<<1 | 0x10 | 0x20)
	want := cat(le16(2), le64(3), le64(9), le32(7), []byte{flags}, le64(0xABCD),
		le32(2), lef32(0.5), lef32(-1), []byte{1}, le16(3), []byte("doc"))
	if !bytes.Equal(b, want) {
		t.Fatalf("search body\n got %x\nwant %x", b, want)
	}

	// Sparse-only, no iso: flags carry only the keyword bits.
	b, _ = (&SearchRequest{Terms: []uint64{1}}).Encode()
	if !bytes.Equal(b, cat(le16(1), le64(1), le32(0), []byte{0x00})) {
		t.Fatalf("sparse body %x", b)
	}
	// Dense-only auto resolves to the vector bits.
	b, _ = (&SearchRequest{Embedding: []float32{1}}).Encode()
	if !bytes.Equal(b, cat(le16(0), le32(0), []byte{1<<1 | 0x10}, le32(1), lef32(1))) {
		t.Fatalf("dense body %x", b)
	}
	for _, tc := range []struct {
		mode SearchMode
		wire byte
	}{{ModeSparse, 0}, {ModeDense, 1}, {ModeHybrid, 2}} {
		b, err := (&SearchRequest{Mode: tc.mode, Terms: []uint64{1}, Embedding: []float32{1}}).Encode()
		if err != nil || (b[2+8+4]>>1)&0x07 != tc.wire || b[2+8+4]&0xC0 != 0 {
			t.Errorf("mode %d: flags %#x %v, want wire value %d", tc.mode, b[2+8+4], err, tc.wire)
		}
	}
	if _, err := (&SearchRequest{}).Encode(); err == nil {
		t.Error("an empty search must be rejected client-side")
	}
	many := make([]uint64, MaxQueryTerms+1)
	for i := range many {
		many[i] = uint64(i)
	}
	if _, err := (&SearchRequest{Terms: many}).Encode(); err == nil {
		t.Error("more than 256 terms must be rejected")
	}
	if _, err := (&SearchRequest{Mode: ModeHybrid + 1, Terms: []uint64{1}}).Encode(); err == nil || !strings.Contains(err.Error(), "Recall") {
		t.Errorf("an unknown mode must be refused, got %v", err)
	}
	f, err := (&SearchRequest{Terms: []uint64{1}, Episode: 4}).Frame()
	if err != nil || f.Op != 0x20 || f.EpisodeID != 4 || !bytes.Equal(f.Payload, cat(le16(1), le64(1), le32(0), []byte{0x00})) {
		t.Errorf("search frame %+v %v", f, err)
	}
}

func featureCue(terms []uint64, emb ...float32) []byte {
	b := cat([]byte{1}, le16(uint16(len(terms))))
	for _, id := range terms {
		b = append(b, le64(id)...)
	}
	b = append(b, le32(uint32(len(emb)))...)
	for _, f := range emb {
		b = append(b, lef32(f)...)
	}
	return b
}

func refCue(typ, id string) []byte {
	return cat([]byte{2}, refBytes(typ, id))
}

func TestRecallEncode(t *testing.T) {
	r := &RecallRequest{
		Cues:  []Cue{{Terms: []uint64{9, 3, 9}, Embedding: []float32{0.5}}, {Ref: &Ref{Type: "doc", ID: []byte("a")}}},
		Limit: 7, IsolationKey: 0xABCD, Types: []string{"doc"}, Episode: 11,
	}
	f, err := r.Frame()
	if err != nil {
		t.Fatal(err)
	}
	want := cat([]byte{2}, featureCue([]uint64{3, 9}, 0.5), refCue("doc", "a"), le32(7), []byte{0x01 | 0x02}, le64(0xABCD), []byte{1}, le16(3), []byte("doc"))
	if f.Op != 0x24 || f.EpisodeID != 11 || !bytes.Equal(f.Payload, want) {
		t.Fatalf("recall frame op=0x%02x ep=%d\n got %x\nwant %x", f.Op, f.EpisodeID, f.Payload, want)
	}
	// Terms only, embedding only, reference only: each cue carries its own layout, dim 0 included.
	for _, tc := range []struct {
		name string
		cue  Cue
		want []byte
	}{
		{"terms", Cue{Terms: []uint64{1}}, featureCue([]uint64{1})},
		{"embedding", Cue{Embedding: []float32{1}}, featureCue(nil, 1)},
		{"reference", Cue{Ref: &Ref{Type: "uuid", ID: []byte("0123456789abcdef")}}, refCue("uuid", "0123456789abcdef")},
		{"carried", Cue{Ref: &Ref{Type: "doc", ID: []byte("a")}, Carried: true}, cat([]byte{3}, refBytes("doc", "a"))},
	} {
		b, err := (&RecallRequest{Cues: []Cue{tc.cue}}).Encode()
		if err != nil || !bytes.Equal(b, cat([]byte{1}, tc.want, le32(0), []byte{0})) {
			t.Errorf("%s cue: %x %v", tc.name, b, err)
		}
	}
	// NewEpisode is flag bit2 with header episode 0.
	f, err = (&RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}, NewEpisode: true}).Frame()
	if err != nil || f.EpisodeID != EpisodeNone || !bytes.Equal(f.Payload, cat([]byte{1}, featureCue([]uint64{1}), le32(0), []byte{0x04})) {
		t.Errorf("new-episode recall %+v %v", f, err)
	}
	// Eight cues is the cap.
	eight := make([]Cue, MaxCues)
	for i := range eight {
		eight[i] = Cue{Terms: []uint64{uint64(i + 1)}}
	}
	if b, err := (&RecallRequest{Cues: eight}).Encode(); err != nil || b[0] != MaxCues {
		t.Errorf("eight cues: %v", err)
	}
	carry := func(n int) []Cue {
		q := []Cue{{Terms: []uint64{1}}}
		for i := 0; i < n; i++ {
			q = append(q, Cue{Ref: &Ref{Type: "doc", ID: []byte{byte('a' + i)}}, Carried: true})
		}
		return q
	}
	// Three carried cues is the cap; a carried cue keeps its place among the others.
	b, err := (&RecallRequest{Cues: carry(MaxCarried)}).Encode()
	if want := cat([]byte{4}, featureCue([]uint64{1}), []byte{3}, refBytes("doc", "a"), []byte{3}, refBytes("doc", "b"), []byte{3}, refBytes("doc", "c"), le32(0), []byte{0}); err != nil || !bytes.Equal(b, want) {
		t.Errorf("three carried cues:\n got %x\nwant %x (%v)", b, want, err)
	}

	many := make([]uint64, MaxQueryTerms+1)
	for i := range many {
		many[i] = uint64(i)
	}
	for _, tc := range []struct {
		name string
		req  RecallRequest
		msg  string
	}{
		{"no cues", RecallRequest{}, "1..8 cues"},
		{"nine cues", RecallRequest{Cues: append(eight, Cue{Terms: []uint64{1}})}, "1..8 cues"},
		{"empty cue", RecallRequest{Cues: []Cue{{Terms: []uint64{1}}, {}}}, "cue 1"},
		{"ref and features", RecallRequest{Cues: []Cue{{Terms: []uint64{1}, Ref: &Ref{Type: "doc", ID: []byte("a")}}}}, "one or the other"},
		{"ref without id", RecallRequest{Cues: []Cue{{Ref: &Ref{Type: "doc"}}}}, "non-empty type and id"},
		{"ref without type", RecallRequest{Cues: []Cue{{Ref: &Ref{ID: []byte("a")}}}}, "non-empty type and id"},
		{"too many terms", RecallRequest{Cues: []Cue{{Terms: many}}}, "at most 256"},
		{"too many types", RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}, Types: []string{"a", "b", "c", "d", "e", "f", "g", "h", "i"}}, "at most 8 types"},
		{"new episode with episode", RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}, Episode: 3, NewEpisode: true}, "NewEpisode"},
		{"four carried", RecallRequest{Cues: carry(MaxCarried + 1)}, "at most 3 carried cues"},
		{"carried features", RecallRequest{Cues: []Cue{{Terms: []uint64{1}, Carried: true}}}, "only a reference is carried"},
	} {
		if _, err := tc.req.Frame(); err == nil || !strings.Contains(err.Error(), tc.msg) {
			t.Errorf("%s: want error containing %q, got %v", tc.name, tc.msg, err)
		}
	}
}

func TestLearnFrame(t *testing.T) {
	drew := []Ref{{Type: "doc", ID: []byte("a")}, {Type: "uuid", ID: []byte("0123456789abcdef")}}
	f, err := (&LearnRequest{Episode: 9, Acted: true, Reward: RewardOf(1), DrewOn: drew, Close: true}).Frame()
	if err != nil {
		t.Fatal(err)
	}
	want := cat([]byte{0x01 | 0x02 | 0x04 | 0x08}, lef32(1), []byte{2}, refBytes("doc", "a"), refBytes("uuid", "0123456789abcdef"))
	if wf := (Frame{Op: OpLearn, EpisodeID: 9, Payload: want}); !reflect.DeepEqual(f, wf) || f.Op != 0x12 {
		t.Fatalf("learn frame %+v, want %+v (acted, reward, drew-on, close)", f, wf)
	}
	for _, tc := range []struct {
		name string
		req  LearnRequest
		want []byte
	}{
		{"reward -1", LearnRequest{Episode: 9, Reward: RewardOf(-1)}, cat([]byte{0x02}, lef32(-1))},
		{"zero reward is a reward", LearnRequest{Episode: 9, Reward: RewardOf(0)}, cat([]byte{0x02}, lef32(0))},
		{"acted", LearnRequest{Episode: 9, Acted: true}, []byte{0x01}},
		{"close", LearnRequest{Episode: 9, Close: true}, []byte{0x04}},
		{"acted and close", LearnRequest{Episode: 9, Acted: true, Close: true}, []byte{0x05}},
		{"drew-on only", LearnRequest{Episode: 9, DrewOn: drew[:1]}, cat([]byte{0x08, 1}, refBytes("doc", "a"))},
	} {
		f, err := tc.req.Frame()
		if err != nil || f.Op != OpLearn || f.EpisodeID != 9 || !bytes.Equal(f.Payload, tc.want) {
			t.Errorf("%s: %+v %v, want payload %x", tc.name, f, err, tc.want)
		}
	}
	if _, err := (&LearnRequest{Acted: true}).Frame(); !errors.Is(err, ErrNoEpisode) {
		t.Errorf("EpisodeNone must be refused, got %v", err)
	}
	if _, err := (&LearnRequest{Episode: 9}).Frame(); err == nil {
		t.Error("a learn request with nothing to teach must be rejected")
	}
	sixteen := make([]Ref, MaxDrewOn)
	for i := range sixteen {
		sixteen[i] = Ref{Type: "doc", ID: []byte{byte('a' + i)}}
	}
	if f, err := (&LearnRequest{Episode: 9, DrewOn: sixteen}).Frame(); err != nil || f.Payload[1] != MaxDrewOn {
		t.Errorf("sixteen drew-on: %v", err)
	}
	for _, tc := range []struct {
		name string
		req  LearnRequest
		msg  string
	}{
		{"NaN reward", LearnRequest{Episode: 9, Reward: RewardOf(float32(math.NaN()))}, "[-1, 1]"},
		{"reward above 1", LearnRequest{Episode: 9, Reward: RewardOf(1.5)}, "[-1, 1]"},
		{"reward below -1", LearnRequest{Episode: 9, Reward: RewardOf(-3)}, "[-1, 1]"},
		{"empty drew-on", LearnRequest{Episode: 9, DrewOn: []Ref{}}, "1..16 references"},
		{"seventeen drew-on", LearnRequest{Episode: 9, DrewOn: append(sixteen, drew[0])}, "1..16 references"},
		{"drew-on without type", LearnRequest{Episode: 9, DrewOn: []Ref{{ID: []byte("a")}}}, "non-empty type and id"},
		{"drew-on without id", LearnRequest{Episode: 9, DrewOn: []Ref{{Type: "doc"}}}, "non-empty type and id"},
		{"drew-on long id", LearnRequest{Episode: 9, DrewOn: []Ref{{Type: "doc", ID: make([]byte, math.MaxUint16+1)}}}, "u16 length"},
	} {
		if _, err := tc.req.Frame(); err == nil || !strings.Contains(err.Error(), tc.msg) {
			t.Errorf("%s: want error containing %q, got %v", tc.name, tc.msg, err)
		}
	}
}

func TestLearnScopedReward(t *testing.T) {
	drew := []Ref{{Type: "doc", ID: []byte("a")}}
	f, err := (&LearnRequest{Episode: 9, Reward: RewardOf(-1), DrewOn: drew, ScopedReward: true}).Frame()
	want := cat([]byte{0x02 | 0x08 | 0x20}, lef32(-1), []byte{1}, refBytes("doc", "a"))
	if err != nil || !bytes.Equal(f.Payload, want) {
		t.Fatalf("scoped frame %x %v, want %x", f.Payload, err, want)
	}
	f, err = (&LearnRequest{Episode: 9, Acted: true, Close: true, Reward: RewardOf(0.5), DrewOn: drew, ScopedReward: true}).Frame()
	if err != nil || f.Payload[0] != 0x01|0x02|0x04|0x08|0x20 {
		t.Fatalf("scoped with acted+close: %x %v", f.Payload, err)
	}
	// Unscoped encodings are unchanged: no 0x20 bit.
	f, _ = (&LearnRequest{Episode: 9, Reward: RewardOf(-1), DrewOn: drew}).Frame()
	if f.Payload[0] != 0x0a {
		t.Errorf("unscoped flags %#x, want 0x0a", f.Payload[0])
	}
	for _, tc := range []struct {
		name string
		req  LearnRequest
		msg  string
	}{
		{"no reward", LearnRequest{Episode: 9, DrewOn: drew, ScopedReward: true}, "requires Reward"},
		{"no drew-on", LearnRequest{Episode: 9, Reward: RewardOf(1), ScopedReward: true}, "non-empty DrewOn"},
		{"empty drew-on", LearnRequest{Episode: 9, Reward: RewardOf(1), DrewOn: []Ref{}, ScopedReward: true}, "non-empty DrewOn"},
		{"neither", LearnRequest{Episode: 9, Acted: true, ScopedReward: true}, "requires Reward"},
	} {
		if _, err := tc.req.Frame(); err == nil || !strings.Contains(err.Error(), tc.msg) {
			t.Errorf("%s: want %q, got %v", tc.name, tc.msg, err)
		}
	}
}

func TestUpsertEncode(t *testing.T) {
	r := &UpsertRequest{
		RefType: "ticket", RefID: []byte("t-1"),
		Dense:        []float32{1},
		Sparse:       []TokenWeightPair{{ID: 5, Weight: 1}, {ID: 2, Weight: 2}, {ID: 5, Weight: 1}},
		IsolationKey: 77,
		Generated:    true,
	}
	b, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	want := cat(le16(6), []byte("ticket"), le16(3), []byte("t-1"), []byte{0x01 | 0x02 | 0x04 | 0x20},
		le32(0),
		le32(1), lef32(1),
		le16(2), le64(2), le64(5), lef32(2), lef32(2),
		le64(77),
		[]byte{pfGenerated})
	if !bytes.Equal(b, want) {
		t.Fatalf("upsert body\n got %x\nwant %x", b, want)
	}

	// Default reference: {"uuid", 16-byte id}.
	var id [16]byte
	id[0] = 0xEE
	b, _ = (&UpsertRequest{ID: id}).Encode()
	if !bytes.Equal(b, cat(le16(4), []byte("uuid"), le16(16), id[:], []byte{0}, le32(0))) {
		t.Fatalf("default ref body %x", b)
	}
}

// ---- client against a scripted in-process server ----

type fakeServer struct {
	ln       net.Listener
	requests chan Frame
	handle   func(req Frame) []Frame
	capab    []byte // the server CAPAB payload; nil reports no reader
	auths    chan []byte
}

func newFakeServer(t *testing.T, handle func(req Frame) []Frame) *fakeServer {
	t.Helper()
	return newFakeServerCapab(t, nil, handle)
}

// newFakeServerCapab is newFakeServer reporting capab in its CAPAB frame.
func newFakeServerCapab(t *testing.T, capab []byte, handle func(req Frame) []Frame) *fakeServer {
	t.Helper()
	return newFakeServerListener(t, capab, handle, nil)
}

// newFakeServerListener is newFakeServerCapab with wrap applied to the listener (e.g. tls.NewListener).
func newFakeServerListener(t *testing.T, capab []byte, handle func(req Frame) []Frame, wrap func(net.Listener) net.Listener) *fakeServer {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	if wrap != nil {
		ln = wrap(ln)
	}
	s := &fakeServer{ln: ln, requests: make(chan Frame, 64), auths: make(chan []byte, 64), handle: handle, capab: capab}
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go s.serve(conn)
		}
	}()
	t.Cleanup(func() { ln.Close() })
	return s
}

func (s *fakeServer) serve(conn net.Conn) {
	defer conn.Close()
	for {
		f, err := readFrame(conn)
		if err != nil {
			return
		}
		var replies []Frame
		switch f.Op {
		case OpHello:
		case OpAuth:
			s.auths <- f.Payload
			replies = []Frame{{Op: OpCapab, Payload: s.capab}}
		case OpCapab:
			replies = []Frame{{Op: OpReady}}
		default:
			s.requests <- f
			replies = s.handle(f)
		}
		for _, r := range replies {
			r.StreamID = f.StreamID
			if _, err := conn.Write(r.Encode()); err != nil {
				return
			}
		}
	}
}

func (s *fakeServer) client(t *testing.T) Client {
	t.Helper()
	c, err := NewClient(Config{Addr: s.ln.Addr().String(), Token: "tok", Namespace: "default", Plaintext: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func searchHit(score float32, hit byte, typ, id string) []byte {
	return cat(reserved(8), lef32(score), []byte{hit}, refBytes(typ, id))
}

func refBytes(typ, id string) []byte {
	return cat(le16(uint16(len(typ))), []byte(typ), le16(uint16(len(id))), []byte(id))
}

func TestClientSearchRoundTrip(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		return []Frame{
			{Op: OpResult, Payload: searchHit(0.75, 0x08, "doc", "a")},
			{Op: OpResult, Payload: searchHit(0.5, 0, "uuid", "0123456789abcdef")},
			{Op: OpResultEnd, Payload: searchEnd(req.EpisodeID, 2, 1)},
		}
	})
	c := srv.client(t)
	res, err := c.Search(context.Background(), &SearchRequest{Terms: QueryTerms("hello"), Episode: 42})
	if err != nil {
		t.Fatal(err)
	}
	req := <-srv.requests
	if req.Op != OpSearch || req.EpisodeID != 42 {
		t.Errorf("request op/episode = 0x%02x/%d", req.Op, req.EpisodeID)
	}
	if res.EpisodeID != 42 || len(res.Hits) != 2 || res.Generated != 1 {
		t.Fatalf("result %+v", res)
	}
	h := res.Hits[0]
	if h.Score != 0.75 || !h.Fired || h.RefType != "doc" || string(h.RefID) != "a" {
		t.Errorf("hit0 %+v", h)
	}
	if res.Hits[1].Fired || string(res.Hits[1].ID[:]) != "0123456789abcdef" {
		t.Errorf("16-byte ref not mirrored into ID: %+v", res.Hits[1])
	}
}

func TestClientServerErrorKeepsConnection(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		if req.Op == OpSearch {
			return []Frame{{Op: OpError, Payload: []byte("malformed search")}}
		}
		return []Frame{{Op: OpPong}}
	})
	c := srv.client(t)
	_, err := c.Search(context.Background(), &SearchRequest{Terms: []uint64{1}})
	var se *ServerError
	if !errors.As(err, &se) || se.Message != "malformed search" || se.Op != OpSearch {
		t.Fatalf("want ServerError, got %v", err)
	}
	<-srv.requests
	if err := c.Ping(context.Background()); err != nil {
		t.Fatalf("ping after error: %v", err)
	}
}

// recallHit lays out a Recall Result frame with its reserved bytes filled, so the decoder is seen
// to skip them.
func recallHit(hit, cues byte, typ, id string) []byte {
	return cat(reserved(8), []byte{hit, cues}, refBytes(typ, id), reserved(10))
}

func TestClientRecallRoundTrip(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		return []Frame{
			{Op: OpResult, Payload: recallHit(0x01, 0x03, "doc", "b")},
			{Op: OpResult, Payload: recallHit(0x03, 0x00, "uuid", "0123456789abcdef")},
			{Op: OpResult, Payload: recallHit(0x08, 0x02, "doc", "c")},
			{Op: OpResultEnd, Payload: recallEnd(req.EpisodeID, 1, 0, 0, 0)},
		}
	})
	c := srv.client(t)
	req := &RecallRequest{Cues: []Cue{{Terms: QueryTerms("apple pie")}, {Ref: &Ref{Type: "doc", ID: []byte("a")}}}, Limit: 3, Episode: 31}
	res, err := c.Recall(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	f := <-srv.requests
	want, _ := req.Encode()
	if f.Op != OpRecall || f.EpisodeID != 31 || !bytes.Equal(f.Payload, want) {
		t.Errorf("recall frame op=0x%02x ep=%d body=%x", f.Op, f.EpisodeID, f.Payload)
	}
	if res.EpisodeID != 31 || len(res.Hits) != 3 {
		t.Fatalf("result %+v", res)
	}
	if h := res.Hits[0]; !h.Learned || h.Fired || h.Cues != 0x03 || h.RefType != "doc" || string(h.RefID) != "b" {
		t.Errorf("hit0 %+v", h)
	}
	if h := res.Hits[1]; !h.Learned || h.Cues != 0 || string(h.ID[:]) != "0123456789abcdef" {
		t.Errorf("hit1 (learned with no cue, 16-byte ref mirrored into ID) %+v", h)
	}
	if h := res.Hits[2]; h.Learned || !h.Fired || h.Generated || h.Cues != 0x02 || string(h.RefID) != "c" {
		t.Errorf("hit2 (found by a cue, fired) %+v", h)
	}
	if want := (RecallLearning{Outcome: LearningApplied}); res.Learning != want {
		t.Errorf("learning %+v, want %+v", res.Learning, want)
	}
}

func TestClientRecallNewEpisode(t *testing.T) {
	const minted = 0xFEEDFACE
	srv := newFakeServer(t, func(req Frame) []Frame {
		return []Frame{{Op: OpResultEnd, Payload: recallEnd(minted, 3, 0, 0, 0)}}
	})
	c := srv.client(t)
	res, err := c.Recall(context.Background(), &RecallRequest{Cues: []Cue{{Embedding: []float32{1}}}, NewEpisode: true})
	if err != nil {
		t.Fatal(err)
	}
	f := <-srv.requests
	if f.EpisodeID != EpisodeNone || f.Payload[len(f.Payload)-1] != 0x04 {
		t.Errorf("new-episode frame ep=%d body=%x", f.EpisodeID, f.Payload)
	}
	if res.EpisodeID != minted || len(res.Hits) != 0 || res.Learning.Outcome != LearningAbsent {
		t.Errorf("result %+v", res)
	}
}

func TestClientRecallMalformedHit(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		if req.Op == OpPing {
			return []Frame{{Op: OpPong}}
		}
		return []Frame{{Op: OpResult, Payload: recallHit(1, 1, "doc", "b")[:11]}, {Op: OpResultEnd, Payload: recallEnd(0, 3, 0, 0, 0)}}
	})
	c := srv.client(t)
	if _, err := c.Recall(context.Background(), &RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}}); err == nil || !strings.Contains(err.Error(), "truncated recall result") {
		t.Fatalf("want truncated-hit error, got %v", err)
	}
	<-srv.requests
	if err := c.Ping(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func searchEnd(ep uint64, returned, generated uint8) []byte {
	return cat(le64(ep), []byte{returned, generated})
}

var learnAck = []byte{0, 0, 0, 0}

// reserved is n bytes of uniform filler for fields the SDK skips, so a decoder that reads them
// shows up as a wrong value.
func reserved(n int) []byte {
	return bytes.Repeat([]byte{0xAA}, n)
}

// recallEnd lays out a Recall ResultEnd with capped zero and every reserved byte filled.
func recallEnd(ep uint64, outcome, carried, generated, genCues uint8) []byte {
	return cat(le64(ep), []byte{outcome}, reserved(11), []byte{0, carried, generated, genCues}, reserved(2))
}

func TestClientRecallLearningEnd(t *testing.T) {
	var end []byte
	srv := newFakeServer(t, func(req Frame) []Frame {
		hit := recallHit(1, 1, "doc", "b")
		if req.Op == OpSearch {
			hit = searchHit(0.5, 0, "doc", "b")
		}
		return []Frame{
			{Op: OpResult, Payload: hit},
			{Op: OpResultEnd, Payload: end},
		}
	})
	c := srv.client(t)
	ctx := context.Background()
	req := &RecallRequest{Cues: []Cue{{Terms: QueryTerms("apple")}}, Episode: 9}
	for _, tc := range []struct {
		name string
		end  []byte
		want RecallLearning
	}{
		{"applied", recallEnd(9, 1, 0, 0, 0), RecallLearning{Outcome: LearningApplied}},
		{"nothing yet", recallEnd(9, 2, 0, 0, 0), RecallLearning{Outcome: LearningNothingYet}},
		{"absent", recallEnd(9, 3, 0, 0, 0), RecallLearning{Outcome: LearningAbsent}},
		{"failed", recallEnd(9, 4, 0, 0, 0), RecallLearning{Outcome: LearningFailed}},
		{"carried and generated", recallEnd(9, 1, 2, 3, 1), RecallLearning{Outcome: LearningApplied, Carried: 2, Generated: 3, GeneratedCues: 1}},
		{"every field", recallEnd(0x0102030405060708, 1, 21, 22, 23), RecallLearning{Outcome: LearningApplied, Carried: 21, Generated: 22, GeneratedCues: 23}},
	} {
		end = tc.end
		res, err := c.Recall(ctx, req)
		<-srv.requests
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if tc.name == "every field" {
			if res.EpisodeID != 0x0102030405060708 {
				t.Errorf("episode %#x", res.EpisodeID)
			}
			if res.Learning != tc.want {
				t.Errorf("every field: %+v, want %+v", res.Learning, tc.want)
			}
			continue
		}
		if res.EpisodeID != 9 || len(res.Hits) != 1 || string(res.Hits[0].RefID) != "b" || res.Learning != tc.want {
			t.Errorf("%s: result %+v, want learning %+v", tc.name, res, tc.want)
		}
	}
	for _, tc := range []struct {
		name string
		end  []byte
		msg  string
	}{
		{"episode-only end", le64(9), "8 bytes"},
		{"empty end", nil, "0 bytes"},
		{"old 24-byte end", recallEnd(9, 1, 0, 0, 0)[:24], "24 bytes"},
		{"short", recallEnd(9, 1, 0, 0, 0)[:25], "25 bytes"},
		{"long", append(recallEnd(9, 1, 0, 0, 0), 0), "27 bytes"},
		{"outcome 0", recallEnd(9, 0, 0, 0, 0), "unknown learning outcome 0"},
		{"outcome 5", recallEnd(9, 5, 0, 0, 0), "unknown learning outcome 5"},
	} {
		end = tc.end
		_, err := c.Recall(ctx, req)
		<-srv.requests
		if err == nil || !strings.Contains(err.Error(), tc.msg) {
			t.Errorf("%s: want error containing %q, got %v", tc.name, tc.msg, err)
		}
	}

	// Search's end has a fixed length; any other length there is malformed.
	end = searchEnd(9, 1, 1)
	if res, err := c.Search(ctx, &SearchRequest{Terms: []uint64{1}, Episode: 9}); err != nil || res.EpisodeID != 9 || res.Generated != 1 {
		t.Errorf("search with 10-byte end: %+v %v", res, err)
	}
	<-srv.requests
	for _, e := range [][]byte{nil, le64(9), recallEnd(9, 1, 0, 0, 0)} {
		end = e
		if _, err := c.Search(ctx, &SearchRequest{Terms: []uint64{1}, Episode: 9}); err == nil || !strings.Contains(err.Error(), "want 10") {
			t.Errorf("search with %d-byte end: want length error, got %v", len(e), err)
		}
		<-srv.requests
	}
}

func TestClientSearchThenLearn(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		switch req.Op {
		case OpSearch:
			return []Frame{{Op: OpResult, Payload: searchHit(0.5, 0x08, "doc", "a")}, {Op: OpResultEnd, Payload: searchEnd(req.EpisodeID, 1, 0)}}
		case OpPing:
			return []Frame{{Op: OpPong}}
		default:
			return []Frame{{Op: OpAck, Payload: learnAck}}
		}
	})
	c := srv.client(t)
	ctx := context.Background()
	ep, _ := NewEpisodeID()
	res, err := c.Search(ctx, &SearchRequest{Terms: QueryTerms("apple"), Episode: ep})
	if err != nil || res.EpisodeID != ep || len(res.Hits) != 1 || !res.Hits[0].Fired {
		t.Fatalf("search %+v %v", res, err)
	}
	<-srv.requests
	if _, err := c.Learn(ctx, &LearnRequest{Episode: res.EpisodeID, Acted: true, Reward: RewardOf(0.5), Close: true}); err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; f.Op != OpLearn || f.EpisodeID != ep || !bytes.Equal(f.Payload, cat([]byte{0x07}, lef32(0.5))) {
		t.Errorf("learn frame %+v, want one Learn {acted|reward|close, 0.5}", f)
	}
	if err := c.Ping(ctx); err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; f.Op != OpPing {
		t.Errorf("Learn sent more than one frame: next op 0x%02x", f.Op)
	}
}

func TestClientLearnUnknownEpisode(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		switch req.Op {
		case OpLearn:
			return []Frame{{Op: OpError, Payload: []byte("unknown episode")}}
		case OpPing:
			return []Frame{{Op: OpPong}}
		default:
			return []Frame{{Op: OpAck}}
		}
	})
	c := srv.client(t)
	ctx := context.Background()
	_, err := c.Learn(ctx, &LearnRequest{Episode: 3, Acted: true, Close: true})
	var se *ServerError
	if !errors.As(err, &se) || se.Op != OpLearn || se.Message != "unknown episode" {
		t.Fatalf("want the Learn ServerError, got %v", err)
	}
	if err := c.Ping(ctx); err != nil {
		t.Fatalf("ping after error: %v", err)
	}
	for _, op := range []byte{OpLearn, OpPing} {
		if f := <-srv.requests; f.Op != op {
			t.Errorf("sent op 0x%02x, want 0x%02x", f.Op, op)
		}
	}
}

func TestClientARQLUsesWireSearch(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame { return []Frame{{Op: OpResultEnd, Payload: searchEnd(req.EpisodeID, 0, 0)}} })
	c := srv.client(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if _, err := c.ARQL(ctx, `find text "hello world" top 3 episode 8`); err != nil {
		t.Fatal(err)
	}
	f := <-srv.requests
	want, _ := (&SearchRequest{Terms: QueryTerms("hello world"), Limit: 3}).Encode()
	if f.EpisodeID != 8 || !bytes.Equal(f.Payload, want) {
		t.Errorf("ARQL frame episode=%d body=%x want %x", f.EpisodeID, f.Payload, want)
	}
	if _, err := c.ARQL(ctx, `search text "hello world" top 3 episode 8`); err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; !bytes.Equal(f.Payload, want) {
		t.Errorf("'search' verb body %x want %x", f.Payload, want)
	}
	// A query never names a namespace: a leading word that is not a clause keyword is an error.
	if _, err := c.ARQL(ctx, `find elsewhere text hi`); err == nil {
		t.Error("an ARQL query naming a namespace must fail")
	}
}

// ---- mock / context helpers ----

func TestMockClient(t *testing.T) {
	ctx := context.Background()
	var pingCalled, upsertCalled bool
	m := &MockClient{
		PingFunc: func(ctx context.Context) error { pingCalled = true; return nil },
		UpsertFunc: func(ctx context.Context, id [16]byte, dense []float32, sparse []TokenWeightPair, isoKey uint64) (*UpsertResult, error) {
			upsertCalled = true
			return &UpsertResult{Fired: true}, nil
		},
	}
	if err := m.Ping(ctx); err != nil || !pingCalled {
		t.Fatalf("ping: %v %v", err, pingCalled)
	}
	var id [16]byte
	if res, err := m.Upsert(ctx, id, nil, Tokenize("test text"), 0); err != nil || !upsertCalled || !res.Fired {
		t.Fatalf("upsert: %+v %v %v", res, err, upsertCalled)
	}
	if _, err := m.Learn(ctx, &LearnRequest{Episode: 1, Acted: true}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Learn(ctx, &LearnRequest{Acted: true}); !errors.Is(err, ErrNoEpisode) {
		t.Errorf("default mock Learn must refuse EpisodeNone, got %v", err)
	}
	if _, err := m.Learn(ctx, &LearnRequest{Episode: 1, Reward: RewardOf(2)}); err == nil {
		t.Error("default mock Learn must refuse a reward outside [-1, 1]")
	}
	if _, err := m.Learn(ctx, &LearnRequest{Episode: 1, DrewOn: []Ref{{Type: "doc", ID: []byte("a")}}}); err != nil {
		t.Errorf("default mock Learn with DrewOn: %v", err)
	}
	carried := []Cue{{Terms: []uint64{1}}}
	for i := 0; i <= MaxCarried; i++ {
		carried = append(carried, Cue{Ref: &Ref{Type: "doc", ID: []byte{byte('a' + i)}}, Carried: true})
	}
	if _, err := m.Recall(ctx, &RecallRequest{Cues: carried}); err == nil {
		t.Error("default mock Recall must refuse more than MaxCarried carried cues")
	}
	if _, err := m.Recall(ctx, &RecallRequest{}); err == nil {
		t.Error("default mock Recall must validate the request")
	}
	if res, err := m.Recall(ctx, &RecallRequest{Cues: []Cue{{Ref: &Ref{Type: "doc", ID: []byte("a")}}}, Episode: 4}); err != nil || res.EpisodeID != 4 || res.Learning.Outcome != LearningAbsent {
		t.Errorf("default mock Recall: %+v %v", res, err)
	}
	if res, err := m.Recall(ctx, &RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}, NewEpisode: true}); err != nil || res.EpisodeID == EpisodeNone {
		t.Errorf("default mock Recall must mint an episode for NewEpisode: %+v %v", res, err)
	}
	if _, err := m.ARQL(ctx, "find ef 10"); err == nil {
		t.Error("default mock ARQL must surface parse errors")
	}
}

func TestContextHelpers_And_GenericARQL(t *testing.T) {
	ctx := context.Background()
	type SearchVars struct {
		Vec   []float32 `arbor:"vec"`
		Terms []uint64  `arbor:"terms"`
		Iso   uint64    `arbor:"iso"`
	}
	vars := SearchVars{Vec: []float32{0.5, 0.5}, Terms: []uint64{100}, Iso: HashIsolationKey([]byte("org:example"))}

	var got *SearchRequest
	m := &MockClient{
		SearchFunc: func(ctx context.Context, req *SearchRequest) (*SearchResult, error) {
			got = req
			return &SearchResult{Hits: []SearchHit{{Score: 0.95}}}, nil
		},
	}
	ctx = WithClient(ctx, m)
	if Current(ctx) != m {
		t.Errorf("expected Current(ctx) to return the mock client")
	}
	query := `find dense $vec sparse $terms iso $iso`
	res, err := ARQL[SearchVars](ctx, query, vars)
	if err != nil {
		t.Fatalf("generic ARQL: %v", err)
	}
	if len(res.Hits) != 1 || res.Hits[0].Score != 0.95 {
		t.Errorf("unexpected query result: %v", res)
	}
	if got == nil || !reflect.DeepEqual(got.Embedding, vars.Vec) || !reflect.DeepEqual(got.Terms, vars.Terms) ||
		got.IsolationKey != vars.Iso {
		t.Errorf("compiled request %+v", got)
	}

	SetGlobalClient(m)
	defer SetGlobalClient(nil)
	if _, err := ARQL[SearchVars](context.Background(), query, vars); err != nil {
		t.Fatalf("generic ARQL with GlobalClient: %v", err)
	}
}

func TestGlobalClient(t *testing.T) {
	SetGlobalClient(nil)
	if GlobalClient() != nil {
		t.Errorf("expected global client to be nil initially")
	}
	m := &MockClient{}
	SetGlobalClient(m)
	defer SetGlobalClient(nil)
	if GlobalClient() != m || Current(context.Background()) != m {
		t.Errorf("expected the registered global client")
	}
}

func TestMockClient_UpsertAtom(t *testing.T) {
	var called bool
	m := &MockClient{
		UpsertAtomFunc: func(ctx context.Context, req *UpsertRequest) (*UpsertResult, error) {
			called = req.RefType == "ticket"
			return &UpsertResult{Fired: true}, nil
		},
	}
	if res, err := m.UpsertAtom(context.Background(), &UpsertRequest{RefType: "ticket"}); err != nil || !called || !res.Fired {
		t.Fatalf("UpsertAtom: %+v %v %v", res, err, called)
	}
	var d MockClient
	if res, err := d.UpsertAtom(context.Background(), &UpsertRequest{Episode: 5}); err != nil || !res.Fired {
		t.Errorf("default mock UpsertAtom with an episode: %+v %v", res, err)
	}
	if res, err := d.UpsertAtom(context.Background(), &UpsertRequest{}); err != nil || res.Fired {
		t.Errorf("default mock UpsertAtom without an episode: %+v %v", res, err)
	}
}

func TestDeleteIsoEncode(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame { return []Frame{{Op: OpAck}} })
	c := srv.client(t)
	ctx := context.Background()
	head := cat(le16(3), []byte("doc"), le16(1), []byte("x"))
	if err := c.DeleteRef(ctx, "doc", []byte("x")); err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; f.Op != OpDelete || !bytes.Equal(f.Payload, head) {
		t.Errorf("delete without iso %x", f.Payload)
	}
	if err := c.DeleteRefIso(ctx, "doc", []byte("x"), 9); err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; f.Op != OpDelete || !bytes.Equal(f.Payload, cat(head, []byte{0x01}, le64(9))) {
		t.Errorf("delete with iso %x", f.Payload)
	}
}

func TestClientRecallCarried(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		return []Frame{
			{Op: OpResult, Payload: recallHit(0x01, 0x01, "doc", "b")},
			{Op: OpResultEnd, Payload: recallEnd(req.EpisodeID, 1, 1, 0, 0)},
		}
	})
	c := srv.client(t)
	ctx := context.Background()
	req := &RecallRequest{Cues: []Cue{{Terms: QueryTerms("apple")}, {Ref: &Ref{Type: "doc", ID: []byte("a")}, Carried: true}}, Episode: 5}
	res, err := c.Recall(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	f := <-srv.requests
	if want := cat([]byte{2}, featureCue(QueryTerms("apple")), []byte{3}, refBytes("doc", "a"), le32(0), []byte{0}); !bytes.Equal(f.Payload, want) {
		t.Errorf("carried recall body\n got %x\nwant %x", f.Payload, want)
	}
	if res.Learning.Carried != 1 || len(res.Hits) != 1 {
		t.Errorf("result %+v, want Learning.Carried 1", res)
	}
	four := &RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}}
	for i := 0; i <= MaxCarried; i++ {
		four.Cues = append(four.Cues, Cue{Ref: &Ref{Type: "doc", ID: []byte{byte('a' + i)}}, Carried: true})
	}
	if _, err := c.Recall(ctx, four); err == nil || !strings.Contains(err.Error(), "carried cues") {
		t.Fatalf("four carried cues: want client-side error, got %v", err)
	}
	select {
	case f := <-srv.requests:
		t.Errorf("four carried cues reached the server: op 0x%02x", f.Op)
	default:
	}
}

func TestClientLearnDrewOnNotUnderKey(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		switch req.Op {
		case OpLearn:
			if req.Payload[0]&0x08 != 0 {
				return []Frame{{Op: OpError, Payload: []byte("reference not under the episode's key")}}
			}
			return []Frame{{Op: OpAck}}
		case OpPing:
			return []Frame{{Op: OpPong}}
		default:
			return []Frame{{Op: OpAck}}
		}
	})
	c := srv.client(t)
	ctx := context.Background()
	_, err := c.Learn(ctx, &LearnRequest{Episode: 3, DrewOn: []Ref{{Type: "doc", ID: []byte("z")}}, Close: true})
	var se *ServerError
	if !errors.As(err, &se) || se.Op != OpLearn || se.Message != "reference not under the episode's key" {
		t.Fatalf("want the drew-on ServerError, got %v", err)
	}
	if f := <-srv.requests; f.Op != OpLearn || !bytes.Equal(f.Payload, cat([]byte{0x0C, 1}, refBytes("doc", "z"))) {
		t.Errorf("learn frame %+v", f)
	}
	if _, err := c.Learn(ctx, &LearnRequest{Episode: 3, Reward: RewardOf(2)}); err == nil || !strings.Contains(err.Error(), "[-1, 1]") {
		t.Fatalf("out-of-range reward: want client-side error, got %v", err)
	}
	if err := c.Ping(ctx); err != nil {
		t.Fatalf("ping after error: %v", err)
	}
	if f := <-srv.requests; f.Op != OpPing {
		t.Errorf("out-of-range reward reached the server: op 0x%02x", f.Op)
	}
}

func TestClientProvenance(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		switch req.Op {
		case OpRecall:
			return []Frame{
				{Op: OpResult, Payload: recallHit(0x04, 0x01, "thought", "a")},
				{Op: OpResult, Payload: recallHit(0x00, 0x01, "doc", "b")},
				{Op: OpResultEnd, Payload: cat(recallEnd(req.EpisodeID, 3, 0, 0, 0)[:22], []byte{1, 2, 0xAA, 0xAA})},
			}
		case OpLearn:
			return []Frame{{Op: OpAck, Payload: []byte{2, 1, 5, 3}}}
		default:
			return []Frame{{Op: OpAck, Payload: upsertAck(0)}}
		}
	})
	c := srv.client(t)
	ctx := context.Background()

	if _, err := c.UpsertAtom(ctx, &UpsertRequest{RefType: "thought", RefID: []byte("a"), Generated: true}); err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; !bytes.Equal(f.Payload, cat(refBytes("thought", "a"), []byte{ufProvenance}, le32(0), []byte{pfGenerated})) {
		t.Errorf("generated upsert body %x", f.Payload)
	}

	res, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}, Episode: 4})
	<-srv.requests
	if err != nil {
		t.Fatal(err)
	}
	if !res.Hits[0].Generated || res.Hits[1].Generated || res.Learning.Generated != 1 || res.Learning.GeneratedCues != 2 {
		t.Errorf("recall provenance %+v", res)
	}

	rep, err := c.Learn(ctx, &LearnRequest{Episode: 4, Acted: true})
	<-srv.requests
	if err != nil {
		t.Fatal(err)
	}
	if want := (LearnReport{DrewOn: 2, DrewOnGenerated: 1, Trace: 5, TraceGenerated: 3}); *rep != want {
		t.Errorf("learn report %+v, want %+v", *rep, want)
	}
}

func TestDecodeLearnAckLength(t *testing.T) {
	for _, p := range [][]byte{nil, {1, 2, 3}, {1, 2, 3, 4, 5}} {
		if _, err := decodeLearnAck(p); err == nil || !strings.Contains(err.Error(), "want 4") {
			t.Errorf("%d-byte ack: want length error, got %v", len(p), err)
		}
	}
}

func upsertAck(hit byte) []byte {
	return cat(reserved(8), []byte{hit})
}

func TestClientUpsertAck(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		if req.EpisodeID != EpisodeNone {
			return []Frame{{Op: OpAck, Payload: upsertAck(0x08)}}
		}
		return []Frame{{Op: OpAck, Payload: upsertAck(0)}}
	})
	c := srv.client(t)
	ctx := context.Background()
	req := &UpsertRequest{RefType: "ticket", RefID: []byte("a"), Episode: 11}
	res, err := c.UpsertAtom(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	f := <-srv.requests
	want, _ := req.Encode()
	if f.Op != OpUpsert || f.EpisodeID != 11 || !bytes.Equal(f.Payload, want) {
		t.Errorf("upsert frame op=0x%02x ep=%d body=%x", f.Op, f.EpisodeID, f.Payload)
	}
	if *res != (UpsertResult{Fired: true}) {
		t.Errorf("upsert with episode %+v", *res)
	}
	var id [16]byte
	res, err = c.Upsert(ctx, id, nil, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if f := <-srv.requests; f.EpisodeID != EpisodeNone {
		t.Errorf("Upsert sent episode %d, want EpisodeNone", f.EpisodeID)
	}
	if *res != (UpsertResult{}) {
		t.Errorf("upsert without episode %+v", *res)
	}
}

func TestDecodeUpsertAckLength(t *testing.T) {
	for _, p := range [][]byte{nil, make([]byte, 8), make([]byte, 10)} {
		if _, err := decodeUpsertAck(p); err == nil || !strings.Contains(err.Error(), "want 9") {
			t.Errorf("%d-byte ack: want length error, got %v", len(p), err)
		}
	}
}

func TestDecodeSearchHitTruncated(t *testing.T) {
	p := searchHit(0.5, 0x08, "doc", "a")
	if _, err := decodeSearchHit(p[:13]); err == nil {
		t.Error("a search hit cut after the hit byte must be refused")
	}
	if _, err := decodeSearchHit(cat(le64(1), lef32(0.5), refBytes("doc", "a"))); err == nil {
		t.Error("the pre-hit-byte layout must not decode")
	}
}

func TestVariables(t *testing.T) {
	cases := []struct {
		q    string
		want []string
	}{
		{`search text "hello" top 5`, nil},
		{`search dense $vec`, []string{"vec"}},
		{`search sparse $tokens text $q`, []string{"tokens", "q"}},
		{`search text "$5 off"`, []string{"5 off"}}, // ParseARQL treats quoted $ as a variable too
		{"search # dense $vec\n text \"x\"", nil},   // comments are skipped
		{`search text $`, nil},                      // a bare $ is not a name
	}
	for _, c := range cases {
		if got := Variables(c.q); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("Variables(%q) = %v, want %v", c.q, got, c.want)
		}
	}
}

func TestDecodeRecallHitBytes(t *testing.T) {
	// {8 reserved}{u8 flags}{u8 cues}{u16 len, type}{u16 len, pk}{10 reserved}
	raw := []byte{
		0x11, 0x22, 0x33, 0x44, 0x01, 0x00, 0x00, 0x00,
		0x0b, 0x03,
		0x03, 0x00, 'd', 'o', 'c',
		0x02, 0x00, 'p', 'k',
		0x02, 0x00,
		0, 0, 0, 0, 0, 0, 0xf8, 0x3f,
	}
	h, err := decodeRecallHit(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !h.Learned || h.Generated || !h.Fired || h.Cues != 3 || h.RefType != "doc" || string(h.RefID) != "pk" {
		t.Errorf("hit %+v", h)
	}
	for name, p := range map[string][]byte{
		"no tail":       raw[:len(raw)-10],
		"short tail":    raw[:len(raw)-1],
		"no head":       raw[8:],
		"trailing byte": append(append([]byte(nil), raw...), 0),
	} {
		if _, err := decodeRecallHit(p); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

// Every flag bit the server sets on a hit from learned state reads as Learned; the others do not.
func TestRecallHitLearnedFlag(t *testing.T) {
	for _, tc := range []struct {
		flags   byte
		learned bool
	}{
		{0x00, false}, {0x01, true}, {0x02, true}, {0x03, true}, {0x10, true},
		{0x04, false}, {0x08, false}, {0x0c, false}, {0x18, true},
	} {
		h, err := decodeRecallHit(recallHit(tc.flags, 0, "doc", "a"))
		if err != nil {
			t.Fatal(err)
		}
		if h.Learned != tc.learned {
			t.Errorf("flags 0x%02x: Learned = %v, want %v", tc.flags, h.Learned, tc.learned)
		}
	}
}

func TestDecodeRecallEndBytes(t *testing.T) {
	raw := []byte{
		1, 2, 3, 4, 5, 6, 7, 8, // episode
		4,          // outcome: failed
		9,          // reserved
		10,         // reserved
		11,         // reserved
		0x0c, 0x01, // reserved
		0x0d, 0x02, // reserved
		0xfd, 0xff, 0xff, 0xff, // reserved
		1,  // capped
		14, // carried
		15, // generated
		16, // generated_cues
		17, // reserved
		18, // reserved
	}
	ep, l, err := decodeRecallEnd(raw)
	if err != nil {
		t.Fatal(err)
	}
	want := RecallLearning{Outcome: LearningFailed, Capped: true, Carried: 14, Generated: 15, GeneratedCues: 16}
	if ep != 0x0807060504030201 || l != want {
		t.Errorf("end %#x %+v, want %+v", ep, l, want)
	}
}

// The server's CAPAB frame is read and ignored, whatever it says, and a Recall body never sets
// any flag beyond isolation, types and new episode.
func TestCapabIsIgnoredAndRecallSetsNoExtraFlags(t *testing.T) {
	for _, capab := range [][]byte{nil, {1, 0, 1}, {1, 1, 1}, {9, 9, 9, 9}} {
		srv := newFakeServerCapab(t, capab, func(req Frame) []Frame {
			return []Frame{{Op: OpResultEnd, Payload: recallEnd(0, 3, 0, 0, 0)}}
		})
		req := &RecallRequest{Cues: []Cue{{Ref: &Ref{Type: "doc", ID: []byte("a")}}}, Limit: 5, IsolationKey: 7, Types: []string{"doc"}}
		if _, err := srv.client(t).Recall(context.Background(), req); err != nil {
			t.Fatalf("capab %x: %v", capab, err)
		}
		f := <-srv.requests
		want, _ := req.Encode()
		if !bytes.Equal(f.Payload, want) {
			t.Fatalf("capab %x: body %x, want %x", capab, f.Payload, want)
		}
		flags := want[len(want)-(8+1+2+len("doc"))-1] // flags precede {u64 iso}{u8 n, u16 len, "doc"}
		if flags != rfISO|rfTypes {
			t.Fatalf("recall flags 0x%02x, want 0x%02x", flags, rfISO|rfTypes)
		}
	}
}

// A Recall answer is only Result frames and a ResultEnd: any other op drops the response.
func TestRecallRefusesAnUnexpectedOp(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		return []Frame{{Op: 0x39, Payload: []byte{1}}}
	})
	if _, err := srv.client(t).Recall(context.Background(), &RecallRequest{Cues: []Cue{{Terms: []uint64{1}}}}); err == nil || !strings.Contains(err.Error(), "unexpected response op") {
		t.Fatalf("want an unexpected-op error, got %v", err)
	}
}

// authNamespace decodes an Auth payload {u16 token_len, token, u16 ns_len, ns_name}.
func authNamespace(t *testing.T, p []byte) string {
	t.Helper()
	tl := int(binary.LittleEndian.Uint16(p))
	nl := int(binary.LittleEndian.Uint16(p[2+tl:]))
	return string(p[4+tl : 4+tl+nl])
}

// The namespace is the connection's alone: pinned at Auth on every pooled connection, and no
// request carries it, so the same request bytes run in whichever namespace the client pinned.
func TestRequestsCarryNoNamespace(t *testing.T) {
	srv := newFakeServer(t, func(req Frame) []Frame {
		return []Frame{{Op: OpResultEnd, Payload: searchEnd(0, 0, 0)}}
	})
	c, err := NewClient(Config{Addr: srv.ln.Addr().String(), Token: "tok", Namespace: "second", Plaintext: true})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if ns := authNamespace(t, <-srv.auths); ns != "second" {
		t.Fatalf("Auth pinned %q, want %q", ns, "second")
	}
	ctx := context.Background()
	if _, err := c.ARQL(ctx, `search text "hello"`); err != nil {
		t.Fatal(err)
	}
	req := &SearchRequest{Terms: QueryTerms("hello")}
	want, _ := req.Encode()
	if f := <-srv.requests; f.Op != OpSearch || !bytes.Equal(f.Payload, want) || bytes.Contains(f.Payload, []byte("second")) {
		t.Errorf("search frame carries more than the request: op=0x%02x body=%x", f.Op, f.Payload)
	}
	// A second pooled connection (concurrent use) authenticates into the same namespace.
	c2 := c.(*concreteClient)
	a, err := c2.getConn(ctx)
	if err != nil {
		t.Fatal(err)
	}
	b, err := c2.getConn(ctx)
	if err != nil {
		t.Fatal(err)
	}
	a.Close()
	b.Close()
	if ns := authNamespace(t, <-srv.auths); ns != "second" {
		t.Errorf("pooled connection pinned %q, want %q", ns, "second")
	}
}
