package arbor

import (
	"bytes"
	"io"
	"testing"
)

func BenchmarkFrame_Encode(b *testing.B) {
	payload := make([]byte, 1024) // 1KB payload
	frame := &Frame{
		Op:        OpSearch,
		Flags:     0x01,
		StreamID:  12345,
		EpisodeID: 67890,
		Payload:   payload,
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = frame.Encode()
	}
}

func BenchmarkFrame_Decode(b *testing.B) {
	payload := make([]byte, 1024)
	frame := &Frame{
		Op:        OpSearch,
		Flags:     0x01,
		StreamID:  12345,
		EpisodeID: 67890,
		Payload:   payload,
	}
	encoded := frame.Encode()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r := bytes.NewReader(encoded)
		_, _ = readFrame(r)
	}
}

func BenchmarkARQL_ParseBasic(b *testing.B) {
	query := `
		find
		text "apple pie"
		top 10
	`

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = ParseARQL(query)
	}
}

func BenchmarkARQL_ParseWithBindings(b *testing.B) {
	query := `
		find
		dense $my_vec
		sparse $my_tokens
		iso $my_iso
	`
	bindings := []Binding{
		Bind("my_vec", []float32{0.1, 0.2, 0.3}),
		Bind("my_tokens", []uint64{42}),
		Bind("my_iso", uint64(99)),
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = ParseARQL(query, bindings...)
	}
}

// Reader that does nothing to benchmark raw readFrame parsing overhead
type zeroReader struct {
	data []byte
	off  int
}

func (z *zeroReader) Read(p []byte) (int, error) {
	if z.off >= len(z.data) {
		return 0, io.EOF
	}
	n := copy(p, z.data[z.off:])
	z.off += n
	return n, nil
}

func BenchmarkFrame_Decode_NoAllocReader(b *testing.B) {
	payload := make([]byte, 1024)
	frame := &Frame{
		Op:        OpSearch,
		Flags:     0x01,
		StreamID:  12345,
		EpisodeID: 67890,
		Payload:   payload,
	}
	encoded := frame.Encode()
	r := &zeroReader{data: encoded}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r.off = 0
		_, _ = readFrame(r)
	}
}

func benchCueTerms() []uint64 {
	return QueryTerms("the quick brown fox jumps over the lazy dog near the river bank at dawn")
}

func benchEmbedding(dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(i%7) / 7
	}
	return v
}

func BenchmarkSearchRequest_Encode(b *testing.B) {
	req := &SearchRequest{Terms: benchCueTerms(), Embedding: benchEmbedding(768), Limit: 20, IsolationKey: 42, Types: []string{"doc"}}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = req.Encode()
	}
}

func BenchmarkSearchRequest_EncodeSparse(b *testing.B) {
	req := &SearchRequest{Terms: benchCueTerms(), Limit: 20}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = req.Encode()
	}
}

func BenchmarkRecallRequest_Frame(b *testing.B) {
	req := &RecallRequest{Cues: []Cue{{Terms: benchCueTerms(), Embedding: benchEmbedding(768)}, {Ref: &Ref{Type: "doc", ID: []byte("0123456789abcdef")}}}, Limit: 20, IsolationKey: 42, Types: []string{"doc"}, Episode: 7}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = req.Frame()
	}
}

func BenchmarkLearnRequest_Frame(b *testing.B) {
	req := &LearnRequest{Episode: 7, Acted: true, Reward: RewardOf(0.5), Close: true}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = req.Frame()
	}
}

func BenchmarkDecodeRecallHit(b *testing.B) {
	p := (&bytes.Buffer{})
	putU64(p, 7)
	p.Write([]byte{0x01 | 0x08, 0x03})
	_ = putRef(p, "doc", []byte("0123456789abcdef"))
	payload := p.Bytes()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = decodeRecallHit(payload)
	}
}

func BenchmarkDecodeSearchHit(b *testing.B) {
	p := (&bytes.Buffer{})
	putU64(p, 7)
	putU32(p, 0x3f000000)
	p.WriteByte(0x08)
	_ = putRef(p, "doc", []byte("0123456789abcdef"))
	payload := p.Bytes()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = decodeSearchHit(payload)
	}
}

func BenchmarkDecodeUpsertAck(b *testing.B) {
	payload := []byte{7, 0, 0, 0, 1, 0, 0, 0, 0x08}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = decodeUpsertAck(payload)
	}
}
