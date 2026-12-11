package arbor

import (
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"slices"
	"sort"
)

// TokenizerVersion is the version of the tokenizer this SDK implements. Clients writing to one
// namespace must all use the same tokenizer version: term ids only match if every client hashes
// identically.
const TokenizerVersion = 1

// MaxQueryTerms is the most term ids one Search or Recall feature cue may carry; the server
// rejects more.
const MaxQueryTerms = 256

// MaxTypes is the most reference types a Search / Recall filter may name.
const MaxTypes = 8

const (
	fnvOffset64 uint64 = 14695981039346656037
	fnvPrime64  uint64 = 1099511628211
	maxTermLen         = 64 // tokens longer than this are truncated before hashing
)

// TermID hashes one already-normalized token to its u64 term id (FNV-1a 64 over the bytes), as
// the server does. The token is NOT lowercased or truncated here; Tokenize does that.
func TermID(token string) uint64 {
	h := fnvOffset64
	for i := 0; i < len(token); i++ {
		h ^= uint64(token[i])
		h *= fnvPrime64
	}
	return h
}

func isASCIIAlnum(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

// Tokenize tokenizes text exactly as the server does (TokenizerVersion 1): split on every byte that is not ASCII alphanumeric (so any non-ASCII byte is a separator),
// lowercase ASCII, truncate each token to 64 bytes, hash with TermID, accumulate the raw term
// frequency, and return the run sorted ascending by id and deduplicated. No stemming, stopwords
// or Unicode folding; single-character tokens are kept.
//
// The result is directly usable as Upsert sparse features. For a query, take only the ids
// (TermIDs, or QueryTerms).
func Tokenize(text string) []TokenWeightPair {
	tf := make(map[uint64]float32)
	var buf [maxTermLen]byte
	i := 0
	for i < len(text) {
		for i < len(text) && !isASCIIAlnum(text[i]) {
			i++
		}
		start := i
		for i < len(text) && isASCIIAlnum(text[i]) {
			i++
		}
		if i == start {
			continue
		}
		n := i - start
		if n > maxTermLen {
			n = maxTermLen
		}
		for k := 0; k < n; k++ {
			c := text[start+k]
			if c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			buf[k] = c
		}
		tf[TermID(string(buf[:n]))]++
	}
	out := make([]TokenWeightPair, 0, len(tf))
	for id, w := range tf {
		out = append(out, TokenWeightPair{ID: id, Weight: w})
	}
	sort.Slice(out, func(a, b int) bool { return out[a].ID < out[b].ID })
	return out
}

// QueryTerms tokenizes text into a query term run: sorted, deduplicated ids, no weights.
func QueryTerms(text string) []uint64 {
	return TermIDs(Tokenize(text))
}

// TermIDs returns the ids of a sparse feature run, in order.
func TermIDs(pairs []TokenWeightPair) []uint64 {
	ids := make([]uint64, len(pairs))
	for i, p := range pairs {
		ids[i] = p.ID
	}
	return ids
}

// normalizeTerms returns ids sorted ascending and deduplicated, as the server requires. The input
// is not modified.
func normalizeTerms(ids []uint64) []uint64 {
	if len(ids) == 0 {
		return nil
	}
	out := make([]uint64, len(ids))
	copy(out, ids)
	slices.Sort(out)
	return slices.Compact(out)
}

// normalizeSparse sorts a sparse feature run by id and merges duplicates by summing weights.
func normalizeSparse(pairs []TokenWeightPair) []TokenWeightPair {
	if len(pairs) == 0 {
		return nil
	}
	out := append([]TokenWeightPair(nil), pairs...)
	sort.SliceStable(out, func(a, b int) bool { return out[a].ID < out[b].ID })
	w := 1
	for r := 1; r < len(out); r++ {
		if out[r].ID == out[w-1].ID {
			out[w-1].Weight += out[r].Weight
		} else {
			out[w] = out[r]
			w++
		}
	}
	return out[:w]
}

// HashIsolationKey derives a u64 isolation key from bytes (FNV-1a 64). An isolation key is a
// partition label, not a security boundary: derive it from server-issued IDs (e.g. UUIDs), never
// user-controlled strings. The server only sees the u64, so every client writing to a namespace
// must derive keys the same way. 0 means "no isolation".
func HashIsolationKey(b []byte) uint64 {
	h := fnvOffset64
	for _, c := range b {
		h ^= uint64(c)
		h *= fnvPrime64
	}
	return h
}

// NewEpisodeID returns a random non-zero episode id for a client-chosen episode: send the id in a
// Search, Recall or Upsert to add its results to that episode, then Learn on the same id. RecallRequest.NewEpisode has the server mint one instead.
func NewEpisodeID() (uint64, error) {
	var b [8]byte
	for {
		if _, err := rand.Read(b[:]); err != nil {
			return 0, fmt.Errorf("arbor: episode id: %w", err)
		}
		if id := binary.LittleEndian.Uint64(b[:]); id != EpisodeNone {
			return id, nil
		}
	}
}
