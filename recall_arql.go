package arbor

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Cue kinds, as Query.CueKinds names them: how each recall cue was written.
const (
	CueKindText   = "text"
	CueKindSparse = "sparse"
	CueKindDense  = "dense"
	CueKindRef    = "ref"
)

// Query verbs.
const (
	VerbSearch  = "search"
	VerbRecall  = "recall"
	VerbPredict = "predict"
)

// Query is a parsed ARQL query. Exactly one of Search, Recall or PredictShare is non-nil,
// and Verb names it (VerbSearch, VerbRecall, or VerbPredict for PredictShare). Two pointers keep each request a plain, ready-to-send value that
// callers switch on by Verb, without type assertions or an interface that outside code could
// implement. For a recall, CueKinds[c] is the CueKind* of Recall.Cues[c]: text and sparse cues
// both become Terms, so only the query text tells them apart.
type Query struct {
	Verb   string
	Search *SearchRequest
	Recall *RecallRequest
	// PredictShare is a `predict` query.
	PredictShare *PredictShareRequest
	CueKinds     []string
}

// ParseQuery compiles an ARQL query of either verb. A search/find query parses exactly as
// ParseARQL does (see its doc). A recall query is:
//
//	recall                        runs in the connection's namespace; a query never names one
//	  cue "<words>" | $str        a feature cue from text (QueryTerms)
//	  cue sparse <ids> | $var     a feature cue from term ids: literal "1,2,3", []uint64, or a string
//	  cue dense $var              a feature cue with an embedding: []float32 / []float64 (variables only)
//	  cue ref <type> "<id>"       a reference cue {Type, ID}. A canonical UUID string (8-4-4-4-12 hex)
//	                              becomes its 16 raw bytes; any other id is its UTF-8 bytes. type may
//	                              be a $var (string); id a $var (string, same rule, or []byte as is).
//	  iso <u64> | $var            isolation key, as in search (u64 only)
//	  iso uuid "<uuid>" | $var    isolation key HashIsolationKey(the UUID's 16 raw bytes)
//	  top <n> | limit <n>         result limit (0 = server default 20)
//	  types a,b | $var            result reference-type filter (at most 8)
//	  episode <u64> | $var        join that episode
//	  episode new                 open a fresh episode (RecallRequest.NewEpisode)
//
// 'cue' repeats and the kinds mix freely. A cue's position is its index: cue 0, 1, ... are
// bits 0, 1, ... of RecallHit.Cues. A recall needs 1..MaxCues cues. A bare word after cue is
// text; to cue on a word that is also a keyword (cue "limit"), quote it.
//
// 'text', 'sparse' and 'dense' are search keywords and an error in recall ("write each cue as
// cue ..."). 'mode' is not a recall parameter. 'learn' is gone: use 'episode new'. With no
// 'episode' a recall is a pure read with no episode side effects. 'iso' takes a u64; a bare
// word or a $var bound to a string or []byte is an error (use 'iso uuid').
//
// Example:
//
//	recall iso 9919311041335180979 types ticket,doc cue "refund" cue "failed charge" cue ref customer "c-77" limit 16
//
// A predict query estimates which references are likely to come next given reference cues:
//
//	predict [iso ...] cue ref <type> "<id>" ... [types a,b] [budget <n>|$var] [min_generation <u64>|$var]
//
// It is a PredictShareRequest. iso, types, and cue ref are written exactly as in recall. Only
// 'cue ref' cues are allowed (text, sparse and dense cues are errors) and a predict needs
// 1..MaxPredictCues of them. 'budget' is the work budget, at most MaxPredictShareWork. 'episode',
// 'top'/'limit' and 'mode' are errors: a predict has none. The result is Query.PredictShare, with
// CueKinds all CueKindRef.
//
// Example:
//
//	predict iso 9919311041335180979 cue ref event "e-9" cue ref ticket "t-1001" types ticket,product budget 4096
func ParseQuery(queryStr string, bindings ...Binding) (Query, error) {
	tokens, quoted := scan(queryStr)
	if len(tokens) > 0 && strings.EqualFold(tokens[0], VerbRecall) {
		req, kinds, err := parseRecall(tokens, quoted, bindings)
		if err != nil {
			return Query{}, err
		}
		return Query{Verb: VerbRecall, Recall: req, CueKinds: kinds}, nil
	}
	if len(tokens) > 0 && strings.EqualFold(tokens[0], VerbPredict) {
		return parsePredict(tokens, quoted, bindings)
	}
	req, err := ParseARQL(queryStr, bindings...)
	if err != nil {
		return Query{}, err
	}
	return Query{Verb: VerbSearch, Search: req}, nil
}

func parseRecall(tokens []string, quoted []bool, bindings []Binding) (*RecallRequest, []string, error) {
	vars := bindingMap(bindings)
	req := &RecallRequest{}
	var kinds []string

	i := 1
	for i < len(tokens) {
		key := strings.ToLower(tokens[i])
		if err := rejectKeyword(key, VerbRecall); err != nil {
			return nil, nil, err
		}
		switch key {
		case kwCue:
			cue, kind, n, err := cueClause(vars, tokens, quoted, i)
			if err != nil {
				return nil, nil, err
			}
			req.Cues = append(req.Cues, cue)
			kinds = append(kinds, kind)
			i += n
			continue
		case kwIso:
			k, n, err := isoClause(vars, tokens, i)
			if err != nil {
				return nil, nil, err
			}
			req.IsolationKey = k
			i += n
			continue
		}
		if i+1 >= len(tokens) {
			return nil, nil, fmt.Errorf("missing value for keyword '%s'", key)
		}
		val := tokens[i+1]
		i += 2

		switch key {
		case kwMode:
			return nil, nil, fmt.Errorf("'mode' is not a Recall parameter")
		case kwTop, kwLimit:
			n, err := topValue(val)
			if err != nil {
				return nil, nil, err
			}
			req.Limit = n
		case kwTypes:
			types, err := typesValue(vars, val)
			if err != nil {
				return nil, nil, err
			}
			req.Types = types
		case kwEpisode:
			ep, isNew, err := episodeValue(vars, val)
			if err != nil {
				return nil, nil, err
			}
			req.Episode, req.NewEpisode = ep, isNew
		default:
			return nil, nil, fmt.Errorf("unknown ARQL keyword: %s", key)
		}
	}

	if len(req.Cues) == 0 {
		return nil, nil, fmt.Errorf("recall needs at least one cue, e.g. cue \"words\", cue sparse 1,2, cue dense $v or cue ref ticket \"<id>\"")
	}
	if len(req.Cues) > MaxCues {
		return nil, nil, fmt.Errorf("recall carries at most %d cues, got %d", MaxCues, len(req.Cues))
	}
	if err := req.Validate(); err != nil {
		return nil, nil, err
	}
	return req, kinds, nil
}

const cueExamples = "e.g. cue \"words\", cue sparse 1,2, cue dense $v or cue ref ticket \"<id>\""

// cueClause parses the cue at tokens[i] and returns it, its kind and the tokens it used.
func cueClause(vars map[string]interface{}, tokens []string, quoted []bool, i int) (Cue, string, int, error) {
	if i+1 >= len(tokens) || isClauseKeyword(tokens[i+1], quoted[i+1]) {
		return Cue{}, "", 0, fmt.Errorf("cue needs something to cue on, %s", cueExamples)
	}
	val := tokens[i+1]
	if !quoted[i+1] {
		switch strings.ToLower(val) {
		case kwSparse:
			if i+2 >= len(tokens) || isClauseKeyword(tokens[i+2], quoted[i+2]) {
				return Cue{}, "", 0, fmt.Errorf("cue sparse needs term ids, e.g. cue sparse 1,2,3")
			}
			terms, err := sparseTerms(vars, tokens[i+2], false)
			return Cue{Terms: terms}, CueKindSparse, 3, err
		case kwDense:
			if i+2 >= len(tokens) || isClauseKeyword(tokens[i+2], quoted[i+2]) {
				return Cue{}, "", 0, fmt.Errorf("cue dense needs a variable, e.g. cue dense $v")
			}
			emb, err := denseValue(vars, tokens[i+2])
			return Cue{Embedding: emb}, CueKindDense, 3, err
		case kwRef:
			if i+3 >= len(tokens) || isClauseKeyword(tokens[i+2], quoted[i+2]) || isClauseKeyword(tokens[i+3], quoted[i+3]) {
				return Cue{}, "", 0, fmt.Errorf("cue ref needs a type and an id, e.g. cue ref ticket \"01a1cca4-0556-721b-b660-b54c2db47862\"")
			}
			ref, err := cueRef(vars, tokens[i+2], tokens[i+3])
			return Cue{Ref: ref}, CueKindRef, 4, err
		}
	}
	terms, err := textTerms(vars, val)
	return Cue{Terms: terms}, CueKindText, 2, err
}

// cueRef builds a reference cue from a cue ref clause's two values.
func cueRef(vars map[string]interface{}, typeVal, idVal string) (*Ref, error) {
	t := typeVal
	if v, name, isVar, err := lookupVar(vars, typeVal); isVar {
		if err != nil {
			return nil, err
		}
		str, ok := v.(string)
		if !ok {
			return nil, fmt.Errorf("invalid type for cue ref type variable '%s': expected string", name)
		}
		t = str
	}
	if t == "" {
		return nil, fmt.Errorf("cue ref needs a non-empty type")
	}
	id, err := refIDValue(vars, idVal)
	if err != nil {
		return nil, err
	}
	return &Ref{Type: t, ID: id}, nil
}

// refIDValue resolves a ref_id value (literal or $var) to the reference id bytes.
func refIDValue(vars map[string]interface{}, val string) ([]byte, error) {
	v, name, isVar, err := lookupVar(vars, val)
	if err != nil {
		return nil, err
	}
	if !isVar {
		return refIDBytes(val), nil
	}
	switch x := v.(type) {
	case string:
		return refIDBytes(x), nil
	case []byte:
		return append([]byte(nil), x...), nil
	default:
		return nil, fmt.Errorf("invalid type for cue ref id variable '%s': expected string or []byte", name)
	}
}

// refIDBytes returns the 16 raw bytes of a canonical UUID string, else the string's bytes.
func refIDBytes(s string) []byte {
	if id, ok := parseUUID(s); ok {
		return id[:]
	}
	return []byte(s)
}

// parseUUID parses the canonical 8-4-4-4-12 hex form (either case); nothing looser.
func parseUUID(s string) ([16]byte, bool) {
	var out [16]byte
	if len(s) != 36 || s[8] != '-' || s[13] != '-' || s[18] != '-' || s[23] != '-' {
		return out, false
	}
	n := 0
	for i := 0; i < 36; {
		if s[i] == '-' {
			i++
			continue
		}
		hi, ok1 := hexNibble(s[i])
		lo, ok2 := hexNibble(s[i+1])
		if !ok1 || !ok2 {
			return out, false
		}
		out[n] = hi<<4 | lo
		n++
		i += 2
	}
	return out, true
}

func hexNibble(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	}
	return 0, false
}

// lookupVar resolves val when it is a $variable: (value, name, true, err).
func lookupVar(vars map[string]interface{}, val string) (interface{}, string, bool, error) {
	if !strings.HasPrefix(val, "$") {
		return nil, "", false, nil
	}
	name := val[1:]
	v, ok := vars[name]
	if !ok {
		return nil, name, true, fmt.Errorf("variable '%s' not bound", name)
	}
	return v, name, true, nil
}

// denseValue resolves a dense clause value; an unbound $vec / $vec(N) is a unit vector.
func denseValue(vars map[string]interface{}, val string) ([]float32, error) {
	if !strings.HasPrefix(val, "$") {
		return nil, fmt.Errorf("dense query requires variable reference starting with $, got: %s", val)
	}
	name := val[1:]
	if v, ok := vars[name]; ok {
		switch x := v.(type) {
		case []float32:
			return x, nil
		case []float64:
			out := make([]float32, len(x))
			for k, f := range x {
				out[k] = float32(f)
			}
			return out, nil
		default:
			return nil, fmt.Errorf("invalid type for dense variable '%s': expected []float32 or []float64", name)
		}
	}
	if name == "vec" {
		return unitVector(1536), nil
	}
	if strings.HasPrefix(name, "vec(") && strings.HasSuffix(name, ")") {
		dims, err := strconv.Atoi(name[4 : len(name)-1])
		if err != nil || dims <= 0 || dims > math.MaxUint16 {
			return nil, fmt.Errorf("invalid vector size: %s", name[4:len(name)-1])
		}
		return unitVector(dims), nil
	}
	return nil, fmt.Errorf("variable '%s' not bound", name)
}

func topValue(val string) (uint32, error) {
	n, err := strconv.ParseUint(val, 10, 32)
	if err != nil {
		return 0, fmt.Errorf("invalid top count: %s", val)
	}
	return uint32(n), nil
}

func typesValue(vars map[string]interface{}, val string) ([]string, error) {
	var types []string
	if v, name, isVar, err := lookupVar(vars, val); isVar {
		if err != nil {
			return nil, err
		}
		switch x := v.(type) {
		case []string:
			types = x
		case string:
			types = splitList(x)
		default:
			return nil, fmt.Errorf("invalid type for types variable '%s': expected []string or string", name)
		}
	} else {
		types = splitList(val)
	}
	if len(types) == 0 || len(types) > MaxTypes {
		return nil, fmt.Errorf("types names 1..%d reference types, got %d", MaxTypes, len(types))
	}
	return types, nil
}
