package arbor

import (
	"context"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
)

// ARQL compiles an ARQL text query with variable bindings and runs it as a Search.
func (c *concreteClient) ARQL(ctx context.Context, queryStr string, bindings ...Binding) (*SearchResult, error) {
	req, err := ParseARQL(queryStr, bindings...)
	if err != nil {
		return nil, err
	}
	return c.Search(ctx, req)
}

// ARQL runs an ARQL query with the client from the context, using struct fields as variables.
func ARQL[T any](ctx context.Context, queryStr string, vars T) (*SearchResult, error) {
	c := Current(ctx)
	if c == nil {
		return nil, fmt.Errorf("arbor: no client found in context or default client")
	}
	bindings, err := structToBindings(vars)
	if err != nil {
		return nil, err
	}
	return c.ARQL(ctx, queryStr, bindings...)
}

// structToBindings maps a struct's exported fields to bindings (name = `arbor` tag or the
// lowercased field name).
func structToBindings(val interface{}) ([]Binding, error) {
	v := reflect.ValueOf(val)
	if v.Kind() == reflect.Ptr {
		v = v.Elem()
	}
	if v.Kind() != reflect.Struct {
		return nil, fmt.Errorf("arbor: expected a struct for variables, got %s", v.Kind())
	}
	t := v.Type()
	bindings := make([]Binding, 0, v.NumField())
	for i := 0; i < v.NumField(); i++ {
		field := t.Field(i)
		if !field.IsExported() {
			continue
		}
		name := field.Tag.Get("arbor")
		if name == "" {
			name = strings.ToLower(field.Name)
		}
		bindings = append(bindings, Binding{Name: name, Value: v.Field(i).Interface()})
	}
	return bindings, nil
}

// Variables returns the $names queryStr references, in order, in every value position
// (cue text, cue ref type and id, iso uuid, ...). ParseARQL treats any value that starts
// with $ as a variable (quoted or not) and substitutes placeholders for some unbound
// ones ($vec, $tokens), so a caller that binds nothing should refuse a query whose
// Variables is non-empty.
func Variables(queryStr string) []string {
	var names []string
	toks, _ := scan(queryStr)
	for _, tok := range toks {
		if len(tok) > 1 && tok[0] == '$' {
			names = append(names, tok[1:])
		}
	}
	return names
}

// scan splits queryStr into tokens, skipping # comments and honoring "quoted" strings.
// quoted[k] reports whether token k was written in quotes, so a quoted word is never
// mistaken for a keyword.
func scan(queryStr string) (tokens []string, quoted []bool) {
	tokens = make([]string, 0, 16)
	quoted = make([]bool, 0, 16)
	inQuotes := false
	inComment := false
	start := -1
	emit := func(end int, q bool) {
		tokens = append(tokens, queryStr[start:end])
		quoted = append(quoted, q)
		start = -1
	}
	for i := 0; i < len(queryStr); i++ {
		ch := queryStr[i]
		if inComment {
			if ch == '\n' {
				inComment = false
			}
			continue
		}
		if ch == '#' && !inQuotes {
			if start != -1 {
				emit(i, false)
			}
			inComment = true
			continue
		}
		if ch == '"' {
			if inQuotes {
				emit(i, true)
				inQuotes = false
			} else {
				if start != -1 {
					emit(i, false)
				}
				start = i + 1
				inQuotes = true
			}
			continue
		}
		if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') && !inQuotes {
			if start != -1 {
				emit(i, false)
			}
		} else if start == -1 {
			start = i
		}
	}
	if start != -1 {
		emit(len(queryStr), false)
	}
	return tokens, quoted
}

func splitList(val string) []string {
	return strings.FieldsFunc(val, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\r' || r == '\n'
	})
}

// parseTermIDs parses a literal list of u64 term ids ("12,34 56"). Weights ("id:w") are an
// error: the engine's Search carries ids only.
func parseTermIDs(val string) ([]uint64, error) {
	var ids []uint64
	for _, part := range splitList(val) {
		if strings.Contains(part, ":") {
			return nil, fmt.Errorf("term '%s' has a weight; Search term ids carry no weights (use 'text' or bare ids)", part)
		}
		id, err := strconv.ParseUint(part, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid term id '%s'", part)
		}
		ids = append(ids, id)
	}
	return ids, nil
}

func parseU64Value(name string, v interface{}) (uint64, error) {
	switch x := v.(type) {
	case uint64:
		return x, nil
	case uint32:
		return uint64(x), nil
	case uint:
		return uint64(x), nil
	case int:
		if x < 0 {
			return 0, fmt.Errorf("'%s' must be non-negative", name)
		}
		return uint64(x), nil
	case int64:
		if x < 0 {
			return 0, fmt.Errorf("'%s' must be non-negative", name)
		}
		return uint64(x), nil
	case string:
		return strconv.ParseUint(x, 10, 64)
	default:
		return 0, fmt.Errorf("invalid type for '%s': %T", name, v)
	}
}

// unitVector returns a unit vector of the specified dimensions.
func unitVector(dims int) []float32 {
	val := float32(1.0 / math.Sqrt(float64(dims)))
	vec := make([]float32, dims)
	for i := range vec {
		vec[i] = val
	}
	return vec
}

// unsupportedKeywords are clauses an older ARQL draft accepted for parameters Search does not
// have. They are parse errors, never silently ignored.
var unsupportedKeywords = map[string]string{
	"expand":  "Search has no expansion (use Recall)",
	"hops":    "Search has no expansion (use Recall)",
	"hop_min": "Search has no expansion (use Recall)",
}

// ParseARQL compiles a search query into a SearchRequest.
//
//	search                        ('find' is the same verb) runs in the connection's namespace; a query never names one
//	  mode sparse|dense|hybrid|auto   keyword / vector / both combined (default auto: from what is
//	                              present; 'learned' is an error: use recall)
//	  text "<words>" | $str       tokenized with Tokenize into term ids
//	  sparse <ids> | $var         term ids: literal "1,2,3", []uint64, or a string to tokenize
//	  dense $var                  []float32 / []float64 ($vec / $vec(N) unbound = unit vector)
//	  iso <u64> | $var            isolation key: a u64, or a $var bound to a uint64 (used as is)
//	  iso uuid "<uuid>" | $var    isolation key HashIsolationKey(the UUID's 16 raw bytes); the value
//	                              must be a canonical UUID string (8-4-4-4-12 hex, either case)
//	  top <n>                     result limit (u32; 0 = server default 20)
//	  types a,b | $var            reference-type filter (at most 8)
//	  episode <u64> | $var        join that episode: add the returned hits to it
//	  episode new                 open a fresh episode (NewEpisodeID)
//
// With no 'episode' a search is a pure read. 'iso' takes a u64 and nothing else: a bare word
// ("iso acme") and a $var bound to a string or []byte are errors, so a key is never hashed by
// accident; hash a UUID with 'iso uuid', or call HashIsolationKey and bind the uint64.
//
// 'cue' is a recall keyword and an error here. 'learn' is gone (use 'episode new'). expand, hops
// and hop_min are errors: Search has no such parameters.
// ParseARQL parses search only. A 'recall' query is an error here: ParseQuery parses both verbs.
//
// Example:
//
//	search iso 9919311041335180979 text "refund policy" types ticket,faq top 16
func ParseARQL(queryStr string, bindings ...Binding) (*SearchRequest, error) {
	vars := bindingMap(bindings)

	tokens, _ := scan(queryStr)
	if len(tokens) == 0 {
		return nil, fmt.Errorf("empty query")
	}
	if strings.EqualFold(tokens[0], VerbRecall) {
		return nil, fmt.Errorf("'recall' is not a Search: parse it with ParseQuery")
	}
	if strings.EqualFold(tokens[0], VerbPredict) {
		return nil, fmt.Errorf("'predict' is not a Search: parse it with ParseQuery")
	}
	if !strings.EqualFold(tokens[0], VerbSearch) && !strings.EqualFold(tokens[0], "find") {
		return nil, fmt.Errorf("query must start with 'search' or 'find'")
	}
	req := &SearchRequest{Mode: ModeAuto}
	var newEpisode bool

	i := 1
	for i < len(tokens) {
		key := strings.ToLower(tokens[i])
		if err := rejectKeyword(key, VerbSearch); err != nil {
			return nil, err
		}
		if key == kwIso {
			k, n, err := isoClause(vars, tokens, i)
			if err != nil {
				return nil, err
			}
			req.IsolationKey = k
			i += n
			continue
		}
		if i+1 >= len(tokens) {
			return nil, fmt.Errorf("missing value for keyword '%s'", key)
		}
		val := tokens[i+1]
		i += 2

		switch key {
		case kwMode:
			switch strings.ToLower(val) {
			case "sparse":
				req.Mode = ModeSparse
			case "learned":
				return nil, fmt.Errorf("mode learned is not a Search mode: learned ranking is recall (Client.Recall)")
			case "dense":
				req.Mode = ModeDense
			case "hybrid":
				req.Mode = ModeHybrid
			case "auto":
				req.Mode = ModeAuto
			default:
				return nil, fmt.Errorf("unknown mode '%s'", val)
			}
		case kwText:
			terms, err := textTerms(vars, val)
			if err != nil {
				return nil, err
			}
			req.Terms = append(req.Terms, terms...)
		case kwSparse:
			terms, err := sparseTerms(vars, val, true)
			if err != nil {
				return nil, err
			}
			req.Terms = append(req.Terms, terms...)
		case kwDense:
			emb, err := denseValue(vars, val)
			if err != nil {
				return nil, err
			}
			req.Embedding = emb
		case kwTop, kwLimit:
			n, err := topValue(val)
			if err != nil {
				return nil, err
			}
			req.Limit = n
		case kwTypes:
			types, err := typesValue(vars, val)
			if err != nil {
				return nil, err
			}
			req.Types = types
		case kwEpisode:
			ep, isNew, err := episodeValue(vars, val)
			if err != nil {
				return nil, err
			}
			req.Episode, newEpisode = ep, isNew
		default:
			return nil, fmt.Errorf("unknown ARQL keyword: %s", key)
		}
	}

	if newEpisode {
		ep, err := NewEpisodeID()
		if err != nil {
			return nil, err
		}
		req.Episode = ep
	}

	hasDense := len(req.Embedding) > 0
	hasTerms := len(req.Terms) > 0
	switch req.Mode {
	case ModeDense:
		if !hasDense {
			return nil, fmt.Errorf("mode dense requires a 'dense' clause")
		}
	case ModeSparse:
		if !hasTerms {
			return nil, fmt.Errorf("mode sparse requires a 'sparse' or 'text' clause")
		}
	case ModeHybrid:
		if !hasDense || !hasTerms {
			return nil, fmt.Errorf("mode hybrid requires both 'dense' and 'sparse'/'text' clauses")
		}
	}
	if err := req.Validate(); err != nil {
		return nil, err
	}
	return req, nil
}

// ARQL keywords, defined once: the parsers and their errors build on these.
const (
	kwCue     = "cue"
	kwText    = "text"
	kwSparse  = "sparse"
	kwDense   = "dense"
	kwRef     = "ref"
	kwMode    = "mode"
	kwIso     = "iso"
	kwUUID    = "uuid"
	kwTop     = "top"
	kwLimit   = "limit"
	kwTypes   = "types"
	kwEpisode = "episode"
	kwNew     = "new"
	kwLearn   = "learn"

	kwPredict       = "predict"
	kwBudget        = "budget"
	kwMinGeneration = "min_generation"
)

// clauseKeywords are the words that start a clause in either verb. An unquoted one never
// stands in for a value (so `cue limit 5` is a bare cue, not a cue about "limit").
var clauseKeywords = map[string]bool{
	kwCue: true, kwText: true, kwMode: true, kwIso: true, kwTop: true, kwLimit: true,
	kwTypes: true, kwEpisode: true, kwLearn: true,
}

// isClauseKeyword reports whether an unquoted token is a clause keyword.
func isClauseKeyword(tok string, quoted bool) bool {
	return !quoted && clauseKeywords[strings.ToLower(tok)]
}

// rejectKeyword errors on keywords that no longer exist or belong to the other verb.
func rejectKeyword(key, verb string) error {
	if why, bad := unsupportedKeywords[key]; bad {
		return fmt.Errorf("ARQL keyword '%s' is not supported: %s", key, why)
	}
	switch {
	case key == kwLearn:
		return fmt.Errorf("use `episode new` to open an episode")
	case key == kwCue && verb == VerbSearch:
		return fmt.Errorf("cue is a recall keyword; a search takes text, sparse and dense")
	case verb == VerbPredict && (key == kwText || key == kwSparse || key == kwDense):
		return fmt.Errorf("a predict takes references only: write cue ref <type> \"<id>\"")
	case verb != VerbPredict && (key == kwBudget || key == kwMinGeneration):
		return fmt.Errorf("ARQL keyword '%s' belongs to predict", key)
	case verb == VerbRecall && (key == kwText || key == kwSparse || key == kwDense):
		return fmt.Errorf("in recall, write each cue as `cue ...` (e.g. cue \"words\", cue sparse 1,2, cue dense $v)")
	}
	return nil
}

func bindingMap(bindings []Binding) map[string]interface{} {
	if len(bindings) == 0 {
		return nil
	}
	vars := make(map[string]interface{}, len(bindings))
	for _, b := range bindings {
		vars[b.Name] = b.Value
	}
	return vars
}

// textTerms resolves a text value (literal or a string $var) to term ids.
func textTerms(vars map[string]interface{}, val string) ([]uint64, error) {
	s := val
	if v, name, isVar, err := lookupVar(vars, val); isVar {
		if err != nil {
			return nil, err
		}
		str, ok := v.(string)
		if !ok {
			return nil, fmt.Errorf("invalid type for text variable '%s': expected string", name)
		}
		s = str
	}
	return QueryTerms(s), nil
}

// sparseTerms resolves a sparse value: a literal id list, or a $var that is []uint64 or a
// string to tokenize. With placeholder, an unbound $tokens is the fixed run 1,2 (search only).
func sparseTerms(vars map[string]interface{}, val string, placeholder bool) ([]uint64, error) {
	if !strings.HasPrefix(val, "$") {
		ids, err := parseTermIDs(val)
		if err != nil {
			return nil, fmt.Errorf("invalid sparse terms: %w", err)
		}
		return ids, nil
	}
	name := val[1:]
	v, ok := vars[name]
	if !ok {
		if placeholder && name == "tokens" {
			return []uint64{1, 2}, nil
		}
		return nil, fmt.Errorf("variable '%s' not bound", name)
	}
	switch x := v.(type) {
	case []uint64:
		return x, nil
	case string:
		return QueryTerms(x), nil
	case []TokenWeightPair:
		return nil, fmt.Errorf("sparse variable '%s' is []TokenWeightPair; term ids carry no weights (bind []uint64, e.g. TermIDs(pairs))", name)
	default:
		return nil, fmt.Errorf("invalid type for sparse variable '%s': expected []uint64 or string", name)
	}
}

// isoClause parses the iso clause at tokens[i] and returns the key and how many tokens it used.
// `iso <u64>|$var` takes a u64 and nothing else; `iso uuid <uuid>|$var` hashes a UUID.
func isoClause(vars map[string]interface{}, tokens []string, i int) (uint64, int, error) {
	if i+1 >= len(tokens) {
		return 0, 0, fmt.Errorf("missing value for keyword 'iso'")
	}
	val := tokens[i+1]
	if strings.EqualFold(val, kwUUID) {
		if i+2 >= len(tokens) {
			return 0, 0, fmt.Errorf("iso uuid needs a UUID, e.g. iso uuid \"01a1cca4-0556-721b-b660-b54c2db47862\"")
		}
		k, err := isoUUID(vars, tokens[i+2])
		return k, 3, err
	}
	if v, name, isVar, err := lookupVar(vars, val); isVar {
		if err != nil {
			return 0, 0, err
		}
		k, ok := v.(uint64)
		if !ok {
			return 0, 0, fmt.Errorf("iso variable '%s' is %T: iso takes a u64; bind a uint64, or write iso uuid $%s for a UUID string", name, v, name)
		}
		return k, 2, nil
	}
	k, err := strconv.ParseUint(val, 10, 64)
	if err != nil {
		return 0, 0, fmt.Errorf("iso takes a u64; use iso uuid \"...\" to hash a UUID (got %q)", val)
	}
	return k, 2, nil
}

// isoUUID hashes a canonical UUID (literal or string $var) into an isolation key.
func isoUUID(vars map[string]interface{}, val string) (uint64, error) {
	s := val
	if v, name, isVar, err := lookupVar(vars, val); isVar {
		if err != nil {
			return 0, err
		}
		str, ok := v.(string)
		if !ok {
			return 0, fmt.Errorf("invalid type for iso uuid variable '%s': expected a UUID string", name)
		}
		s = str
	}
	id, ok := parseUUID(s)
	if !ok {
		return 0, fmt.Errorf("iso uuid needs a canonical UUID (8-4-4-4-12 hex), got %q", s)
	}
	return HashIsolationKey(id[:]), nil
}

// episodeValue resolves an episode value: a u64 (literal or $var), or the word `new`.
func episodeValue(vars map[string]interface{}, val string) (id uint64, isNew bool, err error) {
	if v, name, isVar, err := lookupVar(vars, val); isVar {
		if err != nil {
			return 0, false, err
		}
		ep, err := parseU64Value(name, v)
		if err != nil {
			return 0, false, fmt.Errorf("invalid episode: %w", err)
		}
		return ep, false, nil
	}
	if strings.EqualFold(val, kwNew) {
		return 0, true, nil
	}
	ep, err := strconv.ParseUint(val, 10, 64)
	if err != nil {
		return 0, false, fmt.Errorf("invalid episode %q: want a u64, a $var, or `new`", val)
	}
	return ep, false, nil
}
