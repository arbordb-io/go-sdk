package arbor

import (
	"fmt"
	"strconv"
	"strings"
)

// isPredictKeyword reports whether an unquoted token starts a clause in a predict: the clause
// words of recall and search plus the predict-only ones. The predict-only ones are keywords only
// inside a predict, so `cue budget` in a recall is still a cue on the word "budget".
func isPredictKeyword(tok string, quoted bool) bool {
	if quoted {
		return false
	}
	switch strings.ToLower(tok) {
	case kwBudget, kwMinGeneration:
		return true
	}
	return isClauseKeyword(tok, quoted)
}

// parsePredict compiles `predict ...` (tokens[0] is the verb).
func parsePredict(tokens []string, quoted []bool, bindings []Binding) (Query, error) {
	vars := bindingMap(bindings)
	i := 1

	var (
		cues   []Ref
		iso    uint64
		types  []string
		minGen uint64
		budget uint32
	)
	for i < len(tokens) {
		key := strings.ToLower(tokens[i])
		if err := rejectKeyword(key, VerbPredict); err != nil {
			return Query{}, err
		}
		switch key {
		case kwCue:
			ref, err := predictCue(vars, tokens, quoted, i)
			if err != nil {
				return Query{}, err
			}
			cues = append(cues, *ref)
			i += 4
			continue
		case kwIso:
			k, n, err := isoClause(vars, tokens, i)
			if err != nil {
				return Query{}, err
			}
			iso = k
			i += n
			continue
		case kwMode:
			return Query{}, fmt.Errorf("'mode' is not a Predict parameter")
		case kwEpisode:
			return Query{}, fmt.Errorf("'episode' is not a Predict parameter: a predict is a pure read")
		case kwTop, kwLimit:
			return Query{}, fmt.Errorf("'%s' is not a Predict parameter: a predict has no limit (it returns at most 16 hits)", key)
		}
		if i+1 >= len(tokens) {
			return Query{}, fmt.Errorf("missing value for keyword '%s'", key)
		}
		val := tokens[i+1]
		i += 2
		switch key {
		case kwTypes:
			t, err := typesValue(vars, val)
			if err != nil {
				return Query{}, err
			}
			types = t
		case kwMinGeneration:
			g, err := u64Value(vars, kwMinGeneration, val)
			if err != nil {
				return Query{}, err
			}
			minGen = g
		case kwBudget:
			b, err := u64Value(vars, kwBudget, val)
			if err != nil {
				return Query{}, err
			}
			if b > MaxPredictShareWork {
				return Query{}, fmt.Errorf("budget is at most %d, got %d", MaxPredictShareWork, b)
			}
			budget = uint32(b)
		default:
			return Query{}, fmt.Errorf("unknown ARQL keyword: %s", key)
		}
	}

	if len(cues) == 0 {
		return Query{}, fmt.Errorf("predict needs at least one cue, e.g. cue ref ticket \"<id>\"")
	}
	if len(cues) > MaxPredictCues {
		return Query{}, fmt.Errorf("predict carries at most %d cues, got %d", MaxPredictCues, len(cues))
	}
	kinds := make([]string, len(cues))
	for k := range kinds {
		kinds[k] = CueKindRef
	}

	req := &PredictShareRequest{Cues: cues, IsolationKey: iso, Types: types, MinGeneration: minGen, WorkBudget: budget}
	if _, err := req.Encode(); err != nil {
		return Query{}, err
	}
	return Query{Verb: VerbPredict, PredictShare: req, CueKinds: kinds}, nil
}

const predictCueUsage = "cue ref <type> \"<id>\""

// predictCue parses the cue at tokens[i]: only `cue ref <type> <id>` (4 tokens).
func predictCue(vars map[string]interface{}, tokens []string, quoted []bool, i int) (*Ref, error) {
	if i+1 >= len(tokens) || isPredictKeyword(tokens[i+1], quoted[i+1]) {
		return nil, fmt.Errorf("cue needs something to cue on: a predict takes references only, %s", predictCueUsage)
	}
	if quoted[i+1] || !strings.EqualFold(tokens[i+1], kwRef) {
		return nil, fmt.Errorf("a predict takes references only (%s); text, sparse and dense cues are for recall", predictCueUsage)
	}
	if i+3 >= len(tokens) || isPredictKeyword(tokens[i+2], quoted[i+2]) || isPredictKeyword(tokens[i+3], quoted[i+3]) {
		return nil, fmt.Errorf("cue ref needs a type and an id, e.g. %s", predictCueUsage)
	}
	return cueRef(vars, tokens[i+2], tokens[i+3])
}

// u64Value resolves a u64 literal or a $var.
func u64Value(vars map[string]interface{}, name, val string) (uint64, error) {
	if v, vn, isVar, err := lookupVar(vars, val); isVar {
		if err != nil {
			return 0, err
		}
		n, err := parseU64Value(vn, v)
		if err != nil {
			return 0, fmt.Errorf("invalid %s: %w", name, err)
		}
		return n, nil
	}
	n, err := strconv.ParseUint(val, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: want a u64 or a $var", name, val)
	}
	return n, nil
}
