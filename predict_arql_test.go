package arbor

import (
	"bytes"
	"reflect"
	"strings"
	"testing"
)

func mustPredict(t *testing.T, q string, b ...Binding) Query {
	t.Helper()
	got, err := ParseQuery(q, b...)
	if err != nil {
		t.Fatalf("ParseQuery(%q): %v", q, err)
	}
	if got.Verb != VerbPredict || got.PredictShare == nil || got.Recall != nil || got.Search != nil {
		t.Fatalf("want predict only, got %+v", got)
	}
	return got
}

func TestPredict(t *testing.T) {
	q := mustPredict(t, `predict iso uuid "`+testUUID+`" cue ref doc "a" types doc budget 4096 min_generation 3`)
	r := q.PredictShare
	if r == nil {
		t.Fatalf("got %+v", q)
	}
	if r.IsolationKey != HashIsolationKey(testUUIDBytes) || r.WorkBudget != 4096 || r.MinGeneration != 3 ||
		!reflect.DeepEqual(r.Types, []string{"doc"}) || len(r.Cues) != 1 || r.Cues[0].Type != "doc" || string(r.Cues[0].ID) != "a" {
		t.Fatalf("got %+v", r)
	}
	// budget at the maximum, and 0 (server default)
	if got := mustPredict(t, `predict cue ref a "x" budget 16384`).PredictShare.WorkBudget; got != MaxPredictShareWork {
		t.Fatalf("budget %d", got)
	}
	if got := mustPredict(t, `predict cue ref a "x"`).PredictShare.WorkBudget; got != 0 {
		t.Fatalf("budget %d", got)
	}
}

func TestPredictBindings(t *testing.T) {
	q := mustPredict(t, `predict cue ref $t $id cue ref doc $raw iso $k types $ts budget $b min_generation $g`,
		Bind("t", "doc"), Bind("id", testUUID), Bind("raw", []byte{1, 2}), Bind("k", uint64(9)),
		Bind("ts", []string{"a", "b"}), Bind("b", 100), Bind("g", uint64(5)))
	r := q.PredictShare
	if r.IsolationKey != 9 || r.WorkBudget != 100 || r.MinGeneration != 5 ||
		!bytes.Equal(r.Cues[0].ID, testUUIDBytes) || r.Cues[0].Type != "doc" || !bytes.Equal(r.Cues[1].ID, []byte{1, 2}) ||
		!reflect.DeepEqual(r.Types, []string{"a", "b"}) {
		t.Fatalf("got %+v", r)
	}
	plain := mustPredict(t, `predict iso uuid $u cue ref doc $id`, Bind("u", testUUID), Bind("id", "plain")).PredictShare
	if plain.IsolationKey != HashIsolationKey(testUUIDBytes) || string(plain.Cues[0].ID) != "plain" {
		t.Fatalf("got %+v", plain)
	}
}

func TestPredictQuotedKeywordIdAndType(t *testing.T) {
	r := mustPredict(t, `predict cue ref "budget" "limit"`).PredictShare
	if r.Cues[0].Type != "budget" || string(r.Cues[0].ID) != "limit" {
		t.Fatalf("got %+v", r.Cues[0])
	}
}

func TestPredictErrors(t *testing.T) {
	nine := `predict` + strings.Repeat(` cue ref a "x"`, 9)
	cases := []struct{ want, q string }{
		{"at least one cue", `predict`},
		{"at least one cue", `predict budget 5`},
		{"at most 8 cues", nine},
		{"references only", `predict cue "words"`},
		{"references only", `predict cue sparse 1,2`},
		{"references only", `predict cue dense $v`},
		{"references only", `predict text "words" cue ref a "x"`},
		{"references only", `predict sparse 1,2`},
		{"references only", `predict dense $v`},
		{"cue needs something", `predict cue`},
		{"cue needs something", `predict cue limit`},
		{"type and an id", `predict cue ref a`},
		{"type and an id", `predict cue ref a types x`},
		{"not a Predict parameter", `predict cue ref a "x" episode 5`},
		{"not a Predict parameter", `predict cue ref a "x" episode new`},
		{"not a Predict parameter", `predict cue ref a "x" top 5`},
		{"not a Predict parameter", `predict cue ref a "x" limit 5`},
		{"not a Predict parameter", `predict cue ref a "x" mode dense`},
		{"at most 16384", `predict cue ref a "x" budget 16385`},
		{"invalid budget", `predict cue ref a "x" budget lots`},
		{"invalid min_generation", `predict cue ref a "x" min_generation -1`},
		{"missing value", `predict cue ref a "x" min_generation`},
		{"missing value", `predict cue ref a "x" types`},
		{"iso takes a u64", `predict cue ref a "x" iso acme`},
		{"iso uuid needs a canonical UUID", `predict cue ref a "x" iso uuid nope`},
		{"types names 1..8", `predict cue ref a "x" types a,b,c,d,e,f,g,h,i`},
		{"not bound", `predict cue ref a $missing`},
		{"expected string", `predict cue ref $t "x"`},
		{"episode new", `predict cue ref a "x" learn 1`},
		{"unknown ARQL keyword", `predict cue ref a "x" bogus 1`},
		{"not supported", `predict cue ref a "x" hops 5`},
		{"belongs to predict", `recall cue "x" budget 5`},
		{"belongs to predict", `search text "x" min_generation 5`},
		{"not a Search", `predict cue ref a "x"`}, // via ParseARQL, below
	}
	for _, c := range cases[:len(cases)-1] {
		recallErr(t, c.want, c.q, Bind("t", 5), Bind("v", []float32{1}))
	}
	if _, err := ParseARQL(cases[len(cases)-1].q); err == nil || !strings.Contains(err.Error(), "not a Search") {
		t.Fatalf("ParseARQL(predict): %v", err)
	}
}

func TestPredictDoesNotBreakRecallAndSearch(t *testing.T) {
	// words that are predict keywords stay ordinary cue text outside a predict
	for _, w := range []string{"budget", "share", "min_generation", "predict"} {
		r := mustRecall(t, `recall cue `+w+` cue ref doc "x"`)
		if len(r.Cues) != 2 || !reflect.DeepEqual(r.Cues[0].Terms, QueryTerms(w)) {
			t.Fatalf("%s: %+v", w, r.Cues)
		}
	}
	if r := mustRecall(t, `recall cue "budget" cue "share" limit 5`); len(r.Cues) != 2 || r.Limit != 5 {
		t.Fatalf("got %+v", r)
	}
	q, err := ParseQuery(`search text "predict share" top 3`)
	if err != nil || q.Verb != VerbSearch || q.Search == nil || q.Search.Limit != 3 {
		t.Fatalf("search: %+v %v", q, err)
	}
	recallErr(t, "recall needs at least one cue", `recall`)
}

func TestQueriesTakeNoNamespaceToken(t *testing.T) {
	for _, q := range []string{`search ns text "a"`, `recall ns cue "a"`, `predict ns cue ref a "x"`} {
		if _, err := ParseQuery(q); err == nil {
			t.Errorf("%q: a query naming a namespace must fail", q)
		}
	}
}
