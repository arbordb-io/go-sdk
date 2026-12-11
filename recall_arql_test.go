package arbor

import (
	"bytes"
	"reflect"
	"strings"
	"testing"
)

const testUUID = "01a1cca4-0556-721b-b660-b54c2db47862"

var testUUIDBytes = []byte{0x01, 0xa1, 0xcc, 0xa4, 0x05, 0x56, 0x72, 0x1b, 0xb6, 0x60, 0xb5, 0x4c, 0x2d, 0xb4, 0x78, 0x62}

func mustRecall(t *testing.T, q string, b ...Binding) *RecallRequest {
	t.Helper()
	got, err := ParseQuery(q, b...)
	if err != nil {
		t.Fatalf("ParseQuery(%q): %v", q, err)
	}
	if got.Verb != VerbRecall || got.Recall == nil || got.Search != nil {
		t.Fatalf("want recall only, got %+v", got)
	}
	return got.Recall
}

func recallErr(t *testing.T, want string, q string, b ...Binding) {
	t.Helper()
	_, err := ParseQuery(q, b...)
	if err == nil {
		t.Fatalf("ParseQuery(%q): want error containing %q, got nil", q, want)
	}
	if !strings.Contains(err.Error(), want) {
		t.Fatalf("ParseQuery(%q): error %q does not contain %q", q, err, want)
	}
}

func TestRecallCueKindsMixAndOrder(t *testing.T) {
	q, err := ParseQuery(`RECALL cue "refund policy" cue sparse 3,1,2 cue dense $v cue ref doc "`+testUUID+`" cue "shipping" cue sparse $s`,
		Bind("v", []float64{1, 0}), Bind("s", []uint64{9}))
	if err != nil {
		t.Fatal(err)
	}
	r := q.Recall
	if len(r.Cues) != 6 {
		t.Fatalf("got %+v", r)
	}
	if !reflect.DeepEqual(q.CueKinds, []string{CueKindText, CueKindSparse, CueKindDense, CueKindRef, CueKindText, CueKindSparse}) {
		t.Fatalf("kinds = %v", q.CueKinds)
	}
	// cue order is the index: cue c is bit c of RecallHit.Cues
	if !reflect.DeepEqual(r.Cues[0].Terms, QueryTerms("refund policy")) {
		t.Fatalf("cue 0: %+v", r.Cues[0])
	}
	if !reflect.DeepEqual(r.Cues[1].Terms, []uint64{3, 1, 2}) {
		t.Fatalf("cue 1: %+v", r.Cues[1])
	}
	if !reflect.DeepEqual(r.Cues[2].Embedding, []float32{1, 0}) {
		t.Fatalf("cue 2: %+v", r.Cues[2])
	}
	if r.Cues[3].Ref == nil || r.Cues[3].Ref.Type != "doc" || !bytes.Equal(r.Cues[3].Ref.ID, testUUIDBytes) {
		t.Fatalf("cue 3: %+v", r.Cues[3])
	}
	if !reflect.DeepEqual(r.Cues[4].Terms, QueryTerms("shipping")) || !reflect.DeepEqual(r.Cues[5].Terms, []uint64{9}) {
		t.Fatalf("cues 4,5: %+v %+v", r.Cues[4], r.Cues[5])
	}
	for _, c := range []int{0, 1, 2, 4, 5} {
		if r.Cues[c].Ref != nil {
			t.Fatalf("cue %d has a Ref", c)
		}
	}
}

func TestRecallCanonicalExample(t *testing.T) {
	r := mustRecall(t, `recall iso 9919311041335180979 types doc,faq cue "refund" cue "failed charge" cue ref doc "01a1cca4-0556-721b-b660-b54c2db47862" limit 16`)
	if r.IsolationKey != 9919311041335180979 || r.Limit != 16 || !reflect.DeepEqual(r.Types, []string{"doc", "faq"}) || len(r.Cues) != 3 {
		t.Fatalf("got %+v", r)
	}
	if !reflect.DeepEqual(r.Cues[1].Terms, QueryTerms("failed charge")) || !bytes.Equal(r.Cues[2].Ref.ID, testUUIDBytes) {
		t.Fatalf("cues: %+v", r.Cues)
	}
}

func TestRecallCueRef(t *testing.T) {
	r := mustRecall(t, `recall cue ref doc "`+testUUID+`" cue ref doc "key-7" cue ref doc "`+strings.ToUpper(testUUID)+`"`)
	if len(r.Cues) != 3 {
		t.Fatalf("cues = %d", len(r.Cues))
	}
	for _, c := range r.Cues {
		if c.Ref == nil || len(c.Terms) != 0 || c.Carried {
			t.Fatalf("bad ref cue %+v", c)
		}
	}
	if r.Cues[0].Ref.Type != "doc" || len(r.Cues[0].Ref.ID) != 16 || !bytes.Equal(r.Cues[0].Ref.ID, testUUIDBytes) {
		t.Fatalf("uuid id: %+v", r.Cues[0].Ref)
	}
	if r.Cues[1].Ref.Type != "doc" || string(r.Cues[1].Ref.ID) != "key-7" {
		t.Fatalf("non-uuid id: %+v", r.Cues[1].Ref)
	}
	if r.Cues[2].Ref.Type != "doc" || !bytes.Equal(r.Cues[2].Ref.ID, testUUIDBytes) {
		t.Fatalf("type switch / uppercase uuid: %+v", r.Cues[2].Ref)
	}
}

func TestRecallNonCanonicalUUIDIsText(t *testing.T) {
	for _, id := range []string{"01a1cca405567 21bb660b54c2db47862", "01a1cca40556721bb660b54c2db47862", "01a1cca4-0556-721b-b660-b54c2db4786g", "01a1cca4-0556-721b-b660-b54c2db478620"} {
		r := mustRecall(t, `recall cue ref t "`+id+`"`)
		if string(r.Cues[0].Ref.ID) != id {
			t.Fatalf("%q should stay text, got %x", id, r.Cues[0].Ref.ID)
		}
	}
}

func TestRecallQuotedKeywordWordsAreCueText(t *testing.T) {
	r := mustRecall(t, `recall cue "limit" cue "sparse" cue "ref" cue "dense" cue bare`)
	want := [][]uint64{QueryTerms("limit"), QueryTerms("sparse"), QueryTerms("ref"), QueryTerms("dense"), QueryTerms("bare")}
	for c := range want {
		if !reflect.DeepEqual(r.Cues[c].Terms, want[c]) {
			t.Fatalf("cue %d: %+v", c, r.Cues[c])
		}
	}
}

func TestRecallCueCount(t *testing.T) {
	recallErr(t, "at least one cue", `recall`)
	recallErr(t, "at least one cue", `recall top 5`)
	cue8 := strings.Repeat(` cue "a"`, MaxCues)
	if r := mustRecall(t, `recall`+cue8); len(r.Cues) != MaxCues {
		t.Fatalf("cues = %d", len(r.Cues))
	}
	recallErr(t, "at most 8 cues", `recall`+cue8+` cue "a"`)
}

func TestRecallTextSparseDenseRefusedInRecall(t *testing.T) {
	for _, q := range []string{
		`recall text "a"`,
		`recall cue "a" text "b"`,
		`recall sparse 1,2`,
		`recall cue "a" sparse 1,2`,
		`recall dense $v`,
	} {
		recallErr(t, "write each cue as `cue", q, Bind("v", []float32{1}))
	}
}

func TestCueRefusedInSearch(t *testing.T) {
	for _, q := range []string{`search cue "a"`, `find text "a" cue "b"`, `search cue`} {
		if _, err := ParseARQL(q); err == nil || !strings.Contains(err.Error(), "cue is a recall keyword") {
			t.Fatalf("ParseARQL(%q) = %v", q, err)
		}
		recallErr(t, "cue is a recall keyword", q)
	}
}

func TestBareCueAndRefErrors(t *testing.T) {
	recallErr(t, "cue needs something", `recall cue`)
	recallErr(t, "cue needs something", `recall cue limit 5`)
	recallErr(t, "cue needs something", `recall cue "a" cue`)
	recallErr(t, "cue needs something", `recall cue iso 5`)
	recallErr(t, "cue sparse needs term ids", `recall cue sparse`)
	recallErr(t, "cue sparse needs term ids", `recall cue sparse limit 5`)
	recallErr(t, "cue dense needs a variable", `recall cue dense`)
	recallErr(t, "cue ref needs a type and an id", `recall cue ref`)
	recallErr(t, "cue ref needs a type and an id", `recall cue ref doc`)
	recallErr(t, "cue ref needs a type and an id", `recall cue ref doc limit 5`)
	recallErr(t, "cue ref needs a type and an id", `recall cue "a" cue ref doc`)
	recallErr(t, "e.g. cue ref ticket", `recall cue ref`)
	recallErr(t, "non-empty type", `recall cue ref "" x`)
	recallErr(t, "non-empty", `recall cue ref t ""`)
}

func TestRecallPlainClauses(t *testing.T) {
	r := mustRecall(t, `recall cue "a" iso 42 limit 5 types x,y`)
	if r.IsolationKey != 42 || r.Limit != 5 || !reflect.DeepEqual(r.Types, []string{"x", "y"}) {
		t.Fatalf("got %+v", r)
	}
	r = mustRecall(t, `recall cue "a" top 7 # comment about nothing
	`)
	if len(r.Cues) != 1 || r.Limit != 7 {
		t.Fatalf("comment not skipped: %+v", r)
	}
}

func TestEpisodeForBothVerbs(t *testing.T) {
	r := mustRecall(t, `recall cue "a"`)
	if r.Episode != 0 || r.NewEpisode {
		t.Fatalf("default must be a pure read: %+v", r)
	}
	r = mustRecall(t, `recall cue "a" episode new`)
	if !r.NewEpisode || r.Episode != 0 {
		t.Fatalf("episode new: %+v", r)
	}
	r = mustRecall(t, `recall cue "a" episode NEW`)
	if !r.NewEpisode {
		t.Fatalf("episode NEW: %+v", r)
	}
	r = mustRecall(t, `recall cue "a" episode 5`)
	if r.Episode != 5 || r.NewEpisode {
		t.Fatalf("episode n: %+v", r)
	}
	r = mustRecall(t, `recall cue "a" episode $e`, Bind("e", uint64(6)))
	if r.Episode != 6 || r.NewEpisode {
		t.Fatalf("episode $e: %+v", r)
	}
	recallErr(t, "invalid episode", `recall cue "a" episode x`)

	s, err := ParseARQL(`search text "a"`)
	if err != nil || s.Episode != 0 {
		t.Fatalf("search: %+v %v", s, err)
	}
	s, err = ParseARQL(`search text "a" episode new`)
	if err != nil || s.Episode == 0 {
		t.Fatalf("search episode new: %+v %v", s, err)
	}
	s, err = ParseARQL(`search text "a" episode 5`)
	if err != nil || s.Episode != 5 {
		t.Fatalf("search episode n: %+v %v", s, err)
	}
	s, err = ParseARQL(`search text "a" episode $e`, Bind("e", uint64(6)))
	if err != nil || s.Episode != 6 {
		t.Fatalf("search episode $e: %+v %v", s, err)
	}
}

func TestLearnRefused(t *testing.T) {
	for _, q := range []string{
		`recall cue "a" learn on`, `recall cue "a" learn off`, `recall cue "a" learn`,
		`search text "a" learn on`, `search text "a" learn off`, `find text "a" learn`,
	} {
		_, err := ParseQuery(q)
		if err == nil || !strings.Contains(err.Error(), "use `episode new` to open an episode") {
			t.Fatalf("ParseQuery(%q) = %v", q, err)
		}
	}
}

func TestIsoForms(t *testing.T) {
	want := HashIsolationKey(testUUIDBytes)
	if want == HashIsolationKey([]byte(testUUID)) {
		t.Fatal("test needs the raw-byte hash to differ from the text hash")
	}
	for _, verb := range []string{`recall cue "a"`, `search text "a"`} {
		iso := func(clause string, b ...Binding) (uint64, error) {
			q, err := ParseQuery(verb+" "+clause, b...)
			if err != nil {
				return 0, err
			}
			if q.Recall != nil {
				return q.Recall.IsolationKey, nil
			}
			return q.Search.IsolationKey, nil
		}
		for clause, wantKey := range map[string]uint64{
			`iso 9919311041335180979`:     9919311041335180979,
			`iso 0`:                       0,
			`iso uuid "` + testUUID + `"`: want,
			`iso UUID "` + strings.ToUpper(testUUID) + `"`: want,
		} {
			if got, err := iso(clause); err != nil || got != wantKey {
				t.Fatalf("%s %s = %d, %v; want %d", verb, clause, got, err, wantKey)
			}
		}
		if got, err := iso(`iso $k`, Bind("k", uint64(77))); err != nil || got != 77 {
			t.Fatalf("iso $k: %d %v", got, err)
		}
		if got, err := iso(`iso uuid $u`, Bind("u", testUUID)); err != nil || got != want {
			t.Fatalf("iso uuid $u: %d %v", got, err)
		}
		for _, c := range []struct {
			clause, want string
			b            []Binding
		}{
			{`iso acme`, `iso takes a u64; use iso uuid "..." to hash a UUID`, nil},
			{`iso -1`, "iso takes a u64", nil},
			{`iso 18446744073709551616`, "iso takes a u64", nil},
			{`iso`, "missing value", nil},
			{`iso $k`, "iso takes a u64", []Binding{Bind("k", "acme")}},
			{`iso $k`, "iso takes a u64", []Binding{Bind("k", []byte("acme"))}},
			{`iso $k`, "iso takes a u64", []Binding{Bind("k", testUUID)}},
			{`iso $k`, "not bound", nil},
			{`iso uuid`, "iso uuid needs a UUID", nil},
			{`iso uuid acme`, "canonical UUID", nil},
			{`iso uuid 12345`, "canonical UUID", nil},
			{`iso uuid "01a1cca405567 21bb660b54c2db47862"`, "canonical UUID", nil},
			{`iso uuid $u`, "not bound", nil},
			{`iso uuid $u`, "canonical UUID", []Binding{Bind("u", "acme")}},
			{`iso uuid $u`, "expected a UUID string", []Binding{Bind("u", testUUIDBytes)}},
			{`iso uuid $u`, "expected a UUID string", []Binding{Bind("u", uint64(1))}},
		} {
			if _, err := iso(c.clause, c.b...); err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("%s %s: err %v, want %q", verb, c.clause, err, c.want)
			}
		}
	}
}

func TestRecallVariables(t *testing.T) {
	r := mustRecall(t, `recall cue $q cue sparse $s cue ref $t $id cue ref doc $raw iso $iso types $ty episode $ep`,
		Bind("q", "hello"), Bind("s", []uint64{4, 5}), Bind("t", "doc"), Bind("id", testUUID),
		Bind("raw", []byte{1, 2, 3}), Bind("iso", uint64(5)), Bind("ty", []string{"a", "b"}), Bind("ep", uint64(9)))
	if len(r.Cues) != 4 || !reflect.DeepEqual(r.Cues[0].Terms, QueryTerms("hello")) || !reflect.DeepEqual(r.Cues[1].Terms, []uint64{4, 5}) {
		t.Fatalf("got %+v", r.Cues)
	}
	if r.Cues[2].Ref.Type != "doc" || !bytes.Equal(r.Cues[2].Ref.ID, testUUIDBytes) || !bytes.Equal(r.Cues[3].Ref.ID, []byte{1, 2, 3}) {
		t.Fatalf("ref vars: %+v %+v", r.Cues[2].Ref, r.Cues[3].Ref)
	}
	if r.IsolationKey != 5 || !reflect.DeepEqual(r.Types, []string{"a", "b"}) || r.Episode != 9 {
		t.Fatalf("got %+v", r)
	}
	// the bound []byte is copied, not aliased
	raw := []byte{1, 2, 3}
	r = mustRecall(t, `recall cue ref t $raw`, Bind("raw", raw))
	raw[0] = 99
	if r.Cues[0].Ref.ID[0] != 1 {
		t.Fatal("ref id aliases the binding")
	}
	recallErr(t, "not bound", `recall cue $nope`)
	recallErr(t, "not bound", `recall cue sparse $nope`)
	recallErr(t, "not bound", `recall cue ref t $nope`)
	recallErr(t, "not bound", `recall cue ref $nope x`)
	recallErr(t, "expected string", `recall cue $q`, Bind("q", 1))
	recallErr(t, "expected string", `recall cue ref $t x`, Bind("t", 1))
	recallErr(t, "expected string or []byte", `recall cue ref t $i`, Bind("i", 1))
	recallErr(t, "expected []uint64 or string", `recall cue sparse $s`, Bind("s", 1))
	recallErr(t, "carry no weights", `recall cue sparse $s`, Bind("s", []TokenWeightPair{{ID: 1, Weight: 1}}))
	recallErr(t, "not bound", `recall cue sparse $tokens`) // the search-only placeholder is not a recall thing
}

func TestRecallDense(t *testing.T) {
	r := mustRecall(t, `recall cue dense $v cue "a"`, Bind("v", []float64{1, 0}))
	if len(r.Cues) != 2 || !reflect.DeepEqual(r.Cues[0].Embedding, []float32{1, 0}) {
		t.Fatalf("got %+v", r.Cues)
	}
	recallErr(t, "variable reference", `recall cue dense 1,2`)
	recallErr(t, "expected []float32", `recall cue dense $v`, Bind("v", "x"))
}

func TestRecallErrors(t *testing.T) {
	recallErr(t, "at least one cue", `recall`)
	recallErr(t, "'mode' is not a Recall parameter", `recall mode sparse cue "a"`)
	recallErr(t, "unknown ARQL keyword: about", `recall about doc x cue "a"`)
	recallErr(t, "unknown ARQL keyword: ref_type", `recall ref_type doc cue "a"`)
	recallErr(t, "unknown ARQL keyword: bogus", `recall bogus 1`)
	recallErr(t, "not supported", `recall hops 2 cue "a"`)
	recallErr(t, "missing value", `recall cue "a" top`)
	recallErr(t, "invalid top", `recall cue "a" top x`)
	recallErr(t, "invalid sparse", `recall cue sparse 1:2`)
	recallErr(t, "types names", `recall cue "a" types a,b,c,d,e,f,g,h,i`)
	recallErr(t, "needs", `recall cue "!!!"`) // a cue with no features is invalid
}

func TestParseQuerySearch(t *testing.T) {
	q, err := ParseQuery(`find text "hello" top 3`)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := ParseARQL(`find text "hello" top 3`)
	if q.Verb != VerbSearch || q.Recall != nil || !reflect.DeepEqual(q.Search, want) {
		t.Fatalf("got %+v", q)
	}
	if _, err := ParseQuery(``); err == nil {
		t.Fatal("empty query must fail")
	}
	if _, err := ParseQuery(`delete ns`); err == nil {
		t.Fatal("unknown verb must fail")
	}
}

func TestParseARQLRecall(t *testing.T) {
	_, err := ParseARQL(`recall text "a"`)
	if err == nil || !strings.Contains(err.Error(), "ParseQuery") {
		t.Fatalf("want error pointing to ParseQuery, got %v", err)
	}
	r, err := ParseARQL(`search text "a" sparse 1,2 top 4`)
	if err != nil || r.Limit != 4 {
		t.Fatalf("search changed: %+v %v", r, err)
	}
	if _, err := ParseARQL(`search about t x`); err == nil {
		t.Fatal("about is not a keyword")
	}
}

func TestVariablesCoversRecall(t *testing.T) {
	got := Variables(`recall cue $a cue sparse $b cue ref $c $d cue ref "$e" x cue dense $i iso uuid $f iso uuid "$j" types $g episode $h`)
	want := []string{"a", "b", "c", "d", "e", "i", "f", "j", "g", "h"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
}
