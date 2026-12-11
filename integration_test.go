package arbor

import (
	"context"
	"errors"
	"fmt"
	"os"
	"testing"
	"time"
)

// TestIntegrationRoundTrip runs against a real engine. It is skipped unless ARBOR_IT_ADDR is set:
//
//	ARBOR_IT_ADDR=127.0.0.1:17481 ARBOR_IT_TOKEN=arb_... [ARBOR_IT_NAMESPACE=default] go test -run Integration -v
//
// Point it at a test ArborDB instance with a valid API key and namespace. The connection is plaintext
// unless ARBOR_IT_TLS is set (use that for any server that is not on localhost).
// ARBOR_IT_DENSE_DIM is the namespace's embedding dimensions (default 1536); the server drops a
// dense vector of any other length.
func TestIntegrationRoundTrip(t *testing.T) {
	addr := os.Getenv("ARBOR_IT_ADDR")
	if addr == "" {
		t.Skip("ARBOR_IT_ADDR not set; skipping the live-engine round trip")
	}
	ns := os.Getenv("ARBOR_IT_NAMESPACE")
	if ns == "" {
		ns = "default"
	}
	c, err := NewClient(Config{Addr: addr, Token: os.Getenv("ARBOR_IT_TOKEN"), Namespace: ns, MaxConns: 2, Plaintext: os.Getenv("ARBOR_IT_TLS") == ""})
	if err != nil {
		t.Fatalf("connect: %v", err)
	}
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	if err := c.Ping(ctx); err != nil {
		t.Fatalf("ping: %v", err)
	}

	dim := 1536
	if v := os.Getenv("ARBOR_IT_DENSE_DIM"); v != "" {
		if _, err := fmt.Sscan(v, &dim); err != nil || dim < 4 {
			t.Fatalf("ARBOR_IT_DENSE_DIM=%q: want an integer >= 4", v)
		}
	}
	vec := func(head ...float32) []float32 {
		v := make([]float32, dim)
		copy(v, head)
		return v
	}

	run := fmt.Sprintf("it-%d", time.Now().UnixNano())
	// Each run writes and reads its own isolation partition, so reruns against a used datadir
	// do not see earlier runs' references.
	iso := HashIsolationKey([]byte(run))
	docs := []struct {
		id    string
		text  string
		dense []float32
	}{
		{run + "-apple", "apple pie with cinnamon and apple slices", vec(1)},
		{run + "-pear", "pear tart with cinnamon", vec(0.9, 0.1)},
		{run + "-rocket", "rocket engine thrust and orbital mechanics", vec(0, 0, 1)},
	}
	for _, d := range docs {
		res, err := c.UpsertAtom(ctx, &UpsertRequest{RefType: "doc", RefID: []byte(d.id), Dense: d.dense, Sparse: Tokenize(d.text), IsolationKey: iso})
		if err != nil {
			t.Fatalf("upsert %s: %v", d.id, err)
		}
		if res.Fired {
			t.Errorf("upsert %s without episode: %+v, want not fired", d.id, *res)
		}
	}
	var uid [16]byte
	copy(uid[:], "0123456789abcdef")
	if res, err := c.Upsert(ctx, uid, nil, Tokenize("uuid keyed note about rockets"), iso); err != nil {
		t.Fatalf("upsert by uuid: %v", err)
	} else if res.Fired {
		t.Errorf("upsert by uuid: %+v, want not fired", *res)
	}
	if err := c.Flush(ctx); err != nil {
		t.Fatalf("flush: %v", err)
	}
	t.Logf("upserted %d references (3 typed 'doc', 1 'uuid') and flushed", len(docs)+1)

	logHits := func(label string, r *SearchResult) {
		t.Logf("%s: episode=%d hits=%d", label, r.EpisodeID, len(r.Hits))
		for _, h := range r.Hits {
			t.Logf("  score=%.4f fired=%v ref=%s/%s", h.Score, h.Fired, h.RefType, h.RefID)
			if h.Fired && r.EpisodeID == EpisodeNone {
				t.Errorf("%s: hit %s/%s fired without an episode", label, h.RefType, h.RefID)
			}
		}
	}

	// Sparse.
	sp, err := c.Search(ctx, &SearchRequest{Mode: ModeSparse, Terms: QueryTerms("apple cinnamon"), Limit: 5, IsolationKey: iso})
	if err != nil {
		t.Fatalf("sparse query: %v", err)
	}
	logHits("sparse 'apple cinnamon'", sp)
	if len(sp.Hits) == 0 || string(sp.Hits[0].RefID) != docs[0].id || sp.Hits[0].RefType != "doc" {
		t.Errorf("sparse: want %s first", docs[0].id)
	}
	if sp.EpisodeID != EpisodeNone {
		t.Errorf("episode-less query echoed episode %d", sp.EpisodeID)
	}

	// Dense.
	dn, err := c.Search(ctx, &SearchRequest{Mode: ModeDense, Embedding: vec(0, 0.1, 1), Limit: 2, IsolationKey: iso})
	if err != nil {
		t.Fatalf("dense query: %v", err)
	}
	logHits("dense ~rocket", dn)
	if len(dn.Hits) == 0 || string(dn.Hits[0].RefID) != docs[2].id {
		t.Errorf("dense: want %s first", docs[2].id)
	}

	// Type filter and the 16-byte uuid reference.
	ty, err := c.Search(ctx, &SearchRequest{Terms: QueryTerms("rockets rocket"), Types: []string{"uuid"}, IsolationKey: iso})
	if err != nil {
		t.Fatalf("typed query: %v", err)
	}
	logHits("sparse 'rockets rocket' types=[uuid]", ty)
	if len(ty.Hits) != 1 || ty.Hits[0].ID != uid {
		t.Errorf("type filter: want only the uuid reference")
	}

	// ARQL through the same wire.
	aq, err := c.ARQL(ctx, fmt.Sprintf(`find text "pear tart" iso %d top 3`, iso))
	if err != nil {
		t.Fatalf("ARQL: %v", err)
	}
	logHits("ARQL text 'pear tart'", aq)
	if len(aq.Hits) == 0 || string(aq.Hits[0].RefID) != docs[1].id {
		t.Errorf("ARQL: want %s first", docs[1].id)
	}

	// Episode: a hybrid Search opens it on its first 4 returned hits, then one Learn acts, rewards, closes.
	ep, err := NewEpisodeID()
	if err != nil {
		t.Fatal(err)
	}
	hy, err := c.Search(ctx, &SearchRequest{Terms: QueryTerms("cinnamon"), Embedding: vec(1, 0.05), Limit: 2, Episode: ep, IsolationKey: iso})
	if err != nil {
		t.Fatalf("hybrid episode query: %v", err)
	}
	logHits(fmt.Sprintf("hybrid 'cinnamon' episode=%d", ep), hy)
	if hy.EpisodeID != ep {
		t.Errorf("ResultEnd episode = %d, want %d", hy.EpisodeID, ep)
	}
	for _, h := range hy.Hits {
		if !h.Fired {
			t.Errorf("episode search: hit %s/%s within the first %d not fired", h.RefType, h.RefID, 4)
		}
	}
	closing := &LearnRequest{Episode: ep, Acted: true, Reward: RewardOf(1), Close: true}
	rep1, err := c.Learn(ctx, closing)
	if err != nil {
		t.Fatalf("learn: %v", err)
	}
	t.Logf("episode %d: acted, reward(+1), close -> Ack %+v", ep, *rep1)
	// A byte-identical retry of the closing Learn gets the original Ack; any other Learn for the
	// closed episode is "episode closed", and one that never existed is "unknown episode".
	if rep2, err := c.Learn(ctx, closing); err != nil || *rep2 != *rep1 {
		t.Errorf("retry of the closing learn: %+v %v, want the original Ack %+v", rep2, err, *rep1)
	}
	var se *ServerError
	_, err = c.Learn(ctx, &LearnRequest{Episode: ep, Acted: true, Close: true})
	if !errors.As(err, &se) || se.Op != OpLearn || se.Message != "episode closed" {
		t.Errorf("non-identical learn on closed episode: want ServerError \"episode closed\", got %v", err)
	}
	never, err := NewEpisodeID()
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Learn(ctx, &LearnRequest{Episode: never, Acted: true, Close: true})
	if !errors.As(err, &se) || se.Op != OpLearn || se.Message != "unknown episode" {
		t.Errorf("learn on never-opened episode: want ServerError \"unknown episode\", got %v", err)
	}

	// An Upsert with an episode opens it on first touch and fires the written atom into it once
	// durable, so Learn can draw on it.
	upEp, err := NewEpisodeID()
	if err != nil {
		t.Fatal(err)
	}
	fig := Ref{Type: "doc", ID: []byte(run + "-fig")}
	up, err := c.UpsertAtom(ctx, &UpsertRequest{RefType: fig.Type, RefID: fig.ID, Sparse: Tokenize("fig jam"), IsolationKey: iso, Episode: upEp})
	if err != nil {
		t.Fatalf("upsert into episode %d: %v", upEp, err)
	}
	t.Logf("upsert %s into episode %d -> fired=%v", fig.ID, upEp, up.Fired)
	if !up.Fired {
		t.Errorf("upsert into episode: %+v, want fired", *up)
	}
	if _, err := c.Learn(ctx, &LearnRequest{Episode: upEp, DrewOn: []Ref{fig}, Close: true}); err != nil {
		t.Errorf("learn drew-on the upserted %s in episode %d: %v", fig.ID, upEp, err)
	}
	if _, err := c.Learn(ctx, &LearnRequest{Reward: RewardOf(1)}); err != ErrNoEpisode {
		t.Errorf("learn without episode: %v", err)
	}

	// Recall: hits in recall order, no score; the learning report says whether learned state
	// shaped them (on a fresh partition it is usually absent or nothing-yet). Learned hits come
	// first, then what the cues found directly.
	logRecall := func(label string, r *RecallResult) {
		t.Logf("%s: hits=%d episode=%d learning=%+v (%s)", label, len(r.Hits), r.EpisodeID, r.Learning, r.Learning.Outcome)
		for _, h := range r.Hits {
			t.Logf("  learned=%v fired=%v cues=%#02x ref=%s/%s", h.Learned, h.Fired, h.Cues, h.RefType, h.RefID)
			if h.Fired && r.EpisodeID == EpisodeNone {
				t.Errorf("%s: hit %s/%s fired without an episode", label, h.RefType, h.RefID)
			}
		}
		if r.Learning.Outcome == LearningFailed {
			t.Errorf("%s: learned ranking failed: %+v", label, r.Learning)
		}
		learned, direct := 0, false
		for _, h := range r.Hits {
			if h.Learned {
				learned++
				if direct {
					t.Errorf("%s: learned hit %s/%s after a hit found directly by a cue", label, h.RefType, h.RefID)
				}
			} else {
				direct = true
			}
		}
		if r.Learning.Outcome != LearningApplied && learned != 0 {
			t.Errorf("%s: %d learned hits without LearningApplied", label, learned)
		}
	}

	// One feature cue.
	rc, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Terms: QueryTerms("cinnamon"), Embedding: vec(1, 0.05)}}, Limit: 3, IsolationKey: iso})
	if err != nil {
		t.Fatalf("recall: %v", err)
	}
	logRecall("recall 'cinnamon'", rc)
	if len(rc.Hits) == 0 || rc.EpisodeID != EpisodeNone {
		t.Errorf("feature recall: want hits and no episode, got %d hits episode %d", len(rc.Hits), rc.EpisodeID)
	}
	for _, h := range rc.Hits {
		if !h.Learned && h.Cues&0x01 == 0 {
			t.Errorf("feature recall: hit %s neither learned nor found by cue 0", h.RefID)
		}
	}

	// Two feature cues together: each hit says which cues found it.
	r2, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Terms: QueryTerms("apple")}, {Embedding: vec(0, 0, 1)}}, Limit: 4, IsolationKey: iso})
	if err != nil {
		t.Fatalf("two-cue recall: %v", err)
	}
	logRecall("recall 'apple' + ~rocket", r2)
	var sawApple, sawRocket bool
	for _, h := range r2.Hits {
		if string(h.RefID) == docs[0].id && h.Cues&0x01 != 0 {
			sawApple = true
		}
		if string(h.RefID) == docs[2].id && h.Cues&0x02 != 0 {
			sawRocket = true
		}
		if !h.Learned && h.Cues&^0x03 != 0 {
			t.Errorf("two-cue recall: hit %s claims cue mask %#02x beyond two cues", h.RefID, h.Cues)
		}
	}
	if !sawApple || !sawRocket {
		t.Errorf("two-cue recall: want %s from cue 0 and %s from cue 1", docs[0].id, docs[2].id)
	}

	// A reference cue shapes the recall and is never returned itself.
	rr, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Ref: &Ref{Type: "doc", ID: []byte(docs[0].id)}}, {Terms: QueryTerms("cinnamon")}}, Limit: 3, IsolationKey: iso})
	if err != nil {
		t.Fatalf("reference-cue recall: %v", err)
	}
	logRecall("recall ref apple + 'cinnamon'", rr)
	for _, h := range rr.Hits {
		if string(h.RefID) == docs[0].id {
			t.Errorf("reference-cue recall returned the cue's own reference %s", h.RefID)
		}
	}
	ro, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Ref: &Ref{Type: "doc", ID: []byte(docs[0].id)}}}, IsolationKey: iso})
	if err != nil {
		t.Fatalf("reference-only recall: %v", err)
	}
	logRecall("recall ref apple only", ro)
	for _, h := range ro.Hits {
		if string(h.RefID) == docs[0].id || !h.Learned {
			t.Errorf("reference-only recall: hit %s must be learned and not the cue itself", h.RefID)
		}
	}

	// NewEpisode: the server mints the episode, Learn acts and closes it in one op, and a Learn
	// on the now-closed episode is an episode-closed ServerError.
	rn, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Terms: QueryTerms("pear tart")}}, Limit: 2, IsolationKey: iso, NewEpisode: true})
	if err != nil {
		t.Fatalf("new-episode recall: %v", err)
	}
	logRecall("recall 'pear tart' new episode", rn)
	if rn.EpisodeID == EpisodeNone {
		t.Fatalf("NewEpisode: server minted no episode")
	}
	// DrewOn names what the caller used: a reference the episode holds is accepted, a stored one
	// it never fired is added as drawn on, and one not stored under its key is refused with
	// nothing applied, so the episode stays open.
	if len(rn.Hits) == 0 {
		t.Fatalf("new-episode recall returned no hits to draw on")
	}
	if !rn.Hits[0].Fired {
		t.Fatalf("new-episode recall: first hit %s/%s did not fire into episode %d", rn.Hits[0].RefType, rn.Hits[0].RefID, rn.EpisodeID)
	}
	drew := Ref{Type: rn.Hits[0].RefType, ID: rn.Hits[0].RefID}
	if _, err := c.Learn(ctx, &LearnRequest{Episode: rn.EpisodeID, DrewOn: []Ref{drew}}); err != nil {
		t.Fatalf("learn drew-on %s/%s held by episode %d: %v", drew.Type, drew.ID, rn.EpisodeID, err)
	}
	t.Logf("episode %d: drew-on %s/%s -> Ack", rn.EpisodeID, drew.Type, drew.ID)
	absent := Ref{Type: "doc", ID: []byte(run + "-absent")}
	for _, d := range docs {
		held := false
		for _, h := range rn.Hits {
			held = held || string(h.RefID) == d.id
		}
		if !held {
			absent.ID = []byte(d.id)
			break
		}
	}
	if _, err := c.Learn(ctx, &LearnRequest{Episode: rn.EpisodeID, DrewOn: []Ref{absent}}); err != nil {
		t.Errorf("learn drew-on %s the episode never fired: want Ack, got %v", absent.ID, err)
	}
	unknown := Ref{Type: "doc", ID: []byte(run + "-unknown")}
	_, err = c.Learn(ctx, &LearnRequest{Episode: rn.EpisodeID, DrewOn: []Ref{unknown}})
	if !errors.As(err, &se) || se.Op != OpLearn || se.Message != "reference not under the episode's key" {
		t.Errorf("learn drew-on %s not stored: want ServerError \"reference not under the episode's key\", got %v", unknown.ID, err)
	}
	if _, err := c.Learn(ctx, &LearnRequest{Episode: rn.EpisodeID, Reward: RewardOf(2)}); err == nil {
		t.Error("a reward outside [-1, 1] must be refused client-side")
	}
	if _, err := c.Learn(ctx, &LearnRequest{Episode: rn.EpisodeID, Acted: true, Close: true}); err != nil {
		t.Fatalf("learn acted+close on minted episode %d: %v", rn.EpisodeID, err)
	}
	t.Logf("episode %d: acted+close -> Ack", rn.EpisodeID)
	_, err = c.Learn(ctx, &LearnRequest{Episode: rn.EpisodeID, Reward: RewardOf(1)})
	if !errors.As(err, &se) || se.Op != OpLearn || se.Message != "episode closed" {
		t.Errorf("learn on closed episode: want ServerError \"episode closed\", got %v", err)
	}
	if _, err := c.Recall(ctx, &RecallRequest{Cues: []Cue{{Terms: QueryTerms("pear")}}, Episode: 5, NewEpisode: true}); err == nil {
		t.Error("NewEpisode with an Episode must be refused client-side")
	}

	// Carried cues shape the recall like reference cues, are never returned, and are counted
	// in the learning report; a fourth is refused client-side.
	carry := []Ref{{Type: "doc", ID: []byte(docs[0].id)}, {Type: "doc", ID: []byte(docs[1].id)}, {Type: "uuid", ID: uid[:]}, {Type: "doc", ID: []byte(docs[2].id)}}
	for n := 1; n <= MaxCarried; n++ {
		cues := []Cue{{Terms: QueryTerms("cinnamon rocket")}}
		for i := 0; i < n; i++ {
			cues = append(cues, Cue{Ref: &carry[i], Carried: true})
		}
		rc, err := c.Recall(ctx, &RecallRequest{Cues: cues, Limit: 4, IsolationKey: iso})
		if err != nil {
			t.Fatalf("recall with %d carried: %v", n, err)
		}
		logRecall(fmt.Sprintf("recall 'cinnamon rocket' + %d carried", n), rc)
		if int(rc.Learning.Carried) != n {
			t.Errorf("recall with %d carried: Learning.Carried = %d", n, rc.Learning.Carried)
		}
		for _, h := range rc.Hits {
			for i := 0; i < n; i++ {
				if h.RefType == carry[i].Type && string(h.RefID) == string(carry[i].ID) {
					t.Errorf("recall with %d carried returned carried reference %s/%s", n, h.RefType, h.RefID)
				}
			}
		}
	}
	four := []Cue{{Terms: QueryTerms("cinnamon")}}
	for i := range carry {
		four = append(four, Cue{Ref: &carry[i], Carried: true})
	}
	if _, err := c.Recall(ctx, &RecallRequest{Cues: four, IsolationKey: iso}); err == nil {
		t.Error("four carried cues must be refused client-side")
	}

	// Delete, then the reference no longer comes back.
	if err := c.DeleteRefIso(ctx, "doc", []byte(docs[2].id), iso); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if err := c.DeleteIso(ctx, uid, iso); err != nil {
		t.Fatalf("delete uuid: %v", err)
	}
	after, err := c.Search(ctx, &SearchRequest{Terms: QueryTerms("rocket orbital rockets"), IsolationKey: iso})
	if err != nil {
		t.Fatalf("query after delete: %v", err)
	}
	logHits("after delete 'rocket orbital rockets'", after)
	for _, h := range after.Hits {
		if string(h.RefID) == docs[2].id || h.ID == uid {
			t.Errorf("deleted reference %s/%s still returned", h.RefType, h.RefID)
		}
	}
}

// TestIntegrationPredictIsPure teaches a partition by repeated Search + Learn, then checks that a
// prediction is a pure read: the Recall before and after it answers the same hits, and the key's
// status and generation do not move. Same environment as TestIntegrationRoundTrip.
func TestIntegrationPredictIsPure(t *testing.T) {
	addr := os.Getenv("ARBOR_IT_ADDR")
	if addr == "" {
		t.Skip("ARBOR_IT_ADDR not set; skipping the live-engine prediction purity check")
	}
	ns := os.Getenv("ARBOR_IT_NAMESPACE")
	if ns == "" {
		ns = "default"
	}
	c, err := NewClient(Config{Addr: addr, Token: os.Getenv("ARBOR_IT_TOKEN"), Namespace: ns, MaxConns: 2, Plaintext: os.Getenv("ARBOR_IT_TLS") == ""})
	if err != nil {
		t.Fatalf("connect: %v", err)
	}
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	vec := func(head ...float32) []float32 {
		v := make([]float32, 1536)
		copy(v, head)
		return v
	}
	run := fmt.Sprintf("pure-%d", time.Now().UnixNano())
	iso := HashIsolationKey([]byte(run))
	texts := []string{"reset a locked account", "rotate an api key", "export billing invoices", "update the payment method", "configure single sign on", "delete a workspace"}
	refs := make([]Ref, len(texts))
	for i, text := range texts {
		refs[i] = Ref{Type: "doc", ID: []byte(fmt.Sprintf("%s-doc-%d", run, i))}
		if _, err := c.UpsertAtom(ctx, &UpsertRequest{RefType: refs[i].Type, RefID: refs[i].ID, Dense: vec(1, float32(i)*0.05, float32(i)*0.02), Sparse: Tokenize(text), IsolationKey: iso}); err != nil {
			t.Fatalf("upsert %d: %v", i, err)
		}
	}
	if err := c.Flush(ctx); err != nil {
		t.Fatalf("flush: %v", err)
	}
	cue := func() *RecallRequest {
		return &RecallRequest{Cues: []Cue{{Terms: QueryTerms("locked account key"), Embedding: vec(1)}}, Limit: 6, IsolationKey: iso, Types: []string{"doc"}}
	}
	// Teach: each episode's Search returns the same three references and draws on all three, so
	// the engine learns that they are used together.
	var used []Ref
	for i := 0; i < 40; i++ {
		time.Sleep(20 * time.Millisecond)
		ep, err := NewEpisodeID()
		if err != nil {
			t.Fatal(err)
		}
		res, err := c.Search(ctx, &SearchRequest{Terms: QueryTerms("locked account key"), Embedding: vec(1), Limit: 3, IsolationKey: iso, Types: []string{"doc"}, Episode: ep})
		if err != nil || len(res.Hits) != 3 {
			t.Fatalf("teaching search %d: %v (%d hits)", i, err, len(res.Hits))
		}
		drew := make([]Ref, len(res.Hits))
		for j, h := range res.Hits {
			drew[j] = Ref{Type: h.RefType, ID: h.RefID}
		}
		used = drew
		if _, err := c.Learn(ctx, &LearnRequest{Episode: ep, Acted: true, DrewOn: drew, Close: true}); err != nil {
			t.Fatalf("teaching learn %d: %v", i, err)
		}
	}
	var st *KeyStatus
	// Learning lands on the server's own schedule; wait for the key's first generation.
	for i := 0; i < 300; i++ {
		if st, err = c.ObserveStatus(ctx, iso); err != nil {
			t.Fatal(err)
		}
		if st.Present && st.Generation > 0 {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	if st.Generation == 0 {
		t.Skipf("no learned generation for the key within 30s (%+v); nothing for a prediction to read", *st)
	}
	t.Logf("after teaching: %+v", *st)

	before, err := c.Recall(ctx, cue())
	if err != nil {
		t.Fatal(err)
	}
	statusBefore, err := c.ObserveStatus(ctx, iso)
	if err != nil {
		t.Fatal(err)
	}
	var first *PredictShareResult
	for i := 0; i < 3; i++ {
		p, err := c.PredictShare(ctx, &PredictShareRequest{Cues: used[:2], IsolationKey: iso, Types: []string{"doc"}})
		if err != nil {
			t.Fatalf("predict: %v", err)
		}
		if first == nil {
			first = p
			t.Logf("prediction from two of the three references used together: status=%s gen=%d unresolved=%d hits=%d", p.Status, p.Generation, p.Unresolved, len(p.Hits))
			for _, h := range p.Hits {
				t.Logf("  rank=%d share=%.4f ref=%s/%s", h.Rank, h.Share, h.RefType, h.RefID)
			}
		} else if fmt.Sprint(p.Hits) != fmt.Sprint(first.Hits) || p.Generation != first.Generation || p.Status != first.Status {
			t.Errorf("predict %d differs from the first: %+v vs %+v", i, p, first)
		}
		if p.Generation != statusBefore.Generation {
			t.Errorf("predict saw generation %d, the key status says %d", p.Generation, statusBefore.Generation)
		}
	}
	if first.Status != PredictAnswered || len(first.Hits) != 1 || string(first.Hits[0].RefID) != string(used[2].ID) {
		t.Errorf("two of the references used together should predict the third: %+v", first)
	}
	const timed = 50
	start := time.Now()
	for i := 0; i < timed; i++ {
		if _, err := c.PredictShare(ctx, &PredictShareRequest{Cues: used[:2], IsolationKey: iso, Types: []string{"doc"}}); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("prediction round trip: %v mean over %d", time.Since(start)/timed, timed)
	statusAfter, err := c.ObserveStatus(ctx, iso)
	if err != nil {
		t.Fatal(err)
	}
	after, err := c.Recall(ctx, cue())
	if err != nil {
		t.Fatal(err)
	}
	if *statusAfter != *statusBefore {
		t.Errorf("a prediction moved the key status:\n before %+v\n after  %+v", *statusBefore, *statusAfter)
	}
	if len(before.Hits) != len(after.Hits) {
		t.Fatalf("recall hits before %d, after %d", len(before.Hits), len(after.Hits))
	}
	for i := range before.Hits {
		b, a := before.Hits[i], after.Hits[i]
		if string(b.RefID) != string(a.RefID) || b.Learned != a.Learned || b.Cues != a.Cues {
			t.Errorf("recall hit %d changed across a prediction: %+v vs %+v", i, b, a)
		}
	}
	if before.Learning != after.Learning {
		t.Errorf("learning report changed across a prediction: %+v vs %+v", before.Learning, after.Learning)
	}
	t.Logf("pure: %d recall hits identical, key status identical %+v", len(after.Hits), *statusAfter)
}
