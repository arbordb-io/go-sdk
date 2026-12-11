package arbor

import (
	"bytes"
	"context"
	"errors"
	"math"
	"testing"
)

// predictShareHitFrame lays out a prediction Result frame, with its reserved bytes filled so the
// decoder is seen to skip them.
func predictShareHitFrame(rank uint16, kind byte, share float64, typ, id string) []byte {
	return cat(le16(rank), []byte{kind}, le64(math.Float64bits(share)), reserved(8),
		le16(uint16(len(typ))), []byte(typ), le16(uint16(len(id))), []byte(id))
}

// predictShareEndFrame lays out a prediction ResultEnd; every field the SDK does not report is
// reserved filler.
func predictShareEndFrame(status, flags byte, generation uint64, unresolved, returned uint16) []byte {
	return cat([]byte{PredictShareVersion, predictReadShare, status, flags}, le64(generation), reserved(26),
		le16(unresolved), le16(returned), reserved(36))
}

func TestPredictShareEncodesTheWireLayout(t *testing.T) {
	req := &PredictShareRequest{
		Cues:          []Ref{{Type: "state", ID: []byte("a")}, {Type: "state", ID: []byte("bc")}},
		IsolationKey:  0x61,
		Types:         []string{"next"},
		MinGeneration: 5,
		WorkBudget:    64,
	}
	got, err := req.Encode()
	if err != nil {
		t.Fatal(err)
	}
	want := cat(
		[]byte{3, 2},
		le16(5), []byte("state"), le16(1), []byte("a"),
		le16(5), []byte("state"), le16(2), []byte("bc"),
		[]byte{0x01 | 0x02 | 0x04},
		le64(0x61),
		[]byte{1}, le16(4), []byte("next"),
		le64(5),
		le32(64),
	)
	if !bytes.Equal(got, want) {
		t.Fatalf("body\n got %x\nwant %x", got, want)
	}
	plain, err := (&PredictShareRequest{Cues: []Ref{{Type: "s", ID: []byte("x")}}}).Encode()
	if err != nil {
		t.Fatal(err)
	}
	if want := cat([]byte{3, 1}, le16(1), []byte("s"), le16(1), []byte("x"), []byte{0}, le32(0)); !bytes.Equal(plain, want) {
		t.Fatalf("plain body %x, want %x", plain, want)
	}
	bad := map[string]*PredictShareRequest{
		"no cue":    {},
		"nine cues": {Cues: make([]Ref, MaxPredictCues+1)},
		"budget":    {Cues: []Ref{{Type: "s", ID: []byte("x")}}, WorkBudget: MaxPredictShareWork + 1},
	}
	for name, r := range bad {
		if _, err := r.Encode(); err == nil {
			t.Errorf("%s: encoded", name)
		}
	}
}

func TestPredictShareDecodesHitsAndEnd(t *testing.T) {
	srv := newFakeServerCapab(t, []byte{1, 1, 1}, func(req Frame) []Frame {
		return []Frame{
			{Op: OpResult, Payload: predictShareHitFrame(1, 4, 0.75, "faq", "faq-42")},
			{Op: OpResult, Payload: predictShareHitFrame(2, 4, 0.25, "faq", "faq-7")},
			{Op: OpResultEnd, Payload: predictShareEndFrame(2, 0x04, 9, 1, 2)},
		}
	})
	req := &PredictShareRequest{Cues: []Ref{{Type: "doc", ID: []byte("doc-1")}}, IsolationKey: 7, Types: []string{"faq"}}
	res, err := srv.client(t).(SharePredictor).PredictShare(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	f := <-srv.requests
	if want, _ := req.Encode(); f.Op != 0x27 || f.EpisodeID != EpisodeNone || !bytes.Equal(f.Payload, want) {
		t.Fatalf("frame op 0x%02x episode %d body %x", f.Op, f.EpisodeID, f.Payload)
	}
	hits := res.Hits
	if res.Status != PredictAnswered || res.Generation != 9 || res.Unresolved != 1 || res.Capped || !res.Truncated {
		t.Fatalf("result %+v", *res)
	}
	if len(hits) != 2 || string(hits[0].RefID) != "faq-42" || hits[0].Share != 0.75 || hits[1].Rank != 2 || hits[1].RefType != "faq" {
		t.Fatalf("hits %+v", hits)
	}
	if res.Status.String() != "answered" {
		t.Fatalf("status name %q", res.Status)
	}
}

func TestPredictShareRefusesMalformedFrames(t *testing.T) {
	good := predictShareHitFrame(1, 4, 0.5, "next", "x")
	bad := map[string][]byte{
		"truncated":    good[:len(good)-1],
		"trailing":     append(append([]byte(nil), good...), 0),
		"unknown kind": predictShareHitFrame(1, 1, 0.5, "next", "x"),
	}
	for name, p := range bad {
		if _, err := DecodePredictShareHit(p); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	end := func(status byte, returned uint16) []byte {
		return predictShareEndFrame(status, 0x01, 2, 0, returned)
	}
	var r PredictShareResult
	if err := DecodePredictShareEnd(end(byte(PredictIncomplete), 0), &r); err != nil || r.Status != PredictIncomplete || !r.Capped {
		t.Fatalf("incomplete: %+v, %v", r, err)
	}
	r = PredictShareResult{Hits: []PredictShareHit{{}}}
	if err := DecodePredictShareEnd(end(byte(PredictIncomplete), 1), &r); err == nil {
		t.Fatal("an incomplete read with a hit was accepted")
	}
	r = PredictShareResult{}
	if err := DecodePredictShareEnd(end(1, 0), &r); err == nil {
		t.Fatal("status 1, below the known range, was accepted")
	}
	if err := DecodePredictShareEnd(end(7, 0), &r); err == nil {
		t.Fatal("an unknown status was accepted")
	}
	if err := DecodePredictShareEnd(end(2, 0)[:predictEnd], &r); err == nil {
		t.Fatal("a short end was accepted")
	}
	v2 := end(2, 0)
	v2[0] = 2
	if err := DecodePredictShareEnd(v2, &r); !errors.Is(err, ErrPredictShareUnsupported) {
		t.Fatalf("a version 2 end: %v", err)
	}
	wrong := end(2, 0)
	wrong[1] = predictReadShare + 1
	if err := DecodePredictShareEnd(wrong, &r); err == nil {
		t.Fatal("an unknown read kind was accepted")
	}
	flags := end(2, 0)
	flags[3] = 0x08
	if err := DecodePredictShareEnd(flags, &r); err == nil {
		t.Fatal("an unknown flag was accepted")
	}
}

func TestPredictShareOnAnOlderServerIsUnsupported(t *testing.T) {
	for _, msg := range []string{"unknown op", "predict version unsupported"} {
		srv := newFakeServerCapab(t, []byte{1, 1, 1}, func(req Frame) []Frame {
			return []Frame{{Op: OpError, Payload: []byte(msg)}}
		})
		_, err := srv.client(t).(SharePredictor).PredictShare(context.Background(), &PredictShareRequest{Cues: []Ref{{Type: "s", ID: []byte("x")}}})
		if !errors.Is(err, ErrPredictShareUnsupported) {
			t.Fatalf("%s: %v", msg, err)
		}
	}
}
