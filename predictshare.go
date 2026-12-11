package arbor

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// PredictShareVersion is the prediction request version this SDK speaks.
const PredictShareVersion byte = 3

// MaxPredictShareWork is the largest work budget one PredictShare may ask for.
const MaxPredictShareWork = 16384

const (
	predictShareTail = 32 // reply trailer after the common end fields
	predictReadShare = 3  // the only read kind a version 3 reply may report
	predictHitShare  = 4  // the only hit kind a version 3 reply may carry
	predictEndFlags  = 0x07
)

// ErrPredictShareUnsupported is returned when the server does not support this prediction version.
// Nothing falls back to another read.
var ErrPredictShareUnsupported = errors.New("arbor: this server does not support prediction version 3; nothing is substituted")

// PredictShareRequest asks which references are likely to come next given the cue references.
// It is a pure read: it opens no episode and changes nothing. It costs more than Recall, and its
// cost grows with how much learned state the cues touch, so prefer Recall on latency-sensitive
// paths.
type PredictShareRequest struct {
	// Cues are 1..MaxPredictCues stored references. One stored nowhere under the key is counted in
	// Unresolved and the rest are read.
	Cues []Ref
	// IsolationKey partitions the read and resolves the cues.
	IsolationKey uint64
	// Types limits which reference types may answer (at most MaxTypes).
	Types []string
	// MinGeneration, when non-zero, answers PredictStale instead of reading learned state older
	// than this generation (see KeyStatus.Generation).
	MinGeneration uint64
	// WorkBudget bounds the read's work, at most MaxPredictShareWork; 0 takes the server's default.
	WorkBudget uint32
}

// PredictShareHit is one likely next reference. Share is its relative part of this answer; shares
// of the full answer sum to 1 (returned hits sum to less when Truncated). It is not calibrated, so
// do not compare it across predictions.
type PredictShareHit struct {
	Rank    uint16
	RefType string
	RefID   []byte
	Share   float64
}

// PredictShareResult is one prediction.
type PredictShareResult struct {
	// Status is PredictAnswered (one most likely answer), PredictAmbiguous (the top answers tie),
	// PredictNoInformation (nothing learned applies), PredictStale or PredictIncomplete (the work
	// budget ran out; no hits).
	Status PredictStatus
	// Hits are the likely next references, most likely first.
	Hits []PredictShareHit
	// Generation is opaque; it increases when learned state for the key changes. Compare it only
	// via MinGeneration.
	Generation uint64
	// Unresolved is the number of cues that name no stored reference under the key.
	Unresolved uint16
	// Capped is true when the read was cut at a work bound.
	Capped bool
	// Truncated is true when there were more answers than Hits holds.
	Truncated bool
}

// Encode builds the prediction request body: {u8 version}{u8 n_cues}{refs}{u8 flags}[u64
// iso][type filter][u64 min_generation]{u32 work_budget}.
func (r *PredictShareRequest) Encode() ([]byte, error) {
	if len(r.Cues) == 0 || len(r.Cues) > MaxPredictCues {
		return nil, fmt.Errorf("arbor: a predict carries 1..%d cues, got %d", MaxPredictCues, len(r.Cues))
	}
	if len(r.Types) > MaxTypes {
		return nil, fmt.Errorf("arbor: a type filter names at most %d types, got %d", MaxTypes, len(r.Types))
	}
	if r.WorkBudget > MaxPredictShareWork {
		return nil, fmt.Errorf("arbor: a predict work budget is at most %d, got %d", MaxPredictShareWork, r.WorkBudget)
	}
	var b bytes.Buffer
	b.WriteByte(PredictShareVersion)
	b.WriteByte(byte(len(r.Cues)))
	for i := range r.Cues {
		if err := putRef(&b, r.Cues[i].Type, r.Cues[i].ID); err != nil {
			return nil, err
		}
	}
	var flags byte
	if r.IsolationKey != 0 {
		flags |= pdfISO
	}
	if len(r.Types) > 0 {
		flags |= pdfTypes
	}
	if r.MinGeneration != 0 {
		flags |= pdfMinGen
	}
	b.WriteByte(flags)
	if flags&pdfISO != 0 {
		putU64(&b, r.IsolationKey)
	}
	if flags&pdfTypes != 0 {
		if err := putTypes(&b, r.Types); err != nil {
			return nil, err
		}
	}
	if flags&pdfMinGen != 0 {
		putU64(&b, r.MinGeneration)
	}
	b.Write(binary.LittleEndian.AppendUint32(nil, r.WorkBudget))
	return b.Bytes(), nil
}

// DecodePredictShareHit reads one prediction Result frame: {u16 rank}{u8 kind}{f64 share}
// {8 reserved}{u16 len, type}{u16 len, id}.
func DecodePredictShareHit(p []byte) (PredictShareHit, error) {
	c := cursor{p: p, ok: true}
	h := PredictShareHit{Rank: c.u16()}
	kind := c.u8()
	h.Share = math.Float64frombits(c.u64())
	c.skip(8)
	h.RefType, h.RefID = c.ref()
	if !c.ok {
		return PredictShareHit{}, errors.New("arbor: truncated predict result frame")
	}
	if len(c.p) != 0 {
		return PredictShareHit{}, fmt.Errorf("arbor: predict result frame has %d trailing bytes", len(c.p))
	}
	if kind != predictHitShare {
		return PredictShareHit{}, fmt.Errorf("arbor: predict hit has unknown kind %d", kind)
	}
	return h, nil
}

// DecodePredictShareEnd reads a prediction ResultEnd into r, whose Hits are already collected. The
// layout is fixed-length; bytes this SDK does not report are reserved and skipped.
func DecodePredictShareEnd(p []byte, r *PredictShareResult) error {
	if len(p) > 0 && p[0] != PredictShareVersion {
		return fmt.Errorf("%w (server answered version %d)", ErrPredictShareUnsupported, p[0])
	}
	if want := predictEnd + predictShareTail; len(p) != want {
		return fmt.Errorf("arbor: predict ResultEnd payload of %d bytes (want %d)", len(p), want)
	}
	if p[1] != predictReadShare {
		return fmt.Errorf("arbor: predict ResultEnd has unknown read kind %d", p[1])
	}
	st := PredictStatus(p[2])
	if st < PredictAnswered || st > PredictIncomplete {
		return fmt.Errorf("arbor: predict ResultEnd has unknown status %d", p[2])
	}
	if p[3]&^predictEndFlags != 0 {
		return fmt.Errorf("arbor: predict ResultEnd has unknown flags 0x%02x", p[3])
	}
	le := binary.LittleEndian
	r.Status = st
	r.Capped, r.Truncated = p[3]&0x01 != 0, p[3]&0x04 != 0
	r.Generation = le.Uint64(p[4:])
	r.Unresolved = le.Uint16(p[38:])
	if got := int(le.Uint16(p[40:])); got != len(r.Hits) {
		return fmt.Errorf("arbor: predict ResultEnd counts %d hits, %d arrived", got, len(r.Hits))
	}
	if (st == PredictIncomplete || st == PredictStale) && len(r.Hits) != 0 {
		return errors.New("arbor: an incomplete or stale predict returned hits; refusing the result")
	}
	return nil
}

// SharePredictor is implemented by a client that can predict.
type SharePredictor interface {
	PredictShare(ctx context.Context, req *PredictShareRequest) (*PredictShareResult, error)
}

// PredictShare runs one prediction. Servers without it fail with ErrPredictShareUnsupported.
func (c *concreteClient) PredictShare(ctx context.Context, req *PredictShareRequest) (*PredictShareResult, error) {
	body, err := req.Encode()
	if err != nil {
		return nil, err
	}
	res := &PredictShareResult{}
	end, err := c.stream(ctx, OpPredict, EpisodeNone, body, maxResultHits, func(p []byte) error {
		h, err := DecodePredictShareHit(p)
		if err == nil {
			res.Hits = append(res.Hits, h)
		}
		return err
	})
	if err != nil {
		var se *ServerError
		if errors.As(err, &se) && (se.Message == "unknown op" || se.Message == "predict version unsupported") {
			return nil, fmt.Errorf("%w: %s", ErrPredictShareUnsupported, se.Message)
		}
		return nil, err
	}
	if err := DecodePredictShareEnd(end, res); err != nil {
		return nil, err
	}
	return res, nil
}
