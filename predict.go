package arbor

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
)

// Op codes of the learned-state reads (ArborDB wire protocol).
const (
	OpObserve byte = 0x26
	OpPredict byte = 0x27
)

// MaxPredictCues is the most cues one PredictShare carries.
const MaxPredictCues = 8

const (
	pdfISO     byte = 0x01
	pdfTypes   byte = 0x02
	pdfMinGen  byte = 0x04
	predictEnd      = 46

	observeStatusKind  byte = 0x16 // the status read of an observe request
	keyStatusGenAt          = 10   // offset of the generation in a status reply
	keyStatusPresentAt      = 18   // offset of the present flag in a status reply
)

// PredictStatus says whether a prediction answered, and if not, why.
type PredictStatus uint8

const (
	// PredictAnswered: one most likely answer, the first hit.
	PredictAnswered PredictStatus = 2
	// PredictAmbiguous: the strongest answers tie, so the prediction declines to pick one.
	PredictAmbiguous PredictStatus = 3
	// PredictNoInformation: nothing learned applies to the cues, so the prediction declines.
	PredictNoInformation PredictStatus = 4
	// PredictStale: the learned state was older than the request's MinGeneration; no hits.
	PredictStale PredictStatus = 5
	// PredictIncomplete: the work budget ran out before an answer; no hits, and nothing is
	// claimed.
	PredictIncomplete PredictStatus = 6
)

func (s PredictStatus) String() string {
	switch s {
	case PredictAnswered:
		return "answered"
	case PredictAmbiguous:
		return "ambiguous"
	case PredictNoInformation:
		return "no-information"
	case PredictStale:
		return "stale"
	case PredictIncomplete:
		return "incomplete"
	}
	return fmt.Sprintf("PredictStatus(%d)", uint8(s))
}

// KeyStatus is the learned-state status of one isolation key.
type KeyStatus struct {
	// Present is true when the key has learned state.
	Present bool
	// Generation is opaque; it increases when learned state for the key changes. Compare it only
	// via MinGeneration.
	Generation uint64
}

// keyStatusLen is the exact length of a status reply; the bytes other than the generation and
// the present flag are reserved and skipped.
const keyStatusLen = 2 + 8 + 8 + 1 + 7*8 + 2*4

// ObserveStatus reads one isolation key's learned-state status without changing anything.
func (c *concreteClient) ObserveStatus(ctx context.Context, isoKey uint64) (*KeyStatus, error) {
	var b bytes.Buffer
	b.WriteByte(observeStatusKind)
	putU64(&b, isoKey)
	f, err := c.roundTrip(ctx, OpObserve, EpisodeNone, b.Bytes(), OpResult)
	if err != nil {
		return nil, err
	}
	p := f.Payload
	if len(p) != keyStatusLen {
		return nil, fmt.Errorf("arbor: status payload of %d bytes (want %d)", len(p), keyStatusLen)
	}
	return &KeyStatus{
		Present:    p[keyStatusPresentAt] != 0,
		Generation: binary.LittleEndian.Uint64(p[keyStatusGenAt:]),
	}, nil
}
