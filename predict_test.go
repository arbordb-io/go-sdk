package arbor

import (
	"context"
	"strings"
	"testing"
)

// The status reply is fixed-length: only the present flag and the generation are reported, and
// every other byte is reserved and skipped.
func TestClientObserveStatus(t *testing.T) {
	payload := cat(reserved(10), le64(12), []byte{1}, reserved(64))
	srv := newFakeServer(t, func(req Frame) []Frame {
		if req.Op != OpObserve || len(req.Payload) != 9 || req.Payload[0] != 0x16 {
			t.Errorf("op %#x body %x", req.Op, req.Payload)
		}
		return []Frame{{Op: OpResult, Payload: payload}}
	})
	c := srv.client(t)
	s, err := c.ObserveStatus(context.Background(), 5)
	if err != nil {
		t.Fatal(err)
	}
	if *s != (KeyStatus{Present: true, Generation: 12}) {
		t.Fatalf("%+v", s)
	}
	<-srv.requests
	payload = payload[:len(payload)-1]
	if _, err := c.ObserveStatus(context.Background(), 5); err == nil || !strings.Contains(err.Error(), "want 83") {
		t.Fatalf("a short status reply: %v", err)
	}
}
