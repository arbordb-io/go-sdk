package arbor

import (
	"context"
	"net"
	"testing"
	"time"
)

// silentListener accepts TCP connections and never answers the handshake.
func silentListener(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	var held []net.Conn
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			held = append(held, c)
		}
	}()
	t.Cleanup(func() {
		ln.Close()
		<-done
		for _, c := range held {
			c.Close()
		}
	})
	return ln.Addr().String()
}

func TestNewClientContext_HandshakeBoundedByDeadline(t *testing.T) {
	addr := silentListener(t)
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()

	start := time.Now()
	_, err := NewClientContext(ctx, Config{Addr: addr, Namespace: "ns", Plaintext: true})
	if err == nil {
		t.Fatal("expected a handshake error from a silent peer")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("handshake took %v; the 200ms deadline was not applied", elapsed)
	}
}

func TestNewClientContext_TLSDialHonoursCanceledContext(t *testing.T) {
	addr := silentListener(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := NewClientContext(ctx, Config{Addr: addr, Namespace: "ns", InsecureSkipVerify: true})
	if err == nil {
		t.Fatal("expected a canceled context to stop the TLS dial")
	}
}
