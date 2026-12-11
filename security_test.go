package arbor

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"fmt"
	"log/slog"
	"math/big"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const secretToken = "arb_supersecrettoken123"

// ---- TLS ----

func TestConfigRejectsContradictoryTLSSettings(t *testing.T) {
	for name, cfg := range map[string]Config{
		"plaintext+insecure": {Addr: "127.0.0.1:1", Plaintext: true, InsecureSkipVerify: true},
		"plaintext+tlsconf":  {Addr: "127.0.0.1:1", Plaintext: true, TLSConfig: &tls.Config{}},
	} {
		if _, err := NewClient(cfg); err == nil || !strings.Contains(err.Error(), "contradictory") {
			t.Errorf("%s: got %v, want a config error", name, err)
		}
	}
}

func TestTLSConfigDefaults(t *testing.T) {
	base := &tls.Config{MinVersion: tls.VersionTLS10, NextProtos: []string{"x"}}
	got := Config{Addr: "db.example.com:7000", TLSConfig: base}.tlsConfig()
	if got.MinVersion != tls.VersionTLS12 || got.ServerName != "db.example.com" || got.InsecureSkipVerify {
		t.Fatalf("got MinVersion=%#x ServerName=%q insecure=%v", got.MinVersion, got.ServerName, got.InsecureSkipVerify)
	}
	if base.MinVersion != tls.VersionTLS10 || base.ServerName != "" {
		t.Fatal("the caller's TLSConfig was modified")
	}
	if got.NextProtos[0] != "x" {
		t.Fatal("TLSConfig was not used as the base")
	}
	if c := (Config{Addr: "h:1"}).tlsConfig(); c.MinVersion != tls.VersionTLS12 {
		t.Fatalf("default MinVersion %#x", c.MinVersion)
	}
	keep := Config{Addr: "h:1", TLSConfig: &tls.Config{MinVersion: tls.VersionTLS13, ServerName: "other"}}.tlsConfig()
	if keep.MinVersion != tls.VersionTLS13 || keep.ServerName != "other" {
		t.Fatal("a stricter MinVersion or explicit ServerName was overridden")
	}
	if c := (Config{Addr: "h:1", InsecureSkipVerify: true}).tlsConfig(); !c.InsecureSkipVerify {
		t.Fatal("InsecureSkipVerify not applied")
	}
}

func selfSigned(t *testing.T) (tls.Certificate, *x509.CertPool) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "test"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		KeyUsage: x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		IPAddresses: []net.IP{net.ParseIP("127.0.0.1")}, BasicConstraintsValid: true, IsCA: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	kb, _ := x509.MarshalECPrivateKey(key)
	cert, err := tls.X509KeyPair(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: kb}))
	if err != nil {
		t.Fatal(err)
	}
	leaf, _ := x509.ParseCertificate(der)
	pool := x509.NewCertPool()
	pool.AddCert(leaf)
	return cert, pool
}

func TestTLSDefaultAndOptions(t *testing.T) {
	cert, pool := selfSigned(t)
	srv := newFakeServerListener(t, nil, func(Frame) []Frame { return []Frame{{Op: OpPong}} }, func(ln net.Listener) net.Listener {
		return tls.NewListener(ln, &tls.Config{Certificates: []tls.Certificate{cert}})
	})
	addr := srv.ln.Addr().String()

	if _, err := NewClient(Config{Addr: addr, Token: "tok", Namespace: "n"}); err == nil {
		t.Fatal("a self-signed certificate must be rejected by default")
	}
	for name, cfg := range map[string]Config{
		"insecure": {Addr: addr, Token: "tok", Namespace: "n", InsecureSkipVerify: true},
		"rootcas":  {Addr: addr, Token: "tok", Namespace: "n", TLSConfig: &tls.Config{RootCAs: pool}},
	} {
		c, err := NewClient(cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if err := c.Ping(context.Background()); err != nil {
			t.Fatalf("%s: ping: %v", name, err)
		}
		c.Close()
	}
}

func TestTLSIsDefaultAgainstPlaintextServer(t *testing.T) {
	srv := newFakeServer(t, func(Frame) []Frame { return nil })
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_, err := NewClientContext(ctx, Config{Addr: srv.ln.Addr().String(), Token: "tok", Namespace: "n"})
	if err == nil || !strings.Contains(err.Error(), "Config.Plaintext") {
		t.Fatalf("got %v, want a TLS error mentioning Config.Plaintext", err)
	}
	select {
	case <-srv.auths:
		t.Fatal("the API key reached a plaintext server without Plaintext set")
	default:
	}
}

// ---- raw scripted server (handshake handled; the script owns each request) ----

type rawServer struct {
	ln    net.Listener
	conns atomic.Int32
}

// newRawServer completes the handshake on every connection, then calls script with the connection
// number (1-based) and each request frame; script returns false to stop serving that connection.
func newRawServer(t *testing.T, script func(n int, conn net.Conn, req Frame) bool) *rawServer {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s := &rawServer{ln: ln}
	var wg sync.WaitGroup
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			n := int(s.conns.Add(1))
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer conn.Close()
				for {
					f, err := readFrame(conn)
					if err != nil {
						return
					}
					switch f.Op {
					case OpHello:
					case OpAuth:
						conn.Write((&Frame{Op: OpCapab}).Encode())
					case OpCapab:
						conn.Write((&Frame{Op: OpReady}).Encode())
					default:
						if !script(n, conn, f) {
							return
						}
					}
				}
			}()
		}
	}()
	t.Cleanup(func() { ln.Close() })
	return s
}

func (s *rawServer) client(t *testing.T) Client {
	t.Helper()
	c, err := NewClient(Config{Addr: s.ln.Addr().String(), Token: "tok", Namespace: "n", Plaintext: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

// ---- frame size ----

func TestReadFrameRejectsOversizedPayloadBeforeAllocating(t *testing.T) {
	hdr := (&Frame{Op: OpResult}).Encode()
	hdr[24], hdr[25], hdr[26], hdr[27] = 0xff, 0xff, 0xff, 0xff
	_, err := readFrame(bytes.NewReader(hdr)) // no payload follows: it must fail on the size alone
	if !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("got %v", err)
	}
	ok := (&Frame{Op: OpResult, Payload: make([]byte, 1024)}).Encode()
	if _, err := readFrame(bytes.NewReader(ok)); err != nil {
		t.Fatal(err)
	}
}

func TestOversizedFrameDiscardsConnection(t *testing.T) {
	srv := newRawServer(t, func(n int, conn net.Conn, req Frame) bool {
		if n == 1 {
			hdr := (&Frame{Op: OpPong, StreamID: req.StreamID}).Encode()
			hdr[27] = 0x7f // ~2 GiB
			conn.Write(hdr)
			return true
		}
		conn.Write((&Frame{Op: OpPong, StreamID: req.StreamID}).Encode())
		return true
	})
	c := srv.client(t)
	if err := c.Ping(context.Background()); !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("got %v", err)
	}
	if err := c.Ping(context.Background()); err != nil {
		t.Fatalf("second ping: %v", err)
	}
	if got := srv.conns.Load(); got != 2 {
		t.Fatalf("the desynced connection was reused (conns=%d)", got)
	}
}

// ---- bounded streams ----

func hitFrames(n int) []Frame {
	var out []Frame
	for i := 0; i < n; i++ {
		out = append(out, Frame{Op: OpResult, Payload: searchHit(1, 0, "uuid", "0123456789abcdef")})
	}
	return append(out, Frame{Op: OpResultEnd, Payload: make([]byte, searchEndLen)})
}

func TestSearchStopsAtRequestedLimit(t *testing.T) {
	srv := newFakeServer(t, func(Frame) []Frame { return hitFrames(3) })
	c := srv.client(t)
	if _, err := c.Search(context.Background(), &SearchRequest{Terms: []uint64{1}, Limit: 3}); err != nil {
		t.Fatalf("exactly Limit hits must pass: %v", err)
	}
	_, err := c.Search(context.Background(), &SearchRequest{Terms: []uint64{1}, Limit: 2})
	if err == nil || !strings.Contains(err.Error(), "more than the 2 results") {
		t.Fatalf("got %v", err)
	}
}

func TestSearchWithoutLimitHasHardMaximum(t *testing.T) {
	srv := newFakeServer(t, func(Frame) []Frame { return hitFrames(maxResultHits + 1) })
	c := srv.client(t)
	if _, err := c.Search(context.Background(), &SearchRequest{Terms: []uint64{1}}); err == nil {
		t.Fatal("more than maxResultHits hits must fail")
	}
}

func TestRecallStopsAtLimit(t *testing.T) {
	srv := newFakeServer(t, func(Frame) []Frame {
		var out []Frame
		for i := 0; i < 3; i++ {
			out = append(out, Frame{Op: OpResult, Payload: recallHit(0, 1, "uuid", "0123456789abcdef")})
		}
		return append(out, Frame{Op: OpResultEnd, Payload: make([]byte, recallEndLen)})
	})
	c := srv.client(t)
	_, err := c.Recall(context.Background(), &RecallRequest{Cues: []Cue{{Ref: &Ref{Type: "doc", ID: []byte("a")}}}, Limit: 2})
	if err == nil || !strings.Contains(err.Error(), "more than the 2 results") {
		t.Fatalf("got %v", err)
	}
}

// PredictShare passes maxResultHits to stream; a flood past it is cut off whatever the hit payloads are.
func TestStreamStopsAtHardMaximum(t *testing.T) {
	srv := newFakeServer(t, func(Frame) []Frame {
		out := make([]Frame, maxResultHits+1)
		for i := range out {
			out[i] = Frame{Op: OpResult, Payload: []byte{0}}
		}
		return out
	})
	c := srv.client(t).(*concreteClient)
	_, err := c.stream(context.Background(), OpPredict, EpisodeNone, nil, maxResultHits, func([]byte) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "more than the") {
		t.Fatalf("got %v", err)
	}
}

func TestStreamBoundsTotalBytes(t *testing.T) {
	old := maxResponseBytes
	maxResponseBytes = 100
	t.Cleanup(func() { maxResponseBytes = old })
	srv := newFakeServer(t, func(Frame) []Frame { return hitFrames(5) }) // each hit is ~37 bytes
	c := srv.client(t)
	_, err := c.Search(context.Background(), &SearchRequest{Terms: []uint64{1}, Limit: 10})
	if err == nil || !strings.Contains(err.Error(), "exceeds 100 bytes") {
		t.Fatalf("got %v", err)
	}
}

// ---- context cancellation ----

func TestCancelWithoutDeadlineInterruptsStalledRequest(t *testing.T) {
	srv := newRawServer(t, func(n int, conn net.Conn, req Frame) bool {
		if n == 1 {
			return true // read the request, never answer
		}
		conn.Write((&Frame{Op: OpPong, StreamID: req.StreamID}).Encode())
		return true
	})
	c := srv.client(t)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	errc := make(chan error, 1)
	go func() { errc <- c.Ping(ctx) }()
	select {
	case err := <-errc:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("got %v, want context.Canceled", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("cancellation did not interrupt the stalled request")
	}
	// The interrupted connection must not be reused: the next call dials a second one.
	if err := c.Ping(context.Background()); err != nil {
		t.Fatalf("ping after cancel: %v", err)
	}
	if got := srv.conns.Load(); got != 2 {
		t.Fatalf("interrupted connection was pooled (conns=%d)", got)
	}
}

func TestCancelInterruptsStalledStream(t *testing.T) {
	srv := newRawServer(t, func(int, net.Conn, Frame) bool { return true })
	c := srv.client(t)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	_, err := c.Search(ctx, &SearchRequest{Terms: []uint64{1}})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

func TestCancelledHandshakeReturnsCtxErr(t *testing.T) {
	addr := silentListener(t)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	_, err := NewClientContext(ctx, Config{Addr: addr, Namespace: "ns", Plaintext: true})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

// ---- token redaction ----

func TestConfigNeverPrintsToken(t *testing.T) {
	cfg := Config{Addr: "h:1", Token: secretToken, Namespace: "n"}
	var buf bytes.Buffer
	slog.New(slog.NewTextHandler(&buf, nil)).Info("cfg", "config", cfg)
	slog.New(slog.NewJSONHandler(&buf, nil)).Info("cfg", "config", cfg)
	outs := []string{
		fmt.Sprintf("%v", cfg), fmt.Sprintf("%+v", cfg), fmt.Sprintf("%#v", cfg), fmt.Sprintf("%s", cfg),
		fmt.Sprintf("%v", &cfg), fmt.Sprintf("%+v", &cfg), fmt.Sprintf("%#v", &cfg), cfg.String(), buf.String(),
	}
	cl := &concreteClient{cfg: cfg}
	outs = append(outs, fmt.Sprintf("%v", cl), fmt.Sprintf("%+v", cl), fmt.Sprintf("%#v", cl))
	for i, o := range outs {
		if strings.Contains(o, secretToken) || strings.Contains(o, "supersecret") {
			t.Errorf("output %d leaks the token: %s", i, o)
		}
	}
	if !strings.Contains(cfg.String(), "arb_…redacted") || !strings.Contains(buf.String(), "arb_…redacted") {
		t.Error("expected the redaction marker")
	}
	if strings.Contains(Config{Addr: "h:1"}.String(), "redacted") {
		t.Error("an empty token should not be shown as redacted")
	}
}

// ---- server error text ----

func TestServerErrorMessageIsSanitized(t *testing.T) {
	long := strings.Repeat("x", 2000)
	srv := newFakeServer(t, func(req Frame) []Frame {
		if req.Op == OpFlush {
			return []Frame{{Op: OpError, Payload: []byte(long)}}
		}
		return []Frame{{Op: OpError, Payload: []byte("bad\x1b[31m\r\nfake log line\x00\x7f")}}
	})
	c := srv.client(t)
	var se *ServerError
	err := c.Flush(context.Background())
	if !errors.As(err, &se) || len(se.Message) != 512 {
		t.Fatalf("got %v", err)
	}
	_, err = c.Search(context.Background(), &SearchRequest{Terms: []uint64{1}})
	if !errors.As(err, &se) {
		t.Fatalf("got %v", err)
	}
	if se.Message != "bad?[31m??fake log line??" {
		t.Fatalf("message %q", se.Message)
	}
}

// ---- vec(N) ----

func TestARQLVecDimsBounded(t *testing.T) {
	for _, n := range []string{"0", "-1", "65536", "4000000000", "x"} {
		if _, err := denseValue(nil, "$vec("+n+")"); err == nil {
			t.Errorf("vec(%s) accepted", n)
		}
	}
	v, err := denseValue(nil, "$vec(65535)")
	if err != nil || len(v) != 65535 {
		t.Fatalf("vec(65535): %v", err)
	}
}

// ---- global client ----

func TestGlobalClientRaceFree(t *testing.T) {
	defer SetGlobalClient(nil)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(2)
		go func() { defer wg.Done(); SetGlobalClient(&MockClient{}) }()
		go func() { defer wg.Done(); _ = Current(context.Background()); _ = GlobalClient() }()
	}
	wg.Wait()
}
