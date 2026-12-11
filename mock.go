package arbor

import (
	"context"
)

// MockClient implements the Client interface for unit testing. A nil func returns a zero value
// and no error.
type MockClient struct {
	PingFunc          func(ctx context.Context) error
	FlushFunc         func(ctx context.Context) error
	UpsertFunc        func(ctx context.Context, id [16]byte, dense []float32, sparse []TokenWeightPair, isoKey uint64) (*UpsertResult, error)
	UpsertAtomFunc    func(ctx context.Context, req *UpsertRequest) (*UpsertResult, error)
	DeleteFunc        func(ctx context.Context, id [16]byte) error
	DeleteRefFunc     func(ctx context.Context, refType string, refID []byte) error
	DeleteIsoFunc     func(ctx context.Context, id [16]byte, isoKey uint64) error
	DeleteRefIsoFunc  func(ctx context.Context, refType string, refID []byte, isoKey uint64) error
	SearchFunc        func(ctx context.Context, req *SearchRequest) (*SearchResult, error)
	RecallFunc        func(ctx context.Context, req *RecallRequest) (*RecallResult, error)
	LearnFunc         func(ctx context.Context, req *LearnRequest) (*LearnReport, error)
	PredictShareFunc  func(ctx context.Context, req *PredictShareRequest) (*PredictShareResult, error)
	ObserveStatusFunc func(ctx context.Context, isoKey uint64) (*KeyStatus, error)
	ARQLFunc          func(ctx context.Context, queryStr string, bindings ...Binding) (*SearchResult, error)
	CloseFunc         func() error
}

var _ Client = (*MockClient)(nil)

func (m *MockClient) Ping(ctx context.Context) error {
	if m.PingFunc != nil {
		return m.PingFunc(ctx)
	}
	return nil
}

func (m *MockClient) Flush(ctx context.Context) error {
	if m.FlushFunc != nil {
		return m.FlushFunc(ctx)
	}
	return nil
}

func (m *MockClient) Upsert(ctx context.Context, id [16]byte, dense []float32, sparse []TokenWeightPair, isoKey uint64) (*UpsertResult, error) {
	if m.UpsertFunc != nil {
		return m.UpsertFunc(ctx, id, dense, sparse, isoKey)
	}
	return &UpsertResult{}, nil
}

// UpsertAtom mocks UpsertAtom. Without UpsertAtomFunc it reports Fired when req.Episode is set:
// a mock has no episode limit to keep the atom out.
func (m *MockClient) UpsertAtom(ctx context.Context, req *UpsertRequest) (*UpsertResult, error) {
	if m.UpsertAtomFunc != nil {
		return m.UpsertAtomFunc(ctx, req)
	}
	return &UpsertResult{Fired: req.Episode != EpisodeNone}, nil
}

func (m *MockClient) Delete(ctx context.Context, id [16]byte) error {
	if m.DeleteFunc != nil {
		return m.DeleteFunc(ctx, id)
	}
	return nil
}

func (m *MockClient) DeleteIso(ctx context.Context, id [16]byte, isoKey uint64) error {
	if m.DeleteIsoFunc != nil {
		return m.DeleteIsoFunc(ctx, id, isoKey)
	}
	return nil
}

func (m *MockClient) DeleteRefIso(ctx context.Context, refType string, refID []byte, isoKey uint64) error {
	if m.DeleteRefIsoFunc != nil {
		return m.DeleteRefIsoFunc(ctx, refType, refID, isoKey)
	}
	return nil
}

func (m *MockClient) DeleteRef(ctx context.Context, refType string, refID []byte) error {
	if m.DeleteRefFunc != nil {
		return m.DeleteRefFunc(ctx, refType, refID)
	}
	return nil
}

func (m *MockClient) Search(ctx context.Context, req *SearchRequest) (*SearchResult, error) {
	if m.SearchFunc != nil {
		return m.SearchFunc(ctx, req)
	}
	return &SearchResult{}, nil
}

// Recall mocks Recall. Without RecallFunc it still validates the request, as the client does,
// mints an episode for NewEpisode, and reports LearningAbsent: a mock has no learned state.
func (m *MockClient) Recall(ctx context.Context, req *RecallRequest) (*RecallResult, error) {
	if m.RecallFunc != nil {
		return m.RecallFunc(ctx, req)
	}
	if err := req.Validate(); err != nil {
		return nil, err
	}
	ep := req.Episode
	if req.NewEpisode {
		var err error
		if ep, err = NewEpisodeID(); err != nil {
			return nil, err
		}
	}
	return &RecallResult{EpisodeID: ep, Learning: RecallLearning{Outcome: LearningAbsent}}, nil
}

// Learn mocks Learn. Without LearnFunc it still validates the request as the client does
// (EpisodeNone, an empty request, a reward outside [-1, 1], a malformed DrewOn); it cannot know
// which references an episode holds or whether it is closed.
func (m *MockClient) Learn(ctx context.Context, req *LearnRequest) (*LearnReport, error) {
	if m.LearnFunc != nil {
		return m.LearnFunc(ctx, req)
	}
	if _, err := req.Frame(); err != nil {
		return nil, err
	}
	return &LearnReport{}, nil
}

// ARQL mocks ARQL. Without ARQLFunc it compiles the query with ParseARQL (so syntax errors
// surface) and then calls Search.
func (m *MockClient) ARQL(ctx context.Context, queryStr string, bindings ...Binding) (*SearchResult, error) {
	if m.ARQLFunc != nil {
		return m.ARQLFunc(ctx, queryStr, bindings...)
	}
	req, err := ParseARQL(queryStr, bindings...)
	if err != nil {
		return nil, err
	}
	return m.Search(ctx, req)
}

func (m *MockClient) Close() error {
	if m.CloseFunc != nil {
		return m.CloseFunc()
	}
	return nil
}

// PredictShare mocks PredictShare. Without PredictShareFunc it validates the request and answers no information.
func (m *MockClient) PredictShare(ctx context.Context, req *PredictShareRequest) (*PredictShareResult, error) {
	if m.PredictShareFunc != nil {
		return m.PredictShareFunc(ctx, req)
	}
	if _, err := req.Encode(); err != nil {
		return nil, err
	}
	return &PredictShareResult{Status: PredictNoInformation}, nil
}

// ObserveStatus mocks ObserveStatus.
func (m *MockClient) ObserveStatus(ctx context.Context, isoKey uint64) (*KeyStatus, error) {
	if m.ObserveStatusFunc != nil {
		return m.ObserveStatusFunc(ctx, isoKey)
	}
	return &KeyStatus{}, nil
}
