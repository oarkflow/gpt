package inference

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/model"
)

type fakeProvider struct {
	name  string
	delay time.Duration
	seen  chan model.CompletionRequest
}

func (p fakeProvider) Name() string { return p.name }

func (p fakeProvider) Complete(ctx context.Context, req model.CompletionRequest) (model.CompletionResponse, error) {
	if p.seen != nil {
		p.seen <- req
	}
	if p.delay > 0 {
		select {
		case <-time.After(p.delay):
		case <-ctx.Done():
			return model.CompletionResponse{}, ctx.Err()
		}
	}
	return model.CompletionResponse{Model: req.Model, Content: "ok"}, nil
}

func (p fakeProvider) Stream(ctx context.Context, req model.CompletionRequest) (<-chan model.StreamEvent, error) {
	ch := make(chan model.StreamEvent, 2)
	go func() {
		defer close(ch)
		ch <- model.StreamEvent{Delta: "ok"}
		ch <- model.StreamEvent{Done: true}
	}()
	return ch, nil
}

func TestEngineAppliesDefaultsAndTrimsPrompt(t *testing.T) {
	seen := make(chan model.CompletionRequest, 1)
	registry := model.NewRegistry()
	registry.Register(fakeProvider{name: "local", seen: seen})
	engine := NewEngine(config.InferenceConfig{
		DefaultProvider:     "local",
		MaxConcurrent:       1,
		QueueTimeout:        time.Second,
		RequestTimeout:      time.Second,
		DefaultMaxTokens:    77,
		MaxPromptCharacters: 10,
		Temperature:         0.4,
	}, registry)

	_, err := engine.Complete(context.Background(), model.CompletionRequest{
		Messages: []domain.Message{{Role: "user", Content: strings.Repeat("a", 40)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	req := <-seen
	if req.MaxTokens != 77 {
		t.Fatalf("expected default max tokens, got %d", req.MaxTokens)
	}
	if req.Temperature != 0.4 {
		t.Fatalf("expected default temperature, got %f", req.Temperature)
	}
	if len(req.Messages) != 1 || len(req.Messages[0].Content) != 10 {
		t.Fatalf("expected prompt trimmed to 10 chars, got %#v", req.Messages)
	}
}

func TestEngineRejectsWhenQueueTimesOut(t *testing.T) {
	registry := model.NewRegistry()
	registry.Register(fakeProvider{name: "local", delay: 50 * time.Millisecond})
	engine := NewEngine(config.InferenceConfig{
		DefaultProvider:     "local",
		MaxConcurrent:       1,
		QueueTimeout:        time.Millisecond,
		RequestTimeout:      time.Second,
		DefaultMaxTokens:    16,
		MaxPromptCharacters: 100,
	}, registry)

	started := make(chan struct{})
	go func() {
		close(started)
		_, _ = engine.Complete(context.Background(), model.CompletionRequest{})
	}()
	<-started
	time.Sleep(5 * time.Millisecond)
	if _, err := engine.Complete(context.Background(), model.CompletionRequest{}); err == nil {
		t.Fatal("expected queue timeout")
	}
	if engine.Snapshot().Rejected == 0 {
		t.Fatal("expected rejected stat to increment")
	}
}
