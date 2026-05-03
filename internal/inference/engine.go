package inference

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/model"
)

type Engine struct {
	cfg        config.InferenceConfig
	providers  *model.Registry
	slots      chan struct{}
	stats      Stats
	mu         sync.RWMutex
	byProvider map[string]*ProviderStats
}

type Stats struct {
	Started       atomic.Uint64
	Completed     atomic.Uint64
	Failed        atomic.Uint64
	Rejected      atomic.Uint64
	StreamStarted atomic.Uint64
	Active        atomic.Int64
}

type ProviderStats struct {
	Requests       uint64        `json:"requests"`
	Failures       uint64        `json:"failures"`
	LastLatency    time.Duration `json:"last_latency"`
	LastError      string        `json:"last_error,omitempty"`
	LastSuccessful *time.Time    `json:"last_successful,omitempty"`
}

type Snapshot struct {
	DefaultProvider string                   `json:"default_provider"`
	MaxConcurrent   int                      `json:"max_concurrent"`
	Active          int64                    `json:"active"`
	Started         uint64                   `json:"started"`
	Completed       uint64                   `json:"completed"`
	Failed          uint64                   `json:"failed"`
	Rejected        uint64                   `json:"rejected"`
	StreamStarted   uint64                   `json:"stream_started"`
	Providers       []string                 `json:"providers"`
	ByProvider      map[string]ProviderStats `json:"by_provider"`
}

func NewEngine(cfg config.InferenceConfig, providers *model.Registry) *Engine {
	if cfg.MaxConcurrent <= 0 {
		cfg.MaxConcurrent = 1
	}
	if cfg.QueueTimeout <= 0 {
		cfg.QueueTimeout = 5 * time.Second
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = 2 * time.Minute
	}
	if cfg.DefaultMaxTokens <= 0 {
		cfg.DefaultMaxTokens = 1024
	}
	if cfg.MaxPromptCharacters <= 0 {
		cfg.MaxPromptCharacters = 96 * 1024
	}
	return &Engine{
		cfg:        cfg,
		providers:  providers,
		slots:      make(chan struct{}, cfg.MaxConcurrent),
		byProvider: map[string]*ProviderStats{},
	}
}

func (e *Engine) Complete(ctx context.Context, req model.CompletionRequest) (model.CompletionResponse, error) {
	providerName := e.providerName(req)
	provider, err := e.providers.Get(providerName)
	if err != nil {
		e.stats.Failed.Add(1)
		e.recordFailure(providerName, 0, err)
		return model.CompletionResponse{}, err
	}
	if err := e.acquire(ctx); err != nil {
		e.stats.Rejected.Add(1)
		return model.CompletionResponse{}, err
	}
	defer e.release()
	req = e.normalize(req)
	start := time.Now()
	e.stats.Started.Add(1)
	e.stats.Active.Add(1)
	defer e.stats.Active.Add(-1)
	runCtx, cancel := context.WithTimeout(ctx, e.cfg.RequestTimeout)
	defer cancel()
	resp, err := provider.Complete(runCtx, req)
	if err != nil {
		e.stats.Failed.Add(1)
		e.recordFailure(providerName, time.Since(start), err)
		return model.CompletionResponse{}, err
	}
	e.stats.Completed.Add(1)
	e.recordSuccess(providerName, time.Since(start))
	return resp, nil
}

func (e *Engine) Stream(ctx context.Context, req model.CompletionRequest) (<-chan model.StreamEvent, error) {
	providerName := e.providerName(req)
	provider, err := e.providers.Get(providerName)
	if err != nil {
		e.stats.Failed.Add(1)
		e.recordFailure(providerName, 0, err)
		return nil, err
	}
	if err := e.acquire(ctx); err != nil {
		e.stats.Rejected.Add(1)
		return nil, err
	}
	req = e.normalize(req)
	req.Stream = true
	start := time.Now()
	e.stats.Started.Add(1)
	e.stats.StreamStarted.Add(1)
	e.stats.Active.Add(1)
	runCtx, cancel := context.WithTimeout(ctx, e.cfg.RequestTimeout)
	upstream, err := provider.Stream(runCtx, req)
	if err != nil {
		cancel()
		e.release()
		e.stats.Active.Add(-1)
		e.stats.Failed.Add(1)
		e.recordFailure(providerName, time.Since(start), err)
		return nil, err
	}
	out := make(chan model.StreamEvent, 16)
	go func() {
		defer close(out)
		defer cancel()
		defer e.release()
		defer e.stats.Active.Add(-1)
		for event := range upstream {
			if event.Error != nil {
				e.stats.Failed.Add(1)
				e.recordFailure(providerName, time.Since(start), event.Error)
				out <- event
				return
			}
			out <- event
			if event.Done {
				e.stats.Completed.Add(1)
				e.recordSuccess(providerName, time.Since(start))
				return
			}
		}
		e.stats.Completed.Add(1)
		e.recordSuccess(providerName, time.Since(start))
	}()
	return out, nil
}

func (e *Engine) Snapshot() Snapshot {
	e.mu.RLock()
	defer e.mu.RUnlock()
	byProvider := make(map[string]ProviderStats, len(e.byProvider))
	for k, v := range e.byProvider {
		byProvider[k] = *v
	}
	return Snapshot{
		DefaultProvider: e.cfg.DefaultProvider,
		MaxConcurrent:   e.cfg.MaxConcurrent,
		Active:          e.stats.Active.Load(),
		Started:         e.stats.Started.Load(),
		Completed:       e.stats.Completed.Load(),
		Failed:          e.stats.Failed.Load(),
		Rejected:        e.stats.Rejected.Load(),
		StreamStarted:   e.stats.StreamStarted.Load(),
		Providers:       e.providers.Names(),
		ByProvider:      byProvider,
	}
}

func (e *Engine) Health(ctx context.Context) error {
	if len(e.providers.Names()) == 0 {
		return errors.New("no model providers registered")
	}
	if _, err := e.providers.Get(e.cfg.DefaultProvider); err != nil {
		return err
	}
	_ = ctx
	return nil
}

func (e *Engine) providerName(req model.CompletionRequest) string {
	if strings.TrimSpace(req.Provider) != "" {
		return req.Provider
	}
	if strings.TrimSpace(req.Model) != "" {
		if _, err := e.providers.Get(req.Model); err == nil {
			return req.Model
		}
	}
	return e.cfg.DefaultProvider
}

func (e *Engine) normalize(req model.CompletionRequest) model.CompletionRequest {
	if req.MaxTokens <= 0 {
		req.MaxTokens = e.cfg.DefaultMaxTokens
	}
	if req.Temperature == 0 {
		req.Temperature = e.cfg.Temperature
	}
	req.Messages = trimMessages(req.Messages, e.cfg.MaxPromptCharacters)
	return req
}

func (e *Engine) acquire(ctx context.Context) error {
	queueCtx, cancel := context.WithTimeout(ctx, e.cfg.QueueTimeout)
	defer cancel()
	select {
	case e.slots <- struct{}{}:
		return nil
	case <-queueCtx.Done():
		return fmt.Errorf("inference queue timeout: %w", queueCtx.Err())
	}
}

func (e *Engine) release() {
	select {
	case <-e.slots:
	default:
	}
}

func (e *Engine) recordSuccess(provider string, latency time.Duration) {
	e.mu.Lock()
	defer e.mu.Unlock()
	stat := e.providerStats(provider)
	stat.Requests++
	stat.LastLatency = latency
	stat.LastError = ""
	now := time.Now().UTC()
	stat.LastSuccessful = &now
}

func (e *Engine) recordFailure(provider string, latency time.Duration, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	stat := e.providerStats(provider)
	stat.Requests++
	stat.Failures++
	stat.LastLatency = latency
	stat.LastError = err.Error()
}

func (e *Engine) providerStats(provider string) *ProviderStats {
	stat := e.byProvider[provider]
	if stat == nil {
		stat = &ProviderStats{}
		e.byProvider[provider] = stat
	}
	return stat
}

func trimMessages(messages []domain.Message, maxChars int) []domain.Message {
	if maxChars <= 0 {
		return messages
	}
	total := 0
	kept := make([]domain.Message, 0, len(messages))
	for i := len(messages) - 1; i >= 0; i-- {
		msg := messages[i]
		size := len(msg.Content)
		if total+size > maxChars && len(kept) > 0 {
			break
		}
		if total+size > maxChars {
			msg.Content = tail(msg.Content, maxChars-total)
		}
		total += len(msg.Content)
		kept = append(kept, msg)
	}
	for l, r := 0, len(kept)-1; l < r; l, r = l+1, r-1 {
		kept[l], kept[r] = kept[r], kept[l]
	}
	return kept
}

func tail(input string, max int) string {
	if max <= 0 {
		return ""
	}
	if len(input) <= max {
		return input
	}
	return input[len(input)-max:]
}
