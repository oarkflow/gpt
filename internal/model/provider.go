package model

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
)

type CompletionRequest struct {
	Provider    string           `json:"provider,omitempty"`
	Model       string           `json:"model"`
	Query       string           `json:"query,omitempty"`
	AnswerQuery string           `json:"answer_query,omitempty"`
	Messages    []domain.Message `json:"messages"`
	MaxTokens   int              `json:"max_tokens"`
	Stream      bool             `json:"stream"`
	Tools       []ToolSchema     `json:"tools,omitempty"`
	System      string           `json:"system,omitempty"`
	Temperature float64          `json:"temperature,omitempty"`
	Format      ResponseFormat   `json:"format,omitempty"`
}

type ToolSchema struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Schema      any    `json:"schema"`
}

const (
	FormatAuto         = "auto"
	FormatText         = "text"
	FormatSummary      = "summary"
	FormatBullets      = "bullets"
	FormatNumberedList = "numbered_list"
	FormatTable        = "table"
	FormatJSON         = "json"
	FormatCSV          = "csv"
)

type ResponseFormat struct {
	Format  string         `json:"format,omitempty"`
	Intent  string         `json:"intent,omitempty"`
	Schema  any            `json:"schema,omitempty"`
	Options map[string]any `json:"options,omitempty"`
}

type CompletionResponse struct {
	Model     string            `json:"model"`
	Content   string            `json:"content"`
	ToolCalls []domain.ToolCall `json:"tool_calls,omitempty"`
	Raw       map[string]any    `json:"raw,omitempty"`
}

type StreamEvent struct {
	Delta string `json:"delta"`
	Done  bool   `json:"done"`
	Error error  `json:"-"`
}

type ModelProvider interface {
	Name() string
	Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error)
	Stream(ctx context.Context, req CompletionRequest) (<-chan StreamEvent, error)
}

type Registry struct {
	providers map[string]ModelProvider
}

func NewRegistry() *Registry {
	return &Registry{providers: map[string]ModelProvider{}}
}

func (r *Registry) Register(provider ModelProvider) {
	r.providers[provider.Name()] = provider
}

func (r *Registry) Get(name string) (ModelProvider, error) {
	p, ok := r.providers[name]
	if !ok {
		return nil, fmt.Errorf("provider %q not registered", name)
	}
	return p, nil
}

func (r *Registry) Names() []string {
	out := make([]string, 0, len(r.providers))
	for k := range r.providers {
		out = append(out, k)
	}
	return out
}

type httpProvider struct {
	name      string
	baseURL   string
	apiKey    string
	model     string
	headers   map[string]string
	timeout   time.Duration
	path      string
	transform func(CompletionRequest) map[string]any
	parse     func([]byte) (CompletionResponse, error)
	parseSSE  func([]byte) (StreamEvent, bool)
}

func NewOpenAIProvider(name string, cfg config.ProviderConfig) ModelProvider {
	return &httpProvider{
		name:    name,
		baseURL: strings.TrimRight(cfg.BaseURL, "/"),
		apiKey:  cfg.APIKey,
		model:   cfg.Model,
		headers: cfg.Headers,
		timeout: cfg.Timeout,
		path:    "/chat/completions",
		transform: func(req CompletionRequest) map[string]any {
			msgs := make([]map[string]string, 0, len(req.Messages))
			for _, m := range req.Messages {
				msgs = append(msgs, map[string]string{"role": m.Role, "content": m.Content})
			}
			body := map[string]any{
				"model":       choose(req.Model, cfg.Model),
				"messages":    msgs,
				"stream":      req.Stream,
				"max_tokens":  req.MaxTokens,
				"temperature": req.Temperature,
			}
			if NormalizeResponseFormat(req.Format).Format == FormatJSON {
				body["response_format"] = map[string]any{"type": "json_object"}
			}
			return body
		},
		parse:    parseOpenAIChat,
		parseSSE: parseOpenAIStreamEvent,
	}
}

func NewAnthropicProvider(name string, cfg config.ProviderConfig) ModelProvider {
	headers := map[string]string{"anthropic-version": "2023-06-01"}
	for k, v := range cfg.Headers {
		headers[k] = v
	}
	return &httpProvider{
		name:    name,
		baseURL: strings.TrimRight(cfg.BaseURL, "/"),
		apiKey:  cfg.APIKey,
		model:   cfg.Model,
		headers: headers,
		timeout: cfg.Timeout,
		path:    "/messages",
		transform: func(req CompletionRequest) map[string]any {
			msgs := make([]map[string]string, 0, len(req.Messages))
			for _, m := range req.Messages {
				if m.Role == "system" {
					continue
				}
				msgs = append(msgs, map[string]string{"role": m.Role, "content": m.Content})
			}
			return map[string]any{
				"model":      choose(req.Model, cfg.Model),
				"messages":   msgs,
				"max_tokens": max(req.MaxTokens, 512),
				"system":     req.System,
				"stream":     req.Stream,
			}
		},
		parse:    parseAnthropicMessage,
		parseSSE: parseAnthropicStreamEvent,
	}
}

func NewLocalProvider(name string, cfg config.LocalConfig) ModelProvider {
	httpCfg := config.ProviderConfig{BaseURL: cfg.BaseURL, Model: cfg.Model, Timeout: cfg.Timeout}
	return NewOpenAIProvider(name, httpCfg)
}

func (p *httpProvider) Name() string { return p.name }

func (p *httpProvider) Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error) {
	if p.baseURL == "" {
		return CompletionResponse{
			Model:   choose(req.Model, p.model),
			Content: "No provider configured. This is a bootstrap response from the local scaffold.",
		}, nil
	}
	body, _ := json.Marshal(p.transform(req))
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL+p.path, bytes.NewReader(body))
	if err != nil {
		return CompletionResponse{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if p.apiKey != "" {
		if strings.Contains(p.name, "anthropic") {
			httpReq.Header.Set("x-api-key", p.apiKey)
		} else {
			httpReq.Header.Set("Authorization", "Bearer "+p.apiKey)
		}
	}
	for k, v := range p.headers {
		httpReq.Header.Set(k, v)
	}
	client := &http.Client{Timeout: chooseDuration(p.timeout, time.Minute)}
	resp, err := client.Do(httpReq)
	if err != nil {
		return CompletionResponse{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return CompletionResponse{}, err
	}
	if resp.StatusCode >= 300 {
		return CompletionResponse{}, fmt.Errorf("%s provider error: %s", p.name, strings.TrimSpace(string(data)))
	}
	return p.parse(data)
}

func (p *httpProvider) Stream(ctx context.Context, req CompletionRequest) (<-chan StreamEvent, error) {
	req.Stream = true
	if p.baseURL == "" || p.parseSSE == nil {
		ch := make(chan StreamEvent, 2)
		go func() {
			defer close(ch)
			resp, err := p.Complete(ctx, req)
			if err != nil {
				ch <- StreamEvent{Error: err, Done: true}
				return
			}
			ch <- StreamEvent{Delta: resp.Content}
			ch <- StreamEvent{Done: true}
		}()
		return ch, nil
	}
	body, _ := json.Marshal(p.transform(req))
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL+p.path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if p.apiKey != "" {
		if strings.Contains(p.name, "anthropic") {
			httpReq.Header.Set("x-api-key", p.apiKey)
		} else {
			httpReq.Header.Set("Authorization", "Bearer "+p.apiKey)
		}
	}
	for k, v := range p.headers {
		httpReq.Header.Set(k, v)
	}
	client := &http.Client{Timeout: 0}
	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		defer resp.Body.Close()
		data, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("%s provider stream error: %s", p.name, strings.TrimSpace(string(data)))
	}
	ch := make(chan StreamEvent, 16)
	go func() {
		defer close(ch)
		defer resp.Body.Close()
		scanner := bufio.NewScanner(resp.Body)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if payload == "[DONE]" {
				break
			}
			event, ok := p.parseSSE([]byte(payload))
			if !ok {
				continue
			}
			select {
			case ch <- event:
			case <-ctx.Done():
				ch <- StreamEvent{Error: ctx.Err(), Done: true}
				return
			}
		}
		if err := scanner.Err(); err != nil {
			ch <- StreamEvent{Error: err, Done: true}
			return
		}
		ch <- StreamEvent{Done: true}
	}()
	return ch, nil
}

func parseOpenAIChat(data []byte) (CompletionResponse, error) {
	var payload struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		return CompletionResponse{}, err
	}
	if len(payload.Choices) == 0 {
		return CompletionResponse{}, errors.New("empty choices")
	}
	msg := payload.Choices[0].Message
	return CompletionResponse{Model: payload.Model, Content: msg.Content, ToolCalls: parseOpenAIToolCalls(msg.ToolCalls)}, nil
}

func parseAnthropicMessage(data []byte) (CompletionResponse, error) {
	var payload struct {
		Model   string `json:"model"`
		Content []struct {
			Type  string         `json:"type"`
			Text  string         `json:"text"`
			Name  string         `json:"name"`
			Input map[string]any `json:"input"`
		} `json:"content"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		return CompletionResponse{}, err
	}
	var parts []string
	var calls []domain.ToolCall
	for _, item := range payload.Content {
		if item.Type == "text" {
			parts = append(parts, item.Text)
		}
		if item.Type == "tool_use" && item.Name != "" {
			calls = append(calls, domain.ToolCall{Name: item.Name, Arguments: item.Input})
		}
	}
	return CompletionResponse{Model: payload.Model, Content: strings.Join(parts, "\n"), ToolCalls: calls}, nil
}

func parseOpenAIToolCalls(raw []struct {
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}) []domain.ToolCall {
	var calls []domain.ToolCall
	for _, call := range raw {
		if call.Type != "function" || call.Function.Name == "" {
			continue
		}
		args := map[string]any{}
		if call.Function.Arguments != "" {
			_ = json.Unmarshal([]byte(call.Function.Arguments), &args)
		}
		calls = append(calls, domain.ToolCall{Name: call.Function.Name, Arguments: args})
	}
	return calls
}

func parseOpenAIStreamEvent(data []byte) (StreamEvent, bool) {
	var payload struct {
		Choices []struct {
			Delta struct {
				Content string `json:"content"`
			} `json:"delta"`
			FinishReason any `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(data, &payload); err != nil || len(payload.Choices) == 0 {
		return StreamEvent{}, false
	}
	return StreamEvent{Delta: payload.Choices[0].Delta.Content}, payload.Choices[0].Delta.Content != ""
}

func parseAnthropicStreamEvent(data []byte) (StreamEvent, bool) {
	var payload struct {
		Type  string `json:"type"`
		Delta struct {
			Text string `json:"text"`
		} `json:"delta"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		return StreamEvent{}, false
	}
	if payload.Type == "content_block_delta" && payload.Delta.Text != "" {
		return StreamEvent{Delta: payload.Delta.Text}, true
	}
	return StreamEvent{}, false
}

func choose(primary, fallback string) string {
	if primary != "" {
		return primary
	}
	return fallback
}

func chooseDuration(primary, fallback time.Duration) time.Duration {
	if primary > 0 {
		return primary
	}
	return fallback
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
