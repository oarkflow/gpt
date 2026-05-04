package model

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
)

func TestParseOpenAIChatToolCalls(t *testing.T) {
	resp, err := parseOpenAIChat([]byte(`{
		"model": "test",
		"choices": [{
			"message": {
				"content": "",
				"tool_calls": [{
					"type": "function",
					"function": {
						"name": "search_index",
						"arguments": "{\"query\":\"Nepal\"}"
					}
				}]
			}
		}]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "search_index" || resp.ToolCalls[0].Arguments["query"] != "Nepal" {
		t.Fatalf("unexpected tool calls %#v", resp.ToolCalls)
	}
}

func TestParseAnthropicToolUse(t *testing.T) {
	resp, err := parseAnthropicMessage([]byte(`{
		"model": "claude",
		"content": [
			{"type":"text","text":"I will search."},
			{"type":"tool_use","name":"search_index","input":{"query":"Kathmandu"}}
		]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "I will search." {
		t.Fatalf("unexpected content %q", resp.Content)
	}
	if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Arguments["query"] != "Kathmandu" {
		t.Fatalf("unexpected tool calls %#v", resp.ToolCalls)
	}
}

func TestOpenAIProviderSendsJSONResponseFormat(t *testing.T) {
	var requestBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&requestBody); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"test","choices":[{"message":{"content":"{\"answer\":\"Kathmandu\"}"}}]}`))
	}))
	defer server.Close()

	provider := NewOpenAIProvider("openai", config.ProviderConfig{BaseURL: server.URL, Model: "test"})
	_, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{{Role: "user", Content: "Capital of Nepal"}},
		Format:   ResponseFormat{Format: FormatJSON},
	})
	if err != nil {
		t.Fatal(err)
	}
	format, ok := requestBody["response_format"].(map[string]any)
	if !ok || format["type"] != "json_object" {
		t.Fatalf("expected json response_format, got %#v", requestBody["response_format"])
	}
}
