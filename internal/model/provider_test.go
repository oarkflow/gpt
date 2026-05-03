package model

import "testing"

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
