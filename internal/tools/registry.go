package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/storage"
)

type Tool struct {
	Name        string
	Description string
	Schema      any
	Run         func(context.Context, map[string]any) (domain.ToolResult, error)
}

type Registry struct {
	tools map[string]Tool
}

func NewRegistry(index *rag.Index, meta *storage.SQLiteStore, cfg *config.Config) *Registry {
	r := &Registry{tools: map[string]Tool{}}
	r.Register(Tool{
		Name:        "search_index",
		Description: "Search indexed chunks by lexical BM25 retrieval.",
		Schema:      map[string]any{"type": "object", "required": []string{"query"}},
		Run: func(ctx context.Context, args map[string]any) (domain.ToolResult, error) {
			query, _ := args["query"].(string)
			queries := rag.NewSynonymGraph(cfg.RAG.QueryAliases, cfg.RAG.QueryStopwords).ExpandQueries(query)
			results, err := index.SearchMulti(ctx, queries, 5, nil)
			return domain.ToolResult{Name: "search_index", Output: results}, err
		},
	})
	r.Register(Tool{
		Name:        "list_sources",
		Description: "List configured sources.",
		Schema:      map[string]any{"type": "object"},
		Run: func(ctx context.Context, args map[string]any) (domain.ToolResult, error) {
			sources, err := meta.ListSources(ctx)
			return domain.ToolResult{Name: "list_sources", Output: sources}, err
		},
	})
	r.Register(Tool{
		Name:        "http_fetch",
		Description: "Fetch a URL over HTTP GET.",
		Schema:      map[string]any{"type": "object", "required": []string{"url"}},
		Run: func(ctx context.Context, args map[string]any) (domain.ToolResult, error) {
			url, _ := args["url"].(string)
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
			if err != nil {
				return domain.ToolResult{Name: "http_fetch", IsError: true}, err
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				return domain.ToolResult{Name: "http_fetch", IsError: true}, err
			}
			defer resp.Body.Close()
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			return domain.ToolResult{Name: "http_fetch", Output: map[string]any{"status": resp.StatusCode, "body": string(body)}}, nil
		},
	})
	r.Register(Tool{
		Name:        "transform_json",
		Description: "Pretty-print JSON input.",
		Schema:      map[string]any{"type": "object", "required": []string{"json"}},
		Run: func(ctx context.Context, args map[string]any) (domain.ToolResult, error) {
			raw, _ := args["json"].(string)
			var data any
			if err := json.Unmarshal([]byte(raw), &data); err != nil {
				return domain.ToolResult{Name: "transform_json", IsError: true}, err
			}
			body, _ := json.MarshalIndent(data, "", "  ")
			return domain.ToolResult{Name: "transform_json", Output: string(body)}, nil
		},
	})
	_ = cfg
	return r
}

func (r *Registry) Register(tool Tool) {
	r.tools[tool.Name] = tool
}

func (r *Registry) Execute(ctx context.Context, call domain.ToolCall) (domain.ToolResult, error) {
	tool, ok := r.tools[call.Name]
	if !ok {
		return domain.ToolResult{Name: call.Name, IsError: true}, fmt.Errorf("unknown tool %q", call.Name)
	}
	return tool.Run(ctx, call.Arguments)
}

func (r *Registry) Schemas() []map[string]any {
	out := make([]map[string]any, 0, len(r.tools))
	for _, tool := range r.tools {
		out = append(out, map[string]any{
			"name":         tool.Name,
			"description":  tool.Description,
			"input_schema": tool.Schema,
		})
	}
	return out
}

func ExtractToolCalls(text string) []domain.ToolCall {
	var calls []domain.ToolCall
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "tool:") {
			continue
		}
		parts := strings.SplitN(strings.TrimPrefix(line, "tool:"), " ", 2)
		call := domain.ToolCall{Name: strings.TrimSpace(parts[0]), Arguments: map[string]any{}}
		if len(parts) == 2 {
			_ = json.Unmarshal([]byte(parts[1]), &call.Arguments)
		}
		calls = append(calls, call)
	}
	return calls
}
