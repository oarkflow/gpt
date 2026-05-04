package api

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/inference"
	"github.com/oarkflow/gpt/internal/ingest"
	"github.com/oarkflow/gpt/internal/model"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/security"
	"github.com/oarkflow/gpt/internal/session"
	"github.com/oarkflow/gpt/internal/storage"
	"github.com/oarkflow/gpt/internal/tools"
)

func TestOpenAICompatibleModelsAndSearch(t *testing.T) {
	server := testServer(t)
	modelReq, _ := http.NewRequest(http.MethodGet, "/v1/models", nil)
	modelReq.Header.Set("Authorization", "Bearer dev-user-key")
	modelResp, err := server.app.Test(modelReq)
	if err != nil {
		t.Fatal(err)
	}
	if modelResp.StatusCode != http.StatusOK {
		t.Fatalf("expected models 200, got %d", modelResp.StatusCode)
	}

	body := bytes.NewBufferString(`{"query":"capital Nepal Kathmandu","limit":2}`)
	searchReq, _ := http.NewRequest(http.MethodPost, "/v1/search", body)
	searchReq.Header.Set("Authorization", "Bearer dev-user-key")
	searchReq.Header.Set("Content-Type", "application/json")
	searchResp, err := server.app.Test(searchReq)
	if err != nil {
		t.Fatal(err)
	}
	if searchResp.StatusCode != http.StatusOK {
		t.Fatalf("expected search 200, got %d", searchResp.StatusCode)
	}
	var payload struct {
		Data []domain.SearchResult `json:"data"`
	}
	if err := json.NewDecoder(searchResp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Data) == 0 || payload.Data[0].Citation.SourceID != "wiki" {
		t.Fatalf("expected wiki citation, got %#v", payload.Data)
	}
	if payload.Data[0].Document.Content != "" {
		t.Fatalf("expected slim search document without content, got %q", payload.Data[0].Document.Content)
	}
}

func TestChatReturnsTokenUsage(t *testing.T) {
	server := testServer(t)
	body := bytes.NewBufferString(`{"model":"local-gguf","messages":[{"role":"user","content":"Capital of Nepal"}],"stream":false}`)
	req, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", body)
	req.Header.Set("Authorization", "Bearer dev-user-key")
	req.Header.Set("Content-Type", "application/json")
	resp, err := server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected chat 200, got %d", resp.StatusCode)
	}
	var payload struct {
		Usage session.Usage `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if payload.Usage.InputTokens == 0 || payload.Usage.ContextTokens == 0 || payload.Usage.OutputTokens == 0 {
		t.Fatalf("expected input/context/output token usage, got %#v", payload.Usage)
	}
	if len(payload.Usage.RetrievedSources) == 0 || payload.Usage.RetrievedSources[0] != "wiki" {
		t.Fatalf("expected retrieved source usage, got %#v", payload.Usage)
	}
	if payload.Usage.Intent != "unknown" || payload.Usage.RetrievalConfidence <= 0 {
		t.Fatalf("expected intent and confidence usage, got %#v", payload.Usage)
	}
}

func TestChatAcceptsOpenAIJSONResponseFormat(t *testing.T) {
	server := testServer(t)
	body := bytes.NewBufferString(`{"model":"extractive","messages":[{"role":"user","content":"Capital of Nepal"}],"response_format":{"type":"json_object"}}`)
	req, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", body)
	req.Header.Set("Authorization", "Bearer dev-user-key")
	req.Header.Set("Content-Type", "application/json")
	resp, err := server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		payload, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected chat 200, got %d: %s", resp.StatusCode, payload)
	}
	var payload struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage session.Usage `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if payload.Usage.ResponseFormat != model.FormatJSON {
		t.Fatalf("expected json usage format, got %#v", payload.Usage)
	}
	var content map[string]any
	if err := json.Unmarshal([]byte(payload.Choices[0].Message.Content), &content); err != nil {
		t.Fatalf("expected valid json content, got %q: %v", payload.Choices[0].Message.Content, err)
	}
}

func TestChatAcceptsNativeCSVFormat(t *testing.T) {
	server := testServer(t)
	body := bytes.NewBufferString(`{"model":"extractive","format":"csv","intent":"export","messages":[{"role":"user","content":"Capital of Nepal"}]}`)
	req, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", body)
	req.Header.Set("Authorization", "Bearer dev-user-key")
	req.Header.Set("Content-Type", "application/json")
	resp, err := server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		payload, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected chat 200, got %d: %s", resp.StatusCode, payload)
	}
	var payload struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage session.Usage `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if payload.Usage.ResponseFormat != model.FormatCSV || payload.Usage.ResponseIntent != "export" {
		t.Fatalf("expected csv export usage, got %#v", payload.Usage)
	}
	if !strings.HasPrefix(payload.Choices[0].Message.Content, "item,detail\n") {
		t.Fatalf("expected csv content, got %q", payload.Choices[0].Message.Content)
	}
}

func TestIngestVendorsRequiresAuth(t *testing.T) {
	server := testServer(t)
	req, _ := http.NewRequest(http.MethodGet, "/v1/ingest/vendors", nil)
	resp, err := server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected unauthorized, got %d", resp.StatusCode)
	}

	req, _ = http.NewRequest(http.MethodGet, "/v1/ingest/vendors", nil)
	req.Header.Set("Authorization", "Bearer dev-user-key")
	resp, err = server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected ok, got %d", resp.StatusCode)
	}
}

func TestDirectSourceIngestRequiresAdminAndIndexesSource(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("<html><body><p>Pokhara is a city in Nepal.</p></body></html>"))
	}))
	defer upstream.Close()
	server := testServer(t)
	body := bytes.NewBufferString(`{"location":"` + upstream.URL + `","kind":"http","id":"runtime-nepal"}`)
	req, _ := http.NewRequest(http.MethodPost, "/v1/ingest/sources", body)
	req.Header.Set("Authorization", "Bearer dev-user-key")
	req.Header.Set("Content-Type", "application/json")
	resp, err := server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected non-admin forbidden, got %d", resp.StatusCode)
	}

	body = bytes.NewBufferString(`{"location":"` + upstream.URL + `","kind":"http","id":"runtime-nepal"}`)
	req, _ = http.NewRequest(http.MethodPost, "/v1/ingest/sources", body)
	req.Header.Set("Authorization", "Bearer dev-admin-key")
	req.Header.Set("Content-Type", "application/json")
	resp, err = server.app.Test(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		payload, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected admin ingest ok, got %d: %s", resp.StatusCode, payload)
	}
	var ingestPayload struct {
		SourceID string `json:"source_id"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&ingestPayload); err != nil {
		t.Fatal(err)
	}
	if ingestPayload.SourceID != "runtime-nepal" {
		t.Fatalf("expected source id, got %#v", ingestPayload)
	}

	searchBody := bytes.NewBufferString(`{"query":"Pokhara Nepal","limit":2}`)
	searchReq, _ := http.NewRequest(http.MethodPost, "/v1/search", searchBody)
	searchReq.Header.Set("Authorization", "Bearer dev-user-key")
	searchReq.Header.Set("Content-Type", "application/json")
	searchResp, err := server.app.Test(searchReq)
	if err != nil {
		t.Fatal(err)
	}
	if searchResp.StatusCode != http.StatusOK {
		t.Fatalf("expected search ok, got %d", searchResp.StatusCode)
	}
	var payload struct {
		Data []domain.SearchResult `json:"data"`
	}
	if err := json.NewDecoder(searchResp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, result := range payload.Data {
		if result.Citation.SourceID == "runtime-nepal" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected runtime source in search results, got %#v", payload.Data)
	}
}

func testServer(t *testing.T) *Server {
	t.Helper()
	ctx := context.Background()
	root := t.TempDir()
	cfg := config.Config{}
	cfg.Server.Addr = ":0"
	cfg.Server.MaxRequestBody = 1 << 20
	cfg.Storage.Root = root
	cfg.Storage.SQLitePath = filepath.Join(root, "meta.db")
	cfg.Storage.IndexDir = filepath.Join(root, "index")
	cfg.Storage.DocumentsDir = filepath.Join(root, "documents")
	cfg.Inference.DefaultProvider = "local-gguf"
	cfg.Inference.MaxConcurrent = 1
	cfg.Inference.DefaultMaxTokens = 32
	cfg.Inference.MaxPromptCharacters = 1024
	cfg.Security.BootstrapAPIKey = "dev-user-key"
	cfg.Security.AdminAPIKey = "dev-admin-key"
	cfg.Providers.Local.BaseURL = ""
	cfg.Providers.Local.Model = "local"

	meta, err := storage.NewSQLiteStore(cfg.Storage.SQLitePath)
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(cfg.Storage.DocumentsDir)
	if err != nil {
		t.Fatal(err)
	}
	index, err := rag.NewIndex(rag.Options{DataDir: cfg.Storage.IndexDir, DocumentStore: docs, MetaStore: meta})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{SourceID: "wiki", URI: "memory://nepal", Title: "Nepal", Content: "Kathmandu is the capital of Nepal."}); err != nil {
		t.Fatal(err)
	}
	providers := model.NewRegistry()
	providers.Register(model.NewExtractiveProvider("extractive"))
	providers.Register(model.NewLocalProvider("local-gguf", cfg.Providers.Local))
	engine := inference.NewEngine(cfg.Inference, providers)
	auth, err := security.NewAuthStore(meta, cfg.Security)
	if err != nil {
		t.Fatal(err)
	}
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	ingestor := ingest.NewService(ingest.Options{Config: &cfg, Index: index, MetaStore: meta, Logger: logger})
	toolRegistry := tools.NewRegistry(index, meta, &cfg)
	chat := session.NewService(session.Options{
		Inference: engine,
		Index:     index,
		Sessions:  session.NewStore(meta),
		Tools:     toolRegistry,
		Logger:    logger,
		Config:    &cfg,
	})
	return New(Options{
		Config:    &cfg,
		Logger:    logger,
		Chat:      chat,
		Index:     index,
		Ingestor:  ingestor,
		Auth:      auth,
		Providers: providers,
		Inference: engine,
	})
}
