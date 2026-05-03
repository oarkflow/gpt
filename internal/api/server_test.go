package api

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"path/filepath"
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
