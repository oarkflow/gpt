package ingest

import (
	"context"
	"database/sql"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/storage"
	_ "modernc.org/sqlite"
)

func TestSQLiteConnectorStreamsRowsThroughParserPipeline(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "source.db")
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	if _, err := db.ExecContext(ctx, `create table articles(id integer primary key, title text, body text, tag text)`); err != nil {
		t.Fatal(err)
	}
	if _, err := db.ExecContext(ctx, `insert into articles(title, body, tag) values('RAG notes', 'BM25 is useful without vectors', 'search')`); err != nil {
		t.Fatal(err)
	}

	connector := sqlConnector{src: config.SourceConfig{
		ID:       "articles",
		Kind:     "sqlite",
		Location: dbPath,
		Options: map[string]string{
			"table":           "articles",
			"columns":         "id,title,body,tag",
			"title_column":    "title",
			"content_columns": "body,tag",
		},
	}, driver: "sqlite"}
	items, errs := connector.Stream(ctx)
	var got []string
	for items != nil || errs != nil {
		select {
		case item, ok := <-items:
			if !ok {
				items = nil
				continue
			}
			doc, err := documentFromRaw(config.SourceConfig{
				ID:          "articles",
				Kind:        "sqlite",
				Location:    dbPath,
				DatasetID:   "articles",
				DatasetName: "Articles",
				Options: map[string]string{
					"acl":             "default,admin",
					"content_columns": "body,tag",
				},
			}, item)
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, doc.Title+"|"+doc.Content+"|"+doc.Metadata["column.tag"])
		case err, ok := <-errs:
			if !ok {
				errs = nil
				continue
			}
			t.Fatal(err)
		}
	}
	if len(got) != 1 {
		t.Fatalf("expected 1 document, got %d", len(got))
	}
	want := "RAG notes|body: BM25 is useful without vectors\ntag: search|search"
	if got[0] != want {
		t.Fatalf("unexpected document:\nwant %q\ngot  %q", want, got[0])
	}
}

func TestSQLiteQueryRequiresQueryOrTable(t *testing.T) {
	if _, err := sqlQuery("sqlite", nil); err == nil {
		t.Fatal("expected error")
	}
	query, err := sqlQuery("sqlite", map[string]string{"table": "docs", "columns": "id,title"})
	if err != nil {
		t.Fatal(err)
	}
	if query != "select id,title from docs" {
		t.Fatalf("unexpected query %q", query)
	}
}

func TestVendorsIncludesImplementedConnectors(t *testing.T) {
	vendors := Vendors()
	implemented := map[string]bool{}
	for _, vendor := range vendors {
		if vendor.Status == "implemented" {
			implemented[vendor.Kind] = true
		}
	}
	for _, kind := range []string{"file", "http", "sqlite", "postgres", "mysql", "redis"} {
		if !implemented[kind] {
			t.Fatalf("expected %s vendor to be implemented", kind)
		}
	}
}

func TestVendorsSplitConnectorsAndParsers(t *testing.T) {
	vendors := Vendors()
	implementedParsers := map[string]bool{}
	for _, vendor := range vendors {
		if vendor.Category == "parser" && vendor.Status == "implemented" {
			implementedParsers[vendor.Kind] = true
		}
	}
	for _, kind := range []string{"text", "html", "json", "jsonl", "csv", "tsv"} {
		if !implementedParsers[kind] {
			t.Fatalf("expected %s parser to be implemented", kind)
		}
	}
}

func TestNormalizeAdhocSourceInfersHTTPAndStableID(t *testing.T) {
	src, err := NormalizeAdhocSource(config.SourceConfig{Location: "https://en.wikipedia.org/wiki/Nepal"})
	if err != nil {
		t.Fatal(err)
	}
	if src.Kind != "http" {
		t.Fatalf("expected http kind, got %q", src.Kind)
	}
	if src.ID != "http-en-wikipedia-org-wiki-nepal" {
		t.Fatalf("unexpected stable id %q", src.ID)
	}
	if src.Options["acl"] != "default,admin" {
		t.Fatalf("expected default acl, got %#v", src.Options)
	}
	if src.DatasetID != src.ID || src.Options["dataset_id"] != src.ID {
		t.Fatalf("expected dataset to default to source id, got %#v", src)
	}
}

func TestNormalizeAdhocSourcePreservesDatasetOverride(t *testing.T) {
	src, err := NormalizeAdhocSource(config.SourceConfig{
		Location:    "https://example.com/docs",
		DatasetID:   "product-docs",
		DatasetName: "Product Docs",
	})
	if err != nil {
		t.Fatal(err)
	}
	if src.DatasetID != "product-docs" || src.DatasetName != "Product Docs" {
		t.Fatalf("unexpected dataset fields %#v", src)
	}
	if src.Options["dataset_id"] != "product-docs" || src.Options["dataset_name"] != "Product Docs" {
		t.Fatalf("expected dataset options, got %#v", src.Options)
	}
}

func TestNormalizeAdhocSourceInfersFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "doc.txt")
	if err := os.WriteFile(path, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	src, err := NormalizeAdhocSource(config.SourceConfig{Location: path})
	if err != nil {
		t.Fatal(err)
	}
	if src.Kind != "file" {
		t.Fatalf("expected file kind, got %q", src.Kind)
	}
}

func TestSyncAdhocSourcePersistsAndIndexesHTTPSource(t *testing.T) {
	ctx := context.Background()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("<html><body><h1>Nepal</h1><p>Kathmandu is the capital of Nepal.</p></body></html>"))
	}))
	defer server.Close()

	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := rag.NewIndex(rag.Options{DataDir: filepath.Join(root, "index"), DocumentStore: docs, MetaStore: meta})
	if err != nil {
		t.Fatal(err)
	}
	service := NewService(Options{
		Config:    &config.Config{},
		Index:     index,
		MetaStore: meta,
		Logger:    slog.New(slog.NewTextHandler(io.Discard, nil)),
	})

	src := config.SourceConfig{Location: server.URL}
	normalized, err := NormalizeAdhocSource(src)
	if err != nil {
		t.Fatal(err)
	}
	result, err := service.SyncAdhocSourceWithResult(ctx, src)
	if err != nil {
		t.Fatal(err)
	}
	if result.Indexed != 1 || result.Skipped != 0 || result.DatasetID != normalized.ID {
		t.Fatalf("unexpected ingest result %#v", result)
	}
	persisted, err := meta.LoadSource(ctx, normalized.ID)
	if err != nil {
		t.Fatal(err)
	}
	if persisted.Status != "ready" || persisted.Location != server.URL {
		t.Fatalf("unexpected persisted source %#v", persisted)
	}
	if persisted.DatasetID != normalized.ID || persisted.DocumentCount != 1 {
		t.Fatalf("expected persisted dataset stats, got %#v", persisted)
	}
	results, err := index.Search(ctx, "Kathmandu capital Nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Citation.SourceID != normalized.ID {
		t.Fatalf("expected indexed ad-hoc source result, got %#v", results)
	}
	if err := service.SyncSource(ctx, normalized.ID); err != nil {
		t.Fatalf("expected persisted source id to sync without config: %v", err)
	}
	resynced, err := service.SyncSourceWithResult(ctx, normalized.ID)
	if err != nil {
		t.Fatal(err)
	}
	if resynced.Indexed != 0 || resynced.Skipped != 1 {
		t.Fatalf("expected checksum skip on unchanged source, got %#v", resynced)
	}
}

func TestSyncAdhocSourceMarksMissingDocumentsStale(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	sourceDir := filepath.Join(root, "source")
	if err := os.Mkdir(sourceDir, 0o755); err != nil {
		t.Fatal(err)
	}
	keepPath := filepath.Join(sourceDir, "keep.txt")
	dropPath := filepath.Join(sourceDir, "drop.txt")
	if err := os.WriteFile(keepPath, []byte("Retained alpha document."), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dropPath, []byte("Removed beta document."), 0o644); err != nil {
		t.Fatal(err)
	}
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := rag.NewIndex(rag.Options{DataDir: filepath.Join(root, "index"), DocumentStore: docs, MetaStore: meta})
	if err != nil {
		t.Fatal(err)
	}
	service := NewService(Options{
		Config:    &config.Config{},
		Index:     index,
		MetaStore: meta,
		Logger:    slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	src := config.SourceConfig{ID: "files", Kind: "file", Location: sourceDir, Options: map[string]string{"acl": "default,admin"}}
	if _, err := service.SyncAdhocSourceWithResult(ctx, src); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(dropPath); err != nil {
		t.Fatal(err)
	}
	result, err := service.SyncAdhocSourceWithResult(ctx, src)
	if err != nil {
		t.Fatal(err)
	}
	if result.Stale != 1 {
		t.Fatalf("expected one stale document, got %#v", result)
	}
	results, err := index.Search(ctx, "Removed beta", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 0 {
		t.Fatalf("expected stale document to disappear from active search, got %#v", results)
	}
}

func TestRedisClientRequiresAddress(t *testing.T) {
	_, err := redisClient(config.SourceConfig{Kind: "redis"})
	if err == nil {
		t.Fatal("expected missing address error")
	}
}
