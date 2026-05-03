package ingest

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"

	"github.com/oarkflow/gpt/internal/config"
	_ "modernc.org/sqlite"
)

func TestSQLiteConnectorStreamsRowsAsDocuments(t *testing.T) {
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
	docs, errs := connector.Stream(ctx)
	var got []string
	for docs != nil || errs != nil {
		select {
		case doc, ok := <-docs:
			if !ok {
				docs = nil
				continue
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

func TestRedisClientRequiresAddress(t *testing.T) {
	_, err := redisClient(config.SourceConfig{Kind: "redis"})
	if err == nil {
		t.Fatal("expected missing address error")
	}
}
