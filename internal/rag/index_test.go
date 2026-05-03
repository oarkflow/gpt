package rag

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/storage"
)

func TestIndexSearchReturnsCitations(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	err = index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "memory://rag",
		Title:    "Vectorless RAG",
		Content:  "BM25 retrieval can find precise enterprise documents without embeddings.",
	})
	if err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "BM25 enterprise retrieval", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 1 {
		t.Fatalf("expected one result, got %d", len(results))
	}
	if results[0].Citation.SourceID != "manual" {
		t.Fatalf("unexpected citation source %q", results[0].Citation.SourceID)
	}
	if results[0].Citation.Snippet == "" {
		t.Fatal("expected snippet")
	}
}

func TestIndexSearchIgnoresShortCommonQueryTokens(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "memory://one",
		Title:    "Noise",
		Content:  "The product is in beta and in review with repeated in words.",
	}); err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "memory://two",
		Title:    "Architecture",
		Content:  "The platform is divided into seven regions for deployment.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "how many regions in platform", 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 {
		t.Fatal("expected results")
	}
	if results[0].Document.URI != "memory://two" {
		t.Fatalf("expected relevant result first, got %#v", results[0])
	}
}

func TestIndexSearchUsesGenericTokenVariants(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "memory://tourism",
		Title:    "Tourism",
		Content:  "International visitors prefer mountain routes and heritage destinations.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "places to visit", 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 1 {
		t.Fatalf("expected token-variant match, got %d", len(results))
	}
}

func TestTokenVariantsStemsVisitorForms(t *testing.T) {
	variants := tokenVariants("visitors")
	for _, variant := range variants {
		if variant == "visit" {
			return
		}
	}
	t.Fatalf("expected visit variant, got %#v", variants)
}

func TestIndexSearchDoesNotLetURLTitlePolluteEveryChunk(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "http://example.test/nepal",
		Title:    "http://example.test/nepal",
		Content:  "Noise\nThis unrelated section mentions places once.\n\nTravel\nInternational visitors prefer mountain routes and heritage destinations.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "places to visit destinations", 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 {
		t.Fatal("expected results")
	}
	if results[0].Chunk.Metadata["section"] != "Travel" {
		t.Fatalf("expected travel section first, got %#v", results[0])
	}
}

func TestIndexSearchBoostsSectionFields(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "memory://profile",
		Title:    "Profile",
		Content:  "Biodiversity\nSeveral protected areas cover part of the country.\n\nArea\nTotal 147,516 km2.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "area", 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 {
		t.Fatal("expected results")
	}
	if results[0].Chunk.Metadata["section"] != "Area" {
		t.Fatalf("expected area section first, got %#v", results[0])
	}
}

func TestIndexSearchCombinesDocumentSubjectAndSection(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "http://example.test/Nepal",
		Title:    "http://example.test/Nepal",
		Content:  "History\nNepal appears repeatedly in this unrelated paragraph about Nepal and Nepal again.\n\nArea\nTotal 147,516 km2.\n\nCapital\nand largest city Kathmandu.",
	}); err != nil {
		t.Fatal(err)
	}
	area, err := index.Search(ctx, "area Nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(area) == 0 || area[0].Chunk.Metadata["section"] != "Area" {
		t.Fatalf("expected area section first, got %#v", area)
	}
	capital, err := index.Search(ctx, "capital Nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(capital) == 0 || capital[0].Chunk.Metadata["section"] != "Capital" {
		t.Fatalf("expected capital section first, got %#v", capital)
	}
}

func TestIndexSearchIgnoresCorpusCommonSubjectTerms(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	index, err := NewIndex(Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	var content strings.Builder
	for i := 0; i < 12; i++ {
		fmt.Fprintf(&content, "History %d\nNepal appears repeatedly in an unrelated paragraph about Nepal and Nepal again.\n\n", i)
	}
	content.WriteString("Area\nTotal 147,516 km2.")
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "http://example.test/Nepal",
		Title:    "http://example.test/Nepal",
		Content:  content.String(),
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "area nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Chunk.Metadata["section"] != "Area" {
		t.Fatalf("expected area section first, got %#v", results)
	}
}

func TestChunkDocumentBuildsSectionBuckets(t *testing.T) {
	chunks := ChunkDocument(domain.Document{
		ID:       "doc",
		SourceID: "manual",
		Title:    "Guide",
		Content:  "Operations\nThe cluster runs background jobs.\n\nTravel\nInternational visitors prefer mountain routes and heritage destinations.",
		Metadata: map[string]string{"kind": "fixture"},
	})
	if len(chunks) != 2 {
		t.Fatalf("expected 2 section chunks, got %#v", chunks)
	}
	if chunks[1].Metadata["section"] != "Travel" {
		t.Fatalf("expected section metadata, got %#v", chunks[1])
	}
	if chunks[1].Title != "Guide / Travel" {
		t.Fatalf("expected section title, got %q", chunks[1].Title)
	}
}

func TestIndexReloadsAndCompactsSegments(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	meta, err := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	if err != nil {
		t.Fatal(err)
	}
	docs, err := storage.NewDocumentStore(filepath.Join(root, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{DataDir: filepath.Join(root, "index"), DocumentStore: docs, MetaStore: meta}
	index, err := NewIndex(opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{SourceID: "manual", URI: "memory://one", Title: "One", Content: "Nepal has mountain geography."}); err != nil {
		t.Fatal(err)
	}
	if err := index.Compact(ctx); err != nil {
		t.Fatal(err)
	}
	reloaded, err := NewIndex(opts)
	if err != nil {
		t.Fatal(err)
	}
	results, err := reloaded.Search(ctx, "mountain geography", 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 1 {
		t.Fatalf("expected reloaded result, got %d", len(results))
	}
	if reloaded.Stats().Documents != 1 {
		t.Fatalf("expected 1 document, got %#v", reloaded.Stats())
	}
}
