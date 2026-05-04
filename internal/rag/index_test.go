package rag

import (
	"context"
	"fmt"
	"os"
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

func TestIndexSearchDoesNotTreatProtectedAreasAsAreaField(t *testing.T) {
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
		Content:  "Biodiversity\nMain article: Wildlife of Nepal. Protected areas of Nepal include national parks and conservation regions.\n\nArea\nTotal 147,516 km2.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "Area of Nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Chunk.Metadata["section"] != "Area" {
		t.Fatalf("expected area field before protected areas, got %#v", results)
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

func TestIndexSearchIgnoresFillerTermsForBorderQuery(t *testing.T) {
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
		Synonyms:      NewSynonymGraph(nil, nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "wiki",
		URI:      "memory://nepal",
		Title:    "Nepal",
		Content:  "Overview\nIt borders the Tibet Autonomous Region of China to the north, and India to the south, east, and west.\n\nSport\nThe emblem of Nepal depicts the snowy Himalayas and a plain white map of Nepal.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "Countries that borders with Nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Chunk.Metadata["section"] != "Overview" {
		t.Fatalf("expected border overview chunk first, got %#v", results)
	}
	if !strings.Contains(results[0].Citation.Snippet, "borders") {
		t.Fatalf("expected snippet to focus on border evidence, got %q", results[0].Citation.Snippet)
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

func TestIndexStoresEntityAndAliasMetadata(t *testing.T) {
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
		Synonyms: NewSynonymGraph(map[string][]string{
			"prime minister": {"head of government", "premier"},
		}, nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "http://example.test/Nepal",
		Title:    "http://example.test/Nepal",
		Content:  "Overview\nNepal, officially the Federal Democratic Republic of Nepal, is in South Asia.\n\nGovernment\nThe Prime Minister is the head of government in Kathmandu.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "premier kathmandu", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 {
		t.Fatal("expected result")
	}
	chunk := results[0].Chunk
	if len(chunk.Entities) == 0 || !strings.Contains(strings.Join(chunk.Entities, " "), "Kathmandu") {
		t.Fatalf("expected entity metadata, got %#v", chunk.Entities)
	}
	if !strings.Contains(strings.Join(chunk.Aliases, " "), "Federal Democratic Republic") {
		t.Fatalf("expected document alias metadata, got %#v", chunk.Aliases)
	}
}

func TestSearchMultiUsesRRFExpandedQueries(t *testing.T) {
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
		Synonyms: NewSynonymGraph(map[string][]string{
			"tourism": {"destinations", "travel"},
		}, nil),
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{
		SourceID: "manual",
		URI:      "memory://travel",
		Title:    "Guide",
		Content:  "Tourism\nPremier destinations include Pokhara and Chitwan National Park.",
	}); err != nil {
		t.Fatal(err)
	}
	results, err := index.SearchMulti(ctx, []string{"places to visit", "destinations travel"}, 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Chunk.Metadata["section"] != "Tourism" {
		t.Fatalf("expected tourism result, got %#v", results)
	}
}

func TestSearchMultiReturnsMultipleSources(t *testing.T) {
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
	for _, doc := range []domain.Document{
		{SourceID: "wiki", URI: "memory://wiki", Title: "Nepal", Content: "Capital\nKathmandu is the capital of Nepal."},
		{SourceID: "guide", URI: "memory://guide", Title: "Travel Guide", Content: "Capital\nKathmandu has major heritage sites for visitors."},
	} {
		if err := index.AddDocument(ctx, doc); err != nil {
			t.Fatal(err)
		}
	}
	results, err := index.SearchMulti(ctx, []string{"Kathmandu capital visitors"}, 4, nil)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, result := range results {
		seen[result.Citation.SourceID] = true
	}
	if !seen["wiki"] || !seen["guide"] {
		t.Fatalf("expected results from both sources, got %#v", results)
	}
}

func TestSearchMultiWithFilterRestrictsDatasetsAndSources(t *testing.T) {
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
	for _, doc := range []domain.Document{
		{SourceID: "wiki", URI: "memory://wiki", Title: "Nepal", Content: "Capital\nKathmandu is the capital of Nepal.", Metadata: map[string]string{"dataset_id": "country"}},
		{SourceID: "crm", URI: "memory://crm", Title: "Kathmandu Account", Content: "Capital\nKathmandu Capital LLC is a customer account.", Metadata: map[string]string{"dataset_id": "sales"}},
	} {
		if err := index.AddDocument(ctx, doc); err != nil {
			t.Fatal(err)
		}
	}
	results, err := index.SearchMultiWithFilter(ctx, []string{"Kathmandu capital"}, 5, SearchFilter{DatasetIDs: []string{"sales"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Citation.SourceID != "crm" {
		t.Fatalf("expected sales dataset result, got %#v", results)
	}
	results, err = index.SearchMultiWithFilter(ctx, []string{"Kathmandu capital"}, 5, SearchFilter{SourceIDs: []string{"wiki"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || results[0].Citation.SourceID != "wiki" {
		t.Fatalf("expected wiki source result, got %#v", results)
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
	if chunks[1].Metadata["lead"] == "" {
		t.Fatalf("expected lead sentence metadata, got %#v", chunks[1].Metadata)
	}
}

func TestSentenceWindowChunksOverlapBySentence(t *testing.T) {
	chunks := sentenceWindowChunks("One short sentence. Two short sentence. Three short sentence. Four short sentence. Five short sentence.", 9, 2)
	if len(chunks) < 2 {
		t.Fatalf("expected overlapping chunks, got %#v", chunks)
	}
	if !strings.Contains(chunks[0], "Two short sentence.") || !strings.Contains(chunks[1], "Two short sentence.") {
		t.Fatalf("expected second sentence overlap, got %#v", chunks)
	}
	if !strings.Contains(chunks[0], "Three short sentence.") || !strings.Contains(chunks[1], "Three short sentence.") {
		t.Fatalf("expected third sentence overlap, got %#v", chunks)
	}
}

func TestProximityBonusRewardsCloseTerms(t *testing.T) {
	tokens := tokenize("capital nepal")
	closeScore := proximityBonus("Kathmandu is the capital of Nepal.", tokens, 30)
	farScore := proximityBonus("Capital cities are important. One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive twentysix twentyseven twentyeight twentynine thirty Nepal appears later.", tokens, 30)
	if closeScore <= farScore {
		t.Fatalf("expected close proximity score > far score, got close=%f far=%f", closeScore, farScore)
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

func TestRebuildRestoresLatestStoredDocuments(t *testing.T) {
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
	index, err := NewIndex(Options{DataDir: filepath.Join(root, "index"), DocumentStore: docs, MetaStore: meta})
	if err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{SourceID: "wiki", URI: "memory://nepal", Title: "Nepal", Content: "Area\nOld area value."}); err != nil {
		t.Fatal(err)
	}
	if err := index.AddDocument(ctx, domain.Document{SourceID: "wiki", URI: "memory://nepal", Title: "Nepal", Content: "Area\nTotal 147,516 km2."}); err != nil {
		t.Fatal(err)
	}
	if err := index.Rebuild(ctx); err != nil {
		t.Fatal(err)
	}
	results, err := index.Search(ctx, "Area of Nepal", 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) == 0 || !strings.Contains(results[0].Chunk.Text, "147,516") {
		t.Fatalf("expected rebuilt latest document result, got %#v", results)
	}
	if index.Stats().Documents != 1 {
		t.Fatalf("expected one latest document after rebuild, got %#v", index.Stats())
	}
}

func TestReloadRefreshesInMemoryIndexFromDisk(t *testing.T) {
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
	writer, err := NewIndex(opts)
	if err != nil {
		t.Fatal(err)
	}
	reader, err := NewIndex(opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := writer.AddDocument(ctx, domain.Document{SourceID: "manual", URI: "memory://one", Title: "One", Content: "Area\nTotal 147,516 km2."}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(writer.ReloadMarkerPath()); err != nil {
		t.Fatalf("expected reload marker: %v", err)
	}
	before, err := reader.Search(ctx, "Area", 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(before) != 0 {
		t.Fatalf("expected stale reader before reload, got %#v", before)
	}
	if err := reader.Reload(ctx); err != nil {
		t.Fatal(err)
	}
	after, err := reader.Search(ctx, "Area", 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(after) != 1 || !strings.Contains(after[0].Chunk.Text, "147,516") {
		t.Fatalf("expected reloaded result, got %#v", after)
	}
}
