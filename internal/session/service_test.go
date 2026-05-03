package session

import (
	"strings"
	"testing"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
)

func TestExpandRetrievalQueryPreservesUserQuery(t *testing.T) {
	query := "What is the total storage capacity of Cluster Alpha?"
	got := expandRetrievalQuery("  "+query+"  ", nil)
	if got != query {
		t.Fatalf("expected query to remain unchanged, got %q", got)
	}
}

func TestExpandRetrievalQueryUsesConfiguredAliases(t *testing.T) {
	cfg := &config.Config{RAG: config.RAGConfig{QueryAliases: map[string][]string{
		"visit": []string{"tourism", "destinations"},
	}}}
	got := expandRetrievalQuery("Best places to visit", cfg)
	if !strings.Contains(got, "best") || !strings.Contains(got, "visit") {
		t.Fatalf("expected lexical query terms to be preserved, got %q", got)
	}
	if !strings.Contains(got, "tourism") || !strings.Contains(got, "destinations") {
		t.Fatalf("expected configured aliases, got %q", got)
	}
}

func TestExpandRetrievalQueryRemovesConfiguredStopwords(t *testing.T) {
	cfg := &config.Config{RAG: config.RAGConfig{QueryStopwords: []string{"what", "is", "of"}}}
	got := expandRetrievalQuery("What is the area of Nepal?", cfg)
	if strings.Contains(got, "what") || strings.Contains(got, " is ") || strings.Contains(got, " of ") {
		t.Fatalf("expected configured stopwords to be removed, got %q", got)
	}
	if !strings.Contains(got, "area") || !strings.Contains(got, "nepal") {
		t.Fatalf("expected content terms, got %q", got)
	}
}

func TestFilterCitationsUsesAnswerAndQueryOverlap(t *testing.T) {
	citations := filterCitations("What is the storage capacity?", "The storage capacity is 12 TB.", []domain.Citation{
		{ChunkID: "wrong", Snippet: "The deployment status is production."},
		{ChunkID: "right", Snippet: "Storage capacity: 12 TB. Owner: Platform Team."},
		{ChunkID: "generic", Snippet: "Storage alerts are enabled."},
	})
	if len(citations) == 0 {
		t.Fatalf("expected citations, got %#v", citations)
	}
	if citations[0].ChunkID != "right" {
		t.Fatalf("expected right citation, got %#v", citations[0])
	}
	if !strings.Contains(citations[0].Snippet, "12 TB") {
		t.Fatalf("expected focused snippet with answer value, got %q", citations[0].Snippet)
	}
}

func TestFilterCitationsRanksByAnswerOverlap(t *testing.T) {
	citations := filterCitations("primary endpoint", "Primary endpoint is api.internal.", []domain.Citation{
		{ChunkID: "right", Snippet: "Primary endpoint: api.internal."},
		{ChunkID: "loose", Snippet: "A backup endpoint is available."},
	})
	if len(citations) == 0 || citations[0].ChunkID != "right" {
		t.Fatalf("expected right citation, got %#v", citations[0])
	}
}

func TestFilterCitationsDoesNotTreatAreasAsArea(t *testing.T) {
	citations := filterCitations("Area of Nepal", "Area Total 147,516 km.", []domain.Citation{
		{ChunkID: "wrong", Snippet: "Protected areas of Nepal include national parks."},
		{ChunkID: "right", Snippet: "Total 147,516 km (56,956 sq mi)."},
	})
	if len(citations) == 0 || citations[0].ChunkID != "right" {
		t.Fatalf("expected area value citation, got %#v", citations)
	}
	if len(citations) != 1 {
		t.Fatalf("expected noisy protected areas citation to be removed, got %#v", citations)
	}
}

func TestBuildGroundedPromptIncludesOnlySelectedContextAndRules(t *testing.T) {
	prompt := buildGroundedPrompt(promptInput{
		Query:         "Capital of Nepal",
		Intent:        "factoid",
		LowConfidence: true,
		MaxChars:      220,
		Results: []domain.SearchResult{{
			Score: 9.2,
			Chunk: domain.Chunk{
				ID:       "c1",
				SourceID: "wiki",
				Title:    "Nepal / Capital",
				Text:     "Kathmandu is the capital of Nepal.",
				Metadata: map[string]string{
					"section":     "Capital",
					"ingested_at": "2026-05-03T00:00:00Z",
				},
			},
			Citation: domain.Citation{SourceID: "wiki", Title: "Nepal / Capital", URI: "memory://nepal"},
		}},
	})
	for _, want := range []string{
		"Answer only from the provided context blocks.",
		"Retrieval confidence is low",
		"### CONTEXT BLOCKS",
		"[wiki] Nepal / Capital",
		"### USER QUESTION",
		"Capital of Nepal",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("expected prompt to contain %q, got:\n%s", want, prompt)
		}
	}
}

func TestRetrievalIntentAndLimitUsesOnlyConfiguredRules(t *testing.T) {
	intent, limit := retrievalIntentAndLimit("Capital of Nepal", &config.Config{RAG: config.RAGConfig{TopK: 7}})
	if intent != "unknown" || limit != 7 {
		t.Fatalf("expected no hidden intent classification, got intent=%q limit=%d", intent, limit)
	}
	cfg := &config.Config{RAG: config.RAGConfig{
		TopK: 5,
		IntentRules: map[string]config.IntentRule{
			"short_fact": {Prefixes: []string{"capital"}, TopK: 2},
		},
	}}
	intent, limit = retrievalIntentAndLimit("Capital of Nepal", cfg)
	if intent != "short_fact" || limit != 2 {
		t.Fatalf("expected configured intent rule, got intent=%q limit=%d", intent, limit)
	}
}
