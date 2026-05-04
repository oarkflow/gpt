package session

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/inference"
	"github.com/oarkflow/gpt/internal/model"
)

type fakeJudgeProvider struct {
	content string
	delay   time.Duration
}

func (p fakeJudgeProvider) Name() string { return "judge" }

func (p fakeJudgeProvider) Complete(ctx context.Context, req model.CompletionRequest) (model.CompletionResponse, error) {
	if p.delay > 0 {
		select {
		case <-time.After(p.delay):
		case <-ctx.Done():
			return model.CompletionResponse{}, ctx.Err()
		}
	}
	return model.CompletionResponse{Model: req.Model, Content: p.content}, nil
}

func (p fakeJudgeProvider) Stream(ctx context.Context, req model.CompletionRequest) (<-chan model.StreamEvent, error) {
	ch := make(chan model.StreamEvent)
	close(ch)
	return ch, nil
}

func TestExpandRetrievalQueryPreservesUserQuery(t *testing.T) {
	query := "What is the total storage capacity of Cluster Alpha?"
	got := expandRetrievalQuery("  "+query+"  ", nil)
	for _, want := range []string{"total", "storage", "capacity", "cluster", "alpha"} {
		if !strings.Contains(got, want) {
			t.Fatalf("expected query to preserve %q, got %q", want, got)
		}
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

func TestFallbackAnswerEvidenceRejectsEntityOnlyUnknownQuestion(t *testing.T) {
	analysis := analyzeQuestion("food in Nepal?", nil)
	results := []domain.SearchResult{
		{
			Chunk: domain.Chunk{
				Title: "Nepal / Ancient Nepal",
				Text:  "The oldest discovered archaeological evidence of human settlements in Nepal dates to around the same time.",
				Metadata: map[string]string{
					"section": "Ancient Nepal",
				},
			},
			Citation: domain.Citation{Title: "Nepal / Ancient Nepal"},
		},
	}
	if hasFallbackAnswerEvidence("food in Nepal?", analysis, results) {
		t.Fatal("expected entity-only retrieval to be rejected for unknown fallback")
	}
	results[0].Chunk.Text = "Food traditions in Nepal vary by region."
	if !hasFallbackAnswerEvidence("food in Nepal?", analysis, results) {
		t.Fatal("expected direct food evidence to be accepted")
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

func TestResolveResponseFormatInfersAndPrefersExplicit(t *testing.T) {
	inferred := resolveResponseFormat(model.ResponseFormat{}, "Answer as JSON with the key facts")
	if inferred.Format != model.FormatJSON {
		t.Fatalf("expected inferred json format, got %#v", inferred)
	}
	explicit := resolveResponseFormat(model.ResponseFormat{Format: model.FormatCSV, Intent: "export"}, "Answer as JSON")
	if explicit.Format != model.FormatCSV || explicit.Intent != "export" {
		t.Fatalf("expected explicit format to win, got %#v", explicit)
	}
	summary := resolveResponseFormat(model.ResponseFormat{}, "Summarize the document")
	if summary.Format != model.FormatSummary || summary.Intent != "summarize" {
		t.Fatalf("expected summary format and intent, got %#v", summary)
	}
}

func TestBuildGroundedPromptIncludesFormatInstructions(t *testing.T) {
	tests := []struct {
		name   string
		format string
		want   string
	}{
		{name: "json", format: model.FormatJSON, want: "Return valid JSON only"},
		{name: "csv", format: model.FormatCSV, want: "Return CSV text only with a header row"},
		{name: "table", format: model.FormatTable, want: "Return a markdown table"},
		{name: "bullets", format: model.FormatBullets, want: "Return a bullet list"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			prompt := buildGroundedPrompt(promptInput{
				Query:    "Capital of Nepal",
				Intent:   "factoid",
				MaxChars: 500,
				Format:   model.ResponseFormat{Format: tc.format},
				Results: []domain.SearchResult{{
					Score:    9.2,
					Chunk:    domain.Chunk{Text: "Kathmandu is the capital of Nepal.", Metadata: map[string]string{}},
					Citation: domain.Citation{SourceID: "wiki", Title: "Nepal / Capital", URI: "memory://nepal"},
				}},
			})
			for _, want := range []string{"Answer only from the provided context blocks.", "### OUTPUT FORMAT", tc.want} {
				if !strings.Contains(prompt, want) {
					t.Fatalf("expected prompt to contain %q, got:\n%s", want, prompt)
				}
			}
		})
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

func TestExpandAnswerQueryUsesOnlyAnswerAliasesAndStopwords(t *testing.T) {
	cfg := &config.Config{RAG: config.RAGConfig{
		QueryAliases:    map[string][]string{"county": {"country"}},
		AnswerAliases:   map[string][]string{"neighbor": {"border"}},
		AnswerStopwords: []string{"county", "country"},
	}}
	got := expandAnswerQuery("Is India a neighbor county of Nepal?", cfg)
	if strings.Contains(got, "county") || strings.Contains(got, "country") {
		t.Fatalf("expected answer stopwords removed, got %q", got)
	}
	if !strings.Contains(got, "neighbor") || !strings.Contains(got, "border") {
		t.Fatalf("expected answer aliases only, got %q", got)
	}
}

func TestAnalyzeQuestionInfersValueListWithoutConfigVocabulary(t *testing.T) {
	analysis := analyzeQuestion("In which directions India borders with Nepal?", &config.Config{})
	if analysis.AnswerType != "value_list" {
		t.Fatalf("expected value_list answer type, got %q", analysis.AnswerType)
	}
	if len(analysis.SubjectEntities) != 1 || analysis.SubjectEntities[0] != "India" {
		t.Fatalf("expected India subject entity, got %#v", analysis.SubjectEntities)
	}
	if len(analysis.TargetEntities) != 1 || analysis.TargetEntities[0] != "Nepal" {
		t.Fatalf("expected Nepal target entity, got %#v", analysis.TargetEntities)
	}
	if analysis.RelationSurface != "borders" {
		t.Fatalf("expected relation from question, got %q", analysis.RelationSurface)
	}
}

func TestAnalyzeQuestionInfersDescriptiveSubjectAndAttribute(t *testing.T) {
	analysis := analyzeQuestion("Describe flag of Nepal", &config.Config{})
	if analysis.AnswerType != "descriptive" {
		t.Fatalf("expected descriptive answer type, got %q", analysis.AnswerType)
	}
	if len(analysis.SubjectEntities) != 1 || analysis.SubjectEntities[0] != "Nepal" {
		t.Fatalf("expected Nepal subject, got %#v", analysis.SubjectEntities)
	}
	if len(analysis.TargetEntities) != 1 || analysis.TargetEntities[0] != "flag" {
		t.Fatalf("expected flag attribute, got %#v", analysis.TargetEntities)
	}
}

func TestDescriptiveAnswerUsesBodyEvidenceNotInfoboxResidue(t *testing.T) {
	query := "Describe flag of Nepal"
	analysis := analyzeQuestion(query, &config.Config{})
	results := []domain.SearchResult{
		searchResultForTest("bad", "https://en.wikipedia.org/wiki/Nepal / Flag", "Emblem Motto: Janani Janmabhumishcha Swargadapi Gariyasi Mother and Motherland are Greater Than Heaven. Anthem: Sayaun Thunga Phulka Hundreds of Flowers."),
		searchResultForTest("right", "https://en.wikipedia.org/wiki/Nepal / Flag", "The national flag of Nepal is the world's only non-quadrilateral national flag. It is a simplified combination of two single pennons."),
		searchResultForTest("noise", "https://en.wikipedia.org/wiki/Nepal / Sport Volleyball", "The emblem of Nepal depicts the snowy Himalayas with the national flag at the crest."),
	}
	service := &Service{cfg: &config.Config{}}
	answer, selected, _, ok := service.answerExtractiveFromEvidenceLoop(context.Background(), ChatRequest{}, query, analysis, results)
	if !ok {
		t.Fatal("expected descriptive answer")
	}
	if !strings.Contains(answer, "world's only non-quadrilateral national flag") {
		t.Fatalf("expected flag description, got %q", answer)
	}
	for _, disallowed := range []string{"Motto", "Anthem", "Emblem"} {
		if strings.Contains(answer, disallowed) {
			t.Fatalf("answer included infobox residue %q: %q", disallowed, answer)
		}
	}
	if len(selected) == 0 || selected[0].result.Chunk.ID != "right" {
		t.Fatalf("expected right evidence selected, got %#v", selected)
	}
	citations := citationsForEvidence(query, selected)
	if len(citations) != 1 || citations[0].ChunkID != "right" {
		t.Fatalf("expected only selected citation, got %#v", citations)
	}
}

func TestValueListAnswerUsesSelectedSentenceEvidence(t *testing.T) {
	query := "In which directions India borders with Nepal?"
	analysis := analyzeQuestion(query, &config.Config{})
	results := []domain.SearchResult{
		searchResultForTest("wrong", "Nepal / Foreign relations", "Nepal pursues a policy of balanced relations with India and China. Nepal and India share an open border with free movement of people."),
		searchResultForTest("right", "Nepal / Geography", "It borders the Tibet Autonomous Region of China to the north, and India to the south, east, and west."),
	}
	selected, ok := selectEvidenceCandidates(analysis, results, nil)
	if !ok {
		t.Fatal("expected selected value evidence")
	}
	answer, ok := composeTypedAnswer(analysis, selected)
	if !ok {
		t.Fatal("expected composed value answer")
	}
	if answer != "India borders Nepal to the south, east, and west." {
		t.Fatalf("unexpected answer %q", answer)
	}
	if selected.result.Chunk.ID != "right" {
		t.Fatalf("expected geography citation, got %q", selected.result.Chunk.ID)
	}
	if strings.Contains(selected.text, "open border") {
		t.Fatalf("selected unrelated open-border sentence: %q", selected.text)
	}
}

func TestBooleanAnswerRejectsLooseTokenOverlap(t *testing.T) {
	query := "Has India north border with Nepal?"
	analysis := analyzeQuestion(query, &config.Config{})
	if analysis.AnswerType != "boolean" {
		t.Fatalf("expected boolean answer type, got %q", analysis.AnswerType)
	}
	if analysis.RelationSurface != "border" {
		t.Fatalf("expected relation from question, got %q", analysis.RelationSurface)
	}
	if len(analysis.Constraints) != 1 || analysis.Constraints[0] != "north" {
		t.Fatalf("expected north constraint, got %#v", analysis.Constraints)
	}
	results := []domain.SearchResult{
		searchResultForTest("wrong", "Nepal / Medieval Nepal", "The language became the lingua franca of Nepal as well as much of North-east India."),
		searchResultForTest("right", "Nepal / Geography", "It borders the Tibet Autonomous Region of China to the north, and India to the south, east, and west."),
	}
	selected, ok := selectEvidenceCandidates(analysis, results, nil)
	if !ok {
		t.Fatal("expected selected boolean evidence")
	}
	answer, ok := composeTypedAnswer(analysis, selected)
	if !ok {
		t.Fatal("expected composed boolean answer")
	}
	if !strings.HasPrefix(answer, "No. ") {
		t.Fatalf("expected no answer, got %q", answer)
	}
	if selected.result.Chunk.ID != "right" {
		t.Fatalf("expected geography evidence, got %q", selected.result.Chunk.ID)
	}
}

func TestJudgeExtractiveAnswerAcceptsYesNoAndInsufficient(t *testing.T) {
	completion := model.CompletionRequest{
		Model:       "extractive",
		AnswerQuery: "india neighbor nepal border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Relations\nSection: Relations\nURL: memory://nepal\nScore: 10\nNepal and India share an open border with free movement of people.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	}
	for _, tc := range []struct {
		name string
		raw  string
		want string
	}{
		{name: "yes", raw: `{"label":"yes","evidence_index":0}`, want: "Yes. Nepal and India share an open border"},
		{name: "no", raw: `{"label":"no","evidence_index":0}`, want: "No. Nepal and India share an open border"},
		{name: "insufficient", raw: `{"label":"insufficient","evidence_index":0}`, want: notFoundAnswer},
	} {
		t.Run(tc.name, func(t *testing.T) {
			service := judgeTestService(tc.raw, 0)
			got, ok := service.judgeExtractiveAnswer(context.Background(), "Is India a neighbor county of Nepal?", completion)
			if !ok || !strings.Contains(got, tc.want) {
				t.Fatalf("expected %q ok, got ok=%v answer=%q", tc.want, ok, got)
			}
		})
	}
}

func TestJudgeExtractiveAnswerIgnoresMalformedJSON(t *testing.T) {
	service := judgeTestService(`not json`, 0)
	got, ok := service.judgeExtractiveAnswer(context.Background(), "Is India a neighbor county of Nepal?", model.CompletionRequest{
		Model:       "extractive",
		AnswerQuery: "india neighbor nepal border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Relations\nNepal and India share an open border.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	})
	if ok || got != "" {
		t.Fatalf("expected malformed judge response ignored, got ok=%v answer=%q", ok, got)
	}
}

func TestJudgeExtractiveAnswerTimesOutAndFallsBack(t *testing.T) {
	service := judgeTestService(`{"label":"yes","evidence_index":0}`, 20*time.Millisecond)
	got, ok := service.judgeExtractiveAnswer(context.Background(), "Is India a neighbor county of Nepal?", model.CompletionRequest{
		Model:       "extractive",
		AnswerQuery: "india neighbor nepal border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Relations\nNepal and India share an open border.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	})
	if ok || got != "" {
		t.Fatalf("expected judge timeout fallback, got ok=%v answer=%q", ok, got)
	}
}

func judgeTestService(content string, delay time.Duration) *Service {
	registry := model.NewRegistry()
	registry.Register(fakeJudgeProvider{content: content, delay: delay})
	engine := inference.NewEngine(config.InferenceConfig{
		DefaultProvider:     "judge",
		MaxConcurrent:       1,
		QueueTimeout:        time.Second,
		RequestTimeout:      5 * time.Millisecond,
		DefaultMaxTokens:    64,
		MaxPromptCharacters: 4096,
	}, registry)
	return &Service{
		inference: engine,
		cfg: &config.Config{RAG: config.RAGConfig{
			AnswerJudgeProvider: "judge",
			AnswerJudgeMode:     "always",
		}},
	}
}

func searchResultForTest(id, title, text string) domain.SearchResult {
	return domain.SearchResult{
		Chunk: domain.Chunk{
			ID:    id,
			Title: title,
			Text:  text,
		},
		Document: domain.Document{
			ID:       "doc-" + id,
			Title:    title,
			URI:      "memory://nepal",
			SourceID: "wiki",
		},
		Citation: domain.Citation{
			ChunkID:  id,
			Title:    title,
			SourceID: "wiki",
			URI:      "memory://nepal",
		},
	}
}
