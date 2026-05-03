package session

import (
	"context"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/inference"
	"github.com/oarkflow/gpt/internal/model"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/storage"
	"github.com/oarkflow/gpt/internal/tools"
)

type Store struct {
	meta *storage.SQLiteStore
}

func NewStore(meta *storage.SQLiteStore) *Store {
	return &Store{meta: meta}
}

func (s *Store) Load(ctx context.Context, id string) (domain.Session, error) {
	return s.meta.LoadSession(ctx, id)
}

func (s *Store) Save(ctx context.Context, sess domain.Session) error {
	return s.meta.SaveSession(ctx, sess)
}

type Options struct {
	Inference *inference.Engine
	Index     *rag.Index
	Sessions  *Store
	Tools     *tools.Registry
	Logger    *slog.Logger
	Config    *config.Config
}

type Service struct {
	inference *inference.Engine
	index     *rag.Index
	sessions  *Store
	tools     *tools.Registry
	logger    *slog.Logger
	cfg       *config.Config
}

func NewService(opts Options) *Service {
	return &Service{
		inference: opts.Inference,
		index:     opts.Index,
		sessions:  opts.Sessions,
		tools:     opts.Tools,
		logger:    opts.Logger,
		cfg:       opts.Config,
	}
}

type ChatRequest struct {
	SessionID string
	Model     string
	Messages  []domain.Message
	APIKeyACL []string
}

type ChatResponse struct {
	Model     string              `json:"model"`
	Content   string              `json:"content"`
	Citations []domain.Citation   `json:"citations"`
	Tools     []domain.ToolResult `json:"tools,omitempty"`
	Usage     Usage               `json:"usage"`
}

type Usage struct {
	InputTokens         int      `json:"input_tokens"`
	ContextTokens       int      `json:"context_tokens"`
	OutputTokens        int      `json:"output_tokens"`
	TotalTokens         int      `json:"total_tokens"`
	RetrievedChunks     int      `json:"retrieved_chunks"`
	RetrievedSources    []string `json:"retrieved_sources"`
	RetrievalQuery      string   `json:"retrieval_query"`
	RetrievalQueryCount int      `json:"retrieval_query_count"`
	RetrievalConfidence float64  `json:"retrieval_confidence"`
	LowConfidence       bool     `json:"low_confidence"`
	Intent              string   `json:"intent"`
}

const notFoundAnswer = "This information was not found in the ingested data."

func (s *Service) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	completion, citations, userQuery, usage, err := s.prepareCompletion(ctx, req)
	if err != nil {
		return ChatResponse{}, err
	}
	if usage.RetrievedChunks == 0 {
		usage.OutputTokens = estimateTokens(notFoundAnswer)
		usage.TotalTokens = usage.InputTokens + usage.ContextTokens + usage.OutputTokens
		return ChatResponse{Model: choose(req.Model, "extractive"), Content: notFoundAnswer, Usage: usage}, nil
	}
	resp, err := s.inference.Complete(ctx, completion)
	if err != nil {
		return ChatResponse{}, err
	}
	toolCalls := append([]domain.ToolCall{}, resp.ToolCalls...)
	toolCalls = append(toolCalls, tools.ExtractToolCalls(resp.Content)...)
	var toolResults []domain.ToolResult
	if len(toolCalls) > 0 {
		for _, call := range toolCalls {
			result, err := s.tools.Execute(ctx, call)
			if err != nil {
				result.IsError = true
				result.Output = err.Error()
			}
			toolResults = append(toolResults, result)
		}
	}
	sessionID := req.SessionID
	if sessionID == "" {
		sessionID = fmt.Sprintf("sess_%d", time.Now().UnixNano())
	}
	sess := domain.Session{
		ID:        sessionID,
		Messages:  append(req.Messages, domain.Message{Role: "assistant", Content: resp.Content, Time: time.Now().UTC()}),
		UpdatedAt: time.Now().UTC(),
	}
	_ = s.sessions.Save(ctx, sess)
	usage.OutputTokens = estimateTokens(resp.Content)
	usage.TotalTokens = usage.InputTokens + usage.ContextTokens + usage.OutputTokens
	outputCitations := citations
	if req.Model != "extractive" {
		outputCitations = filterCitations(userQuery, resp.Content, citations)
	}
	return ChatResponse{Model: resp.Model, Content: resp.Content, Citations: outputCitations, Tools: toolResults, Usage: usage}, nil
}

func (s *Service) StreamChat(ctx context.Context, req ChatRequest) (<-chan model.StreamEvent, []domain.Citation, error) {
	completion, citations, _, usage, err := s.prepareCompletion(ctx, req)
	if err != nil {
		return nil, nil, err
	}
	if usage.RetrievedChunks == 0 {
		ch := make(chan model.StreamEvent, 2)
		go func() {
			defer close(ch)
			ch <- model.StreamEvent{Delta: notFoundAnswer}
			ch <- model.StreamEvent{Done: true}
		}()
		return ch, nil, nil
	}
	completion.Stream = true
	events, err := s.inference.Stream(ctx, completion)
	return events, citations, err
}

func (s *Service) prepareCompletion(ctx context.Context, req ChatRequest) (model.CompletionRequest, []domain.Citation, string, Usage, error) {
	userQuery := latestUser(req.Messages)
	query := expandRetrievalQuery(userQuery, s.cfg)
	queries := expandedRetrievalQueries(userQuery, s.cfg)
	intent, limit := retrievalIntentAndLimit(userQuery, s.cfg)
	results, err := s.index.SearchMulti(ctx, queries, limit, req.APIKeyACL)
	if err != nil {
		return model.CompletionRequest{}, nil, "", Usage{}, err
	}
	confidence := retrievalConfidence(results)
	lowConfidence := len(results) > 0 && confidence < lowConfidenceThreshold(s.cfg)
	contextText := buildGroundedPrompt(promptInput{
		Query:         userQuery,
		Results:       results,
		Intent:        intent,
		LowConfidence: lowConfidence,
		MaxChars:      maxContextChars(s.cfg),
	})
	systemContent := contextText
	all := append([]domain.Message{}, req.Messages...)
	all = append([]domain.Message{{
		Role:    "system",
		Content: systemContent,
		Time:    time.Now().UTC(),
	}}, all...)
	citations := make([]domain.Citation, 0, len(results))
	for _, result := range results {
		citations = append(citations, result.Citation)
	}
	usage := Usage{
		InputTokens:         estimateMessageTokens(req.Messages),
		ContextTokens:       estimateContextTokens(results, maxContextChars(s.cfg)),
		RetrievedChunks:     len(results),
		RetrievedSources:    retrievedSources(results),
		RetrievalQuery:      query,
		RetrievalQueryCount: len(queries),
		RetrievalConfidence: confidence,
		LowConfidence:       lowConfidence,
		Intent:              string(intent),
	}
	return model.CompletionRequest{
		Model:    req.Model,
		Query:    query,
		Messages: all,
		System:   strictSystemPrompt(s.cfg),
	}, citations, userQuery, usage, nil
}

func latestUser(messages []domain.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			return messages[i].Content
		}
	}
	return ""
}

func expandRetrievalQuery(query string, cfg *config.Config) string {
	return strings.Join(expandedRetrievalQueries(query, cfg), " ")
}

func expandedRetrievalQueries(query string, cfg *config.Config) []string {
	query = strings.TrimSpace(query)
	if query == "" || cfg == nil || (len(cfg.RAG.QueryAliases) == 0 && len(cfg.RAG.QueryStopwords) == 0) {
		return []string{query}
	}
	return rag.NewSynonymGraph(cfg.RAG.QueryAliases, cfg.RAG.QueryStopwords).ExpandQueries(query)
}

type promptInput struct {
	Query         string
	Results       []domain.SearchResult
	Intent        string
	LowConfidence bool
	MaxChars      int
}

func retrievalIntentAndLimit(query string, cfg *config.Config) (string, int) {
	fallback := 8
	if cfg != nil && cfg.RAG.TopK > 0 {
		fallback = cfg.RAG.TopK
	}
	if cfg == nil || len(cfg.RAG.IntentRules) == 0 {
		return "unknown", fallback
	}
	normalized := " " + strings.ToLower(strings.Join(strings.Fields(query), " ")) + " "
	for name, rule := range cfg.RAG.IntentRules {
		if intentRuleMatches(normalized, rule) {
			if rule.TopK > 0 {
				return name, rule.TopK
			}
			return name, fallback
		}
	}
	return "unknown", fallback
}

func intentRuleMatches(normalizedQuery string, rule config.IntentRule) bool {
	trimmed := strings.TrimSpace(normalizedQuery)
	for _, prefix := range rule.Prefixes {
		prefix = strings.ToLower(strings.Join(strings.Fields(prefix), " "))
		if prefix != "" && strings.HasPrefix(trimmed, prefix) {
			return true
		}
	}
	for _, term := range rule.Contains {
		term = strings.ToLower(strings.Join(strings.Fields(term), " "))
		if term != "" && strings.Contains(normalizedQuery, " "+term+" ") {
			return true
		}
	}
	return false
}

func buildGroundedPrompt(input promptInput) string {
	var b strings.Builder
	b.WriteString(strictSystemPrompt(nil))
	if input.LowConfidence {
		b.WriteString("\n- Retrieval confidence is low. If the evidence does not directly answer the question, say \"")
		b.WriteString(notFoundAnswer)
		b.WriteString("\".")
	}
	fmt.Fprintf(&b, "\n\n### RETRIEVAL\nIntent: %s\nSelected chunks: %d\n\n### CONTEXT BLOCKS\n", input.Intent, len(input.Results))
	remaining := input.MaxChars
	if remaining <= 0 {
		remaining = 8000
	}
	for _, result := range input.Results {
		section := result.Chunk.Section
		if section == "" {
			section = result.Chunk.Metadata["section"]
		}
		ingestedAt := result.Chunk.Metadata["ingested_at"]
		block := fmt.Sprintf("[%s] %s\nSection: %s\nURL: %s\nIngestedAt: %s\nScore: %.4f\n%s\n\n",
			result.Citation.SourceID,
			result.Citation.Title,
			choose(section, "unknown"),
			result.Citation.URI,
			choose(ingestedAt, "unknown"),
			result.Score,
			result.Chunk.Text,
		)
		if remaining <= 0 {
			break
		}
		if len(block) > remaining {
			block = compact(block, remaining)
		}
		b.WriteString(block)
		remaining -= len(block)
	}
	fmt.Fprintf(&b, "### USER QUESTION\n%s\n\n### ANSWER\n", strings.TrimSpace(input.Query))
	return b.String()
}

func strictSystemPrompt(cfg *config.Config) string {
	var b strings.Builder
	custom := ""
	if cfg != nil {
		custom = strings.TrimSpace(cfg.Prompts.System)
	}
	if custom != "" {
		b.WriteString(custom)
		b.WriteString("\n\n")
	}
	b.WriteString("You are a precise context-grounded question-answering assistant.\n")
	b.WriteString("- Answer only from the provided context blocks.\n")
	b.WriteString("- Do not use outside knowledge and do not infer facts not present in context.\n")
	b.WriteString("- If the answer is not directly supported by context, say \"")
	b.WriteString(notFoundAnswer)
	b.WriteString("\".\n")
	b.WriteString("- Keep the answer concise and cite the source or section used when helpful.\n")
	b.WriteString("- If context blocks conflict, mention the discrepancy instead of choosing silently.")
	return b.String()
}

func retrievalConfidence(results []domain.SearchResult) float64 {
	if len(results) == 0 {
		return 0
	}
	return results[0].Score
}

func lowConfidenceThreshold(cfg *config.Config) float64 {
	if cfg != nil && cfg.RAG.LowConfidenceThreshold > 0 {
		return cfg.RAG.LowConfidenceThreshold
	}
	return 1.2
}

func maxContextChars(cfg *config.Config) int {
	if cfg != nil && cfg.RAG.MaxContextChars > 0 {
		return cfg.RAG.MaxContextChars
	}
	return 8000
}

func estimateContextTokens(results []domain.SearchResult, maxChars int) int {
	if len(results) == 0 {
		return 0
	}
	remaining := maxChars
	if remaining <= 0 {
		remaining = 8000
	}
	total := 0
	for _, result := range results {
		text := strings.Join(strings.Fields(result.Chunk.Text), " ")
		if text == "" {
			continue
		}
		if len(text) > remaining {
			text = compact(text, remaining)
		}
		total += estimateTokens(text)
		remaining -= len(text)
		if remaining <= 0 {
			break
		}
	}
	return total
}

func retrievedSources(results []domain.SearchResult) []string {
	seen := map[string]bool{}
	var sources []string
	for _, result := range results {
		source := strings.TrimSpace(result.Citation.SourceID)
		if source == "" || seen[source] {
			continue
		}
		seen[source] = true
		sources = append(sources, source)
	}
	sort.Strings(sources)
	return sources
}

func estimateMessageTokens(messages []domain.Message) int {
	total := 0
	for _, msg := range messages {
		total += estimateTokens(msg.Role)
		total += estimateTokens(msg.Content)
	}
	return total
}

func estimateTokens(text string) int {
	text = strings.TrimSpace(text)
	if text == "" {
		return 0
	}
	words := len(strings.Fields(text))
	chars := len([]rune(text))
	byChars := (chars + 3) / 4
	if byChars > words {
		return byChars
	}
	return words
}

func filterCitations(query, answer string, citations []domain.Citation) []domain.Citation {
	if len(citations) <= 1 {
		return citations
	}
	answerTerms := lexicalTokens(answer)
	queryTerms := lexicalTokens(query)
	var scored []scoredCitation
	for _, citation := range citations {
		haystack := strings.ToLower(citation.Title + " " + citation.Snippet)
		score := citationScore(haystack, answerTerms, queryTerms)
		if score > 0 {
			scored = append(scored, scoredCitation{
				citation: refineCitation(answerTerms, queryTerms, citation),
				score:    score,
			})
		}
	}
	if len(scored) == 0 {
		return citations[:1]
	}
	sort.SliceStable(scored, func(i, j int) bool {
		return scored[i].score > scored[j].score
	})
	limit := citationLimit(citations)
	if len(scored) < limit {
		limit = len(scored)
	}
	filtered := make([]domain.Citation, 0, limit)
	for i := 0; i < limit; i++ {
		filtered = append(filtered, scored[i].citation)
	}
	return filtered
}

type scoredCitation struct {
	citation domain.Citation
	score    int
}

func citationLimit(citations []domain.Citation) int {
	if len(citations) < 3 {
		return len(citations)
	}
	return 3
}

func refineCitation(answerTerms, queryTerms []string, citation domain.Citation) domain.Citation {
	citation.Snippet = focusedSnippet(citation.Snippet, append(answerTerms, queryTerms...))
	return citation
}

func citationScore(haystack string, answerTerms, queryTerms []string) int {
	haystackTerms := lexicalTokenSet(haystack)
	if hasNumericTerms(answerTerms) && !hasAnyNumericOverlap(answerTerms, haystackTerms) {
		return 0
	}
	answerHits := 0
	for _, term := range answerTerms {
		if haystackTerms[strings.ToLower(term)] {
			answerHits++
		}
	}
	queryHits := 0
	for _, term := range queryTerms {
		if haystackTerms[strings.ToLower(term)] {
			queryHits++
		}
	}
	if answerHits == 0 || (queryHits == 0 && len(queryTerms) > 0 && answerHits < 2) {
		return 0
	}
	return answerHits*3 + queryHits
}

func hasNumericTerms(terms []string) bool {
	for _, term := range terms {
		if isNumericToken(term) {
			return true
		}
	}
	return false
}

func hasAnyNumericOverlap(terms []string, haystack map[string]bool) bool {
	for _, term := range terms {
		if isNumericToken(term) && haystack[term] {
			return true
		}
	}
	return false
}

func focusedSnippet(snippet string, terms []string) string {
	snippet = strings.Join(strings.Fields(snippet), " ")
	if snippet == "" {
		return ""
	}
	lower := strings.ToLower(snippet)
	best := -1
	for _, term := range terms {
		if len(term) < 3 {
			continue
		}
		idx := strings.Index(lower, strings.ToLower(term))
		if idx >= 0 && (best < 0 || idx < best) {
			best = idx
		}
	}
	if best < 0 {
		return compact(snippet, 220)
	}
	start := best - 80
	if start < 0 {
		start = 0
	}
	end := best + 180
	if end > len(snippet) {
		end = len(snippet)
	}
	return compact(strings.TrimSpace(snippet[start:end]), 260)
}

func queryKeywords(input string) []string {
	return lexicalTokens(input)
}

func lexicalTokens(input string) []string {
	fields := strings.FieldsFunc(strings.ToLower(input), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
	seen := map[string]bool{}
	var out []string
	for _, field := range fields {
		for _, token := range lexicalVariants(field) {
			if (len([]rune(token)) < 4 && !isNumericToken(token)) || seen[token] {
				continue
			}
			seen[token] = true
			out = append(out, token)
		}
	}
	return out
}

func isNumericToken(token string) bool {
	if token == "" {
		return false
	}
	for _, r := range token {
		if !unicode.IsNumber(r) {
			return false
		}
	}
	return true
}

func lexicalTokenSet(input string) map[string]bool {
	out := map[string]bool{}
	for _, token := range lexicalTokens(input) {
		out[token] = true
	}
	return out
}

func lexicalVariants(token string) []string {
	token = strings.Trim(token, `"'’“”‘’[]{}<>/\\|*_+=~`)
	if len([]rune(token)) < 3 {
		return nil
	}
	var out []string
	add := func(value string) {
		if len([]rune(value)) >= 3 {
			out = append(out, value)
		}
	}
	add(token)
	for _, suffix := range []string{"ization", "ations", "ation", "ments", "ment", "ingly", "edly", "ing", "ers", "ors", "ies", "ied", "ed", "er", "or", "es", "s"} {
		if !strings.HasSuffix(token, suffix) {
			continue
		}
		stem := strings.TrimSuffix(token, suffix)
		if suffix == "ies" || suffix == "ied" {
			stem += "y"
		}
		if (suffix == "s" || suffix == "es") && len([]rune(stem)) <= 4 {
			continue
		}
		add(stem)
	}
	return out
}

func compact(text string, max int) string {
	text = strings.Join(strings.Fields(text), " ")
	if len(text) <= max {
		return text
	}
	return strings.TrimSpace(text[:max]) + "..."
}

func choose(primary, fallback string) string {
	if primary != "" {
		return primary
	}
	return fallback
}
