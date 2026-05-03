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
}

func (s *Service) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	completion, citations, userQuery, err := s.prepareCompletion(ctx, req)
	if err != nil {
		return ChatResponse{}, err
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
	return ChatResponse{Model: resp.Model, Content: resp.Content, Citations: filterCitations(userQuery, resp.Content, citations), Tools: toolResults}, nil
}

func (s *Service) StreamChat(ctx context.Context, req ChatRequest) (<-chan model.StreamEvent, []domain.Citation, error) {
	completion, citations, _, err := s.prepareCompletion(ctx, req)
	if err != nil {
		return nil, nil, err
	}
	completion.Stream = true
	events, err := s.inference.Stream(ctx, completion)
	return events, citations, err
}

func (s *Service) prepareCompletion(ctx context.Context, req ChatRequest) (model.CompletionRequest, []domain.Citation, string, error) {
	userQuery := latestUser(req.Messages)
	query := expandRetrievalQuery(userQuery, s.cfg)
	results, err := s.index.Search(ctx, query, 10, req.APIKeyACL)
	if err != nil {
		return model.CompletionRequest{}, nil, "", err
	}
	contextText := buildContext(results)
	systemContent := contextText
	if s.cfg != nil && strings.TrimSpace(s.cfg.Prompts.ContextHeader) != "" {
		systemContent = strings.TrimSpace(s.cfg.Prompts.ContextHeader) + "\n\n" + contextText
	}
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
	return model.CompletionRequest{
		Model:    req.Model,
		Query:    query,
		Messages: all,
		System:   promptSystem(s.cfg),
	}, citations, userQuery, nil
}

func promptSystem(cfg *config.Config) string {
	if cfg == nil {
		return ""
	}
	return strings.TrimSpace(cfg.Prompts.System)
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
	query = strings.TrimSpace(query)
	if query == "" || cfg == nil || (len(cfg.RAG.QueryAliases) == 0 && len(cfg.RAG.QueryStopwords) == 0) {
		return query
	}
	stopwords := configuredStopwords(cfg)
	seenTerms := map[string]bool{}
	var orderedTerms []string
	for _, token := range lexicalTokens(query) {
		if seenTerms[token] {
			continue
		}
		seenTerms[token] = true
		orderedTerms = append(orderedTerms, token)
	}
	var baseTerms []string
	for _, token := range orderedTerms {
		if !stopwords[token] {
			baseTerms = append(baseTerms, token)
		}
	}
	var expanded []string
	seenExpanded := map[string]bool{}
	for _, token := range orderedTerms {
		for _, alias := range cfg.RAG.QueryAliases[token] {
			alias = strings.TrimSpace(alias)
			if alias == "" || seenExpanded[alias] {
				continue
			}
			seenExpanded[alias] = true
			expanded = append(expanded, alias)
		}
	}
	if len(expanded) == 0 {
		if len(baseTerms) == 0 {
			return query
		}
		return strings.Join(baseTerms, " ")
	}
	if len(baseTerms) == 0 {
		return strings.Join(expanded, " ")
	}
	return strings.Join(baseTerms, " ") + " " + strings.Join(expanded, " ")
}

func configuredStopwords(cfg *config.Config) map[string]bool {
	stopwords := map[string]bool{}
	if cfg == nil {
		return stopwords
	}
	for _, word := range cfg.RAG.QueryStopwords {
		for _, token := range lexicalTokens(word) {
			stopwords[token] = true
		}
	}
	return stopwords
}

func buildContext(results []domain.SearchResult) string {
	var b strings.Builder
	for _, result := range results {
		fmt.Fprintf(&b, "[%s] %s\n%s\n\n", result.Citation.SourceID, result.Citation.Title, result.Chunk.Text)
	}
	return b.String()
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
	answerHits := 0
	for _, term := range answerTerms {
		if strings.Contains(haystack, strings.ToLower(term)) {
			answerHits++
		}
	}
	queryHits := 0
	for _, term := range queryTerms {
		if strings.Contains(haystack, strings.ToLower(term)) {
			queryHits++
		}
	}
	if answerHits == 0 || (queryHits == 0 && len(queryTerms) > 0) {
		return 0
	}
	return answerHits*3 + queryHits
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
			if len([]rune(token)) < 4 || seen[token] {
				continue
			}
			seen[token] = true
			out = append(out, token)
		}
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
