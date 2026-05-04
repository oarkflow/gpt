package session

import (
	"context"
	"encoding/json"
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
	SessionID  string
	Model      string
	Messages   []domain.Message
	APIKeyACL  []string
	DatasetIDs []string
	SourceIDs  []string
	Format     model.ResponseFormat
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
	AnswerQuery         string   `json:"answer_query,omitempty"`
	RetrievalConfidence float64  `json:"retrieval_confidence"`
	LowConfidence       bool     `json:"low_confidence"`
	Intent              string   `json:"intent"`
	AnswerType          string   `json:"answer_type,omitempty"`
	EvidenceLoopCount   int      `json:"evidence_loop_count,omitempty"`
	SelectedEvidence    int      `json:"selected_evidence_count,omitempty"`
	JudgeUsed           bool     `json:"judge_used,omitempty"`
	AnswerConfidence    float64  `json:"answer_confidence,omitempty"`
	ResponseFormat      string   `json:"response_format,omitempty"`
	ResponseIntent      string   `json:"response_intent,omitempty"`
}

const notFoundAnswer = "This information was not found in the ingested data."

func (s *Service) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	completion, _, results, userQuery, usage, err := s.prepareCompletion(ctx, req)
	if err != nil {
		return ChatResponse{}, err
	}
	if usage.RetrievedChunks == 0 {
		usage.OutputTokens = estimateTokens(notFoundAnswer)
		usage.TotalTokens = usage.InputTokens + usage.ContextTokens + usage.OutputTokens
		return ChatResponse{Model: choose(req.Model, "extractive"), Content: notFoundAnswer, Usage: usage}, nil
	}
	analysis := analyzeQuestion(userQuery, s.cfg)
	usage.AnswerType = analysis.AnswerType
	if choose(completion.Model, "extractive") == "extractive" {
		if answer, selected, evidenceUsage, ok := s.answerExtractiveFromEvidenceLoop(ctx, req, userQuery, analysis, results); ok {
			answer = model.FormatAnswer(answer, completion.Format)
			usage.EvidenceLoopCount = evidenceUsage.loopCount
			usage.SelectedEvidence = len(selected)
			usage.AnswerConfidence = evidenceUsage.confidence
			usage.OutputTokens = estimateTokens(answer)
			usage.TotalTokens = usage.InputTokens + usage.ContextTokens + usage.OutputTokens
			if err := s.saveAssistantMessage(ctx, req, answer); err != nil {
				return ChatResponse{}, err
			}
			citations := citationsForEvidence(userQuery, selected)
			return ChatResponse{Model: choose(req.Model, "extractive"), Content: answer, Citations: citations, Usage: usage}, nil
		}
		if !hasFallbackAnswerEvidence(userQuery, analysis, results) {
			usage.OutputTokens = estimateTokens(notFoundAnswer)
			usage.TotalTokens = usage.InputTokens + usage.ContextTokens + usage.OutputTokens
			if err := s.saveAssistantMessage(ctx, req, notFoundAnswer); err != nil {
				return ChatResponse{}, err
			}
			return ChatResponse{Model: choose(req.Model, "extractive"), Content: notFoundAnswer, Usage: usage}, nil
		}
	}
	resp, err := s.inference.Complete(ctx, completion)
	if err != nil {
		return ChatResponse{}, err
	}
	if shouldUseJudge(s.cfg, completion, resp.Content) {
		if judged, ok := s.judgeExtractiveAnswer(ctx, userQuery, completion); ok {
			resp.Content = judged
		}
	}
	if completion.Format.Format == model.FormatJSON {
		resp.Content = model.EnsureJSONContent(resp.Content)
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
	_ = s.saveAssistantMessage(ctx, req, resp.Content)
	usage.OutputTokens = estimateTokens(resp.Content)
	usage.TotalTokens = usage.InputTokens + usage.ContextTokens + usage.OutputTokens
	outputCitations := filterResultCitations(userQuery, resp.Content, results)
	return ChatResponse{Model: resp.Model, Content: resp.Content, Citations: outputCitations, Tools: toolResults, Usage: usage}, nil
}

func (s *Service) saveAssistantMessage(ctx context.Context, req ChatRequest, answer string) error {
	if s.sessions == nil {
		return nil
	}
	sessionID := req.SessionID
	if sessionID == "" {
		sessionID = fmt.Sprintf("sess_%d", time.Now().UnixNano())
	}
	sess := domain.Session{
		ID:        sessionID,
		Messages:  append(req.Messages, domain.Message{Role: "assistant", Content: answer, Time: time.Now().UTC()}),
		UpdatedAt: time.Now().UTC(),
	}
	return s.sessions.Save(ctx, sess)
}

func (s *Service) StreamChat(ctx context.Context, req ChatRequest) (<-chan model.StreamEvent, []domain.Citation, error) {
	completion, citations, _, _, usage, err := s.prepareCompletion(ctx, req)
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

func (s *Service) prepareCompletion(ctx context.Context, req ChatRequest) (model.CompletionRequest, []domain.Citation, []domain.SearchResult, string, Usage, error) {
	userQuery := latestUser(req.Messages)
	responseFormat := resolveResponseFormat(req.Format, userQuery)
	query := expandRetrievalQuery(userQuery, s.cfg)
	queries := expandedRetrievalQueries(userQuery, s.cfg)
	answerQuery := expandAnswerQuery(userQuery, s.cfg)
	intent, limit := retrievalIntentAndLimit(userQuery, s.cfg)
	results, err := s.index.SearchMultiWithFilter(ctx, queries, limit, rag.SearchFilter{ACL: req.APIKeyACL, DatasetIDs: req.DatasetIDs, SourceIDs: req.SourceIDs})
	if err != nil {
		return model.CompletionRequest{}, nil, nil, "", Usage{}, err
	}
	confidence := retrievalConfidence(results)
	lowConfidence := len(results) > 0 && confidence < lowConfidenceThreshold(s.cfg)
	contextText := buildGroundedPrompt(promptInput{
		Query:         userQuery,
		AnswerQuery:   answerQuery,
		Results:       results,
		Intent:        intent,
		LowConfidence: lowConfidence,
		MaxChars:      maxContextChars(s.cfg),
		Format:        responseFormat,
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
		AnswerQuery:         answerQuery,
		RetrievalConfidence: confidence,
		LowConfidence:       lowConfidence,
		Intent:              string(intent),
		ResponseFormat:      responseFormat.Format,
		ResponseIntent:      responseFormat.Intent,
	}
	return model.CompletionRequest{
		Model:       req.Model,
		Query:       query,
		AnswerQuery: answerQuery,
		Messages:    all,
		System:      strictSystemPrompt(s.cfg),
		Format:      responseFormat,
	}, citations, results, userQuery, usage, nil
}

type QuestionAnalysis struct {
	Intent          string
	AnswerType      string
	SubjectEntities []string
	TargetEntities  []string
	RelationTerms   []string
	RelationSurface string
	AnswerTerms     []string
	Constraints     []string
	NeedsJudge      bool
	FallbackQueries []string
}

type evidenceLoopUsage struct {
	loopCount  int
	confidence float64
}

type evidenceCandidate struct {
	result domain.SearchResult
	text   string
	score  float64
	value  string
}

func analyzeQuestion(query string, cfg *config.Config) QuestionAnalysis {
	intent, rule := bestIntentRule(query, cfg)
	answerType := strings.ToLower(strings.TrimSpace(rule.AnswerType))
	if answerType == "" {
		switch {
		case isYesNoQuestionText(query):
			answerType = "boolean"
		case looksLikeDescriptiveQuestion(query):
			answerType = "descriptive"
		case looksLikeValueListQuestion(query):
			answerType = "value_list"
		default:
			answerType = "unknown"
		}
	}
	entities := namedEntitiesFromQuestion(query)
	answerTerms := lexicalTokens(expandAnswerQuery(query, cfg))
	entitySet := map[string]bool{}
	for _, entity := range entities {
		for _, token := range lexicalTokens(entity) {
			entitySet[token] = true
		}
	}
	stop := answerStopwordSet(cfg)
	var filteredAnswerTerms []string
	for _, term := range answerTerms {
		if entitySet[term] || stop[term] {
			continue
		}
		filteredAnswerTerms = append(filteredAnswerTerms, term)
	}
	analysis := QuestionAnalysis{
		Intent:          intent,
		AnswerType:      answerType,
		AnswerTerms:     uniqueStringsLocal(filteredAnswerTerms),
		RelationTerms:   relationTermsForQuestion(query, cfg),
		RelationSurface: "",
		NeedsJudge:      answerType == "boolean",
		FallbackQueries: append([]string{}, rule.FallbackQueries...),
	}
	if len(entities) > 0 {
		analysis.SubjectEntities = []string{entities[0]}
	}
	if len(entities) > 1 {
		analysis.TargetEntities = []string{entities[1]}
	}
	if analysis.AnswerType == "descriptive" {
		if subject, attribute := descriptiveSubjectAndAttribute(query); subject != "" || attribute != "" {
			if subject != "" {
				analysis.SubjectEntities = []string{subject}
			}
			if attribute != "" {
				analysis.TargetEntities = []string{attribute}
				analysis.RelationSurface = attribute
				analysis.RelationTerms = lexicalTokens(attribute)
				analysis.AnswerTerms = lexicalTokens(attribute)
			}
		}
	}
	if analysis.AnswerType != "descriptive" {
		analysis.RelationSurface, analysis.Constraints = relationAndConstraintsFromQuestion(query, analysis.AnswerType, analysis.SubjectEntities, analysis.TargetEntities)
	}
	if analysis.AnswerType == "boolean" && analysis.RelationSurface != "" {
		analysis.RelationTerms = lexicalTokens(analysis.RelationSurface)
	}
	return analysis
}

func bestIntentRule(query string, cfg *config.Config) (string, config.IntentRule) {
	if cfg == nil || len(cfg.RAG.IntentRules) == 0 {
		return "unknown", config.IntentRule{}
	}
	normalized := " " + strings.ToLower(strings.Join(strings.Fields(query), " ")) + " "
	names := make([]string, 0, len(cfg.RAG.IntentRules))
	for name := range cfg.RAG.IntentRules {
		names = append(names, name)
	}
	sort.Strings(names)
	bestName := "unknown"
	var bestRule config.IntentRule
	bestScore := -1
	for _, name := range names {
		rule := cfg.RAG.IntentRules[name]
		if !intentRuleMatches(normalized, rule) {
			continue
		}
		score := 0
		if strings.TrimSpace(rule.AnswerType) != "" {
			score += 100
		}
		score += len(rule.Contains) + len(rule.Prefixes)
		if score > bestScore {
			bestScore = score
			bestName = name
			bestRule = rule
		}
	}
	return bestName, bestRule
}

func looksLikeValueListQuestion(query string) bool {
	fields := lexicalTokens(query)
	if len(fields) == 0 {
		return false
	}
	tokenSet := map[string]bool{}
	for _, field := range fields {
		tokenSet[field] = true
	}
	return tokenSet["which"] || tokenSet["what"]
}

func looksLikeDescriptiveQuestion(query string) bool {
	normalized := strings.ToLower(strings.Join(strings.Fields(query), " "))
	return strings.HasPrefix(normalized, "describe ") ||
		strings.HasPrefix(normalized, "explain ") ||
		strings.HasPrefix(normalized, "tell me about ") ||
		strings.HasPrefix(normalized, "what does ") ||
		(strings.HasPrefix(normalized, "what is ") && strings.Contains(normalized, " like"))
}

func descriptiveSubjectAndAttribute(query string) (string, string) {
	trimmed := strings.TrimSpace(query)
	normalized := strings.ToLower(strings.Join(strings.Fields(trimmed), " "))
	for _, prefix := range []string{"tell me about ", "describe ", "explain "} {
		if !strings.HasPrefix(normalized, prefix) {
			continue
		}
		body := strings.TrimSpace(trimmed[len(prefix):])
		return subjectAttributeFromBody(body)
	}
	if strings.HasPrefix(normalized, "what does ") {
		body := strings.TrimSpace(trimmed[len("what does "):])
		body = trimTrailingQuestionPhrase(body, []string{"look like", "represent", "mean"})
		return subjectAttributeFromBody(body)
	}
	if strings.HasPrefix(normalized, "what is ") && strings.Contains(normalized, " like") {
		body := strings.TrimSpace(trimmed[len("what is "):])
		body = trimTrailingQuestionPhrase(body, []string{"like"})
		return subjectAttributeFromBody(body)
	}
	entities := namedEntitiesFromQuestion(query)
	if len(entities) == 0 {
		return "", ""
	}
	return entities[len(entities)-1], strings.Join(nonEntityQueryTerms(query), " ")
}

func subjectAttributeFromBody(body string) (string, string) {
	body = strings.Trim(strings.TrimSpace(body), "?.!")
	lower := strings.ToLower(body)
	for _, marker := range []string{" of ", " for ", " in "} {
		if idx := strings.LastIndex(lower, marker); idx > 0 {
			attribute := strings.TrimSpace(body[:idx])
			subject := strings.TrimSpace(body[idx+len(marker):])
			return cleanDescriptivePhrase(subject), cleanDescriptivePhrase(attribute)
		}
	}
	entities := namedEntitiesFromQuestion(body)
	if len(entities) > 0 {
		subject := entities[len(entities)-1]
		attr := strings.TrimSpace(strings.Replace(strings.ToLower(body), strings.ToLower(subject), "", 1))
		return cleanDescriptivePhrase(subject), cleanDescriptivePhrase(attr)
	}
	return "", cleanDescriptivePhrase(body)
}

func trimTrailingQuestionPhrase(body string, phrases []string) string {
	lower := strings.ToLower(body)
	for _, phrase := range phrases {
		if idx := strings.LastIndex(lower, phrase); idx >= 0 {
			body = body[:idx]
			break
		}
	}
	return strings.TrimSpace(body)
}

func cleanDescriptivePhrase(input string) string {
	input = strings.Trim(input, " \t\n\r?.!,;:\"'’“”‘’[]{}()")
	parts := surfaceWords(input)
	var kept []string
	for _, part := range parts {
		token := strings.ToLower(part)
		if structuralQuestionToken(token) || structuralRelationGlue(token) || descriptiveLeadToken(token) {
			continue
		}
		kept = append(kept, part)
	}
	return strings.TrimSpace(strings.Join(kept, " "))
}

func descriptiveLeadToken(token string) bool {
	switch token {
	case "describe", "explain", "tell", "about", "look", "like", "represent", "mean", "does":
		return true
	default:
		return false
	}
}

func namedEntitiesFromQuestion(query string) []string {
	fields := strings.FieldsFunc(query, func(r rune) bool {
		return !(unicode.IsLetter(r) || r == '\'' || r == '-')
	})
	var entities []string
	for _, field := range fields {
		field = strings.Trim(field, `"'’“”‘’[]{}<>/\\|*_+=~`)
		if len([]rune(field)) < 2 {
			continue
		}
		runes := []rune(field)
		if unicode.IsUpper(runes[0]) && !isQuestionLead(field) {
			entities = append(entities, field)
		}
	}
	return uniqueStringsLocal(entities)
}

func isQuestionLead(token string) bool {
	switch strings.ToLower(token) {
	case "is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had", "what", "where", "when", "which", "who", "why", "how", "in":
		return true
	default:
		return false
	}
}

func answerStopwordSet(cfg *config.Config) map[string]bool {
	out := map[string]bool{}
	if cfg == nil {
		return out
	}
	for _, stop := range cfg.RAG.AnswerStopwords {
		for _, token := range lexicalTokens(stop) {
			out[token] = true
		}
	}
	return out
}

func relationTermsForQuestion(query string, cfg *config.Config) []string {
	stop := answerStopwordSet(cfg)
	var out []string
	for _, token := range lexicalTokens(expandAnswerQuery(query, cfg)) {
		if stop[token] || structuralQuestionToken(token) || structuralRelationGlue(token) {
			continue
		}
		out = append(out, token)
	}
	return uniqueStringsLocal(out)
}

func relationAndConstraintsFromQuestion(query, answerType string, subjects, targets []string) (string, []string) {
	if len(subjects) == 0 || len(targets) == 0 {
		return "", nil
	}
	lower := strings.ToLower(query)
	subject := strings.ToLower(subjects[0])
	target := strings.ToLower(targets[0])
	subjectIdx := strings.Index(lower, subject)
	targetIdx := strings.Index(lower, target)
	if subjectIdx < 0 || targetIdx < 0 || targetIdx <= subjectIdx {
		return "", nil
	}
	between := query[subjectIdx+len(subjects[0]) : targetIdx]
	words := surfaceWords(between)
	var kept []string
	for _, word := range words {
		if structuralRelationGlue(strings.ToLower(word)) {
			continue
		}
		kept = append(kept, word)
	}
	if len(kept) == 0 {
		return "", nil
	}
	if answerType == "boolean" && len(kept) > 1 {
		return kept[len(kept)-1], lexicalTokens(strings.Join(kept[:len(kept)-1], " "))
	}
	return strings.Join(kept, " "), nil
}

func surfaceWords(input string) []string {
	return strings.FieldsFunc(input, func(r rune) bool {
		return !unicode.IsLetter(r) && r != '\'' && r != '-'
	})
}

func structuralQuestionToken(token string) bool {
	switch strings.ToLower(token) {
	case "which", "what", "where", "when", "who", "whom", "whose", "why", "how":
		return true
	default:
		return false
	}
}

func structuralRelationGlue(token string) bool {
	switch strings.ToLower(token) {
	case "with", "of", "to", "from", "in", "on", "at", "by", "for", "the", "a", "an":
		return true
	default:
		return false
	}
}

func (s *Service) answerExtractiveFromEvidenceLoop(ctx context.Context, req ChatRequest, query string, analysis QuestionAnalysis, initial []domain.SearchResult) (string, []evidenceCandidate, evidenceLoopUsage, bool) {
	switch analysis.AnswerType {
	case "boolean", "value_list", "descriptive":
	default:
		return "", nil, evidenceLoopUsage{}, false
	}
	maxLoops := maxEvidenceLoops(s.cfg)
	if maxLoops < 1 {
		maxLoops = 1
	}
	seen := map[string]bool{}
	results := initial
	for loop := 1; loop <= maxLoops; loop++ {
		if analysis.AnswerType == "descriptive" {
			if selected, ok := selectDescriptiveEvidenceCandidates(analysis, results, s.cfg); ok {
				answer := composeDescriptiveAnswer(selected)
				return answer, selected, evidenceLoopUsage{loopCount: loop, confidence: selected[0].score}, true
			}
		} else if selected, ok := selectEvidenceCandidates(analysis, results, s.cfg); ok {
			answer, ok := composeTypedAnswer(analysis, selected)
			if ok {
				return answer, []evidenceCandidate{selected}, evidenceLoopUsage{loopCount: loop, confidence: selected.score}, true
			}
		}
		for _, result := range results {
			seen[result.Chunk.ID] = true
		}
		if loop == maxLoops || len(analysis.FallbackQueries) == 0 || s.index == nil {
			break
		}
		fallback, err := s.index.SearchMultiWithFilter(ctx, analysis.FallbackQueries, fallbackLimit(analysis, s.cfg), rag.SearchFilter{ACL: req.APIKeyACL, DatasetIDs: req.DatasetIDs, SourceIDs: req.SourceIDs})
		if err != nil {
			break
		}
		for _, result := range fallback {
			if !seen[result.Chunk.ID] {
				results = append(results, result)
			}
		}
	}
	return "", nil, evidenceLoopUsage{loopCount: maxLoops}, false
}

func selectEvidenceCandidates(analysis QuestionAnalysis, results []domain.SearchResult, cfg *config.Config) (evidenceCandidate, bool) {
	limit := candidateSentenceLimit(cfg)
	var candidates []evidenceCandidate
	for _, result := range results {
		for _, sentence := range sentenceSpans(result.Chunk.Text) {
			sentence = strings.Join(strings.Fields(sentence), " ")
			if sentence == "" {
				continue
			}
			candidate := evidenceCandidate{result: result, text: sentence}
			candidate.value = answerValueForCandidate(analysis, sentence, cfg)
			candidate.score = scoreEvidenceCandidate(analysis, candidate, cfg)
			if candidate.score > 0 {
				candidates = append(candidates, candidate)
			}
			if len(candidates) >= limit {
				break
			}
		}
		if len(candidates) >= limit {
			break
		}
	}
	if len(candidates) == 0 {
		return evidenceCandidate{}, false
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		return candidates[i].score > candidates[j].score
	})
	best := candidates[0]
	if analysis.AnswerType == "value_list" && strings.TrimSpace(best.value) == "" {
		return evidenceCandidate{}, false
	}
	if analysis.AnswerType == "boolean" && len(analysis.Constraints) > 0 && strings.TrimSpace(best.value) == "" {
		return evidenceCandidate{}, false
	}
	if best.score < 6 {
		return evidenceCandidate{}, false
	}
	return best, true
}

func selectDescriptiveEvidenceCandidates(analysis QuestionAnalysis, results []domain.SearchResult, cfg *config.Config) ([]evidenceCandidate, bool) {
	limit := candidateSentenceLimit(cfg)
	var candidates []evidenceCandidate
	for _, result := range results {
		for _, sentence := range sentenceSpans(result.Chunk.Text) {
			sentence = strings.Join(strings.Fields(sentence), " ")
			if sentence == "" {
				continue
			}
			candidate := evidenceCandidate{result: result, text: sentence}
			candidate.score = scoreDescriptiveEvidenceCandidate(analysis, candidate)
			if candidate.score > 0 {
				candidates = append(candidates, candidate)
			}
			if len(candidates) >= limit {
				break
			}
		}
		if len(candidates) >= limit {
			break
		}
	}
	if len(candidates) == 0 {
		return nil, false
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		return candidates[i].score > candidates[j].score
	})
	var selected []evidenceCandidate
	seen := map[string]bool{}
	for _, candidate := range candidates {
		if candidate.score < 6 {
			continue
		}
		key := strings.ToLower(candidate.text)
		if seen[key] {
			continue
		}
		seen[key] = true
		selected = append(selected, candidate)
		if len(selected) == 3 {
			break
		}
	}
	return selected, len(selected) > 0
}

func scoreDescriptiveEvidenceCandidate(analysis QuestionAnalysis, candidate evidenceCandidate) float64 {
	attributeTerms := descriptiveAttributeTerms(analysis)
	if len(attributeTerms) == 0 || !containsAnyLexicalTerm(candidate.text, attributeTerms) {
		return 0
	}
	if descriptiveResidueWithoutAttribute(candidate.text, attributeTerms) || describesDifferentObject(candidate.text, attributeTerms) {
		return 0
	}
	subjectScore := 0.0
	for _, subject := range analysis.SubjectEntities {
		switch {
		case candidateContainsEntity(candidate.text, subject):
			subjectScore += 4
		case candidateContextContainsEntity(candidate.result, subject):
			subjectScore += 2
		default:
			return 0
		}
	}
	haystack := lexicalTokenSet(candidate.text)
	attributeHits := 0
	for _, term := range attributeTerms {
		if haystack[term] {
			attributeHits++
		}
	}
	score := subjectScore + float64(attributeHits*5)
	score += descriptiveVerbScore(candidate.text)
	score += proximityScore(candidate.text, analysis.SubjectEntities, attributeTerms)
	if startsWithInfoboxResidue(candidate.text) {
		score -= 8
	}
	if len(strings.Fields(candidate.text)) < 5 {
		score -= 4
	}
	if score < 0 {
		return 0
	}
	return score
}

func descriptiveAttributeTerms(analysis QuestionAnalysis) []string {
	var terms []string
	for _, target := range analysis.TargetEntities {
		terms = append(terms, lexicalTokens(target)...)
	}
	terms = append(terms, analysis.RelationTerms...)
	terms = append(terms, analysis.AnswerTerms...)
	return uniqueStringsLocal(terms)
}

func containsAnyLexicalTerm(text string, terms []string) bool {
	haystack := lexicalTokenSet(text)
	for _, term := range terms {
		if haystack[term] {
			return true
		}
	}
	return false
}

func descriptiveResidueWithoutAttribute(text string, attributeTerms []string) bool {
	if containsAnyLexicalTerm(text, attributeTerms) {
		return false
	}
	return startsWithInfoboxResidue(text)
}

func startsWithInfoboxResidue(text string) bool {
	fields := lexicalTokens(text)
	if len(fields) == 0 {
		return false
	}
	switch fields[0] {
	case "motto", "anthem", "emblem", "capital", "largest", "official", "language", "demonym", "government":
		return true
	default:
		return false
	}
}

func describesDifferentObject(text string, attributeTerms []string) bool {
	fields := lexicalTokens(text)
	if len(fields) == 0 {
		return false
	}
	lead := fields[0]
	if lead == "the" && len(fields) > 1 {
		lead = fields[1]
	}
	if lead != "emblem" {
		return false
	}
	for _, term := range attributeTerms {
		if term == "emblem" {
			return false
		}
	}
	return true
}

func descriptiveVerbScore(text string) float64 {
	haystack := lexicalTokenSet(text)
	score := 0.0
	for _, term := range []string{"is", "are", "has", "have", "depict", "depicts", "feature", "features", "consist", "consists", "comprise", "comprises"} {
		if haystack[term] {
			score += 1.5
		}
	}
	return score
}

func scoreEvidenceCandidate(analysis QuestionAnalysis, candidate evidenceCandidate, cfg *config.Config) float64 {
	directEntities, contextualEntities := entityCoverage(candidate, append(analysis.SubjectEntities, analysis.TargetEntities...))
	requiredEntities := len(append(analysis.SubjectEntities, analysis.TargetEntities...))
	if requiredEntities > 0 && directEntities+contextualEntities < requiredEntities {
		return 0
	}
	if len(analysis.SubjectEntities) > 0 && !candidateContainsEntity(candidate.text, analysis.SubjectEntities[0]) {
		return 0
	}
	haystack := lexicalTokenSet(candidate.text)
	relationHits := 0
	for _, term := range analysis.RelationTerms {
		if haystack[term] {
			relationHits++
		}
	}
	if relationHits == 0 {
		for _, term := range analysis.AnswerTerms {
			if haystack[term] {
				relationHits++
			}
		}
	}
	if relationHits == 0 {
		return 0
	}
	score := float64(directEntities*4 + contextualEntities*2 + relationHits*2)
	if strings.TrimSpace(candidate.value) != "" {
		score += 10
	}
	if len(analysis.Constraints) > 0 {
		if constraintTermsSatisfied(candidate.text+" "+candidate.value, analysis.Constraints) {
			score += float64(len(analysis.Constraints) * 6)
		} else if strings.TrimSpace(candidate.value) != "" {
			score += 4
		}
	}
	if relationSurfaceAppears(candidate.text, analysis.RelationSurface) {
		score += 8
	}
	score += proximityScore(candidate.text, append(analysis.SubjectEntities, analysis.TargetEntities...), append(analysis.RelationTerms, analysis.AnswerTerms...))
	return score
}

func relationSurfaceAppears(text, relation string) bool {
	relation = strings.TrimSpace(relation)
	if relation == "" {
		return false
	}
	return properNameContains(text, relation)
}

func constraintTermsSatisfied(text string, constraints []string) bool {
	if len(constraints) == 0 {
		return true
	}
	haystack := lexicalTokenSet(text)
	for _, term := range constraints {
		if !haystack[term] {
			return false
		}
	}
	return true
}

func entityCoverage(candidate evidenceCandidate, entities []string) (int, int) {
	direct := 0
	contextual := 0
	for _, entity := range entities {
		switch {
		case candidateContainsEntity(candidate.text, entity):
			direct++
		case candidateContextContainsEntity(candidate.result, entity):
			contextual++
		}
	}
	return direct, contextual
}

func candidateContainsEntity(text, entity string) bool {
	entity = strings.TrimSpace(entity)
	if entity == "" {
		return false
	}
	return properNameContains(text, entity)
}

func candidateContextContainsEntity(result domain.SearchResult, entity string) bool {
	context := strings.Join([]string{
		result.Citation.Title,
		result.Chunk.Title,
		result.Chunk.Section,
		result.Document.Title,
		result.Document.URI,
	}, " ")
	return properNameContains(context, entity)
}

func properNameContains(text, name string) bool {
	lowerText := strings.ToLower(text)
	lowerName := strings.ToLower(strings.TrimSpace(name))
	if lowerName == "" {
		return false
	}
	start := 0
	for {
		idx := strings.Index(lowerText[start:], lowerName)
		if idx < 0 {
			return false
		}
		idx += start
		beforeOK := idx == 0 || !isTokenRune(rune(lowerText[idx-1]))
		afterIdx := idx + len(lowerName)
		afterOK := afterIdx >= len(lowerText) || !isTokenRune(rune(lowerText[afterIdx]))
		if beforeOK && afterOK {
			return true
		}
		start = idx + len(lowerName)
	}
}

func isTokenRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsNumber(r)
}

func answerValueForCandidate(analysis QuestionAnalysis, text string, cfg *config.Config) string {
	if analysis.AnswerType != "value_list" && analysis.AnswerType != "boolean" {
		return ""
	}
	return extractValuePhraseAfterEntity(text, analysis.SubjectEntities)
}

func extractValuePhraseAfterEntity(text string, entities []string) string {
	if len(entities) == 0 {
		return ""
	}
	lower := strings.ToLower(text)
	entity := strings.ToLower(strings.TrimSpace(entities[0]))
	idx := strings.Index(lower, entity)
	if idx < 0 {
		return ""
	}
	after := text[idx+len(entity):]
	lowerAfter := strings.ToLower(after)
	marker, markerIdx := firstValuePhraseMarker(lowerAfter)
	if markerIdx < 0 {
		return ""
	}
	phrase := after[markerIdx:]
	if end := strings.IndexAny(phrase, ".;:"); end >= 0 {
		phrase = phrase[:end]
	}
	for _, marker := range []string{" while ", " although ", " though ", " whereas ", " but "} {
		if idx := strings.Index(strings.ToLower(phrase), marker); idx >= 0 {
			phrase = phrase[:idx]
		}
	}
	phrase = strings.TrimSpace(phrase)
	if phrase == "" {
		return ""
	}
	if strings.HasPrefix(strings.ToLower(phrase), strings.TrimSpace(marker)+" ") || strings.EqualFold(strings.TrimSpace(phrase), strings.TrimSpace(marker)) {
		return cleanExtractedPhrase(phrase)
	}
	return cleanExtractedPhrase(strings.TrimSpace(marker) + " " + phrase)
}

func firstValuePhraseMarker(lowerText string) (string, int) {
	markers := []string{
		" to the ", " to ", " in the ", " in ", " at the ", " at ", " on the ", " on ",
		" from the ", " from ", " of the ", " of ", " by the ", " by ", " as the ", " as ",
		" for the ", " for ", " with the ", " with ",
	}
	bestMarker := ""
	bestIdx := -1
	for _, marker := range markers {
		idx := strings.Index(lowerText, marker)
		if idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
			bestIdx = idx
			bestMarker = marker
		}
	}
	return bestMarker, bestIdx
}

func cleanExtractedPhrase(value string) string {
	value = strings.TrimSpace(value)
	value = strings.Trim(value, `"'’“”‘’[]{}()`)
	fields := strings.Fields(value)
	if len(fields) == 0 {
		return ""
	}
	phrase := strings.ToLower(strings.Join(fields, " "))
	phrase = strings.NewReplacer(" ,", ",", " .", ".", " ;", ";").Replace(phrase)
	phrase = strings.TrimRight(phrase, " ,")
	return phrase
}

func proximityScore(text string, entities, terms []string) float64 {
	lower := strings.ToLower(text)
	best := 0.0
	for _, entity := range entities {
		entityIdx := strings.Index(lower, strings.ToLower(entity))
		if entityIdx < 0 {
			continue
		}
		for _, term := range terms {
			if len(term) < 3 {
				continue
			}
			termIdx := strings.Index(lower, strings.ToLower(term))
			if termIdx < 0 {
				continue
			}
			distance := entityIdx - termIdx
			if distance < 0 {
				distance = -distance
			}
			score := 2.0
			if distance < 80 {
				score = 4.0
			} else if distance < 180 {
				score = 3.0
			}
			if score > best {
				best = score
			}
		}
	}
	return best
}

func composeTypedAnswer(analysis QuestionAnalysis, selected evidenceCandidate) (string, bool) {
	switch analysis.AnswerType {
	case "boolean":
		if len(analysis.SubjectEntities) == 0 || len(analysis.TargetEntities) == 0 {
			return "", false
		}
		if len(analysis.Constraints) > 0 {
			if strings.TrimSpace(selected.value) == "" {
				return "", false
			}
			if constraintTermsSatisfied(selected.value, analysis.Constraints) {
				return "Yes. " + selected.text, true
			}
			return "No. " + selected.text, true
		}
		return "Yes. " + selected.text, true
	case "value_list":
		if strings.TrimSpace(selected.value) == "" || len(analysis.SubjectEntities) == 0 || len(analysis.TargetEntities) == 0 || strings.TrimSpace(analysis.RelationSurface) == "" {
			return "", false
		}
		return fmt.Sprintf("%s %s %s %s.", analysis.SubjectEntities[0], analysis.RelationSurface, analysis.TargetEntities[0], selected.value), true
	default:
		return "", false
	}
}

func composeDescriptiveAnswer(selected []evidenceCandidate) string {
	var parts []string
	seen := map[string]bool{}
	for _, candidate := range selected {
		text := strings.TrimSpace(candidate.text)
		if text == "" {
			continue
		}
		key := strings.ToLower(text)
		if seen[key] {
			continue
		}
		seen[key] = true
		parts = append(parts, text)
	}
	return compact(strings.Join(parts, " "), 900)
}

func citationsForEvidence(query string, selected []evidenceCandidate) []domain.Citation {
	citations := make([]domain.Citation, 0, len(selected))
	for _, evidence := range selected {
		citation := evidence.result.Citation
		citation.Snippet = focusedSnippet(evidence.text, append(lexicalTokens(query), lexicalTokens(evidence.text)...))
		citations = append(citations, citation)
	}
	return citations
}

func hasFallbackAnswerEvidence(query string, analysis QuestionAnalysis, results []domain.SearchResult) bool {
	if analysis.AnswerType != "unknown" {
		return true
	}
	required := nonEntityQueryTerms(query)
	if len(required) == 0 {
		return true
	}
	for _, result := range results {
		haystack := lexicalTokenSet(strings.Join([]string{
			result.Chunk.Text,
			result.Chunk.Title,
			result.Chunk.Section,
			result.Chunk.Metadata["section"],
			result.Citation.Title,
		}, " "))
		for _, term := range required {
			if haystack[term] {
				return true
			}
		}
	}
	return false
}

func nonEntityQueryTerms(query string) []string {
	entitySet := map[string]bool{}
	for _, entity := range namedEntitiesFromQuestion(query) {
		for _, token := range lexicalTokens(entity) {
			entitySet[token] = true
		}
	}
	var out []string
	for _, term := range lexicalTokens(query) {
		if entitySet[term] || structuralQuestionToken(term) || structuralRelationGlue(term) {
			continue
		}
		out = append(out, term)
	}
	return uniqueStringsLocal(out)
}

func maxEvidenceLoops(cfg *config.Config) int {
	if cfg != nil && cfg.RAG.MaxEvidenceLoops > 0 {
		return cfg.RAG.MaxEvidenceLoops
	}
	return 2
}

func candidateSentenceLimit(cfg *config.Config) int {
	if cfg != nil && cfg.RAG.CandidateSentenceLimit > 0 {
		return cfg.RAG.CandidateSentenceLimit
	}
	return 32
}

func fallbackLimit(analysis QuestionAnalysis, cfg *config.Config) int {
	if cfg != nil {
		if rule, ok := cfg.RAG.IntentRules[analysis.Intent]; ok && rule.TopK > 0 {
			return rule.TopK
		}
		if cfg.RAG.TopK > 0 {
			return cfg.RAG.TopK
		}
	}
	return 8
}

func uniqueStringsLocal(values []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, value := range values {
		value = strings.TrimSpace(value)
		key := strings.ToLower(value)
		if value == "" || seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, value)
	}
	return out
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
	if query == "" {
		return []string{query}
	}
	if cfg == nil {
		return rag.NewSynonymGraph(nil, nil).ExpandQueries(query)
	}
	return rag.NewSynonymGraph(cfg.RAG.QueryAliases, cfg.RAG.QueryStopwords).ExpandQueries(query)
}

func expandAnswerQuery(query string, cfg *config.Config) string {
	query = strings.TrimSpace(query)
	if query == "" || cfg == nil || (len(cfg.RAG.AnswerAliases) == 0 && len(cfg.RAG.AnswerStopwords) == 0) {
		return query
	}
	return strings.Join(rag.NewSynonymGraph(cfg.RAG.AnswerAliases, cfg.RAG.AnswerStopwords).ExpandQueries(query), " ")
}

func shouldUseJudge(cfg *config.Config, completion model.CompletionRequest, answer string) bool {
	if cfg == nil || strings.TrimSpace(cfg.RAG.AnswerJudgeProvider) == "" {
		return false
	}
	if completion.Model != "extractive" {
		return false
	}
	switch answerJudgeMode(cfg) {
	case "always":
		return isYesNoQuestionText(latestUser(completion.Messages))
	case "ambiguous":
		return isYesNoQuestionText(latestUser(completion.Messages)) && strings.TrimSpace(answer) == notFoundAnswer
	default:
		return false
	}
}

func answerJudgeMode(cfg *config.Config) string {
	mode := strings.ToLower(strings.TrimSpace(cfg.RAG.AnswerJudgeMode))
	if mode == "" {
		if strings.TrimSpace(cfg.RAG.AnswerJudgeProvider) != "" {
			return "ambiguous"
		}
		return "off"
	}
	return mode
}

func (s *Service) judgeExtractiveAnswer(ctx context.Context, userQuery string, completion model.CompletionRequest) (string, bool) {
	candidates := judgeCandidatesFromCompletion(completion)
	if len(candidates) == 0 {
		return "", false
	}
	prompt := buildJudgePrompt(userQuery, completion.AnswerQuery, candidates)
	resp, err := s.inference.Complete(ctx, model.CompletionRequest{
		Provider:    s.cfg.RAG.AnswerJudgeProvider,
		Model:       s.cfg.RAG.AnswerJudgeProvider,
		Messages:    []domain.Message{{Role: "user", Content: prompt}},
		MaxTokens:   128,
		Temperature: 0,
	})
	if err != nil {
		return "", false
	}
	decision, ok := parseJudgeDecision(resp.Content, len(candidates))
	if !ok {
		return "", false
	}
	if decision.Label == "insufficient" {
		return notFoundAnswer, true
	}
	evidence := candidates[decision.EvidenceIndex]
	if decision.Label == "no" {
		return "No. " + evidence, true
	}
	return "Yes. " + evidence, true
}

type judgeDecision struct {
	Label         string `json:"label"`
	EvidenceIndex int    `json:"evidence_index"`
}

func parseJudgeDecision(input string, candidateCount int) (judgeDecision, bool) {
	input = strings.TrimSpace(input)
	if start := strings.Index(input, "{"); start >= 0 {
		input = input[start:]
	}
	if end := strings.LastIndex(input, "}"); end >= 0 {
		input = input[:end+1]
	}
	var decision judgeDecision
	if err := json.Unmarshal([]byte(input), &decision); err != nil {
		return judgeDecision{}, false
	}
	decision.Label = strings.ToLower(strings.TrimSpace(decision.Label))
	if decision.Label != "yes" && decision.Label != "no" && decision.Label != "insufficient" {
		return judgeDecision{}, false
	}
	if decision.Label == "insufficient" {
		return decision, true
	}
	if decision.EvidenceIndex < 0 || decision.EvidenceIndex >= candidateCount {
		return judgeDecision{}, false
	}
	return decision, true
}

func buildJudgePrompt(userQuery, answerQuery string, candidates []string) string {
	var b strings.Builder
	b.WriteString("You are judging whether one evidence sentence directly answers a yes/no question.\n")
	b.WriteString("Return only JSON with this shape: {\"label\":\"yes|no|insufficient\",\"evidence_index\":0}.\n")
	b.WriteString("Use only the evidence sentences. If none directly answers, use label insufficient.\n\n")
	fmt.Fprintf(&b, "Question: %s\n", strings.TrimSpace(userQuery))
	if strings.TrimSpace(answerQuery) != "" {
		fmt.Fprintf(&b, "Answer terms: %s\n", strings.TrimSpace(answerQuery))
	}
	b.WriteString("Evidence:\n")
	for idx, candidate := range candidates {
		fmt.Fprintf(&b, "%d. %s\n", idx, candidate)
	}
	return b.String()
}

func judgeCandidatesFromCompletion(completion model.CompletionRequest) []string {
	contextText := ""
	for _, msg := range completion.Messages {
		if msg.Role == "system" {
			contextText = msg.Content
			break
		}
	}
	var candidates []string
	for _, block := range promptContextBlocks(contextText) {
		for _, span := range sentenceSpans(stripPromptBlockMetadata(block)) {
			span = strings.Join(strings.Fields(span), " ")
			if span != "" {
				candidates = append(candidates, span)
				if len(candidates) >= 16 {
					return candidates
				}
			}
		}
	}
	return candidates
}

func promptContextBlocks(input string) []string {
	if idx := strings.Index(input, "### CONTEXT BLOCKS"); idx >= 0 {
		input = input[idx+len("### CONTEXT BLOCKS"):]
		if end := strings.Index(input, "### USER QUESTION"); end >= 0 {
			input = input[:end]
		}
	}
	return strings.Split(strings.TrimSpace(input), "\n\n")
}

func stripPromptBlockMetadata(block string) string {
	var body []string
	for _, line := range strings.Split(block, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" ||
			strings.HasPrefix(trimmed, "[") ||
			strings.HasPrefix(trimmed, "Section:") ||
			strings.HasPrefix(trimmed, "URL:") ||
			strings.HasPrefix(trimmed, "IngestedAt:") ||
			strings.HasPrefix(trimmed, "Score:") {
			continue
		}
		body = append(body, line)
	}
	return strings.Join(body, " ")
}

func sentenceSpans(input string) []string {
	var spans []string
	start := 0
	for idx, r := range input {
		if r != '.' && r != '?' && r != '!' && r != '\n' {
			continue
		}
		span := strings.TrimSpace(input[start : idx+len(string(r))])
		if span != "" {
			spans = append(spans, span)
		}
		start = idx + len(string(r))
	}
	if start < len(input) {
		if span := strings.TrimSpace(input[start:]); span != "" {
			spans = append(spans, span)
		}
	}
	return spans
}

func isYesNoQuestionText(query string) bool {
	fields := strings.FieldsFunc(strings.ToLower(strings.TrimSpace(query)), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
	if len(fields) == 0 {
		return false
	}
	switch fields[0] {
	case "is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had":
		return true
	default:
		return false
	}
}

type promptInput struct {
	Query         string
	AnswerQuery   string
	Results       []domain.SearchResult
	Intent        string
	LowConfidence bool
	MaxChars      int
	Format        model.ResponseFormat
}

func resolveResponseFormat(requested model.ResponseFormat, query string) model.ResponseFormat {
	requested.Format = strings.ToLower(strings.TrimSpace(requested.Format))
	requested.Intent = strings.ToLower(strings.TrimSpace(requested.Intent))
	if requested.Format == "" || requested.Format == model.FormatAuto {
		requested.Format = inferResponseFormat(query)
	}
	if requested.Intent == "" {
		requested.Intent = inferResponseIntent(query, requested.Format)
	}
	return model.NormalizeResponseFormat(requested)
}

func inferResponseFormat(query string) string {
	normalized := " " + strings.ToLower(strings.Join(strings.Fields(query), " ")) + " "
	switch {
	case strings.Contains(normalized, " json ") || strings.Contains(normalized, " as json ") || strings.Contains(normalized, " valid json "):
		return model.FormatJSON
	case strings.Contains(normalized, " csv ") || strings.Contains(normalized, " as csv ") || strings.Contains(normalized, " comma separated "):
		return model.FormatCSV
	case strings.Contains(normalized, " table ") || strings.Contains(normalized, " tabulate ") || strings.Contains(normalized, " tabulated "):
		return model.FormatTable
	case strings.Contains(normalized, " numbered list ") || strings.Contains(normalized, " ordered list "):
		return model.FormatNumberedList
	case strings.Contains(normalized, " bullet list ") || strings.Contains(normalized, " bullets ") || strings.Contains(normalized, " bullet points "):
		return model.FormatBullets
	case strings.Contains(normalized, " summarize ") || strings.Contains(normalized, " summary ") || strings.Contains(normalized, " tl;dr "):
		return model.FormatSummary
	default:
		return model.FormatText
	}
}

func inferResponseIntent(query, format string) string {
	normalized := " " + strings.ToLower(strings.Join(strings.Fields(query), " ")) + " "
	switch {
	case strings.Contains(normalized, " compare ") || strings.Contains(normalized, " comparison "):
		return "compare"
	case strings.Contains(normalized, " extract ") || strings.Contains(normalized, " fields "):
		return "extract_fields"
	case format == model.FormatCSV || strings.Contains(normalized, " export "):
		return "export"
	case format == model.FormatSummary || strings.Contains(normalized, " summarize ") || strings.Contains(normalized, " summary "):
		return "summarize"
	default:
		return ""
	}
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
		text := focusedContextText(result.Chunk.Text, input.Query+" "+input.AnswerQuery, 1200)
		block := fmt.Sprintf("[%s] %s\nSection: %s\nURL: %s\nIngestedAt: %s\nScore: %.4f\n%s\n\n",
			result.Citation.SourceID,
			result.Citation.Title,
			choose(section, "unknown"),
			result.Citation.URI,
			choose(ingestedAt, "unknown"),
			result.Score,
			text,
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
	if instructions := responseFormatInstructions(input.Format); instructions != "" {
		b.WriteString("\n\n### OUTPUT FORMAT\n")
		b.WriteString(instructions)
	}
	fmt.Fprintf(&b, "### USER QUESTION\n%s\n\n### ANSWER\n", strings.TrimSpace(input.Query))
	return b.String()
}

func responseFormatInstructions(format model.ResponseFormat) string {
	format = model.NormalizeResponseFormat(format)
	switch format.Format {
	case model.FormatSummary:
		return "Return a concise summary answer using only supported evidence.\n"
	case model.FormatBullets:
		return "Return a bullet list. Each bullet must be directly supported by the context.\n"
	case model.FormatNumberedList:
		return "Return a numbered list. Each item must be directly supported by the context.\n"
	case model.FormatTable:
		return "Return a markdown table. Do not use JSON or CSV unless explicitly requested.\n"
	case model.FormatJSON:
		return "Return valid JSON only. Do not wrap it in markdown fences and do not include prose outside the JSON.\n"
	case model.FormatCSV:
		return "Return CSV text only with a header row. Do not wrap it in markdown fences and do not include prose outside the CSV.\n"
	default:
		return ""
	}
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

func focusedContextText(text, query string, maxChars int) string {
	text = strings.Join(strings.Fields(text), " ")
	if maxChars <= 0 || len(text) <= maxChars {
		return text
	}
	terms := lexicalTokens(query)
	spans := sentenceSpans(text)
	if len(spans) == 0 {
		return compact(text, maxChars)
	}
	type scoredSpan struct {
		text  string
		score int
		index int
	}
	var scored []scoredSpan
	for idx, span := range spans {
		haystack := lexicalTokenSet(span)
		score := 0
		for _, term := range terms {
			if haystack[term] {
				score++
			}
		}
		scored = append(scored, scoredSpan{text: span, score: score, index: idx})
	}
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].score == scored[j].score {
			return scored[i].index < scored[j].index
		}
		return scored[i].score > scored[j].score
	})
	var chosen []scoredSpan
	used := 0
	for _, span := range scored {
		if span.score == 0 && len(chosen) > 0 {
			break
		}
		next := len(span.text) + 1
		if used+next > maxChars && len(chosen) > 0 {
			break
		}
		chosen = append(chosen, span)
		used += next
		if used >= maxChars {
			break
		}
	}
	sort.Slice(chosen, func(i, j int) bool { return chosen[i].index < chosen[j].index })
	var out []string
	for _, span := range chosen {
		out = append(out, span.text)
	}
	return compact(strings.Join(out, " "), maxChars)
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

func filterResultCitations(query, answer string, results []domain.SearchResult) []domain.Citation {
	if len(results) == 0 {
		return nil
	}
	if evidence := answerEvidenceText(answer); evidence != "" && evidence != notFoundAnswer {
		var exact []domain.Citation
		for _, result := range results {
			if strings.Contains(strings.ToLower(result.Chunk.Text), strings.ToLower(evidence)) {
				citation := result.Citation
				citation.Snippet = focusedSnippet(result.Chunk.Text, append(lexicalTokens(query), lexicalTokens(evidence)...))
				exact = append(exact, citation)
			}
		}
		if len(exact) > 0 {
			return exact[:1]
		}
	}
	answerTerms := lexicalTokens(answer)
	queryTerms := lexicalTokens(query)
	var scored []scoredCitation
	for _, result := range results {
		haystack := strings.ToLower(result.Citation.Title + " " + result.Chunk.Text)
		score := citationScore(haystack, answerTerms, queryTerms)
		if score <= 0 {
			continue
		}
		citation := result.Citation
		citation.Snippet = focusedSnippet(result.Chunk.Text, append(answerTerms, queryTerms...))
		scored = append(scored, scoredCitation{citation: citation, score: score})
	}
	if len(scored) == 0 {
		return []domain.Citation{results[0].Citation}
	}
	sort.SliceStable(scored, func(i, j int) bool {
		return scored[i].score > scored[j].score
	})
	limit := citationLimit(make([]domain.Citation, len(results)))
	if len(scored) < limit {
		limit = len(scored)
	}
	filtered := make([]domain.Citation, 0, limit)
	for i := 0; i < limit; i++ {
		filtered = append(filtered, scored[i].citation)
	}
	return filtered
}

func answerEvidenceText(answer string) string {
	answer = strings.TrimSpace(answer)
	for _, prefix := range []string{"Yes. ", "No. "} {
		if strings.HasPrefix(answer, prefix) {
			return strings.TrimSpace(strings.TrimPrefix(answer, prefix))
		}
	}
	return answer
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
