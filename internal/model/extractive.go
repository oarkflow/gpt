package model

import (
	"context"
	"math"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/oarkflow/gpt/internal/domain"
)

type extractiveProvider struct {
	name string
}

func NewExtractiveProvider(name string) ModelProvider {
	return extractiveProvider{name: name}
}

func (p extractiveProvider) Name() string { return p.name }

func (p extractiveProvider) Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error) {
	_ = ctx
	query := strings.TrimSpace(req.Query)
	if query == "" {
		query = latestUserContent(req.Messages)
	}
	return CompletionResponse{
		Model:   p.name,
		Content: extractiveEvidence(query, extractSystemContext(req.Messages)),
	}, nil
}

func (p extractiveProvider) Stream(ctx context.Context, req CompletionRequest) (<-chan StreamEvent, error) {
	resp, err := p.Complete(ctx, req)
	if err != nil {
		return nil, err
	}
	ch := make(chan StreamEvent, 2)
	go func() {
		defer close(ch)
		ch <- StreamEvent{Delta: resp.Content}
		ch <- StreamEvent{Done: true}
	}()
	_ = ctx
	return ch, nil
}

func extractiveEvidence(query, contextText string) string {
	contextText = strings.TrimSpace(contextText)
	if contextText == "" {
		return ""
	}
	blocks := contextBlocks(contextText)
	if len(blocks) == 0 {
		return compactRunes(contextText, 1200)
	}
	queryTokens := weightedTokenSet(query)
	best := blocks[0]
	bestScore := -1.0
	for _, block := range blocks {
		score := overlapScore(queryTokens, tokenSet(block.ScoreText))
		if score > bestScore {
			best = block
			bestScore = score
		}
	}
	return compactRunes(bestSpan(queryTokens, best.Text), 1200)
}

type evidenceBlock struct {
	Text      string
	ScoreText string
}

func contextBlocks(input string) []evidenceBlock {
	raw := strings.Split(input, "\n\n")
	blocks := make([]evidenceBlock, 0, len(raw))
	for _, block := range raw {
		block, scoreText := stripContextHeader(block)
		block = referenceMarkerPattern.ReplaceAllString(block, " ")
		block = stripLeadingReferenceResidue(block)
		block = strings.Join(strings.Fields(block), " ")
		if block != "" {
			scoreText = referenceMarkerPattern.ReplaceAllString(scoreText, " ")
			scoreText = strings.Join(strings.Fields(scoreText), " ")
			blocks = append(blocks, evidenceBlock{Text: block, ScoreText: scoreText})
		}
	}
	return blocks
}

func stripContextHeader(block string) (string, string) {
	lines := strings.Split(block, "\n")
	if len(lines) < 2 {
		return block, block
	}
	first := strings.TrimSpace(lines[0])
	if strings.HasPrefix(first, "[") && strings.Contains(first, "]") {
		body := strings.Join(lines[1:], "\n")
		section, subject := evidenceFields(first)
		if section == "" {
			return body, body
		}
		signal := sectionSignal(section, subject)
		return section + "\n" + body, body + " " + strings.Repeat(signal+" ", 32)
	}
	return block, block
}

func evidenceFields(line string) (string, string) {
	end := strings.Index(line, "]")
	if end < 0 || end+1 >= len(line) {
		return "", ""
	}
	title := strings.TrimSpace(line[end+1:])
	if title == "" {
		return "", ""
	}
	if idx := strings.LastIndex(title, " / "); idx >= 0 {
		return strings.TrimSpace(title[idx+3:]), evidenceSubject(title[:idx])
	}
	return "", evidenceSubject(title)
}

func evidenceSubject(title string) string {
	title = strings.TrimSpace(title)
	if title == "" || !strings.Contains(title, "://") {
		return ""
	}
	title = strings.TrimRight(title, "/")
	if idx := strings.LastIndex(title, "/"); idx >= 0 {
		title = title[idx+1:]
	}
	title = strings.NewReplacer("_", " ", "-", " ").Replace(title)
	return strings.TrimSpace(title)
}

func sectionSignal(section, subject string) string {
	if section == "" || subject == "" {
		return section
	}
	subjectTokens := tokenSet(subject)
	var kept []string
	for _, token := range strings.Fields(section) {
		if len(tokenSet(token)) == 0 {
			continue
		}
		overlap := false
		for variant := range tokenSet(token) {
			if subjectTokens[variant] > 0 {
				overlap = true
				break
			}
		}
		if !overlap {
			kept = append(kept, token)
		}
	}
	if len(kept) == 0 {
		return section
	}
	return strings.Join(kept, " ")
}

func stripLeadingReferenceResidue(input string) string {
	runes := []rune(input)
	idx := 0
	groups := 0
	for idx < len(runes) {
		for idx < len(runes) && unicode.IsSpace(runes[idx]) {
			idx++
		}
		start := idx
		for idx < len(runes) && unicode.IsNumber(runes[idx]) {
			idx++
		}
		if start == idx {
			break
		}
		groups++
		for idx < len(runes) && unicode.IsSpace(runes[idx]) {
			idx++
		}
	}
	if groups == 0 || idx >= len(runes) || !unicode.IsUpper(runes[idx]) {
		return input
	}
	first := strings.Fields(string(runes[:idx]))
	if groups == 1 && (len(first) != 1 || utf8.RuneCountInString(first[0]) > 4) {
		return input
	}
	return string(runes[idx:])
}

func tokenSet(input string) map[string]float64 {
	tokens := map[string]float64{}
	for _, token := range strings.FieldsFunc(strings.ToLower(input), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	}) {
		for _, variant := range tokenVariants(token) {
			tokens[variant]++
		}
	}
	return tokens
}

func weightedTokenSet(input string) map[string]float64 {
	raw := rawTokens(input)
	weights := map[string]float64{}
	for _, token := range raw {
		for _, variant := range tokenVariants(token) {
			if weights[variant] == 0 {
				weights[variant] = 1
			}
		}
	}
	return weights
}

func rawTokens(input string) []string {
	var out []string
	for _, token := range strings.FieldsFunc(strings.ToLower(input), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	}) {
		token = strings.Trim(token, `"'’“”‘’[]{}<>/\\|*_+=~`)
		if utf8.RuneCountInString(token) >= 3 {
			out = append(out, token)
		}
	}
	return out
}

func tokenVariants(token string) []string {
	token = strings.Trim(token, `"'’“”‘’[]{}<>/\\|*_+=~`)
	if utf8.RuneCountInString(token) < 3 {
		return nil
	}
	var out []string
	add := func(value string) {
		if utf8.RuneCountInString(value) >= 3 {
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

func bestSpan(queryTokens map[string]float64, block string) string {
	spans := splitSpans(block)
	if len(spans) == 0 {
		return block
	}
	best := spans[0]
	bestScore := -1.0
	for _, span := range spans {
		span = strings.Join(strings.Fields(stripLeadingReferenceResidue(referenceMarkerPattern.ReplaceAllString(span, " "))), " ")
		score := overlapScore(queryTokens, tokenSet(span))
		if score > bestScore {
			best = span
			bestScore = score
		}
	}
	return best
}

func splitSpans(input string) []string {
	var spans []string
	start := 0
	for idx, r := range input {
		if r != '.' && r != '?' && r != '!' && r != '\n' {
			continue
		}
		if r == '.' && isDecimalPoint(input, idx) {
			continue
		}
		span := strings.TrimSpace(input[start : idx+utf8.RuneLen(r)])
		if span != "" {
			spans = append(spans, span)
		}
		start = idx + utf8.RuneLen(r)
	}
	if start < len(input) {
		span := strings.TrimSpace(input[start:])
		if span != "" {
			spans = append(spans, span)
		}
	}
	return spans
}

func isDecimalPoint(input string, idx int) bool {
	if idx <= 0 || idx+1 >= len(input) {
		return false
	}
	return input[idx-1] >= '0' && input[idx-1] <= '9' && input[idx+1] >= '0' && input[idx+1] <= '9'
}

func overlapScore(a, b map[string]float64) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	score := 0.0
	for token, weight := range a {
		if count := b[token]; count > 0 {
			score += weight * math.Log1p(count)
		}
	}
	return score
}

func compactRunes(text string, max int) string {
	text = strings.Join(strings.Fields(text), " ")
	if max <= 0 || utf8.RuneCountInString(text) <= max {
		return text
	}
	var b strings.Builder
	count := 0
	for _, r := range text {
		if count >= max {
			break
		}
		b.WriteRune(r)
		count++
	}
	return strings.TrimSpace(b.String())
}

func extractSystemContext(messages []domain.Message) string {
	for _, msg := range messages {
		if msg.Role != "system" {
			continue
		}
		if idx := strings.Index(msg.Content, "Context:\n"); idx >= 0 {
			return msg.Content[idx+len("Context:\n"):]
		}
		return msg.Content
	}
	return ""
}

func latestUserContent(messages []domain.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			return messages[i].Content
		}
	}
	return ""
}

var (
	referenceMarkerPattern = regexp.MustCompile(`\[\s*\d+[a-zA-Z]?\s*\]`)
)
