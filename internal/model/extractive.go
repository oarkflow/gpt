package model

import (
	"context"
	"math"
	"regexp"
	"sort"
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
		Content: extractiveEvidence(query, latestUserContent(req.Messages), extractSystemContext(req.Messages)),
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

func extractiveEvidence(query, originalQuery, contextText string) string {
	contextText = strings.TrimSpace(contextText)
	if contextText == "" {
		return "This information was not found in the ingested data."
	}
	blocks := contextBlocks(contextText)
	if len(blocks) == 0 {
		return "This information was not found in the ingested data."
	}
	rawQueryTokens := rawTokens(query)

	// Score all blocks and sort by score descending.
	type scored struct {
		block evidenceBlock
		score float64
	}
	var candidates []scored
	for _, block := range blocks {
		score := overlapScore(rawQueryTokens, tokenSet(block.ScoreText))
		if score <= 0 {
			continue
		}
		// Deprioritize trivially short blocks (navigation/metadata residue).
		if len(strings.Fields(block.Text)) < 5 {
			score *= 0.3
		}
		candidates = append(candidates, scored{block: block, score: score})
	}
	if len(candidates) == 0 {
		return "This information was not found in the ingested data."
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })

	// Try each candidate until one passes the overlap check.
	for _, c := range candidates {
		if !hasEnoughMeaningfulOverlap(query, originalQuery, c.block.ScoreText) {
			continue
		}
		text := c.block.Text
		if len([]rune(text)) > 600 {
			text = bestSpan(rawQueryTokens, originalQuery, text)
		}
		return compactRunes(text, 1200)
	}
	return "This information was not found in the ingested data."
}

type evidenceBlock struct {
	Text      string
	ScoreText string
}

func contextBlocks(input string) []evidenceBlock {
	input = extractContextBlockSection(input)
	raw := strings.Split(input, "\n\n")
	blocks := make([]evidenceBlock, 0, len(raw))
	for _, block := range raw {
		block, scoreText := stripContextHeader(block)
		block = referenceMarkerPattern.ReplaceAllString(block, " ")
		block = stripLeadingReferenceResidue(block)
		block = strings.Join(strings.Fields(block), " ")
		if block == "" {
			continue
		}
		scoreText = referenceMarkerPattern.ReplaceAllString(scoreText, " ")
		scoreText = strings.Join(strings.Fields(scoreText), " ")
		blocks = append(blocks, evidenceBlock{Text: block, ScoreText: scoreText})
	}
	return blocks
}

func extractContextBlockSection(input string) string {
	if idx := strings.Index(input, "### CONTEXT BLOCKS"); idx >= 0 {
		input = input[idx+len("### CONTEXT BLOCKS"):]
		if end := strings.Index(input, "### USER QUESTION"); end >= 0 {
			input = input[:end]
		}
		return strings.TrimSpace(input)
	}
	return input
}

func stripContextHeader(block string) (string, string) {
	lines := strings.Split(block, "\n")
	if len(lines) < 2 {
		return block, block
	}
	first := strings.TrimSpace(lines[0])
	if strings.HasPrefix(first, "[") && strings.Contains(first, "]") {
		body := stripBlockMetadata(lines[1:])
		section, subject := evidenceFields(first)
		if section == "" {
			return body, body
		}
		signal := sectionSignal(section, subject)
		scoreSignal := strings.Repeat(signal+" ", 32) + " " + strings.Repeat(subject+" ", 32)
		return section + "\n" + body, body + " " + scoreSignal
	}
	return block, block
}

func stripBlockMetadata(lines []string) string {
	var body []string
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "Section:") ||
			strings.HasPrefix(trimmed, "URL:") ||
			strings.HasPrefix(trimmed, "IngestedAt:") ||
			strings.HasPrefix(trimmed, "Score:") ||
			strings.HasPrefix(trimmed, "Intent:") ||
			strings.HasPrefix(trimmed, "Selected chunks:") {
			continue
		}
		body = append(body, line)
	}
	return strings.Join(body, "\n")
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
			if extractiveStopword(variant) {
				continue
			}
			if weights[variant] == 0 {
				weights[variant] = 1
			}
		}
	}
	return weights
}

func hasEnoughMeaningfulOverlap(query, originalQuery, evidence string) bool {
	queryTokens := meaningfulTokenSet(query)
	if len(queryTokens) == 0 {
		return true
	}
	evidenceTokens := tokenSet(evidence)
	
	// Only apply strict relation rules to the original user query, 
	// preventing synonym expansions from triggering false requirements.
	originalTokens := meaningfulTokenSet(originalQuery)
	if missesRequiredRelation(originalTokens, evidenceTokens) {
		return false
	}
	hits := 0
	for token := range queryTokens {
		if evidenceTokens[token] > 0 {
			hits++
		}
	}
	if len(queryTokens) > 6 {
		return hits >= 2
	}
	return hits >= 1
}

func meaningfulTokenSet(input string) map[string]bool {
	out := map[string]bool{}
	for _, token := range rawTokens(input) {
		for _, variant := range tokenVariants(token) {
			if extractiveStopword(variant) {
				continue
			}
			out[variant] = true
		}
	}
	return out
}

func extractiveStopword(token string) bool {
	switch token {
	case "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
		"give", "has", "have", "how", "in", "into", "is", "it", "of", "on",
		"or", "show", "that", "the", "their", "them", "there", "these", "this",
		"those", "to", "was", "were", "what", "when", "where", "which", "who",
		"with", "without", "page", "article", "source", "data", "information":
		return true
	default:
		return false
	}
}

func missesRequiredRelation(queryTokens map[string]bool, evidenceTokens map[string]float64) bool {
	hasRequired := false
	matchedRequired := false
	for token := range queryTokens {
		if !requiredRelationToken(token) {
			continue
		}
		hasRequired = true
		if evidenceTokens[token] > 0 {
			matchedRequired = true
		}
	}
	return hasRequired && !matchedRequired
}

func requiredRelationToken(token string) bool {
	switch token {
	case "area", "border", "borders", "bordered", "bordering", "bord",
		"capital", "capit", "population", "popul", "province", "provinces",
		"provinc", "provin", "leader", "lead", "minister", "president",
		"currency", "language", "religion", "density", "elevation":
		return true
	default:
		return false
	}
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
		if (suffix == "s" || suffix == "es") && utf8.RuneCountInString(stem) <= 4 {
			continue
		}
		add(stem)
	}
	return out
}

func bestSpan(rawQueryTokens []string, originalQuery, block string) string {
	spans := splitSpans(block)
	if len(spans) == 0 {
		return block
	}
	originalTokens := meaningfulTokenSet(originalQuery)
	best := spans[0]
	bestScore := -1.0
	for _, span := range spans {
		spanText := strings.Join(strings.Fields(stripLeadingReferenceResidue(referenceMarkerPattern.ReplaceAllString(span, " "))), " ")
		spanTokens := tokenSet(spanText)
		score := overlapScore(rawQueryTokens, spanTokens)
		
		// Heavily penalize spans that miss a required relation
		if missesRequiredRelation(originalTokens, spanTokens) {
			score *= 0.1
		}
		
		if score > bestScore {
			best = spanText
			bestScore = score
		}
	}
	return best
}

func splitSpans(input string) []string {
	var sentences []string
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
			sentences = append(sentences, span)
		}
		start = idx + utf8.RuneLen(r)
	}
	if start < len(input) {
		span := strings.TrimSpace(input[start:])
		if span != "" {
			sentences = append(sentences, span)
		}
	}
	if len(sentences) == 0 {
		return nil
	}
	
	// Create sliding windows of 2 sentences to preserve context
	var spans []string
	for i := 0; i < len(sentences); i++ {
		span := sentences[i]
		if i+1 < len(sentences) {
			span += " " + sentences[i+1]
		}
		spans = append(spans, span)
	}
	return spans
}

func isDecimalPoint(input string, idx int) bool {
	if idx <= 0 || idx+1 >= len(input) {
		return false
	}
	return input[idx-1] >= '0' && input[idx-1] <= '9' && input[idx+1] >= '0' && input[idx+1] <= '9'
}

func overlapScore(rawQueryTokens []string, b map[string]float64) float64 {
	if len(rawQueryTokens) == 0 || len(b) == 0 {
		return 0
	}
	score := 0.0
	seen := map[string]bool{}
	for _, token := range rawQueryTokens {
		variants := tokenVariants(token)

		isStopword := false
		for _, variant := range variants {
			if extractiveStopword(variant) {
				isStopword = true
				break
			}
		}
		if isStopword {
			continue
		}

		maxCount := 0.0
		for _, variant := range variants {
			if count := b[variant]; count > maxCount {
				maxCount = count
			}
		}

		if len(variants) > 0 {
			canonical := variants[0]
			for _, v := range variants {
				if len(v) < len(canonical) {
					canonical = v
				}
			}
			if seen[canonical] {
				continue
			}
			seen[canonical] = true
		}

		if maxCount > 0 {
			score += math.Log1p(maxCount)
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
		if strings.Contains(msg.Content, "### CONTEXT BLOCKS") {
			return msg.Content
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
