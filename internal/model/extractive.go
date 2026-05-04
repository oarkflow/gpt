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
	answerQuery := strings.TrimSpace(req.AnswerQuery)
	if answerQuery == "" {
		answerQuery = query
	}
	return CompletionResponse{
		Model:   p.name,
		Content: FormatAnswer(extractiveEvidence(query, answerQuery, latestUserContent(req.Messages), extractSystemContext(req.Messages)), req.Format),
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

func extractiveEvidence(query, answerQuery, originalQuery, contextText string) string {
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
	var candidates []scoredEvidence
	for _, block := range blocks {
		score := overlapScore(rawQueryTokens, tokenSet(block.ScoreText))
		if score <= 0 {
			continue
		}
		// Deprioritize trivially short blocks (navigation/metadata residue).
		if len(strings.Fields(block.Text)) < 5 {
			score *= 0.3
		}
		candidates = append(candidates, scoredEvidence{block: block, score: score})
	}
	if len(candidates) == 0 {
		return "This information was not found in the ingested data."
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })

	if answer := bestYesNoEvidenceAnswer(query, answerQuery, originalQuery, rawQueryTokens, candidates); answer != "" {
		return compactRunes(answer, 1200)
	}
	if isYesNoQuestion(originalQuery) {
		return "This information was not found in the ingested data."
	}
	if answer := bestDescriptiveEvidenceAnswer(query, originalQuery, rawQueryTokens, candidates); answer != "" {
		return compactRunes(answer, 1200)
	}
	if isDescriptiveQuestion(originalQuery) {
		return "This information was not found in the ingested data."
	}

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
	Body      string
	ScoreText string
}

func contextBlocks(input string) []evidenceBlock {
	input = extractContextBlockSection(input)
	raw := strings.Split(input, "\n\n")
	blocks := make([]evidenceBlock, 0, len(raw))
	for _, block := range raw {
		block, scoreText, body := stripContextHeader(block)
		block = referenceMarkerPattern.ReplaceAllString(block, " ")
		block = stripLeadingReferenceResidue(block)
		block = strings.Join(strings.Fields(block), " ")
		if block == "" {
			continue
		}
		body = referenceMarkerPattern.ReplaceAllString(body, " ")
		body = stripLeadingReferenceResidue(body)
		body = strings.Join(strings.Fields(body), " ")
		scoreText = referenceMarkerPattern.ReplaceAllString(scoreText, " ")
		scoreText = strings.Join(strings.Fields(scoreText), " ")
		blocks = append(blocks, evidenceBlock{Text: block, Body: body, ScoreText: scoreText})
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

func stripContextHeader(block string) (string, string, string) {
	lines := strings.Split(block, "\n")
	if len(lines) < 2 {
		return block, block, block
	}
	first := strings.TrimSpace(lines[0])
	if strings.HasPrefix(first, "[") && strings.Contains(first, "]") {
		body := stripBlockMetadata(lines[1:])
		section, subject := evidenceFields(first)
		if section == "" {
			return body, body, body
		}
		signal := sectionSignal(section, subject)
		scoreSignal := strings.Repeat(signal+" ", 32) + " " + strings.Repeat(subject+" ", 32)
		return section + "\n" + body, body + " " + scoreSignal, body
	}
	return block, block, block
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

func hasEnoughMeaningfulOverlap(query, originalQuery, evidence string) bool {
	queryTokens := meaningfulTokenSet(query)
	if len(queryTokens) == 0 {
		return true
	}
	evidenceTokens := tokenSet(evidence)

	hits := 0
	for token := range queryTokens {
		if evidenceTokens[token] > 0 {
			hits++
		}
	}
	if len(nonEntityMeaningfulTokens(queryTokens, originalQuery)) > 0 {
		hasNonEntityHit := false
		for token := range nonEntityMeaningfulTokens(queryTokens, originalQuery) {
			if evidenceTokens[token] > 0 {
				hasNonEntityHit = true
				break
			}
		}
		if !hasNonEntityHit {
			return false
		}
	}
	if len(queryTokens) > 6 {
		return hits >= 2
	}
	return hits >= 1
}

func nonEntityMeaningfulTokens(queryTokens map[string]bool, originalQuery string) map[string]bool {
	entityTokens := map[string]bool{}
	for _, token := range namedTokens(originalQuery) {
		for _, variant := range tokenVariants(token) {
			entityTokens[variant] = true
		}
	}
	out := map[string]bool{}
	for token := range queryTokens {
		if !entityTokens[token] {
			out[token] = true
		}
	}
	return out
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
		"about", "describe", "does", "explain", "give", "has", "have", "how", "in", "into", "is", "it", "like", "look", "mean", "of", "on",
		"or", "show", "that", "the", "their", "them", "there", "these", "this",
		"those", "to", "tell", "was", "were", "what", "when", "where", "which", "who",
		"with", "without", "page", "article", "source", "data", "information":
		return true
	default:
		return false
	}
}

func bestDescriptiveEvidenceAnswer(query, originalQuery string, rawQueryTokens []string, candidates []scoredEvidence) string {
	if !isDescriptiveQuestion(originalQuery) {
		return ""
	}
	attributeTerms := descriptiveAttributeTerms(query, originalQuery)
	if len(attributeTerms) == 0 {
		return ""
	}
	type spanScore struct {
		text  string
		score float64
	}
	var spans []spanScore
	for _, c := range candidates {
		if !hasEnoughMeaningfulOverlap(query, originalQuery, c.block.ScoreText) {
			continue
		}
		body := c.block.Body
		if body == "" {
			body = c.block.Text
		}
		for _, span := range singleSentenceSpans(body) {
			span = strings.Join(strings.Fields(stripLeadingReferenceResidue(referenceMarkerPattern.ReplaceAllString(span, " "))), " ")
			if span == "" || !spanContainsAnyTerm(span, attributeTerms) || startsWithDescriptiveResidue(span) {
				continue
			}
			score := overlapScore(rawQueryTokens, tokenSet(span)) + float64(attributeHitCount(span, attributeTerms))*4
			if describesDifferentObject(span, attributeTerms) {
				score -= 8
			}
			if score >= 4 {
				spans = append(spans, spanScore{text: span, score: score})
			}
		}
	}
	if len(spans) == 0 {
		return ""
	}
	sort.SliceStable(spans, func(i, j int) bool { return spans[i].score > spans[j].score })
	var selected []string
	seen := map[string]bool{}
	for _, span := range spans {
		key := strings.ToLower(span.text)
		if seen[key] {
			continue
		}
		seen[key] = true
		selected = append(selected, span.text)
		if len(selected) == 3 {
			break
		}
	}
	return strings.Join(selected, " ")
}

func isDescriptiveQuestion(query string) bool {
	normalized := strings.ToLower(strings.Join(strings.Fields(query), " "))
	return strings.HasPrefix(normalized, "describe ") ||
		strings.HasPrefix(normalized, "explain ") ||
		strings.HasPrefix(normalized, "tell me about ") ||
		strings.HasPrefix(normalized, "what does ") ||
		(strings.HasPrefix(normalized, "what is ") && strings.Contains(normalized, " like"))
}

func descriptiveAttributeTerms(query, originalQuery string) []string {
	queryTokens := meaningfulTokenSet(query)
	terms := nonEntityMeaningfulTokens(queryTokens, originalQuery)
	var out []string
	for token := range terms {
		if extractiveStopword(token) {
			continue
		}
		out = append(out, token)
	}
	sort.Strings(out)
	return out
}

func spanContainsAnyTerm(text string, terms []string) bool {
	haystack := tokenSet(text)
	for _, term := range terms {
		if haystack[term] > 0 {
			return true
		}
	}
	return false
}

func attributeHitCount(text string, terms []string) int {
	haystack := tokenSet(text)
	hits := 0
	for _, term := range terms {
		if haystack[term] > 0 {
			hits++
		}
	}
	return hits
}

func startsWithDescriptiveResidue(text string) bool {
	tokens := rawTokens(text)
	if len(tokens) == 0 {
		return false
	}
	switch tokens[0] {
	case "motto", "anthem", "emblem", "capital", "largest", "official", "language", "demonym", "government":
		return true
	default:
		return false
	}
}

func describesDifferentObject(text string, attributeTerms []string) bool {
	tokens := rawTokens(text)
	if len(tokens) == 0 {
		return false
	}
	lead := tokens[0]
	if lead == "the" && len(tokens) > 1 {
		lead = tokens[1]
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

type scoredEvidence struct {
	block evidenceBlock
	score float64
}

func bestYesNoEvidenceAnswer(query, answerQuery, originalQuery string, rawQueryTokens []string, candidates []scoredEvidence) string {
	if !isYesNoQuestion(originalQuery) {
		return ""
	}
	bestText := ""
	bestScore := 0.0
	for _, c := range candidates {
		if !hasEnoughMeaningfulOverlap(query, originalQuery, c.block.ScoreText) {
			continue
		}
		for _, span := range candidateEvidenceSpans(c.block.Text, rawQueryTokens, originalQuery) {
			score := yesNoEvidenceScore(answerQuery, originalQuery, span)
			if score > bestScore {
				bestText = span
				bestScore = score
			}
		}
	}
	if bestText == "" {
		return ""
	}
	return "Yes. " + bestText
}

func candidateEvidenceSpans(text string, rawQueryTokens []string, originalQuery string) []string {
	var spans []string
	for _, span := range singleSentenceSpans(text) {
		span = strings.Join(strings.Fields(stripLeadingReferenceResidue(referenceMarkerPattern.ReplaceAllString(span, " "))), " ")
		if span != "" {
			spans = append(spans, span)
		}
	}
	if len(spans) == 0 {
		spans = append(spans, text)
	}
	if len([]rune(text)) > 600 {
		best := bestSpan(rawQueryTokens, originalQuery, text)
		if best != "" {
			spans = append(spans, best)
		}
	}
	return spans
}

func yesNoEvidenceScore(answerQuery, originalQuery, evidence string) float64 {
	if !isYesNoQuestion(originalQuery) {
		return 0
	}
	requiredTokens := yesNoRequiredTokens(originalQuery)
	if len(requiredTokens) == 0 {
		return 0
	}
	requiredPositions := evidenceRequiredTokenPositions(evidence, requiredTokens)
	positions := evidenceTokenPositions(evidence)
	for token := range requiredTokens {
		if len(requiredPositions[token]) == 0 {
			return 0
		}
		positions[token] = requiredPositions[token]
	}
	supportTokens := yesNoSupportTokens(answerQuery, requiredTokens)
	bestSpan := 0
	supportHits := 0
	for token := range supportTokens {
		if len(positions[token]) == 0 {
			continue
		}
		supportHits++
		span := tokenPositionSpan(requiredTokens, positions, positions[token])
		if span > 0 && (bestSpan == 0 || span < bestSpan) {
			bestSpan = span
		}
	}
	if supportHits == 0 || bestSpan == 0 || bestSpan > 18 {
		return 0
	}
	return float64(supportHits+1) + 1/float64(bestSpan)
}

func isYesNoQuestion(query string) bool {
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

func yesNoRequiredTokens(query string) map[string]bool {
	out := map[string]bool{}
	for _, token := range namedTokens(query) {
		for _, variant := range tokenVariants(token) {
			if extractiveStopword(variant) {
				continue
			}
			out[variant] = true
		}
	}
	if len(out) > 0 {
		return out
	}
	return out
}

func yesNoSupportTokens(query string, required map[string]bool) map[string]bool {
	out := map[string]bool{}
	for _, token := range rawTokens(query) {
		for _, variant := range tokenVariants(token) {
			if extractiveStopword(variant) || required[variant] {
				continue
			}
			out[variant] = true
		}
	}
	return out
}

func evidenceTokenPositions(evidence string) map[string][]int {
	positions := map[string][]int{}
	pos := 0
	for _, raw := range evidenceFieldsForPositions(evidence) {
		for _, token := range tokenVariants(strings.ToLower(raw)) {
			positions[token] = append(positions[token], pos)
		}
		pos++
	}
	return positions
}

func evidenceRequiredTokenPositions(evidence string, required map[string]bool) map[string][]int {
	fields := evidenceFieldsForPositions(evidence)
	positions := map[string][]int{}
	for idx, raw := range fields {
		for _, token := range tokenVariants(strings.ToLower(raw)) {
			if !required[token] || embeddedInDifferentProperName(fields, idx, required) {
				continue
			}
			positions[token] = append(positions[token], idx)
		}
	}
	return positions
}

func evidenceFieldsForPositions(evidence string) []string {
	return strings.FieldsFunc(strings.TrimSpace(evidence), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
}

func embeddedInDifferentProperName(fields []string, idx int, required map[string]bool) bool {
	if idx < 0 || idx >= len(fields) {
		return false
	}
	if adjacentUnrequiredProperToken(fields, idx+1, required) {
		return true
	}
	return idx > 0 && adjacentUnrequiredProperToken(fields, idx-1, required)
}

func adjacentUnrequiredProperToken(fields []string, idx int, required map[string]bool) bool {
	if idx < 0 || idx >= len(fields) || !startsUpper(fields[idx]) {
		return false
	}
	for _, token := range tokenVariants(strings.ToLower(fields[idx])) {
		if required[token] {
			return false
		}
	}
	return true
}

func tokenPositionSpan(required map[string]bool, positions map[string][]int, supportPositions []int) int {
	best := 0
	for _, support := range supportPositions {
		minPos, maxPos := support, support
		ok := true
		for token := range required {
			pos := closestPosition(positions[token], support)
			if pos < 0 {
				ok = false
				break
			}
			if pos < minPos {
				minPos = pos
			}
			if pos > maxPos {
				maxPos = pos
			}
		}
		if !ok {
			continue
		}
		span := maxPos - minPos + 1
		if best == 0 || span < best {
			best = span
		}
	}
	return best
}

func closestPosition(positions []int, target int) int {
	if len(positions) == 0 {
		return -1
	}
	best := positions[0]
	bestDistance := best - target
	if bestDistance < 0 {
		bestDistance = -bestDistance
	}
	for _, pos := range positions[1:] {
		distance := pos - target
		if distance < 0 {
			distance = -distance
		}
		if distance < bestDistance {
			best = pos
			bestDistance = distance
		}
	}
	return best
}

func namedTokens(query string) []string {
	fields := strings.FieldsFunc(strings.TrimSpace(query), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
	var out []string
	for idx, field := range fields {
		if idx == 0 {
			continue
		}
		if startsUpper(field) || allCaps(field) {
			out = append(out, strings.ToLower(field))
		}
	}
	return out
}

func startsUpper(input string) bool {
	r, _ := utf8.DecodeRuneInString(input)
	return unicode.IsUpper(r)
}

func allCaps(input string) bool {
	hasLetter := false
	for _, r := range input {
		if !unicode.IsLetter(r) {
			continue
		}
		hasLetter = true
		if unicode.IsLower(r) {
			return false
		}
	}
	return hasLetter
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

func bestSpan(rawQueryTokens []string, _, block string) string {
	spans := splitSpans(block)
	if len(spans) == 0 {
		return block
	}
	best := spans[0]
	bestScore := -1.0
	for _, span := range spans {
		spanText := strings.Join(strings.Fields(stripLeadingReferenceResidue(referenceMarkerPattern.ReplaceAllString(span, " "))), " ")
		spanTokens := tokenSet(spanText)
		score := overlapScore(rawQueryTokens, spanTokens)

		if score > bestScore {
			best = spanText
			bestScore = score
		}
	}
	return best
}

func splitSpans(input string) []string {
	sentences := singleSentenceSpans(input)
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

func singleSentenceSpans(input string) []string {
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
	return sentences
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
