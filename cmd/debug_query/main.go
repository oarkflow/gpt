package main

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/model"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/storage"
)

func main() {
	root := "./data/nepal-wikipedia"
	meta, _ := storage.NewSQLiteStore(filepath.Join(root, "meta.db"))
	docs, _ := storage.NewDocumentStore(filepath.Join(root, "documents"))

	// Create synonym graph with our default stopwords and some basic aliases
	graph := rag.NewSynonymGraph(map[string][]string{
		"best":       {"top", "leading", "notable", "premier"},
		"visit":      {"tourism", "tourist", "travel", "destinations"},
		"place":      {"destination", "site", "location", "attraction"},
		"places":     {"destinations", "sites", "locations", "attractions"},
		"population": {"demographics", "census", "populace"},
		"capital":    {"metropolis", "seat of government"},
		"economy":    {"gdp", "industry", "trade", "exports", "imports"},
		"history":    {"past", "origin", "background", "historical"},
		"geography":  {"terrain", "landscape", "elevation", "topography"},
		"culture":    {"tradition", "customs", "heritage", "festival"},
		"leader":     {"prime minister", "president", "monarch"},
		"language":   {"dialect", "linguistic"},
	}, []string{
		"a", "an", "and", "are", "how", "in", "is", "of", "the", "to", "was", "were", "what", "when", "where", "which", "who",
	})

	index, _ := rag.NewIndex(rag.Options{
		DataDir:       filepath.Join(root, "index"),
		DocumentStore: docs,
		MetaStore:     meta,
		Synonyms:      graph,
	})

	queries := []string{
		"population of Nepal",
	}

	_ = model.NewExtractiveProvider("extractive")

	for _, q := range queries {
		fmt.Printf("\n=== Query: %q ===\n", q)
		tokens := graph.ContentTokens(q)
		fmt.Printf("Tokens: %v\n", tokens)
		expanded := graph.ExpandQueries(q)
		fmt.Printf("Expanded: %v\n", expanded)

		results, _ := index.SearchMulti(context.Background(), expanded, 10, nil)
		fmt.Println("--- Top 10 Chunks ---")

		var contextBuilder strings.Builder
		for i, r := range results {
			if r.Chunk.Section == "Media" {
				fmt.Printf("--- MEDIA CHUNK FULL TEXT ---\n%s\n--------------------------\n", r.Chunk.Text)
			}
			if i < 10 || strings.Contains(r.Chunk.Text, "Tibet Autonomous Region") {
				fmt.Printf("  #%d Score=%.2f Section=%q Text=%s\n", i+1, r.Score, r.Chunk.Section, truncate(r.Chunk.Text, 80))
				// Print term counts for this chunk
				textLow := strings.ToLower(r.Chunk.Text)
				fmt.Printf("      Counts: nepal=%d, country=%d, countries=%d, border=%d, bord=%d\n",
					strings.Count(textLow, "nepal"), strings.Count(textLow, "country"),
					strings.Count(textLow, "countries"), strings.Count(textLow, "border"), strings.Count(textLow, "bord"))
			}
			if i < 10 {
				contextBuilder.WriteString(fmt.Sprintf("[wikipedia-nepal] %s / %s\nSection: %s\nURL: %s\nScore: %.4f\n%s\n\n",
					"http://en.wikipedia.org/wiki/Nepal", r.Chunk.Section, r.Chunk.Section, "http://en.wikipedia.org/wiki/Nepal", r.Score, r.Chunk.Text))
			}
		}

		fmt.Println("--- Extractive Provider Trace ---")
		req := model.CompletionRequest{
			Query: strings.Join(expanded, " "),
			Messages: []domain.Message{
				{Role: "system", Content: "### CONTEXT BLOCKS\n" + contextBuilder.String() + "\n### USER QUESTION\n" + q + "\n\n### ANSWER\n"},
				{Role: "user", Content: q},
			},
		}

		// Let's copy the extractiveEvidence logic here to print scores
		contextText := extractSystemContext(req.Messages)
		blocks := contextBlocks(contextText)
		rawQueryTokens := rawTokens(strings.Join(expanded, " "))
		
		type scored struct {
			block evidenceBlock
			score float64
			index int
		}
		var candidates []scored
		for idx, block := range blocks {
			score := overlapScore(rawQueryTokens, tokenSet(block.ScoreText))
			if score <= 0 {
				continue
			}
			if len(strings.Fields(block.Text)) < 5 {
				score *= 0.3
			}
			candidates = append(candidates, scored{block: block, score: score, index: idx})
		}
		sort.Slice(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })
		
		for _, c := range candidates {
			pass := hasEnoughMeaningfulOverlap(strings.Join(expanded, " "), q, c.block.ScoreText)
			sToks := tokenSet(c.block.ScoreText)
			fmt.Printf("Candidate (Block %d) Score=%.2f Pass=%v nepal=%.0f, country=%.0f, border=%.0f SectionText=%s\n", 
				c.index, c.score, pass, sToks["nepal"], sToks["country"], sToks["border"], truncate(c.block.ScoreText, 80))
			if pass {
				text := c.block.Text
				if len([]rune(text)) > 600 {
					text = bestSpan(rawQueryTokens, q, text)
					fmt.Printf("  -> bestSpan: %s\n", text)
				}
			}
		}
		
		if len(candidates) > 0 {
			// Find the best span for the top candidate
			bestC := candidates[0]
			// We simulate what it actually returns
			for _, c := range candidates {
				if hasEnoughMeaningfulOverlap(strings.Join(expanded, " "), q, c.block.ScoreText) {
					bestC = c
					break
				}
			}
			text := bestC.block.Text
			if len([]rune(text)) > 600 {
				text = bestSpan(rawQueryTokens, q, text)
			}
			fmt.Printf("\nSimulated Extractive Provider Answer: %s\n", text)
		}
	}
}

// Copy needed functions for debug script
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
			strings.HasPrefix(trimmed, "Categories:") {
			continue
		}
		body = append(body, line)
	}
	return strings.TrimSpace(strings.Join(body, "\n"))
}

var referenceMarkerPattern = regexp.MustCompile(`\[\d+]`)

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

func evidenceFields(header string) (string, string) {
	parts := strings.SplitN(header, "]", 2)
	if len(parts) < 2 {
		return "", ""
	}
	meta := strings.TrimSpace(parts[1])
	idx := strings.LastIndex(meta, "/")
	if idx < 0 {
		return meta, ""
	}
	return strings.TrimSpace(meta[idx+1:]), cleanDocumentTitle(meta[:idx])
}

func cleanDocumentTitle(title string) string {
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

type evidenceBlock struct {
	Text      string
	ScoreText string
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

func overlapScore(rawQueryTokens []string, b map[string]float64) float64 {
	if len(rawQueryTokens) == 0 || len(b) == 0 {
		return 0
	}
	score := 0.0
	seen := map[string]bool{}
	for _, token := range rawQueryTokens {
		variants := tokenVariants(token)
		
		// Find if any variant is a stopword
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
		
		// To avoid double-counting the exact same semantic token
		// we use a canonical representation (the shortest variant)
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

func hasEnoughMeaningfulOverlap(query, originalQuery, evidence string) bool {
	queryTokens := meaningfulTokenSet(query)
	if len(queryTokens) == 0 {
		return true
	}
	evidenceTokens := tokenSet(evidence)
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

func extractSystemContext(messages []domain.Message) string {
	for _, msg := range messages {
		if msg.Role == "system" {
			return extractContextBlockSection(msg.Content)
		}
	}
	return ""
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

func truncate(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}

var _ = domain.Document{}
