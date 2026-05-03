package rag

import (
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/oarkflow/gpt/internal/domain"
)

var (
	capitalizedEntityPattern = regexp.MustCompile(`\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:of|and|the|[A-Z][a-z]+|[A-Z]{2,})){0,5}`)
	yearPattern              = regexp.MustCompile(`\b(?:1[5-9]\d{2}|20\d{2}|21\d{2})\b`)
	parentheticalPattern     = regexp.MustCompile(`\(([^)]{2,80})\)`)
	officiallyPattern        = regexp.MustCompile(`(?i)\bofficially\s+(?:the\s+)?([^,.;]+)`)
	alsoKnownPattern         = regexp.MustCompile(`(?i)\balso known as\s+([^,.;]+)`)
)

func enrichChunks(doc domain.Document, chunks []domain.Chunk, graph *SynonymGraph) []domain.Chunk {
	docAliases := documentAliases(doc)
	subject := documentSubject(doc.Title)
	if subject == "" {
		subject = documentSubject(doc.URI)
	}
	if subject != "" {
		docAliases = append(docAliases, subject)
	}
	ingestedAt := doc.UpdatedAt
	if ingestedAt.IsZero() {
		ingestedAt = time.Now().UTC()
	}
	for idx := range chunks {
		chunk := &chunks[idx]
		chunk.SourceURL = doc.URI
		chunk.IngestedAt = ingestedAt
		chunk.Section = chunk.Metadata["section"]
		chunk.Entities = extractEntities(chunk.Section + " " + chunk.Title + " " + chunk.Text)
		chunk.Aliases = uniqueStrings(append(docAliases, aliasesForEntities(chunk.Entities, graph)...))
		if chunk.Metadata == nil {
			chunk.Metadata = map[string]string{}
		}
		chunk.Metadata["source_url"] = doc.URI
		chunk.Metadata["doc_title"] = doc.Title
		chunk.Metadata["chunk_index"] = strconv.Itoa(chunk.Ordinal)
		chunk.Metadata["ingested_at"] = ingestedAt.Format(time.RFC3339)
		if chunk.Section != "" {
			chunk.Metadata["section_title"] = chunk.Section
		}
		if len(chunk.Entities) > 0 {
			chunk.Metadata["entity_tags"] = strings.Join(chunk.Entities, ", ")
		}
		if len(chunk.Aliases) > 0 {
			chunk.Metadata["aliases"] = strings.Join(chunk.Aliases, ", ")
		}
	}
	return chunks
}

func extractEntities(text string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(value string) {
		value = strings.Trim(value, " \t\n\r,.;:()[]{}\"'")
		if len([]rune(value)) < 3 || seen[value] {
			return
		}
		seen[value] = true
		out = append(out, value)
	}
	for _, match := range capitalizedEntityPattern.FindAllString(text, -1) {
		add(match)
	}
	for _, match := range yearPattern.FindAllString(text, -1) {
		add(match)
	}
	sort.Strings(out)
	return out
}

func documentAliases(doc domain.Document) []string {
	var aliases []string
	aliases = append(aliases, aliasCandidates(doc.Title)...)
	first := firstParagraph(doc.Content)
	aliases = append(aliases, aliasCandidates(first)...)
	for _, match := range officiallyPattern.FindAllStringSubmatch(first, -1) {
		aliases = append(aliases, match[1])
	}
	for _, match := range alsoKnownPattern.FindAllStringSubmatch(first, -1) {
		aliases = append(aliases, match[1])
	}
	return uniqueStrings(cleanAliases(aliases))
}

func aliasCandidates(text string) []string {
	var aliases []string
	for _, match := range parentheticalPattern.FindAllStringSubmatch(text, -1) {
		for _, part := range strings.FieldsFunc(match[1], func(r rune) bool { return r == ',' || r == ';' || r == '/' }) {
			aliases = append(aliases, part)
		}
	}
	return aliases
}

func cleanAliases(values []string) []string {
	var out []string
	for _, value := range values {
		value = strings.Trim(value, " \t\n\r,.;:()[]{}\"'")
		if value == "" || strings.Contains(value, "://") || len([]rune(value)) > 80 || containsDigit(value) || len(strings.Fields(value)) > 8 {
			continue
		}
		out = append(out, value)
	}
	return out
}

func containsDigit(value string) bool {
	for _, r := range value {
		if r >= '0' && r <= '9' {
			return true
		}
	}
	return false
}

func aliasesForEntities(entities []string, graph *SynonymGraph) []string {
	if graph == nil {
		return nil
	}
	var aliases []string
	for _, entity := range entities {
		for _, token := range graph.ContentTokens(entity) {
			if canonical := graph.Stemmed[token]; canonical != "" {
				aliases = append(aliases, canonical)
				aliases = append(aliases, graph.Forward[canonical]...)
			}
		}
	}
	return uniqueStrings(aliases)
}

func firstParagraph(content string) string {
	if len(content) > 2500 {
		content = content[:2500]
	}
	parts := strings.Split(content, "\n\n")
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part != "" {
			return part
		}
	}
	return strings.TrimSpace(content)
}

func documentSubject(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	if strings.Contains(raw, "://") {
		if u, err := url.Parse(raw); err == nil {
			raw = strings.Trim(u.Path, "/")
		}
	}
	if idx := strings.Index(raw, " / "); idx >= 0 {
		raw = raw[:idx]
	}
	raw = strings.TrimRight(raw, "/")
	if idx := strings.LastIndex(raw, "/"); idx >= 0 {
		raw = raw[idx+1:]
	}
	raw = strings.NewReplacer("_", " ", "-", " ").Replace(raw)
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.Contains(raw, ".") {
		return ""
	}
	return raw
}
