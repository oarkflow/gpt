package rag

import (
	"sort"
	"strings"
)

type SynonymGraph struct {
	Forward map[string][]string
	Reverse map[string]string
	Stemmed map[string]string
	Stops   map[string]bool
}

func NewSynonymGraph(forward map[string][]string, stopwords []string) *SynonymGraph {
	g := &SynonymGraph{
		Forward: map[string][]string{},
		Reverse: map[string]string{},
		Stemmed: map[string]string{},
		Stops:   map[string]bool{},
	}
	for _, word := range append(defaultQueryStopwords(), stopwords...) {
		for _, token := range tokenize(word) {
			g.Stops[token] = true
		}
	}
	for canonical, aliases := range forward {
		g.Add(canonical, aliases...)
	}
	return g
}

func defaultQueryStopwords() []string {
	return []string{
		"a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
		"give", "has", "have", "how", "in", "into", "is", "it", "of", "on",
		"or", "show", "that", "the", "their", "them", "there", "these", "this",
		"those", "to", "was", "were", "what", "when", "where", "which", "who",
		"with", "without",
	}
}

func (g *SynonymGraph) Add(canonical string, aliases ...string) {
	if g == nil {
		return
	}
	canonTokens := phraseTokens(canonical)
	if len(canonTokens) == 0 {
		return
	}
	canon := strings.Join(canonTokens, " ")
	seen := map[string]bool{}
	addAlias := func(value string) {
		value = strings.TrimSpace(value)
		if value == "" {
			return
		}
		tokens := phraseTokens(value)
		if len(tokens) == 0 {
			return
		}
		alias := strings.Join(tokens, " ")
		if alias == canon || seen[alias] {
			return
		}
		seen[alias] = true
		g.Forward[canon] = append(g.Forward[canon], alias)
		g.Reverse[alias] = canon
		for _, token := range tokens {
			g.Stemmed[token] = canon
		}
	}
	for _, token := range canonTokens {
		g.Stemmed[token] = canon
	}
	for _, alias := range aliases {
		addAlias(alias)
	}
	sort.Strings(g.Forward[canon])
}

func (g *SynonymGraph) ExpandQuery(query string) []string {
	base := g.ContentTokens(query)
	seen := map[string]bool{}
	var terms []string
	add := func(value string) {
		value = strings.TrimSpace(value)
		if value == "" || seen[value] {
			return
		}
		seen[value] = true
		terms = append(terms, value)
	}
	for _, token := range base {
		add(token)
		if g == nil {
			continue
		}
		if canonical := g.Stemmed[token]; canonical != "" {
			add(canonical)
			for _, alias := range g.Forward[canonical] {
				add(alias)
			}
		}
		for _, alias := range g.Forward[token] {
			add(alias)
		}
	}
	if len(terms) == 0 {
		add(strings.TrimSpace(query))
	}
	return terms
}

func (g *SynonymGraph) ExpandQueries(query string) []string {
	terms := g.ExpandQuery(query)
	queries := []string{strings.Join(terms, " ")}
	for _, term := range terms {
		if strings.Contains(term, " ") {
			queries = append(queries, term)
		}
	}
	return uniqueStrings(queries)
}

func (g *SynonymGraph) ContentTokens(input string) []string {
	tokens := canonicalTokens(input)
	if g == nil || len(g.Stops) == 0 {
		return tokens
	}
	var out []string
	for _, token := range tokens {
		if !g.Stops[token] {
			out = append(out, token)
		}
	}
	return out
}

func canonicalTokens(input string) []string {
	seen := map[string]bool{}
	var out []string
	for _, token := range tokenize(input) {
		if seen[token] {
			continue
		}
		seen[token] = true
		out = append(out, token)
	}
	return out
}

func phraseTokens(input string) []string {
	seen := map[string]bool{}
	var out []string
	for _, token := range rawTokens(input) {
		if seen[token] {
			continue
		}
		seen[token] = true
		out = append(out, token)
	}
	return out
}

func uniqueStrings(values []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value == "" || seen[value] {
			continue
		}
		seen[value] = true
		out = append(out, value)
	}
	return out
}
