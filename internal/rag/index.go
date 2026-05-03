package rag

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/storage"
)

type Options struct {
	DataDir       string
	DocumentStore *storage.DocumentStore
	MetaStore     *storage.SQLiteStore
}

type Index struct {
	mu          sync.RWMutex
	dataDir     string
	segmentPath string
	docStore    *storage.DocumentStore
	metaStore   *storage.SQLiteStore
	docs        map[string]domain.Document
	chunks      map[string]domain.Chunk
	postings    map[string]map[string]int
	docFreq     map[string]int
}

type Stats struct {
	Documents    int   `json:"documents"`
	Chunks       int   `json:"chunks"`
	Terms        int   `json:"terms"`
	SegmentBytes int64 `json:"segment_bytes"`
}

type scoreRow struct {
	id    string
	score float64
}

func NewIndex(opts Options) (*Index, error) {
	if err := os.MkdirAll(opts.DataDir, 0o755); err != nil {
		return nil, err
	}
	idx := &Index{
		dataDir:     opts.DataDir,
		segmentPath: filepath.Join(opts.DataDir, "segments.jsonl"),
		docStore:    opts.DocumentStore,
		metaStore:   opts.MetaStore,
		docs:        map[string]domain.Document{},
		chunks:      map[string]domain.Chunk{},
		postings:    map[string]map[string]int{},
		docFreq:     map[string]int{},
	}
	if err := idx.load(); err != nil {
		return nil, err
	}
	return idx, nil
}

func (i *Index) AddDocument(ctx context.Context, doc domain.Document) error {
	i.mu.Lock()
	defer i.mu.Unlock()
	if doc.ID == "" {
		doc.ID = makeID(doc.SourceID, doc.URI, doc.Content)
	}
	if doc.CreatedAt.IsZero() {
		doc.CreatedAt = time.Now().UTC()
	}
	doc.UpdatedAt = time.Now().UTC()
	doc.ContentSHA = checksum(doc.Content)
	chunks := ChunkDocument(doc)
	i.docs[doc.ID] = doc
	if err := i.docStore.Save(doc); err != nil {
		return err
	}
	for _, chunk := range chunks {
		i.chunks[chunk.ID] = chunk
		seen := map[string]bool{}
		for _, tok := range tokenize(indexableChunkText(chunk)) {
			if i.postings[tok] == nil {
				i.postings[tok] = map[string]int{}
			}
			i.postings[tok][chunk.ID]++
			if !seen[tok] {
				i.docFreq[tok]++
				seen[tok] = true
			}
		}
	}
	return i.appendSegment(ctx, doc, chunks)
}

func (i *Index) Search(ctx context.Context, query string, limit int, acl []string) ([]domain.SearchResult, error) {
	i.mu.RLock()
	defer i.mu.RUnlock()
	tokens := tokenize(query)
	queryWeights := queryTokenWeights(query)
	if limit <= 0 {
		limit = 5
	}
	scores := map[string]float64{}
	bestByToken := map[string]scoreRow{}
	N := float64(len(i.chunks))
	for _, tok := range tokens {
		postings := i.postings[tok]
		if len(postings) == 0 {
			continue
		}
		if commonTerm(tok, i.docFreq[tok], N) {
			continue
		}
		idf := math.Log(1 + (N-float64(i.docFreq[tok])+0.5)/(float64(i.docFreq[tok])+0.5))
		queryWeight := queryWeights[tok] * (1 + math.Log1p(float64(len([]rune(tok)))))
		for chunkID, tf := range postings {
			chunk := i.chunks[chunkID]
			if !allowed(chunk.ACL, acl) {
				continue
			}
			dl := float64(len(tokenize(chunk.Text)))
			if dl == 0 {
				dl = 1
			}
			k1 := 1.2
			b := 0.75
			avgdl := 120.0
			if idf > 3 {
				idf = 3
			}
			score := queryWeight * idf * ((float64(tf) * (k1 + 1)) / (float64(tf) + k1*(1-b+b*(dl/avgdl))))
			scores[chunkID] += score
			if score > bestByToken[tok].score {
				bestByToken[tok] = scoreRow{id: chunkID, score: score}
			}
		}
	}
	for chunkID, chunk := range i.chunks {
		if !allowed(chunk.ACL, acl) {
			continue
		}
		if boost := i.sectionBoost(chunk, tokens, N); boost > 0 {
			scores[chunkID] += boost
		}
	}
	rows := make([]scoreRow, 0, len(scores))
	for id, score := range scores {
		rows = append(rows, scoreRow{id: id, score: score})
	}
	sort.Slice(rows, func(a, b int) bool { return rows[a].score > rows[b].score })
	rows = diversifyRows(rows, bestByToken, limit)
	results := make([]domain.SearchResult, 0, len(rows))
	for _, row := range rows {
		chunk := i.chunks[row.id]
		doc := i.docs[chunk.DocumentID]
		results = append(results, domain.SearchResult{
			Chunk:    chunk,
			Score:    row.score,
			Document: doc,
			Citation: domain.Citation{
				ChunkID:    chunk.ID,
				DocumentID: doc.ID,
				SourceID:   doc.SourceID,
				Title:      choose(chunk.Title, doc.Title),
				Snippet:    snippet(chunk.Text, query),
				URI:        doc.URI,
			},
		})
	}
	_ = ctx
	return results, nil
}

func commonTerm(token string, docFreq int, totalChunks float64) bool {
	if totalChunks <= 8 {
		return false
	}
	if len([]rune(token)) < 4 {
		return true
	}
	return float64(docFreq)/totalChunks > 0.35
}

func (i *Index) sectionBoost(chunk domain.Chunk, tokens []string, totalChunks float64) float64 {
	if totalChunks <= 0 {
		return 0
	}
	sectionText := strings.TrimSpace(chunk.Metadata["section"] + " " + chunk.Title)
	if sectionText == "" {
		return 0
	}
	sectionTokens := map[string]bool{}
	for _, token := range tokenize(sectionText) {
		sectionTokens[token] = true
	}
	boost := 0.0
	for _, token := range tokens {
		if !sectionTokens[token] {
			continue
		}
		if commonTerm(token, i.docFreq[token], totalChunks) {
			continue
		}
		boost += 25
	}
	return boost
}

func diversifyRows(rows []scoreRow, bestByToken map[string]scoreRow, limit int) []scoreRow {
	if limit <= 0 || len(rows) <= limit {
		return rows
	}
	selected := make([]scoreRow, 0, limit)
	seen := map[string]bool{}
	tokenRows := make([]scoreRow, 0, len(bestByToken))
	for _, row := range bestByToken {
		if row.id != "" {
			tokenRows = append(tokenRows, row)
		}
	}
	sort.Slice(tokenRows, func(i, j int) bool { return tokenRows[i].score > tokenRows[j].score })
	for _, row := range tokenRows {
		if seen[row.id] {
			continue
		}
		selected = append(selected, scoreRow{id: row.id, score: rowscore(row.id, rows)})
		seen[row.id] = true
		if len(selected) == limit {
			break
		}
	}
	for _, row := range rows {
		if seen[row.id] {
			continue
		}
		selected = append(selected, row)
		seen[row.id] = true
		if len(selected) == limit {
			break
		}
	}
	sort.Slice(selected, func(i, j int) bool { return selected[i].score > selected[j].score })
	return selected
}

func rowscore(id string, rows []scoreRow) float64 {
	for _, row := range rows {
		if row.id == id {
			return row.score
		}
	}
	return 0
}

func queryTokenWeights(query string) map[string]float64 {
	raw := rawTokens(query)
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

func (i *Index) Rebuild(ctx context.Context) error {
	i.mu.Lock()
	defer i.mu.Unlock()
	i.docs = map[string]domain.Document{}
	i.chunks = map[string]domain.Chunk{}
	i.postings = map[string]map[string]int{}
	i.docFreq = map[string]int{}
	_ = os.Remove(i.segmentPath)
	return nil
}

func (i *Index) Compact(ctx context.Context) error {
	i.mu.Lock()
	defer i.mu.Unlock()
	stats := Stats{
		Documents: len(i.docs),
		Chunks:    len(i.chunks),
		Terms:     len(i.postings),
	}
	tmp := i.segmentPath + ".compact"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(f)
	for _, doc := range i.docs {
		var chunks []domain.Chunk
		for _, chunk := range i.chunks {
			if chunk.DocumentID == doc.ID {
				chunks = append(chunks, chunk)
			}
		}
		sort.Slice(chunks, func(a, b int) bool { return chunks[a].Ordinal < chunks[b].Ordinal })
		if err := enc.Encode(struct {
			Document domain.Document `json:"document"`
			Chunks   []domain.Chunk  `json:"chunks"`
		}{doc, chunks}); err != nil {
			_ = f.Close()
			return err
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, i.segmentPath); err != nil {
		return err
	}
	if info, err := os.Stat(i.segmentPath); err == nil {
		stats.SegmentBytes = info.Size()
	}
	return i.metaStore.Audit(ctx, "index.compact", "segments", stats)
}

func (i *Index) Stats() Stats {
	i.mu.RLock()
	defer i.mu.RUnlock()
	var size int64
	if info, err := os.Stat(i.segmentPath); err == nil {
		size = info.Size()
	}
	return Stats{
		Documents:    len(i.docs),
		Chunks:       len(i.chunks),
		Terms:        len(i.postings),
		SegmentBytes: size,
	}
}

func (i *Index) appendSegment(ctx context.Context, doc domain.Document, chunks []domain.Chunk) error {
	f, err := os.OpenFile(i.segmentPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	if err := enc.Encode(struct {
		Document domain.Document `json:"document"`
		Chunks   []domain.Chunk  `json:"chunks"`
	}{doc, chunks}); err != nil {
		return err
	}
	return i.metaStore.Audit(ctx, "index.document", doc.ID, map[string]any{"source_id": doc.SourceID, "uri": doc.URI})
}

func (i *Index) load() error {
	f, err := os.Open(i.segmentPath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1024*1024), 64*1024*1024)
	for sc.Scan() {
		var row struct {
			Document domain.Document `json:"document"`
			Chunks   []domain.Chunk  `json:"chunks"`
		}
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			return err
		}
		i.docs[row.Document.ID] = row.Document
		for _, chunk := range row.Chunks {
			i.chunks[chunk.ID] = chunk
			seen := map[string]bool{}
			for _, tok := range tokenize(indexableChunkText(chunk)) {
				if i.postings[tok] == nil {
					i.postings[tok] = map[string]int{}
				}
				i.postings[tok][chunk.ID]++
				if !seen[tok] {
					i.docFreq[tok]++
					seen[tok] = true
				}
			}
		}
	}
	return sc.Err()
}

func tokenize(input string) []string {
	parts := rawTokens(input)
	out := make([]string, 0, len(parts))
	seen := map[string]bool{}
	for _, p := range parts {
		for _, tok := range tokenVariants(p) {
			if len([]rune(tok)) < 3 || seen[tok] {
				continue
			}
			seen[tok] = true
			out = append(out, tok)
		}
	}
	return out
}

func rawTokens(input string) []string {
	input = strings.ToLower(input)
	replacer := strings.NewReplacer(",", " ", ".", " ", ":", " ", ";", " ", "\n", " ", "\t", " ", "(", " ", ")", " ")
	input = replacer.Replace(input)
	parts := strings.Fields(input)
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.Trim(p, `"'’“”‘’[]{}<>/\\|*_+=~`)
		if len([]rune(p)) >= 3 {
			out = append(out, p)
		}
	}
	return out
}

func indexableChunkText(chunk domain.Chunk) string {
	var parts []string
	if section := strings.TrimSpace(chunk.Metadata["section"]); section != "" {
		for idx := 0; idx < 12; idx++ {
			parts = append(parts, section)
		}
	}
	title := strings.TrimSpace(chunk.Title)
	if title != "" && !strings.Contains(title, "://") {
		for idx := 0; idx < 4; idx++ {
			parts = append(parts, title)
		}
	}
	if subject := documentSubject(chunk.Title); subject != "" {
		for idx := 0; idx < 3; idx++ {
			parts = append(parts, subject)
		}
	}
	parts = append(parts, chunk.Text)
	return strings.TrimSpace(strings.Join(parts, " "))
}

func documentSubject(title string) string {
	title = strings.TrimSpace(title)
	if title == "" || !strings.Contains(title, "://") {
		return ""
	}
	if idx := strings.Index(title, " / "); idx >= 0 {
		title = strings.TrimSpace(title[:idx])
	}
	title = strings.TrimRight(title, "/")
	if idx := strings.LastIndex(title, "/"); idx >= 0 {
		title = title[idx+1:]
	}
	title = strings.NewReplacer("_", " ", "-", " ").Replace(title)
	title = strings.TrimSpace(title)
	if title == "" || strings.Contains(title, ".") {
		return ""
	}
	return title
}

func tokenVariants(token string) []string {
	token = strings.Trim(token, `"'’“”‘’[]{}<>/\\|*_+=~`)
	if len([]rune(token)) < 3 {
		return nil
	}
	var out []string
	add := func(v string) {
		if len([]rune(v)) >= 3 {
			out = append(out, v)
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

func ChunkDocument(doc domain.Document) []domain.Chunk {
	sections := documentSections(doc.Content)
	if len(sections) == 0 {
		return nil
	}
	var chunks []domain.Chunk
	ordinal := 0
	for _, section := range sections {
		for _, text := range chunkText(section.Text, 160, 40) {
			metadata := map[string]string{}
			for k, v := range doc.Metadata {
				metadata[k] = v
			}
			if section.Title != "" {
				metadata["section"] = section.Title
			}
			title := doc.Title
			if section.Title != "" {
				title = strings.TrimSpace(doc.Title + " / " + section.Title)
			}
			chunks = append(chunks, domain.Chunk{
				ID:         fmt.Sprintf("%s-%d", doc.ID, ordinal),
				DocumentID: doc.ID,
				SourceID:   doc.SourceID,
				Ordinal:    ordinal,
				Title:      title,
				Text:       text,
				ACL:        doc.ACL,
				Metadata:   metadata,
			})
			ordinal++
		}
	}
	return chunks
}

type textSection struct {
	Title string
	Text  string
}

func documentSections(content string) []textSection {
	lines := strings.Split(content, "\n")
	var sections []textSection
	current := textSection{}
	var body []string
	flush := func() {
		text := strings.TrimSpace(strings.Join(body, "\n"))
		if text != "" {
			current.Text = text
			sections = append(sections, current)
		}
		body = nil
	}
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if looksLikeHeading(line) && len(body) > 0 {
			flush()
			current = textSection{Title: line}
			continue
		}
		if current.Title == "" && looksLikeHeading(line) {
			current.Title = line
			continue
		}
		body = append(body, line)
	}
	flush()
	if len(sections) == 0 {
		text := strings.TrimSpace(content)
		if text != "" {
			sections = append(sections, textSection{Text: text})
		}
	}
	return sections
}

func looksLikeHeading(line string) bool {
	words := strings.Fields(line)
	if len(words) == 0 || len(words) > 12 {
		return false
	}
	last := line[len(line)-1]
	if last == '.' || last == '?' || last == '!' || last == ',' || last == ';' || last == ':' {
		return false
	}
	letters := 0
	for _, r := range line {
		if r >= '0' && r <= '9' {
			return false
		}
		if strings.ContainsRune("[]{}|", r) {
			return false
		}
		if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
			letters++
		}
	}
	return letters > 0
}

func chunkText(text string, maxWords, overlap int) []string {
	words := strings.Fields(text)
	if len(words) == 0 {
		return nil
	}
	if maxWords <= 0 {
		maxWords = 160
	}
	if overlap < 0 || overlap >= maxWords {
		overlap = 0
	}
	step := maxWords - overlap
	var chunks []string
	for start := 0; start < len(words); start += step {
		end := start + maxWords
		if end > len(words) {
			end = len(words)
		}
		chunks = append(chunks, strings.Join(words[start:end], " "))
		if end == len(words) {
			break
		}
	}
	return chunks
}

func checksum(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func makeID(parts ...string) string {
	return checksum(strings.Join(parts, "|"))[:16]
}

func choose(primary, fallback string) string {
	if strings.TrimSpace(primary) != "" {
		return primary
	}
	return fallback
}

func snippet(text, query string) string {
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		if len(text) > 200 {
			return text[:200]
		}
		return text
	}
	idx := strings.Index(strings.ToLower(text), q)
	if idx < 0 {
		if len(text) > 200 {
			return text[:200]
		}
		return text
	}
	start := idx - 60
	if start < 0 {
		start = 0
	}
	end := idx + len(q) + 140
	if end > len(text) {
		end = len(text)
	}
	return text[start:end]
}

func allowed(chunkACL, userACL []string) bool {
	if len(chunkACL) == 0 || len(userACL) == 0 {
		return true
	}
	set := map[string]struct{}{}
	for _, v := range userACL {
		set[v] = struct{}{}
	}
	for _, v := range chunkACL {
		if _, ok := set[v]; ok {
			return true
		}
	}
	return false
}
