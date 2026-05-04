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
	DataDir         string
	DocumentStore   *storage.DocumentStore
	MetaStore       *storage.SQLiteStore
	Synonyms        *SynonymGraph
	ProximityWindow int
}

type Index struct {
	mu              sync.RWMutex
	dataDir         string
	segmentPath     string
	docStore        *storage.DocumentStore
	metaStore       *storage.SQLiteStore
	synonyms        *SynonymGraph
	proximityWindow int
	docs            map[string]domain.Document
	chunks          map[string]domain.Chunk
	postings        map[string]map[string]int
	docFreq         map[string]int
}

type Stats struct {
	Documents    int   `json:"documents"`
	Chunks       int   `json:"chunks"`
	Terms        int   `json:"terms"`
	SegmentBytes int64 `json:"segment_bytes"`
}

type SearchFilter struct {
	ACL        []string
	DatasetIDs []string
	SourceIDs  []string
}

type ReloadSnapshot struct {
	SegmentModTime time.Time `json:"segment_mod_time"`
	MarkerModTime  time.Time `json:"marker_mod_time"`
}

type scoreRow struct {
	id    string
	score float64
}

func chooseGraph(graph *SynonymGraph) *SynonymGraph {
	if graph != nil {
		return graph
	}
	return NewSynonymGraph(nil, nil)
}

func NewIndex(opts Options) (*Index, error) {
	if err := os.MkdirAll(opts.DataDir, 0o755); err != nil {
		return nil, err
	}
	idx := &Index{
		dataDir:         opts.DataDir,
		segmentPath:     filepath.Join(opts.DataDir, "segments.jsonl"),
		docStore:        opts.DocumentStore,
		metaStore:       opts.MetaStore,
		synonyms:        chooseGraph(opts.Synonyms),
		proximityWindow: chooseInt(opts.ProximityWindow, 30),
		docs:            map[string]domain.Document{},
		chunks:          map[string]domain.Chunk{},
		postings:        map[string]map[string]int{},
		docFreq:         map[string]int{},
	}
	if err := idx.load(); err != nil {
		return nil, err
	}
	return idx, nil
}

func (i *Index) SegmentPath() string {
	return i.segmentPath
}

func (i *Index) ReloadMarkerPath() string {
	return filepath.Join(i.dataDir, "reload.marker")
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
	chunks := enrichChunks(doc, ChunkDocument(doc), i.synonyms)
	i.removeDocumentLocked(doc.ID)
	i.docs[doc.ID] = doc
	if err := i.docStore.Save(doc); err != nil {
		return err
	}
	for _, chunk := range chunks {
		i.chunks[chunk.ID] = chunk
	}
	i.rebuildPostingsLocked()
	if err := i.appendSegment(ctx, doc, chunks); err != nil {
		return err
	}
	return i.touchReloadMarker()
}

func (i *Index) Search(ctx context.Context, query string, limit int, acl []string) ([]domain.SearchResult, error) {
	return i.SearchWithFilter(ctx, query, limit, SearchFilter{ACL: acl})
}

func (i *Index) SearchWithFilter(ctx context.Context, query string, limit int, filter SearchFilter) ([]domain.SearchResult, error) {
	i.mu.RLock()
	defer i.mu.RUnlock()
	tokens := i.queryTokens(query)
	queryWeights := queryTokenWeights(tokens)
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
			if !allowedByFilter(chunk, filter) {
				continue
			}
			dl := float64(len(tokenize(chunk.Text)))
			if dl == 0 {
				dl = 1
			}
			k1 := 1.2
			b := 0.4
			avgdl := 120.0
			score := queryWeight * idf * ((float64(tf) * (k1 + 1)) / (float64(tf) + k1*(1-b+b*(dl/avgdl))))
			scores[chunkID] += score
			if score > bestByToken[tok].score {
				bestByToken[tok] = scoreRow{id: chunkID, score: score}
			}
		}
	}
	for chunkID, chunk := range i.chunks {
		if !allowedByFilter(chunk, filter) {
			continue
		}
		if boost := i.sectionBoost(chunk, tokens, N); boost > 0 {
			scores[chunkID] += boost
		}
		if boost := proximityBonus(chunk.Text, tokens, i.proximityWindow); boost > 0 {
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

func (i *Index) SearchMulti(ctx context.Context, queries []string, limit int, acl []string) ([]domain.SearchResult, error) {
	return i.SearchMultiWithFilter(ctx, queries, limit, SearchFilter{ACL: acl})
}

func (i *Index) SearchMultiWithFilter(ctx context.Context, queries []string, limit int, filter SearchFilter) ([]domain.SearchResult, error) {
	if len(queries) == 0 {
		return nil, nil
	}
	if limit <= 0 {
		limit = 5
	}
	const rrfK = 60.0
	scores := map[string]float64{}
	best := map[string]domain.SearchResult{}
	for _, query := range uniqueStrings(queries) {
		results, err := i.SearchWithFilter(ctx, query, limit*4, filter)
		if err != nil {
			return nil, err
		}
		for rank, result := range results {
			scores[result.Chunk.ID] += 1 / (float64(rank+1) + rrfK)
			if prior, ok := best[result.Chunk.ID]; !ok || result.Score > prior.Score {
				best[result.Chunk.ID] = result
			}
		}
	}
	rows := make([]scoreRow, 0, len(scores))
	for id, score := range scores {
		rows = append(rows, scoreRow{id: id, score: score})
	}
	sort.Slice(rows, func(a, b int) bool { return rows[a].score > rows[b].score })
	rows = diversifyRowsBySource(rows, best, limit)
	if len(rows) > limit {
		rows = rows[:limit]
	}
	out := make([]domain.SearchResult, 0, len(rows))
	for _, row := range rows {
		result := best[row.id]
		if result.Chunk.Metadata == nil {
			result.Chunk.Metadata = map[string]string{}
		}
		result.Chunk.Metadata["rrf_score"] = fmt.Sprintf("%.6f", row.score)
		out = append(out, result)
	}
	return out, nil
}

func diversifyRowsBySource(rows []scoreRow, best map[string]domain.SearchResult, limit int) []scoreRow {
	if limit <= 1 || len(rows) <= 1 {
		return rows
	}
	selected := make([]scoreRow, 0, limit)
	seenRows := map[string]bool{}
	seenSources := map[string]bool{}
	for _, row := range rows {
		source := best[row.id].Citation.SourceID
		if source == "" || seenSources[source] {
			continue
		}
		selected = append(selected, row)
		seenRows[row.id] = true
		seenSources[source] = true
		if len(selected) == limit {
			return selected
		}
	}
	for _, row := range rows {
		if seenRows[row.id] {
			continue
		}
		selected = append(selected, row)
		if len(selected) == limit {
			break
		}
	}
	sort.Slice(selected, func(i, j int) bool { return selected[i].score > selected[j].score })
	return selected
}

func allowedByFilter(chunk domain.Chunk, filter SearchFilter) bool {
	if !allowed(chunk.ACL, filter.ACL) {
		return false
	}
	if len(filter.SourceIDs) > 0 && !containsString(filter.SourceIDs, chunk.SourceID) {
		return false
	}
	if len(filter.DatasetIDs) > 0 {
		datasetID := strings.TrimSpace(chunk.Metadata["dataset_id"])
		if datasetID == "" {
			datasetID = chunk.SourceID
		}
		if !containsString(filter.DatasetIDs, datasetID) {
			return false
		}
	}
	return true
}

func containsString(values []string, target string) bool {
	target = strings.TrimSpace(target)
	for _, value := range values {
		if strings.TrimSpace(value) == target {
			return true
		}
	}
	return false
}

func commonTerm(token string, docFreq int, totalChunks float64) bool {
	if totalChunks <= 8 {
		return false
	}
	if len([]rune(token)) < 4 && shortTokenStopword(token) {
		return true
	}
	return float64(docFreq)/totalChunks > 0.35
}

func shortTokenStopword(token string) bool {
	switch token {
	case "the", "and", "for", "are", "but", "not", "you", "all", "can",
		"had", "her", "was", "one", "our", "out", "has", "its", "let",
		"may", "who", "did", "get", "him", "his", "how", "man", "new",
		"now", "old", "see", "way", "any", "few", "got", "own", "say",
		"she", "too", "use":
		return true
	default:
		return false
	}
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
		tokenIDF := math.Log(1 + (totalChunks-float64(i.docFreq[token])+0.5)/(float64(i.docFreq[token])+0.5))
		boost += 6 * tokenIDF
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

func (i *Index) queryTokens(query string) []string {
	var tokens []string
	if i.synonyms != nil {
		tokens = i.synonyms.ContentTokens(query)
	} else {
		tokens = tokenize(query)
	}
	var out []string
	seen := map[string]bool{}
	for _, token := range tokens {
		if genericSearchTerm(token) || seen[token] {
			continue
		}
		seen[token] = true
		out = append(out, token)
	}
	if len(out) == 0 {
		return tokens
	}
	return out
}

func genericSearchTerm(token string) bool {
	switch token {
	case "country", "countries", "countri", "countrie", "page", "article", "source", "data", "information":
		return true
	default:
		return false
	}
}

func queryTokenWeights(tokens []string) map[string]float64 {
	weights := map[string]float64{}
	for _, token := range tokens {
		if weights[token] == 0 {
			weights[token] = 1
		}
	}
	return weights
}

func proximityBonus(text string, tokens []string, window int) float64 {
	if window <= 0 || len(tokens) < 2 {
		return 0
	}
	positionsByToken := map[string][]int{}
	pos := 0
	for _, raw := range rawTokens(text) {
		for _, token := range tokenVariants(raw) {
			positionsByToken[token] = append(positionsByToken[token], pos)
		}
		pos++
	}
	queryTokens := make([]string, 0, len(tokens))
	seen := map[string]bool{}
	for _, token := range tokens {
		if seen[token] || len(positionsByToken[token]) == 0 {
			continue
		}
		seen[token] = true
		queryTokens = append(queryTokens, token)
	}
	if len(queryTokens) < 2 {
		return 0
	}
	bestSpan := window + 1
	for i := 0; i < len(queryTokens); i++ {
		for j := i + 1; j < len(queryTokens); j++ {
			span := closestSpan(positionsByToken[queryTokens[i]], positionsByToken[queryTokens[j]])
			if span < bestSpan {
				bestSpan = span
			}
		}
	}
	if bestSpan > window {
		return 0
	}
	return 3 + (float64(window-bestSpan) / float64(window) * 7)
}

func closestSpan(a, b []int) int {
	best := int(^uint(0) >> 1)
	ia, ib := 0, 0
	for ia < len(a) && ib < len(b) {
		diff := a[ia] - b[ib]
		if diff < 0 {
			diff = -diff
		}
		if diff < best {
			best = diff
		}
		if a[ia] < b[ib] {
			ia++
		} else {
			ib++
		}
	}
	return best
}

func (i *Index) Rebuild(ctx context.Context) error {
	i.mu.Lock()
	i.docs = map[string]domain.Document{}
	i.chunks = map[string]domain.Chunk{}
	i.postings = map[string]map[string]int{}
	i.docFreq = map[string]int{}
	_ = os.Remove(i.segmentPath)
	i.mu.Unlock()
	if i.docStore == nil {
		return i.touchReloadMarker()
	}
	docs, err := i.docStore.ListLatest()
	if err != nil {
		return err
	}
	for _, doc := range docs {
		if strings.TrimSpace(doc.Content) == "" {
			continue
		}
		if err := i.AddDocument(ctx, doc); err != nil {
			return err
		}
	}
	return i.touchReloadMarker()
}

func (i *Index) Reload(ctx context.Context) error {
	docs := map[string]domain.Document{}
	chunks := map[string]domain.Chunk{}
	postings := map[string]map[string]int{}
	docFreq := map[string]int{}
	if err := i.loadInto(docs, chunks, postings, docFreq); err != nil {
		return err
	}
	i.mu.Lock()
	i.docs = docs
	i.chunks = chunks
	i.postings = postings
	i.docFreq = docFreq
	i.mu.Unlock()
	_ = ctx
	return nil
}

func (i *Index) ReloadSnapshot() ReloadSnapshot {
	var snap ReloadSnapshot
	if info, err := os.Stat(i.segmentPath); err == nil {
		snap.SegmentModTime = info.ModTime()
	}
	if info, err := os.Stat(i.ReloadMarkerPath()); err == nil {
		snap.MarkerModTime = info.ModTime()
	}
	return snap
}

func (i *Index) touchReloadMarker() error {
	if err := os.MkdirAll(i.dataDir, 0o755); err != nil {
		return err
	}
	path := i.ReloadMarkerPath()
	now := time.Now()
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(f, "%s\n", now.UTC().Format(time.RFC3339Nano)); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Chtimes(path, now, now)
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

func (i *Index) Document(id string) (domain.Document, bool) {
	i.mu.RLock()
	defer i.mu.RUnlock()
	doc, ok := i.docs[id]
	return doc, ok
}

func (i *Index) DocumentsBySource(sourceID string) []domain.Document {
	i.mu.RLock()
	defer i.mu.RUnlock()
	var docs []domain.Document
	for _, doc := range i.docs {
		if doc.SourceID == sourceID {
			docs = append(docs, doc)
		}
	}
	sort.Slice(docs, func(a, b int) bool { return docs[a].URI < docs[b].URI })
	return docs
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
	return i.loadInto(i.docs, i.chunks, i.postings, i.docFreq)
}

func (i *Index) loadInto(docs map[string]domain.Document, chunks map[string]domain.Chunk, postings map[string]map[string]int, docFreq map[string]int) error {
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
		removeDocumentFromMaps(row.Document.ID, docs, chunks)
		docs[row.Document.ID] = row.Document
		for _, chunk := range row.Chunks {
			chunks[chunk.ID] = chunk
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	rebuildPostings(chunks, postings, docFreq, i.synonyms)
	return nil
}

func (i *Index) removeDocumentLocked(id string) {
	removeDocumentFromMaps(id, i.docs, i.chunks)
}

func removeDocumentFromMaps(id string, docs map[string]domain.Document, chunks map[string]domain.Chunk) {
	delete(docs, id)
	for chunkID, chunk := range chunks {
		if chunk.DocumentID == id {
			delete(chunks, chunkID)
		}
	}
}

func (i *Index) rebuildPostingsLocked() {
	i.postings = map[string]map[string]int{}
	i.docFreq = map[string]int{}
	rebuildPostings(i.chunks, i.postings, i.docFreq, i.synonyms)
}

func rebuildPostings(chunks map[string]domain.Chunk, postings map[string]map[string]int, docFreq map[string]int, graph *SynonymGraph) {
	for _, chunk := range chunks {
		seen := map[string]bool{}
		for _, tok := range tokenize(indexableChunkText(chunk, graph)) {
			if postings[tok] == nil {
				postings[tok] = map[string]int{}
			}
			postings[tok][chunk.ID]++
			if !seen[tok] {
				docFreq[tok]++
				seen[tok] = true
			}
		}
	}
}

func tokenize(input string) []string {
	parts := rawTokens(input)
	out := make([]string, 0, len(parts))
	seen := map[string]bool{}
	for _, p := range parts {
		for _, tok := range tokenVariants(p) {
			if len([]rune(tok)) < 2 || seen[tok] {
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
	replacer := strings.NewReplacer(",", " ", ".", " ", ":", " ", ";", " ", "?", " ", "!", " ", "\n", " ", "\t", " ", "(", " ", ")", " ")
	input = replacer.Replace(input)
	parts := strings.Fields(input)
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.Trim(p, `"'’“”‘’[]{}<>/\\|*_+=~`)
		if len([]rune(p)) >= 2 {
			out = append(out, p)
		}
	}
	return out
}

func indexableChunkText(chunk domain.Chunk, graph *SynonymGraph) string {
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
	if len(chunk.Entities) > 0 {
		for idx := 0; idx < 8; idx++ {
			parts = append(parts, strings.Join(chunk.Entities, " "))
		}
	}
	if len(chunk.Aliases) > 0 {
		for idx := 0; idx < 6; idx++ {
			parts = append(parts, strings.Join(chunk.Aliases, " "))
		}
	}
	if first := firstSentence(chunk.Text); first != "" {
		for idx := 0; idx < 4; idx++ {
			parts = append(parts, first)
		}
	}
	if graph != nil {
		parts = append(parts, strings.Join(graph.ExpandQuery(strings.Join(append(chunk.Entities, chunk.Aliases...), " ")), " "))
	}
	if chunk.SourceURL != "" {
		parts = append(parts, chunk.SourceURL)
	}
	parts = append(parts, chunk.Text)
	return strings.TrimSpace(strings.Join(parts, " "))
}

func firstSentence(text string) string {
	text = strings.TrimSpace(text)
	if text == "" {
		return ""
	}
	for idx, r := range text {
		if r == '.' || r == '?' || r == '!' || r == '\n' {
			return strings.TrimSpace(text[:idx+len(string(r))])
		}
	}
	return text
}

func tokenVariants(token string) []string {
	token = strings.Trim(token, `"'’“”‘’[]{}<>/\\|*_+=~`)
	if len([]rune(token)) < 2 {
		return nil
	}
	var out []string
	add := func(v string) {
		if len([]rune(v)) >= 2 {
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
		if (suffix == "s" || suffix == "es") && len([]rune(stem)) <= 4 {
			continue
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
		for _, text := range sentenceWindowChunks(section.Text, 400, 2) {
			metadata := map[string]string{}
			for k, v := range doc.Metadata {
				metadata[k] = v
			}
			if section.Title != "" {
				metadata["section"] = section.Title
			}
			if lead := firstSentence(text); lead != "" {
				metadata["lead"] = lead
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

func sentenceWindowChunks(text string, maxWords, overlapSentences int) []string {
	sentences := splitSentences(text)
	if len(sentences) == 0 {
		return nil
	}
	if maxWords <= 0 {
		maxWords = 400
	}
	if overlapSentences < 0 {
		overlapSentences = 0
	}
	var chunks []string
	for start := 0; start < len(sentences); {
		end := start
		words := 0
		for end < len(sentences) {
			count := len(strings.Fields(sentences[end]))
			if end > start && words+count > maxWords {
				break
			}
			words += count
			end++
		}
		if end == start {
			end++
		}
		chunk := strings.TrimSpace(strings.Join(sentences[start:end], " "))
		if chunk != "" {
			chunks = append(chunks, chunk)
		}
		if end >= len(sentences) {
			break
		}
		next := end - overlapSentences
		if next <= start {
			next = end
		}
		start = next
	}
	return chunks
}

func splitSentences(text string) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	var out []string
	start := 0
	for idx, r := range text {
		if r != '.' && r != '?' && r != '!' && r != '\n' {
			continue
		}
		if r == '.' && idx > 0 && idx+1 < len(text) && text[idx-1] >= '0' && text[idx-1] <= '9' && text[idx+1] >= '0' && text[idx+1] <= '9' {
			continue
		}
		end := idx + len(string(r))
		sentence := strings.TrimSpace(text[start:end])
		if sentence != "" {
			out = append(out, sentence)
		}
		start = end
	}
	if start < len(text) {
		sentence := strings.TrimSpace(text[start:])
		if sentence != "" {
			out = append(out, sentence)
		}
	}
	if len(out) == 0 {
		out = append(out, text)
	}
	return out
}

func chooseInt(value, fallback int) int {
	if value > 0 {
		return value
	}
	return fallback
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
		idx = firstTokenMatchIndex(text, query)
	}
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

func firstTokenMatchIndex(text, query string) int {
	lower := strings.ToLower(text)
	for _, token := range tokenize(query) {
		if !snippetAnchorTerm(token) {
			continue
		}
		if idx := strings.Index(lower, token); idx >= 0 {
			return idx
		}
	}
	best := -1
	for _, token := range tokenize(query) {
		if genericSearchTerm(token) || len([]rune(token)) < 4 {
			continue
		}
		idx := strings.Index(lower, token)
		if idx >= 0 && (best < 0 || idx < best) {
			best = idx
		}
	}
	return best
}

func snippetAnchorTerm(token string) bool {
	switch token {
	case "area", "border", "borders", "bordered", "bordering", "bord",
		"capital", "population", "province", "provinces", "currency",
		"language", "religion", "density", "elevation":
		return true
	default:
		return false
	}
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
