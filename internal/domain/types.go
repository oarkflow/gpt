package domain

import "time"

type Document struct {
	ID         string            `json:"id"`
	SourceID   string            `json:"source_id"`
	URI        string            `json:"uri"`
	Title      string            `json:"title"`
	Content    string            `json:"content"`
	ContentSHA string            `json:"content_sha"`
	ACL        []string          `json:"acl"`
	Metadata   map[string]string `json:"metadata"`
	CreatedAt  time.Time         `json:"created_at"`
	UpdatedAt  time.Time         `json:"updated_at"`
}

type Chunk struct {
	ID         string            `json:"id"`
	DocumentID string            `json:"document_id"`
	SourceID   string            `json:"source_id"`
	Ordinal    int               `json:"ordinal"`
	Title      string            `json:"title"`
	Text       string            `json:"text"`
	Section    string            `json:"section,omitempty"`
	Entities   []string          `json:"entities,omitempty"`
	Aliases    []string          `json:"aliases,omitempty"`
	SourceURL  string            `json:"source_url,omitempty"`
	IngestedAt time.Time         `json:"ingested_at,omitempty"`
	ACL        []string          `json:"acl"`
	Metadata   map[string]string `json:"metadata"`
}

type Source struct {
	ID            string            `json:"id"`
	Kind          string            `json:"kind"`
	Location      string            `json:"location"`
	DatasetID     string            `json:"dataset_id,omitempty"`
	DatasetName   string            `json:"dataset_name,omitempty"`
	Status        string            `json:"status"`
	LastSyncAt    *time.Time        `json:"last_sync_at,omitempty"`
	LastError     string            `json:"last_error,omitempty"`
	DocumentCount int               `json:"document_count,omitempty"`
	SkippedCount  int               `json:"skipped_count,omitempty"`
	Checkpoint    []byte            `json:"checkpoint,omitempty"`
	Description   string            `json:"description,omitempty"`
	Options       map[string]string `json:"options,omitempty"`
}

type Session struct {
	ID        string       `json:"id"`
	Messages  []Message    `json:"messages"`
	Summary   string       `json:"summary"`
	UpdatedAt time.Time    `json:"updated_at"`
	Memory    []MemoryFact `json:"memory"`
}

type MemoryFact struct {
	Key   string `json:"key"`
	Value string `json:"value"`
}

type Message struct {
	Role    string    `json:"role"`
	Content string    `json:"content"`
	Time    time.Time `json:"time"`
}

type Citation struct {
	ChunkID    string `json:"chunk_id"`
	DocumentID string `json:"document_id"`
	SourceID   string `json:"source_id"`
	Title      string `json:"title"`
	Snippet    string `json:"snippet"`
	URI        string `json:"uri"`
}

type SearchResult struct {
	Chunk    Chunk    `json:"chunk"`
	Score    float64  `json:"score"`
	Citation Citation `json:"citation"`
	Document Document `json:"document"`
}

type ToolCall struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type ToolResult struct {
	Name    string         `json:"name"`
	Output  any            `json:"output"`
	Meta    map[string]any `json:"meta,omitempty"`
	IsError bool           `json:"is_error"`
}
