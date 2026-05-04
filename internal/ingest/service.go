package ingest

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	_ "github.com/go-sql-driver/mysql"
	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/storage"
	"github.com/redis/go-redis/v9"
	"golang.org/x/net/html"
	_ "modernc.org/sqlite"
)

type Connector interface {
	ID() string
	Kind() string
	Stream(ctx context.Context) (<-chan RawItem, <-chan error)
}

type RawItem struct {
	SourceID    string
	URI         string
	ExternalID  string
	Title       string
	Content     []byte
	Fields      map[string]string
	ContentType string
	RecordType  string
	Metadata    map[string]string
}

type ParsedDocument struct {
	URI         string
	ExternalID  string
	Title       string
	Text        string
	ContentType string
	RecordType  string
	Metadata    map[string]string
}

type IngestResult struct {
	SourceID      string `json:"source_id"`
	DatasetID     string `json:"dataset_id"`
	Status        string `json:"status"`
	Emitted       int    `json:"emitted"`
	Indexed       int    `json:"indexed"`
	Skipped       int    `json:"skipped"`
	Stale         int    `json:"stale"`
	Failed        int    `json:"failed"`
	LastError     string `json:"last_error,omitempty"`
	DocumentCount int    `json:"document_count"`
	SkippedCount  int    `json:"skipped_count"`
}

type Vendor struct {
	Kind        string   `json:"kind"`
	Category    string   `json:"category,omitempty"`
	DisplayName string   `json:"display_name"`
	Status      string   `json:"status"`
	Options     []string `json:"options"`
}

type Options struct {
	Config    *config.Config
	Index     *rag.Index
	MetaStore *storage.SQLiteStore
	Logger    *slog.Logger
}

type Service struct {
	cfg       *config.Config
	index     *rag.Index
	metaStore *storage.SQLiteStore
	logger    *slog.Logger
}

func NewService(opts Options) *Service {
	return &Service{cfg: opts.Config, index: opts.Index, metaStore: opts.MetaStore, logger: opts.Logger}
}

func (s *Service) SyncSource(ctx context.Context, sourceID string) error {
	_, err := s.SyncSourceWithResult(ctx, sourceID)
	return err
}

func (s *Service) SyncSourceWithResult(ctx context.Context, sourceID string) (IngestResult, error) {
	if strings.TrimSpace(sourceID) == "" {
		return s.SyncAllWithResult(ctx)
	}
	for _, src := range s.cfg.Sources {
		if src.ID != sourceID {
			continue
		}
		return s.syncNormalizedSource(ctx, normalizeConfiguredSource(src))
	}
	src, err := s.metaStore.LoadSource(ctx, sourceID)
	if err != nil {
		if err == storage.ErrNotFound {
			return IngestResult{}, fmt.Errorf("source %q not found", sourceID)
		}
		return IngestResult{}, err
	}
	return s.SyncAdhocSourceWithResult(ctx, sourceConfigFromDomain(src))
}

func (s *Service) SyncAdhocSource(ctx context.Context, src config.SourceConfig) error {
	_, err := s.SyncAdhocSourceWithResult(ctx, src)
	return err
}

func (s *Service) SyncAdhocSourceWithResult(ctx context.Context, src config.SourceConfig) (IngestResult, error) {
	normalized, err := NormalizeAdhocSource(src)
	if err != nil {
		return IngestResult{}, err
	}
	if err := s.metaStore.UpsertSource(ctx, domain.Source{
		ID:          normalized.ID,
		Kind:        normalized.Kind,
		Location:    normalized.Location,
		DatasetID:   normalized.DatasetID,
		DatasetName: normalized.DatasetName,
		Status:      "syncing",
		Options:     normalized.Options,
	}); err != nil {
		return IngestResult{}, err
	}
	return s.syncNormalizedSource(ctx, normalized)
}

func (s *Service) syncNormalizedSource(ctx context.Context, src config.SourceConfig) (IngestResult, error) {
	result := IngestResult{SourceID: src.ID, DatasetID: src.DatasetID, Status: "syncing"}
	connector, err := s.connectorFor(src)
	if err != nil {
		result.Status = "error"
		result.LastError = err.Error()
		_ = s.persistSourceStatus(ctx, src, result)
		return result, err
	}
	seenDocs := map[string]bool{}
	items, errs := connector.Stream(ctx)
	for items != nil || errs != nil {
		select {
		case item, ok := <-items:
			if !ok {
				items = nil
				continue
			}
			result.Emitted++
			doc, err := documentFromRaw(src, item)
			if err != nil {
				result.Failed++
				result.Status = "error"
				result.LastError = err.Error()
				_ = s.persistSourceStatus(ctx, src, result)
				return result, err
			}
			seenDocs[doc.ID] = true
			if existing, ok := s.index.Document(doc.ID); ok && sameIndexedDocument(existing, doc) {
				result.Skipped++
				continue
			}
			if err := s.index.AddDocument(ctx, doc); err != nil {
				result.Failed++
				result.Status = "error"
				result.LastError = err.Error()
				_ = s.persistSourceStatus(ctx, src, result)
				return result, err
			}
			result.Indexed++
		case err, ok := <-errs:
			if !ok {
				errs = nil
				continue
			}
			result.Failed++
			result.Status = "error"
			result.LastError = err.Error()
			_ = s.persistSourceStatus(ctx, src, result)
			return result, err
		case <-ctx.Done():
			result.Status = "error"
			result.LastError = ctx.Err().Error()
			_ = s.persistSourceStatus(ctx, src, result)
			return result, ctx.Err()
		}
	}
	stale, err := s.markMissingDocumentsStale(ctx, src, seenDocs)
	if err != nil {
		result.Failed++
		result.Status = "error"
		result.LastError = err.Error()
		_ = s.persistSourceStatus(ctx, src, result)
		return result, err
	}
	result.Stale = stale
	result.Status = "ready"
	result.DocumentCount = result.Indexed + result.Skipped
	result.SkippedCount = result.Skipped
	return result, s.persistSourceStatus(ctx, src, result)
}

func (s *Service) markMissingDocumentsStale(ctx context.Context, src config.SourceConfig, seen map[string]bool) (int, error) {
	var staleCount int
	for _, doc := range s.index.DocumentsBySource(src.ID) {
		if seen[doc.ID] || doc.Metadata["lifecycle_status"] == "stale" {
			continue
		}
		if doc.Metadata == nil {
			doc.Metadata = map[string]string{}
		}
		doc.Metadata["lifecycle_status"] = "stale"
		doc.Content = ""
		if err := s.index.AddDocument(ctx, doc); err != nil {
			return staleCount, err
		}
		staleCount++
	}
	return staleCount, nil
}

func (s *Service) SyncAll(ctx context.Context) error {
	_, err := s.SyncAllWithResult(ctx)
	return err
}

func (s *Service) SyncAllWithResult(ctx context.Context) (IngestResult, error) {
	total := IngestResult{Status: "ready"}
	for _, src := range s.cfg.Sources {
		if !src.Enabled {
			continue
		}
		result, err := s.SyncSourceWithResult(ctx, src.ID)
		total.Emitted += result.Emitted
		total.Indexed += result.Indexed
		total.Skipped += result.Skipped
		total.Stale += result.Stale
		total.Failed += result.Failed
		if err != nil {
			total.Status = "error"
			total.LastError = err.Error()
			return total, err
		}
	}
	total.DocumentCount = total.Indexed
	total.SkippedCount = total.Skipped
	return total, nil
}

func (s *Service) ListSources(ctx context.Context) ([]domain.Source, error) {
	if len(s.cfg.Sources) != 0 {
		for _, src := range s.cfg.Sources {
			src = normalizeConfiguredSource(src)
			_ = s.metaStore.UpsertSource(ctx, domain.Source{ID: src.ID, Kind: src.Kind, Location: src.Location, DatasetID: src.DatasetID, DatasetName: src.DatasetName, Status: "configured", Options: src.Options})
		}
	}
	return s.metaStore.ListSources(ctx)
}

func NormalizeAdhocSource(src config.SourceConfig) (config.SourceConfig, error) {
	src.Location = strings.TrimSpace(src.Location)
	src.Kind = strings.TrimSpace(strings.ToLower(src.Kind))
	src.ID = strings.TrimSpace(src.ID)
	if src.Location == "" {
		return src, fmt.Errorf("source location is required")
	}
	if src.Kind == "" {
		kind, err := InferSourceKind(src.Location)
		if err != nil {
			return src, err
		}
		src.Kind = kind
	}
	if src.ID == "" {
		src.ID = StableSourceID(src.Kind, src.Location)
	}
	if src.DatasetID == "" {
		src.DatasetID = src.ID
	}
	if src.DatasetName == "" {
		src.DatasetName = src.DatasetID
	}
	if src.Options == nil {
		src.Options = map[string]string{}
	}
	if strings.TrimSpace(src.Options["dataset_id"]) == "" {
		src.Options["dataset_id"] = src.DatasetID
	}
	if strings.TrimSpace(src.Options["dataset_name"]) == "" {
		src.Options["dataset_name"] = src.DatasetName
	}
	if strings.TrimSpace(src.Options["acl"]) == "" {
		src.Options["acl"] = "default,admin"
	}
	src.Enabled = true
	return src, nil
}

func normalizeConfiguredSource(src config.SourceConfig) config.SourceConfig {
	src.Kind = strings.TrimSpace(strings.ToLower(src.Kind))
	src.ID = strings.TrimSpace(src.ID)
	src.Location = strings.TrimSpace(src.Location)
	if src.Options == nil {
		src.Options = map[string]string{}
	}
	if src.DatasetID == "" {
		src.DatasetID = strings.TrimSpace(src.Options["dataset_id"])
	}
	if src.DatasetID == "" {
		src.DatasetID = src.ID
	}
	if src.DatasetName == "" {
		src.DatasetName = strings.TrimSpace(src.Options["dataset_name"])
	}
	if src.DatasetName == "" {
		src.DatasetName = src.DatasetID
	}
	src.Options["dataset_id"] = src.DatasetID
	src.Options["dataset_name"] = src.DatasetName
	return src
}

func (s *Service) persistSourceStatus(ctx context.Context, src config.SourceConfig, result IngestResult) error {
	now := time.Now().UTC()
	return s.metaStore.UpsertSource(ctx, domain.Source{
		ID:            src.ID,
		Kind:          src.Kind,
		Location:      src.Location,
		DatasetID:     src.DatasetID,
		DatasetName:   src.DatasetName,
		Status:        result.Status,
		LastSyncAt:    &now,
		LastError:     result.LastError,
		DocumentCount: result.DocumentCount,
		SkippedCount:  result.SkippedCount,
		Options:       src.Options,
	})
}

func InferSourceKind(location string) (string, error) {
	location = strings.TrimSpace(location)
	if parsed, err := url.Parse(location); err == nil {
		switch strings.ToLower(parsed.Scheme) {
		case "http", "https":
			return "http", nil
		}
	}
	if _, err := os.Stat(location); err == nil {
		return "file", nil
	}
	return "", fmt.Errorf("could not infer source kind for %q; pass -kind", location)
}

func StableSourceID(kind, location string) string {
	raw := strings.ToLower(strings.TrimSpace(kind + "-" + location))
	if parsed, err := url.Parse(strings.TrimSpace(location)); err == nil && parsed.Host != "" {
		raw = strings.ToLower(strings.TrimSpace(kind + "-" + parsed.Host + "-" + strings.Trim(parsed.Path, "/")))
	}
	raw = strings.Trim(sourceIDSanitizer.ReplaceAllString(raw, "-"), "-")
	if raw == "" {
		return "source"
	}
	return raw
}

var sourceIDSanitizer = regexp.MustCompile(`[^a-z0-9]+`)

func sourceConfigFromDomain(src domain.Source) config.SourceConfig {
	return config.SourceConfig{
		ID:          src.ID,
		Kind:        src.Kind,
		Location:    src.Location,
		DatasetID:   src.DatasetID,
		DatasetName: src.DatasetName,
		Enabled:     true,
		Options:     src.Options,
	}
}

func (s *Service) Vendors() []Vendor {
	return Vendors()
}

func (s *Service) connectorFor(src config.SourceConfig) (Connector, error) {
	switch src.Kind {
	case "file", "files":
		return fileConnector{src: src}, nil
	case "http":
		return httpConnector{src: src}, nil
	case "sqlite":
		return sqlConnector{src: src, driver: "sqlite"}, nil
	case "postgres", "postgresql":
		return sqlConnector{src: src, driver: "pgx"}, nil
	case "mysql":
		return sqlConnector{src: src, driver: "mysql"}, nil
	case "redis":
		return redisConnector{src: src}, nil
	case "s3", "git", "pdf", "docx", "xml", "yaml", "toml", "badger", "velocity":
		return stubConnector{src: src}, nil
	default:
		return nil, fmt.Errorf("unsupported source kind %q", src.Kind)
	}
}

type fileConnector struct{ src config.SourceConfig }

func (c fileConnector) ID() string   { return c.src.ID }
func (c fileConnector) Kind() string { return c.src.Kind }
func (c fileConnector) Stream(ctx context.Context) (<-chan RawItem, <-chan error) {
	out := make(chan RawItem)
	errs := make(chan error, 1)
	go func() {
		defer close(out)
		defer close(errs)
		info, err := os.Stat(c.src.Location)
		if err != nil {
			errs <- err
			return
		}
		if info.IsDir() {
			err := filepath.Walk(c.src.Location, func(path string, info os.FileInfo, err error) error {
				if err != nil || info.IsDir() {
					return err
				}
				if !pathAllowed(c.src, path) {
					return nil
				}
				item, err := readFileItem(c.src, path)
				if err != nil {
					return err
				}
				select {
				case out <- item:
					return nil
				case <-ctx.Done():
					return ctx.Err()
				}
			})
			if err != nil {
				errs <- err
			}
			return
		}
		if !pathAllowed(c.src, c.src.Location) {
			return
		}
		item, err := readFileItem(c.src, c.src.Location)
		if err != nil {
			errs <- err
			return
		}
		select {
		case out <- item:
		case <-ctx.Done():
			errs <- ctx.Err()
		}
	}()
	return out, errs
}

type httpConnector struct{ src config.SourceConfig }

func (c httpConnector) ID() string   { return c.src.ID }
func (c httpConnector) Kind() string { return c.src.Kind }
func (c httpConnector) Stream(ctx context.Context) (<-chan RawItem, <-chan error) {
	out := make(chan RawItem, 1)
	errs := make(chan error, 1)
	go func() {
		defer close(out)
		defer close(errs)
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.src.Location, nil)
		if err != nil {
			errs <- err
			return
		}
		req.Header.Set("User-Agent", chooseOption(c.src.Options, "user_agent", "oarkflow-gpt/0.1 (+https://github.com/oarkflow/gpt)"))
		for key, value := range optionPrefix(c.src.Options, "header.") {
			req.Header.Set(key, value)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			errs <- err
			return
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(io.LimitReader(resp.Body, int64Option(c.src.Options, "max_bytes", 16<<20)))
		if err != nil {
			errs <- err
			return
		}
		if resp.StatusCode >= 400 {
			errs <- fmt.Errorf("http source %s returned status %d: %s", c.src.Location, resp.StatusCode, strings.TrimSpace(string(body[:min(len(body), 512)])))
			return
		}
		out <- RawItem{
			SourceID:    c.src.ID,
			URI:         c.src.Location,
			ExternalID:  c.src.Location,
			Title:       c.src.Location,
			Content:     body,
			ContentType: resp.Header.Get("Content-Type"),
			RecordType:  "http_response",
			Metadata:    map[string]string{"kind": "http", "http.status": strconv.Itoa(resp.StatusCode)},
		}
	}()
	return out, errs
}

type sqlConnector struct {
	src    config.SourceConfig
	driver string
}

func (c sqlConnector) ID() string   { return c.src.ID }
func (c sqlConnector) Kind() string { return c.src.Kind }
func (c sqlConnector) Stream(ctx context.Context) (<-chan RawItem, <-chan error) {
	out := make(chan RawItem)
	errs := make(chan error, 1)
	go func() {
		defer close(out)
		defer close(errs)
		db, err := sql.Open(c.driver, c.src.Location)
		if err != nil {
			errs <- err
			return
		}
		defer db.Close()
		query, err := sqlQuery(c.src.Kind, c.src.Options)
		if err != nil {
			errs <- err
			return
		}
		rows, err := db.QueryContext(ctx, query)
		if err != nil {
			errs <- err
			return
		}
		defer rows.Close()
		columns, err := rows.Columns()
		if err != nil {
			errs <- err
			return
		}
		for rows.Next() {
			values := make([]sql.NullString, len(columns))
			scan := make([]any, len(columns))
			for i := range values {
				scan[i] = &values[i]
			}
			if err := rows.Scan(scan...); err != nil {
				errs <- err
				return
			}
			fields := map[string]string{}
			for i, col := range columns {
				if values[i].Valid {
					fields[col] = values[i].String
				}
			}
			item := rowItem(c.src, fields)
			select {
			case out <- item:
			case <-ctx.Done():
				errs <- ctx.Err()
				return
			}
		}
		if err := rows.Err(); err != nil {
			errs <- err
		}
	}()
	return out, errs
}

type redisConnector struct{ src config.SourceConfig }

func (c redisConnector) ID() string   { return c.src.ID }
func (c redisConnector) Kind() string { return c.src.Kind }
func (c redisConnector) Stream(ctx context.Context) (<-chan RawItem, <-chan error) {
	out := make(chan RawItem)
	errs := make(chan error, 1)
	go func() {
		defer close(out)
		defer close(errs)
		client, err := redisClient(c.src)
		if err != nil {
			errs <- err
			return
		}
		defer client.Close()
		pattern := chooseOption(c.src.Options, "pattern", "*")
		count := int64Option(c.src.Options, "count", 100)
		var cursor uint64
		for {
			keys, next, err := client.Scan(ctx, cursor, pattern, count).Result()
			if err != nil {
				errs <- err
				return
			}
			for _, key := range keys {
				item, err := redisItem(ctx, c.src, client, key)
				if err != nil {
					if isRedisTypeSkip(err) {
						continue
					}
					errs <- err
					return
				}
				select {
				case out <- item:
				case <-ctx.Done():
					errs <- ctx.Err()
					return
				}
			}
			cursor = next
			if cursor == 0 {
				return
			}
		}
	}()
	return out, errs
}

type stubConnector struct{ src config.SourceConfig }

func (c stubConnector) ID() string   { return c.src.ID }
func (c stubConnector) Kind() string { return c.src.Kind }
func (c stubConnector) Stream(ctx context.Context) (<-chan RawItem, <-chan error) {
	out := make(chan RawItem)
	errs := make(chan error, 1)
	close(out)
	errs <- fmt.Errorf("%s connector is registered but not implemented yet", c.src.Kind)
	close(errs)
	_ = ctx
	return out, errs
}

func readFileItem(src config.SourceConfig, path string) (RawItem, error) {
	body, err := os.ReadFile(path)
	if err != nil {
		return RawItem{}, err
	}
	return RawItem{
		SourceID:    src.ID,
		URI:         path,
		ExternalID:  path,
		Title:       filepath.Base(path),
		Content:     body,
		ContentType: contentTypeForPath(path),
		RecordType:  "file",
		Metadata:    map[string]string{"kind": "file", "path": path},
	}, nil
}

func normalizeContent(path string, body []byte) string {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".csv", ".tsv":
		r := csv.NewReader(strings.NewReader(string(body)))
		rows, _ := r.ReadAll()
		var parts []string
		for _, row := range rows {
			parts = append(parts, strings.Join(row, " | "))
		}
		return strings.Join(parts, "\n")
	case ".json", ".jsonl":
		var data any
		if json.Unmarshal(body, &data) == nil {
			pretty, _ := json.MarshalIndent(data, "", "  ")
			return string(pretty)
		}
	case ".html", ".htm":
		return htmlText(string(body))
	}
	sample := string(body[:min(len(body), 2048)])
	if strings.Contains(strings.ToLower(sample), "<html") {
		return htmlText(string(body))
	}
	return string(body)
}

func documentFromRaw(src config.SourceConfig, item RawItem) (domain.Document, error) {
	parsed, err := parseRawItem(src, item)
	if err != nil {
		return domain.Document{}, err
	}
	metadata := map[string]string{}
	for key, value := range item.Metadata {
		metadata[key] = value
	}
	for key, value := range parsed.Metadata {
		metadata[key] = value
	}
	contentType := choose(parsed.ContentType, item.ContentType)
	recordType := choose(parsed.RecordType, item.RecordType)
	externalID := choose(parsed.ExternalID, item.ExternalID)
	if externalID == "" {
		externalID = choose(parsed.URI, item.URI)
	}
	metadata["dataset_id"] = src.DatasetID
	metadata["dataset_name"] = src.DatasetName
	metadata["content_type"] = contentType
	metadata["record_type"] = recordType
	metadata["external_id"] = externalID
	metadata["lifecycle_status"] = "active"
	return domain.Document{
		ID:       stableDocumentID(src.ID, externalID),
		SourceID: src.ID,
		URI:      choose(parsed.URI, item.URI),
		Title:    choose(parsed.Title, item.Title),
		Content:  parsed.Text,
		ACL:      sourceACL(src),
		Metadata: metadata,
	}, nil
}

func parseRawItem(src config.SourceConfig, item RawItem) (ParsedDocument, error) {
	contentType := explicitParserType(src, item)
	if len(item.Fields) > 0 {
		return parseStructuredRecord(src, item, contentType), nil
	}
	text := normalizeContent(item.URI, item.Content)
	switch contentType {
	case "json", "jsonl":
		var data any
		if json.Unmarshal(item.Content, &data) == nil {
			pretty, _ := json.MarshalIndent(data, "", "  ")
			text = string(pretty)
		}
	case "html":
		text = htmlText(string(item.Content))
	case "csv", "tsv":
		text = delimitedText(contentType, item.Content)
	case "text":
		text = string(item.Content)
	}
	return ParsedDocument{
		URI:         item.URI,
		ExternalID:  item.ExternalID,
		Title:       item.Title,
		Text:        text,
		ContentType: contentType,
		RecordType:  choose(item.RecordType, "blob"),
		Metadata:    map[string]string{},
	}, nil
}

func parseStructuredRecord(src config.SourceConfig, item RawItem, contentType string) ParsedDocument {
	contentColumns := splitCSVOption(src.Options["content_columns"])
	var contentParts []string
	if len(contentColumns) == 0 {
		keys := make([]string, 0, len(item.Fields))
		for key := range item.Fields {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			value := item.Fields[key]
			contentParts = append(contentParts, key+": "+value)
		}
	} else {
		for _, col := range contentColumns {
			if value := item.Fields[col]; value != "" {
				contentParts = append(contentParts, col+": "+value)
			}
		}
	}
	return ParsedDocument{
		URI:         item.URI,
		ExternalID:  item.ExternalID,
		Title:       item.Title,
		Text:        strings.Join(contentParts, "\n"),
		ContentType: contentType,
		RecordType:  choose(item.RecordType, "record"),
		Metadata:    map[string]string{},
	}
}

func explicitParserType(src config.SourceConfig, item RawItem) string {
	if parser := strings.TrimSpace(strings.ToLower(src.Options["parser"])); parser != "" {
		return parser
	}
	ctype := strings.ToLower(item.ContentType)
	switch {
	case strings.Contains(ctype, "html"):
		return "html"
	case strings.Contains(ctype, "json"):
		return "json"
	case strings.Contains(ctype, "csv"):
		return "csv"
	case strings.Contains(ctype, "tab-separated"), strings.Contains(ctype, "tsv"):
		return "tsv"
	case strings.Contains(ctype, "sql-row"):
		return "sql"
	case strings.Contains(ctype, "redis"):
		return "redis"
	case strings.Contains(ctype, "text"):
		return "text"
	}
	ext := strings.ToLower(filepath.Ext(item.URI))
	switch ext {
	case ".html", ".htm":
		return "html"
	case ".json":
		return "json"
	case ".jsonl":
		return "jsonl"
	case ".csv":
		return "csv"
	case ".tsv":
		return "tsv"
	default:
		return "text"
	}
}

func delimitedText(kind string, body []byte) string {
	reader := csv.NewReader(strings.NewReader(string(body)))
	if kind == "tsv" {
		reader.Comma = '\t'
	}
	rows, err := reader.ReadAll()
	if err != nil {
		return string(body)
	}
	var parts []string
	for _, row := range rows {
		parts = append(parts, strings.Join(row, " | "))
	}
	return strings.Join(parts, "\n")
}

func contentTypeForPath(path string) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".html", ".htm":
		return "text/html"
	case ".json":
		return "application/json"
	case ".jsonl":
		return "application/x-jsonlines"
	case ".csv":
		return "text/csv"
	case ".tsv":
		return "text/tab-separated-values"
	default:
		return "text/plain"
	}
}

func stableDocumentID(sourceID, externalID string) string {
	if strings.TrimSpace(externalID) == "" {
		externalID = sourceID
	}
	return checksum(sourceID + "|" + externalID)[:16]
}

func sameIndexedDocument(existing, next domain.Document) bool {
	if existing.ContentSHA != checksum(next.Content) {
		return false
	}
	for _, key := range []string{"dataset_id", "dataset_name", "content_type", "record_type", "external_id"} {
		if existing.Metadata[key] != next.Metadata[key] {
			return false
		}
	}
	return true
}

func checksum(input string) string {
	// Keep this local to ingestion so skip checks use the same sha format as rag documents.
	sum := sha256.Sum256([]byte(input))
	return hex.EncodeToString(sum[:])
}

func sqlQuery(kind string, options map[string]string) (string, error) {
	if query := strings.TrimSpace(options["query"]); query != "" {
		return query, nil
	}
	table := strings.TrimSpace(options["table"])
	if table == "" {
		return "", fmt.Errorf("%s source requires options.query or options.table", kind)
	}
	columns := strings.TrimSpace(options["columns"])
	if columns == "" {
		columns = "*"
	}
	return fmt.Sprintf("select %s from %s", columns, table), nil
}

func rowItem(src config.SourceConfig, fields map[string]string) RawItem {
	idColumn := chooseOption(src.Options, "id_column", "id")
	titleColumn := chooseOption(src.Options, "title_column", "title")
	uriColumn := chooseOption(src.Options, "uri_column", idColumn)
	title := fields[titleColumn]
	if title == "" {
		title = src.ID + " row " + fields[idColumn]
	}
	uri := src.Location + "#" + fields[uriColumn]
	if fields[uriColumn] == "" {
		uri = src.Location + "#" + title
	}
	metadata := map[string]string{"kind": src.Kind}
	for key, value := range fields {
		metadata["column."+key] = value
	}
	return RawItem{
		SourceID:    src.ID,
		URI:         uri,
		ExternalID:  chooseOption(map[string]string{"value": fields[uriColumn]}, "value", title),
		Title:       title,
		Fields:      fields,
		ContentType: "application/x-sql-row",
		RecordType:  "sql_row",
		Metadata:    metadata,
	}
}

func redisClient(src config.SourceConfig) (*redis.Client, error) {
	opts := &redis.Options{
		Addr:     chooseOption(src.Options, "addr", src.Location),
		Username: src.Options["username"],
		Password: src.Options["password"],
		DB:       intOption(src.Options, "db", 0),
	}
	if opts.Addr == "" {
		return nil, fmt.Errorf("redis source requires location or options.addr")
	}
	return redis.NewClient(opts), nil
}

func redisItem(ctx context.Context, src config.SourceConfig, client *redis.Client, key string) (RawItem, error) {
	keyType, err := client.Type(ctx, key).Result()
	if err != nil {
		return RawItem{}, err
	}
	var content string
	fields := map[string]string{}
	switch keyType {
	case "string":
		content, err = client.Get(ctx, key).Result()
	case "hash":
		values, hashErr := client.HGetAll(ctx, key).Result()
		err = hashErr
		fields = values
		content = mapContent(values)
	case "list":
		values, listErr := client.LRange(ctx, key, 0, int64Option(src.Options, "list_limit", 200)-1).Result()
		err = listErr
		content = strings.Join(values, "\n")
	case "set":
		values, setErr := client.SMembers(ctx, key).Result()
		err = setErr
		content = strings.Join(values, "\n")
	case "zset":
		values, zsetErr := client.ZRangeWithScores(ctx, key, 0, int64Option(src.Options, "zset_limit", 200)-1).Result()
		err = zsetErr
		var parts []string
		for _, item := range values {
			parts = append(parts, fmt.Sprintf("%v: %f", item.Member, item.Score))
		}
		content = strings.Join(parts, "\n")
	default:
		return RawItem{}, fmt.Errorf("redis key %q type %q is not ingestible", key, keyType)
	}
	if err != nil {
		return RawItem{}, err
	}
	return RawItem{
		SourceID:    src.ID,
		URI:         src.Location + "#" + key,
		ExternalID:  key,
		Title:       key,
		Content:     []byte(content),
		Fields:      fields,
		ContentType: "application/x-redis-" + keyType,
		RecordType:  "redis_" + keyType,
		Metadata:    map[string]string{"kind": "redis", "redis.key": key, "redis.type": keyType},
	}, nil
}

func isRedisTypeSkip(err error) bool {
	return strings.Contains(err.Error(), "is not ingestible")
}

func mapContent(values map[string]string) string {
	parts := make([]string, 0, len(values))
	for key, value := range values {
		parts = append(parts, key+": "+value)
	}
	return strings.Join(parts, "\n")
}

func intOption(options map[string]string, key string, fallback int) int {
	value, err := strconv.Atoi(strings.TrimSpace(options[key]))
	if err != nil {
		return fallback
	}
	return value
}

func int64Option(options map[string]string, key string, fallback int64) int64 {
	value, err := strconv.ParseInt(strings.TrimSpace(options[key]), 10, 64)
	if err != nil || value <= 0 {
		return fallback
	}
	return value
}

func chooseOption(options map[string]string, key, fallback string) string {
	if v := strings.TrimSpace(options[key]); v != "" {
		return v
	}
	return fallback
}

func choose(primary, fallback string) string {
	if strings.TrimSpace(primary) != "" {
		return primary
	}
	return fallback
}

func optionPrefix(options map[string]string, prefix string) map[string]string {
	out := map[string]string{}
	for key, value := range options {
		if strings.HasPrefix(key, prefix) {
			out[strings.TrimPrefix(key, prefix)] = value
		}
	}
	return out
}

func splitCSVOption(input string) []string {
	var out []string
	for _, part := range strings.Split(input, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}

func sourceACL(src config.SourceConfig) []string {
	return splitCSVOption(src.Options["acl"])
}

func pathAllowed(src config.SourceConfig, path string) bool {
	if includes := splitCSVOption(src.Options["include"]); len(includes) > 0 && !matchesAnyPattern(includes, path) {
		return false
	}
	if excludes := splitCSVOption(src.Options["exclude"]); len(excludes) > 0 && matchesAnyPattern(excludes, path) {
		return false
	}
	if exts := splitCSVOption(src.Options["extensions"]); len(exts) > 0 {
		ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(path)), ".")
		allowed := false
		for _, value := range exts {
			if strings.TrimPrefix(strings.ToLower(value), ".") == ext {
				allowed = true
				break
			}
		}
		if !allowed {
			return false
		}
	}
	return true
}

func matchesAnyPattern(patterns []string, path string) bool {
	base := filepath.Base(path)
	for _, pattern := range patterns {
		pattern = strings.TrimSpace(pattern)
		if pattern == "" {
			continue
		}
		if ok, _ := filepath.Match(pattern, base); ok {
			return true
		}
		if ok, _ := filepath.Match(pattern, path); ok {
			return true
		}
		if strings.Contains(path, pattern) {
			return true
		}
	}
	return false
}

func htmlText(input string) string {
	tokenizer := html.NewTokenizer(strings.NewReader(input))
	var parts []string
	skipDepth := 0
	lastBreak := true
	for {
		switch tokenizer.Next() {
		case html.ErrorToken:
			return strings.TrimSpace(strings.Join(parts, ""))
		case html.StartTagToken:
			token := tokenizer.Token()
			tag := token.Data
			if skipDepth > 0 {
				if !isVoidHTMLTag(tag) {
					skipDepth++
				}
				continue
			}
			if shouldSkipHTMLNode(token) {
				if !isVoidHTMLTag(tag) {
					skipDepth++
				}
			} else if htmlBreakBefore(tag) && !lastBreak {
				parts = append(parts, "\n")
				lastBreak = true
			}
		case html.SelfClosingTagToken:
			continue
		case html.EndTagToken:
			name, _ := tokenizer.TagName()
			tag := string(name)
			if skipDepth > 0 {
				skipDepth--
			} else if skipDepth == 0 && htmlBreakAfter(tag) && !lastBreak {
				parts = append(parts, "\n")
				lastBreak = true
			}
		case html.TextToken:
			if skipDepth > 0 {
				continue
			}
			text := strings.TrimSpace(string(tokenizer.Text()))
			if text != "" {
				if !lastBreak {
					parts = append(parts, " ")
				}
				parts = append(parts, strings.Join(strings.Fields(text), " "))
				lastBreak = false
			}
		}
	}
}

func shouldSkipHTMLTag(tag string) bool {
	return tag == "script" || tag == "style" || tag == "noscript" || tag == "svg"
}

func isVoidHTMLTag(tag string) bool {
	switch tag {
	case "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr":
		return true
	default:
		return false
	}
}

func shouldSkipHTMLNode(token html.Token) bool {
	if shouldSkipHTMLTag(token.Data) || token.Data == "sup" {
		return true
	}
	for _, attr := range token.Attr {
		if attr.Key != "class" && attr.Key != "id" && attr.Key != "role" {
			continue
		}
		value := strings.ToLower(attr.Val)
		for _, marker := range []string{"reference", "references", "navbox", "catlinks", "printfooter", "metadata", "mw-editsection", "footer"} {
			if strings.Contains(value, marker) {
				return true
			}
		}
	}
	return false
}

func htmlBreakBefore(tag string) bool {
	switch tag {
	case "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "table", "section", "article", "div", "blockquote":
		return true
	default:
		return false
	}
}

func htmlBreakAfter(tag string) bool {
	switch tag {
	case "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "table", "section", "article", "div", "blockquote", "br":
		return true
	default:
		return false
	}
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
