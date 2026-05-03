package ingest

import (
	"context"
	"database/sql"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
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
	Stream(ctx context.Context) (<-chan domain.Document, <-chan error)
}

type Vendor struct {
	Kind        string   `json:"kind"`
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
	if strings.TrimSpace(sourceID) == "" {
		return s.SyncAll(ctx)
	}
	for _, src := range s.cfg.Sources {
		if src.ID != sourceID {
			continue
		}
		connector, err := s.connectorFor(src)
		if err != nil {
			return err
		}
		docs, errs := connector.Stream(ctx)
		for docs != nil || errs != nil {
			select {
			case doc, ok := <-docs:
				if !ok {
					docs = nil
					continue
				}
				if err := s.index.AddDocument(ctx, doc); err != nil {
					return err
				}
			case err, ok := <-errs:
				if !ok {
					errs = nil
					continue
				}
				return err
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		now := time.Now().UTC()
		return s.metaStore.UpsertSource(ctx, domain.Source{
			ID:         src.ID,
			Kind:       src.Kind,
			Location:   src.Location,
			Status:     "ready",
			LastSyncAt: &now,
			Options:    src.Options,
		})
	}
	src, err := s.metaStore.LoadSource(ctx, sourceID)
	if err != nil {
		if err == storage.ErrNotFound {
			return fmt.Errorf("source %q not found", sourceID)
		}
		return err
	}
	return s.SyncAdhocSource(ctx, sourceConfigFromDomain(src))
}

func (s *Service) SyncAdhocSource(ctx context.Context, src config.SourceConfig) error {
	normalized, err := NormalizeAdhocSource(src)
	if err != nil {
		return err
	}
	connector, err := s.connectorFor(normalized)
	if err != nil {
		return err
	}
	if err := s.metaStore.UpsertSource(ctx, domain.Source{
		ID:       normalized.ID,
		Kind:     normalized.Kind,
		Location: normalized.Location,
		Status:   "syncing",
		Options:  normalized.Options,
	}); err != nil {
		return err
	}
	docs, errs := connector.Stream(ctx)
	for docs != nil || errs != nil {
		select {
		case doc, ok := <-docs:
			if !ok {
				docs = nil
				continue
			}
			if err := s.index.AddDocument(ctx, doc); err != nil {
				return err
			}
		case err, ok := <-errs:
			if !ok {
				errs = nil
				continue
			}
			return err
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	now := time.Now().UTC()
	return s.metaStore.UpsertSource(ctx, domain.Source{
		ID:         normalized.ID,
		Kind:       normalized.Kind,
		Location:   normalized.Location,
		Status:     "ready",
		LastSyncAt: &now,
		Options:    normalized.Options,
	})
}

func (s *Service) SyncAll(ctx context.Context) error {
	for _, src := range s.cfg.Sources {
		if !src.Enabled {
			continue
		}
		if err := s.SyncSource(ctx, src.ID); err != nil {
			return err
		}
	}
	return nil
}

func (s *Service) ListSources(ctx context.Context) ([]domain.Source, error) {
	if len(s.cfg.Sources) != 0 {
		for _, src := range s.cfg.Sources {
			_ = s.metaStore.UpsertSource(ctx, domain.Source{ID: src.ID, Kind: src.Kind, Location: src.Location, Status: "configured", Options: src.Options})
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
	if src.Options == nil {
		src.Options = map[string]string{}
	}
	if strings.TrimSpace(src.Options["acl"]) == "" {
		src.Options["acl"] = "default,admin"
	}
	src.Enabled = true
	return src, nil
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
		ID:       src.ID,
		Kind:     src.Kind,
		Location: src.Location,
		Enabled:  true,
		Options:  src.Options,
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
func (c fileConnector) Stream(ctx context.Context) (<-chan domain.Document, <-chan error) {
	out := make(chan domain.Document)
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
				doc, err := readFileDocument(c.src, path)
				if err != nil {
					return err
				}
				select {
				case out <- doc:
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
		doc, err := readFileDocument(c.src, c.src.Location)
		if err != nil {
			errs <- err
			return
		}
		select {
		case out <- doc:
		case <-ctx.Done():
			errs <- ctx.Err()
		}
	}()
	return out, errs
}

type httpConnector struct{ src config.SourceConfig }

func (c httpConnector) ID() string   { return c.src.ID }
func (c httpConnector) Kind() string { return c.src.Kind }
func (c httpConnector) Stream(ctx context.Context) (<-chan domain.Document, <-chan error) {
	out := make(chan domain.Document, 1)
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
		out <- domain.Document{
			SourceID: c.src.ID,
			URI:      c.src.Location,
			Title:    c.src.Location,
			Content:  normalizeContent(c.src.Location, body),
			ACL:      sourceACL(c.src),
			Metadata: map[string]string{"kind": "http"},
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
func (c sqlConnector) Stream(ctx context.Context) (<-chan domain.Document, <-chan error) {
	out := make(chan domain.Document)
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
			doc := rowDocument(c.src, fields)
			select {
			case out <- doc:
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
func (c redisConnector) Stream(ctx context.Context) (<-chan domain.Document, <-chan error) {
	out := make(chan domain.Document)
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
				doc, err := redisDocument(ctx, c.src, client, key)
				if err != nil {
					if isRedisTypeSkip(err) {
						continue
					}
					errs <- err
					return
				}
				select {
				case out <- doc:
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
func (c stubConnector) Stream(ctx context.Context) (<-chan domain.Document, <-chan error) {
	out := make(chan domain.Document)
	errs := make(chan error, 1)
	close(out)
	errs <- fmt.Errorf("%s connector is registered but not implemented yet", c.src.Kind)
	close(errs)
	_ = ctx
	return out, errs
}

func readFileDocument(src config.SourceConfig, path string) (domain.Document, error) {
	body, err := os.ReadFile(path)
	if err != nil {
		return domain.Document{}, err
	}
	return domain.Document{
		SourceID: src.ID,
		URI:      path,
		Title:    filepath.Base(path),
		Content:  normalizeContent(path, body),
		ACL:      sourceACL(src),
		Metadata: map[string]string{"kind": "file"},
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

func rowDocument(src config.SourceConfig, fields map[string]string) domain.Document {
	idColumn := chooseOption(src.Options, "id_column", "id")
	titleColumn := chooseOption(src.Options, "title_column", "title")
	uriColumn := chooseOption(src.Options, "uri_column", idColumn)
	contentColumns := splitCSVOption(src.Options["content_columns"])
	var contentParts []string
	if len(contentColumns) == 0 {
		for key, value := range fields {
			contentParts = append(contentParts, key+": "+value)
		}
	} else {
		for _, col := range contentColumns {
			if value := fields[col]; value != "" {
				contentParts = append(contentParts, col+": "+value)
			}
		}
	}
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
	return domain.Document{
		SourceID: src.ID,
		URI:      uri,
		Title:    title,
		Content:  strings.Join(contentParts, "\n"),
		ACL:      sourceACL(src),
		Metadata: metadata,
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

func redisDocument(ctx context.Context, src config.SourceConfig, client *redis.Client, key string) (domain.Document, error) {
	keyType, err := client.Type(ctx, key).Result()
	if err != nil {
		return domain.Document{}, err
	}
	var content string
	switch keyType {
	case "string":
		content, err = client.Get(ctx, key).Result()
	case "hash":
		values, hashErr := client.HGetAll(ctx, key).Result()
		err = hashErr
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
		return domain.Document{}, fmt.Errorf("redis key %q type %q is not ingestible", key, keyType)
	}
	if err != nil {
		return domain.Document{}, err
	}
	return domain.Document{
		SourceID: src.ID,
		URI:      src.Location + "#" + key,
		Title:    key,
		Content:  content,
		ACL:      sourceACL(src),
		Metadata: map[string]string{"kind": "redis", "redis.key": key, "redis.type": keyType},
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
