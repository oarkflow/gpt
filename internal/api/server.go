package api

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"github.com/gofiber/fiber/v3"
	"github.com/gofiber/fiber/v3/middleware/pprof"
	"github.com/gofiber/fiber/v3/middleware/recover"
	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/domain"
	"github.com/oarkflow/gpt/internal/inference"
	"github.com/oarkflow/gpt/internal/ingest"
	"github.com/oarkflow/gpt/internal/model"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/security"
	"github.com/oarkflow/gpt/internal/session"
	oarksse "github.com/oarkflow/sse"
)

type Options struct {
	Config    *config.Config
	Logger    *slog.Logger
	Chat      *session.Service
	Index     *rag.Index
	Ingestor  *ingest.Service
	Auth      *security.AuthStore
	Providers *model.Registry
	Inference *inference.Engine
}

type Server struct {
	cfg            *config.Config
	logger         *slog.Logger
	chat           *session.Service
	index          *rag.Index
	ingestor       *ingest.Service
	auth           *security.AuthStore
	providers      *model.Registry
	inference      *inference.Engine
	app            *fiber.App
	sseHub         *oarksse.Hub
	reloadSnapshot rag.ReloadSnapshot
}

type principal struct {
	Name    string
	IsAdmin bool
}

func New(opts Options) *Server {
	s := &Server{
		cfg:       opts.Config,
		logger:    opts.Logger,
		chat:      opts.Chat,
		index:     opts.Index,
		ingestor:  opts.Ingestor,
		auth:      opts.Auth,
		providers: opts.Providers,
		inference: opts.Inference,
		sseHub: oarksse.NewHub(oarksse.HubOptions{
			StickySize:        32,
			ClientBufferSize:  128,
			HeartbeatInterval: 20 * time.Second,
			MaxEventBytes:     256 * 1024,
			Logger:            opts.Logger,
		}),
	}
	app := fiber.New(fiber.Config{
		ReadTimeout:  opts.Config.Server.ReadTimeout,
		WriteTimeout: opts.Config.Server.WriteTimeout,
		ErrorHandler: func(c fiber.Ctx, err error) error {
			code := fiber.StatusInternalServerError
			var fiberErr *fiber.Error
			if errors.As(err, &fiberErr) {
				code = fiberErr.Code
			}
			return c.Status(code).JSON(fiber.Map{"error": err.Error()})
		},
	})
	app.Use(recover.New())
	app.Use(s.requestID)
	app.Get("/events", oarksse.Handler(s.sseHub, oarksse.HandlerOptions{Logger: opts.Logger}))
	app.Get("/events/health", oarksse.HealthHandler())
	app.Get("/events/ready", oarksse.ReadinessHandler(s.sseHub, nil))
	app.Post("/v1/chat/completions", s.withAuth(s.handleChat))
	app.Post("/v1/completions", s.withAuth(s.handleCompletion))
	app.Get("/v1/models", s.withAuth(s.handleModels))
	app.Post("/v1/search", s.withAuth(s.handleSearch))
	app.Post("/v1/ingest/files", s.withAdmin(s.handleIngestFiles))
	app.Post("/v1/ingest/sources", s.withAdmin(s.handleIngestSource))
	app.Get("/v1/ingest/vendors", s.withAuth(s.handleIngestVendors))
	app.Get("/v1/sources", s.withAuth(s.handleSources))
	app.Get("/health/live", s.handleLive)
	app.Get("/health/ready", s.handleReady)
	app.Get("/metrics", s.handleMetrics)
	app.Get("/admin/inference", s.withAdmin(s.handleInferenceStatus))
	app.Post("/admin/reindex", s.withAdmin(s.handleReindex))
	app.Post("/admin/index/compact", s.withAdmin(s.handleCompactIndex))
	app.Post("/admin/connectors/:id/sync", s.withAdmin(s.handleConnectorSync))
	app.Use("/debug/pprof", pprof.New())
	s.app = app
	return s
}

func (s *Server) Run(ctx context.Context) error {
	errCh := make(chan error, 1)
	if s.cfg.Server.AutoReload {
		s.reloadSnapshot = s.index.ReloadSnapshot()
		go s.watchIndexReload(ctx)
	}
	go func() {
		if err := s.app.Listen(s.cfg.Server.Addr); err != nil {
			errCh <- err
		}
		close(errCh)
	}()
	select {
	case <-ctx.Done():
		s.sseHub.Stop()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), s.cfg.Server.ShutdownWait)
		defer cancel()
		return s.app.ShutdownWithContext(shutdownCtx)
	case err := <-errCh:
		return err
	}
}

func (s *Server) watchIndexReload(ctx context.Context) {
	interval := s.cfg.Server.ReloadInterval
	if interval <= 0 {
		interval = 2 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			snap := s.index.ReloadSnapshot()
			if !reloadChanged(s.reloadSnapshot, snap) {
				continue
			}
			if err := s.index.Reload(ctx); err != nil {
				s.logger.Error("index auto reload failed", "error", err)
				continue
			}
			s.reloadSnapshot = snap
			stats := s.index.Stats()
			s.logger.Info("index auto reloaded", "documents", stats.Documents, "chunks", stats.Chunks, "terms", stats.Terms)
		}
	}
}

func reloadChanged(prev, next rag.ReloadSnapshot) bool {
	return !prev.SegmentModTime.Equal(next.SegmentModTime) || !prev.MarkerModTime.Equal(next.MarkerModTime)
}

func (s *Server) Doctor(ctx context.Context) error {
	if len(s.providers.Names()) == 0 {
		return errors.New("no providers registered")
	}
	if err := s.inference.Health(ctx); err != nil {
		return err
	}
	_, err := s.ingestor.ListSources(ctx)
	return err
}

func (s *Server) withAuth(next func(fiber.Ctx, principal) error) fiber.Handler {
	return func(c fiber.Ctx) error {
		name, isAdmin, err := s.auth.AuthorizeHeader(c.Context(), c.Get("Authorization"))
		if err != nil {
			return c.Status(fiber.StatusUnauthorized).JSON(fiber.Map{"error": err.Error()})
		}
		return next(c, principal{Name: name, IsAdmin: isAdmin})
	}
}

func (s *Server) withAdmin(next func(fiber.Ctx, principal) error) fiber.Handler {
	return s.withAuth(func(c fiber.Ctx, p principal) error {
		if !p.IsAdmin {
			return c.Status(fiber.StatusForbidden).JSON(fiber.Map{"error": "admin key required"})
		}
		return next(c, p)
	})
}

func (s *Server) handleChat(c fiber.Ctx, p principal) error {
	var req struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
		Stream         bool           `json:"stream"`
		DatasetIDs     []string       `json:"dataset_ids"`
		SourceIDs      []string       `json:"source_ids"`
		Format         string         `json:"format"`
		Intent         string         `json:"intent"`
		FormatOptions  map[string]any `json:"format_options"`
		ResponseFormat struct {
			Type       string `json:"type"`
			JSONSchema any    `json:"json_schema"`
		} `json:"response_format"`
	}
	if err := c.Bind().Body(&req); err != nil {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
	}
	messages := make([]domain.Message, 0, len(req.Messages))
	for _, m := range req.Messages {
		messages = append(messages, domain.Message{Role: m.Role, Content: m.Content, Time: time.Now().UTC()})
	}
	responseFormat := chatResponseFormat(req.Format, req.Intent, req.FormatOptions, req.ResponseFormat.Type, req.ResponseFormat.JSONSchema)
	if req.Stream {
		return s.streamChat(c, req.Model, messages, p, req.DatasetIDs, req.SourceIDs, responseFormat)
	}
	resp, err := s.chat.Chat(c.Context(), session.ChatRequest{Model: req.Model, Messages: messages, APIKeyACL: aclForPrincipal(p), DatasetIDs: req.DatasetIDs, SourceIDs: req.SourceIDs, Format: responseFormat})
	if err != nil {
		return c.Status(fiber.StatusBadGateway).JSON(fiber.Map{"error": err.Error()})
	}
	return c.JSON(fiber.Map{
		"id":     "chatcmpl-bootstrap",
		"object": "chat.completion",
		"model":  resp.Model,
		"choices": []any{fiber.Map{
			"index": 0,
			"message": fiber.Map{
				"role":    "assistant",
				"content": resp.Content,
			},
		}},
		"citations":    resp.Citations,
		"tool_results": resp.Tools,
		"usage":        resp.Usage,
		"api_key":      p.Name,
		"is_admin":     p.IsAdmin,
	})
}

func chatResponseFormat(format, intent string, options map[string]any, openAIType string, schema any) model.ResponseFormat {
	responseFormat := model.ResponseFormat{Format: format, Intent: intent, Options: options, Schema: schema}
	switch strings.ToLower(strings.TrimSpace(openAIType)) {
	case "json_object":
		responseFormat.Format = model.FormatJSON
	case "text":
		if responseFormat.Format == "" {
			responseFormat.Format = model.FormatText
		}
	}
	return responseFormat
}

func (s *Server) streamChat(c fiber.Ctx, modelName string, messages []domain.Message, p principal, datasetIDs, sourceIDs []string, format model.ResponseFormat) error {
	events, citations, err := s.chat.StreamChat(c.Context(), session.ChatRequest{Model: modelName, Messages: messages, APIKeyACL: aclForPrincipal(p), DatasetIDs: datasetIDs, SourceIDs: sourceIDs, Format: format})
	if err != nil {
		return c.Status(fiber.StatusBadGateway).JSON(fiber.Map{"error": err.Error()})
	}
	c.Set("Content-Type", "text/event-stream")
	c.Set("Cache-Control", "no-cache")
	c.Set("Connection", "keep-alive")
	return c.SendStreamWriter(func(w *bufio.Writer) {
		writeSSE(w, "citations", fiber.Map{"citations": citations})
		for event := range events {
			if event.Error != nil {
				writeSSE(w, "error", fiber.Map{"error": event.Error.Error()})
				return
			}
			if event.Done {
				writeRawSSE(w, "data: [DONE]\n\n")
				return
			}
			payload := fiber.Map{
				"choices": []any{fiber.Map{
					"delta": fiber.Map{"content": event.Delta},
				}},
			}
			writeSSE(w, "message", payload)
			s.sseHub.Broadcast(oarksse.NewEvent("chat.delta", toJSON(payload)).WithTopic("chat"))
		}
		writeRawSSE(w, "data: [DONE]\n\n")
	})
}

func (s *Server) handleCompletion(c fiber.Ctx, p principal) error {
	return s.handleChat(c, p)
}

func (s *Server) handleModels(c fiber.Ctx, p principal) error {
	models := make([]fiber.Map, 0, len(s.providers.Names()))
	for _, provider := range s.providers.Names() {
		models = append(models, fiber.Map{"id": provider, "object": "model"})
	}
	return c.JSON(fiber.Map{"data": models})
}

func (s *Server) handleSearch(c fiber.Ctx, p principal) error {
	var req struct {
		Query      string   `json:"query"`
		Limit      int      `json:"limit"`
		DatasetIDs []string `json:"dataset_ids"`
		SourceIDs  []string `json:"source_ids"`
	}
	if err := c.Bind().Body(&req); err != nil {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
	}
	queries := rag.NewSynonymGraph(s.cfg.RAG.QueryAliases, s.cfg.RAG.QueryStopwords).ExpandQueries(req.Query)
	results, err := s.index.SearchMultiWithFilter(c.Context(), queries, req.Limit, rag.SearchFilter{ACL: aclForPrincipal(p), DatasetIDs: req.DatasetIDs, SourceIDs: req.SourceIDs})
	if err != nil {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
	}
	return c.JSON(fiber.Map{"data": slimSearchResults(results), "query_count": len(queries)})
}

func (s *Server) handleIngestFiles(c fiber.Ctx, p principal) error {
	return s.handleIngestSource(c, p)
}

func (s *Server) handleIngestSource(c fiber.Ctx, p principal) error {
	var req struct {
		SourceID    string            `json:"source_id"`
		ID          string            `json:"id"`
		Kind        string            `json:"kind"`
		Location    string            `json:"location"`
		DatasetID   string            `json:"dataset_id"`
		DatasetName string            `json:"dataset_name"`
		Options     map[string]string `json:"options"`
	}
	if err := c.Bind().Body(&req); err != nil {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
	}
	if strings.TrimSpace(req.Location) != "" {
		src, err := ingest.NormalizeAdhocSource(config.SourceConfig{
			ID:          req.ID,
			Kind:        req.Kind,
			Location:    req.Location,
			DatasetID:   req.DatasetID,
			DatasetName: req.DatasetName,
			Options:     req.Options,
		})
		if err != nil {
			return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
		}
		result, err := s.ingestor.SyncAdhocSourceWithResult(c.Context(), src)
		if err != nil {
			return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
		}
		return c.JSON(fiber.Map{"ok": true, "source_id": src.ID, "dataset_id": src.DatasetID, "result": result})
	}
	result, err := s.ingestor.SyncSourceWithResult(c.Context(), req.SourceID)
	if err != nil {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
	}
	return c.JSON(fiber.Map{"ok": true, "source_id": req.SourceID, "dataset_id": result.DatasetID, "result": result})
}

func (s *Server) handleSources(c fiber.Ctx, p principal) error {
	sources, err := s.ingestor.ListSources(c.Context())
	if err != nil {
		return c.Status(fiber.StatusInternalServerError).JSON(fiber.Map{"error": err.Error()})
	}
	return c.JSON(fiber.Map{"data": sources})
}

func (s *Server) handleIngestVendors(c fiber.Ctx, p principal) error {
	return c.JSON(fiber.Map{"data": s.ingestor.Vendors()})
}

func (s *Server) handleLive(c fiber.Ctx) error {
	return c.JSON(fiber.Map{"status": "live"})
}

func (s *Server) handleReady(c fiber.Ctx) error {
	if err := s.inference.Health(c.Context()); err != nil {
		return c.Status(fiber.StatusServiceUnavailable).JSON(fiber.Map{"status": "not-ready", "error": err.Error()})
	}
	return c.JSON(fiber.Map{"status": "ready", "providers": s.providers.Names()})
}

func (s *Server) handleMetrics(c fiber.Ctx) error {
	c.Set("Content-Type", "text/plain; version=0.0.4")
	indexStats := s.index.Stats()
	inferenceStats := s.inference.Snapshot()
	return c.SendString(fmt.Sprintf(
		"gpt_registered_providers %d\n"+
			"gpt_index_documents %d\n"+
			"gpt_index_chunks %d\n"+
			"gpt_index_terms %d\n"+
			"gpt_inference_active %d\n"+
			"gpt_inference_started %d\n"+
			"gpt_inference_completed %d\n"+
			"gpt_inference_failed %d\n"+
			"%s",
		len(s.providers.Names()),
		indexStats.Documents,
		indexStats.Chunks,
		indexStats.Terms,
		inferenceStats.Active,
		inferenceStats.Started,
		inferenceStats.Completed,
		inferenceStats.Failed,
		oarksse.MetricsText(s.sseHub, nil),
	))
}

func (s *Server) handleInferenceStatus(c fiber.Ctx, p principal) error {
	return c.JSON(s.inference.Snapshot())
}

func (s *Server) handleReindex(c fiber.Ctx, p principal) error {
	if err := s.index.Rebuild(c.Context()); err != nil {
		return c.Status(fiber.StatusInternalServerError).JSON(fiber.Map{"error": err.Error()})
	}
	s.reloadSnapshot = s.index.ReloadSnapshot()
	return c.JSON(fiber.Map{"ok": true})
}

func (s *Server) handleCompactIndex(c fiber.Ctx, p principal) error {
	if err := s.index.Compact(c.Context()); err != nil {
		return c.Status(fiber.StatusInternalServerError).JSON(fiber.Map{"error": err.Error()})
	}
	s.reloadSnapshot = s.index.ReloadSnapshot()
	return c.JSON(fiber.Map{"ok": true, "stats": s.index.Stats()})
}

func (s *Server) handleConnectorSync(c fiber.Ctx, p principal) error {
	id := strings.TrimSpace(c.Params("id"))
	if id == "" {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": "missing connector id"})
	}
	result, err := s.ingestor.SyncSourceWithResult(c.Context(), id)
	if err != nil {
		return c.Status(fiber.StatusBadRequest).JSON(fiber.Map{"error": err.Error()})
	}
	s.reloadSnapshot = s.index.ReloadSnapshot()
	return c.JSON(fiber.Map{"ok": true, "source_id": id, "dataset_id": result.DatasetID, "result": result})
}

func (s *Server) requestID(c fiber.Ctx) error {
	if c.Get("X-Request-Id") == "" {
		c.Set("X-Request-Id", fmt.Sprintf("req_%d", time.Now().UnixNano()))
	}
	return c.Next()
}

func writeSSE(w *bufio.Writer, eventType string, payload any) {
	writeRawSSE(w, string(oarksse.NewEvent(eventType, toJSON(payload)).Encode()))
}

func writeRawSSE(w *bufio.Writer, payload string) {
	_, _ = w.WriteString(payload)
	_ = w.Flush()
}

func aclForPrincipal(p principal) []string {
	if p.IsAdmin {
		return nil
	}
	return []string{p.Name}
}

func slimSearchResults(results []domain.SearchResult) []fiber.Map {
	out := make([]fiber.Map, 0, len(results))
	for _, result := range results {
		out = append(out, fiber.Map{
			"chunk": fiber.Map{
				"id":          result.Chunk.ID,
				"document_id": result.Chunk.DocumentID,
				"source_id":   result.Chunk.SourceID,
				"ordinal":     result.Chunk.Ordinal,
				"title":       result.Chunk.Title,
				"text":        result.Chunk.Text,
				"section":     result.Chunk.Section,
				"entities":    result.Chunk.Entities,
				"aliases":     result.Chunk.Aliases,
				"source_url":  result.Chunk.SourceURL,
				"ingested_at": result.Chunk.IngestedAt,
				"metadata":    result.Chunk.Metadata,
			},
			"score":    result.Score,
			"citation": result.Citation,
			"document": fiber.Map{
				"id":          result.Document.ID,
				"source_id":   result.Document.SourceID,
				"uri":         result.Document.URI,
				"title":       result.Document.Title,
				"content_sha": result.Document.ContentSHA,
				"metadata":    result.Document.Metadata,
				"created_at":  result.Document.CreatedAt,
				"updated_at":  result.Document.UpdatedAt,
			},
		})
	}
	return out
}

func toJSON(v any) string {
	data, _ := json.Marshal(v)
	return string(data)
}
