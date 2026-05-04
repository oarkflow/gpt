package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/oarkflow/gpt/internal/api"
	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/inference"
	"github.com/oarkflow/gpt/internal/ingest"
	"github.com/oarkflow/gpt/internal/model"
	"github.com/oarkflow/gpt/internal/observability"
	"github.com/oarkflow/gpt/internal/rag"
	"github.com/oarkflow/gpt/internal/security"
	"github.com/oarkflow/gpt/internal/session"
	"github.com/oarkflow/gpt/internal/storage"
	"github.com/oarkflow/gpt/internal/tools"
)

const version = "0.1.0"

func main() {
	if len(os.Args) < 2 {
		printUsage(os.Stderr)
		os.Exit(2)
	}

	switch os.Args[1] {
	case "serve":
		must(runServe(os.Args[2:]))
	case "ingest":
		must(runIngest(os.Args[2:]))
	case "reindex":
		must(runReindex(os.Args[2:]))
	case "stats":
		must(runStats(os.Args[2:]))
	case "sources":
		must(runSources(os.Args[2:]))
	case "reload":
		must(runReload(os.Args[2:]))
	case "doctor":
		must(runDoctor(os.Args[2:]))
	case "version":
		fmt.Println(version)
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", os.Args[1])
		printUsage(os.Stderr)
		os.Exit(2)
	}
}

func printUsage(w *os.File) {
	fmt.Fprintln(w, "usage: gpt <serve|ingest|reindex|reload|stats|sources|doctor|version>")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "commands:")
	fmt.Fprintln(w, "  serve    start HTTP server; auto-reloads index changes by default")
	fmt.Fprintln(w, "  ingest   ingest a URL/path, sync one source with -source, or sync all enabled sources")
	fmt.Fprintln(w, "  reindex  rebuild index from latest stored documents")
	fmt.Fprintln(w, "  reload   force reload index from disk and print stats")
	fmt.Fprintln(w, "  stats    print local index stats")
	fmt.Fprintln(w, "  sources  list configured/persisted sources")
	fmt.Fprintln(w, "  doctor   run provider/source health checks")
	fmt.Fprintln(w, "  version  print binary version")
}

func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	reload := fs.Bool("reload", true, "auto reload index changes while serving")
	fs.Parse(args)

	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	cfg.Server.AutoReload = *reload
	logger := observability.NewLogger(cfg.Log.Level)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	logger.Info("starting server", "addr", cfg.Server.Addr)
	return app.Server.Run(ctx)
}

func runIngest(args []string) error {
	fs := flag.NewFlagSet("ingest", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	sourceID := fs.String("source", "", "source id; omit to sync all enabled sources")
	adhocID := fs.String("id", "", "id for URL/path source ingestion")
	adhocKind := fs.String("kind", "", "source kind for URL/path ingestion; inferred when omitted")
	datasetID := fs.String("dataset-id", "", "dataset/collection id for this source")
	datasetName := fs.String("dataset-name", "", "display name for this source dataset")
	parser := fs.String("parser", "", "parser override: text, html, json, jsonl, csv, tsv")
	acl := fs.String("acl", "default,admin", "comma-separated ACL for URL/path source ingestion")
	maxBytes := fs.String("max-bytes", "", "max bytes for HTTP source ingestion")
	userAgent := fs.String("user-agent", "", "user agent for HTTP source ingestion")
	fs.Parse(args)
	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	logger := observability.NewLogger(cfg.Log.Level)
	ctx := context.Background()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	location := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if location != "" && *sourceID != "" {
		return fmt.Errorf("use either positional URL/path or -source, not both")
	}
	if location != "" {
		options := map[string]string{"acl": strings.TrimSpace(*acl)}
		if strings.TrimSpace(*maxBytes) != "" {
			options["max_bytes"] = strings.TrimSpace(*maxBytes)
		}
		if strings.TrimSpace(*userAgent) != "" {
			options["user_agent"] = strings.TrimSpace(*userAgent)
		}
		if strings.TrimSpace(*parser) != "" {
			options["parser"] = strings.TrimSpace(*parser)
		}
		src, err := ingest.NormalizeAdhocSource(config.SourceConfig{
			ID:          *adhocID,
			Kind:        *adhocKind,
			Location:    location,
			DatasetID:   *datasetID,
			DatasetName: *datasetName,
			Options:     options,
		})
		if err != nil {
			return err
		}
		result, err := app.Ingestor.SyncAdhocSourceWithResult(ctx, src)
		if err != nil {
			return err
		}
		fmt.Printf("ingested source %q dataset %q (%s); emitted=%d indexed=%d skipped=%d failed=%d; index stats: %+v\n", src.ID, src.DatasetID, src.Location, result.Emitted, result.Indexed, result.Skipped, result.Failed, app.Index.Stats())
		return nil
	}
	if *sourceID == "" {
		if err := app.Ingestor.SyncAll(ctx); err != nil {
			return err
		}
		fmt.Printf("ingested all enabled sources; index stats: %+v\n", app.Index.Stats())
		return nil
	}
	if err := app.Ingestor.SyncSource(ctx, *sourceID); err != nil {
		return err
	}
	fmt.Printf("ingested source %q; index stats: %+v\n", *sourceID, app.Index.Stats())
	return nil
}

func runReindex(args []string) error {
	fs := flag.NewFlagSet("reindex", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	fs.Parse(args)
	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	logger := observability.NewLogger(cfg.Log.Level)
	ctx := context.Background()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	if err := app.Index.Rebuild(ctx); err != nil {
		return err
	}
	fmt.Printf("reindexed latest stored documents; index stats: %+v\n", app.Index.Stats())
	return nil
}

func runReload(args []string) error {
	fs := flag.NewFlagSet("reload", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	fs.Parse(args)
	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	logger := observability.NewLogger(cfg.Log.Level)
	ctx := context.Background()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	if err := app.Index.Reload(ctx); err != nil {
		return err
	}
	fmt.Printf("reloaded index from disk; index stats: %+v\n", app.Index.Stats())
	return nil
}

func runStats(args []string) error {
	fs := flag.NewFlagSet("stats", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	fs.Parse(args)
	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	logger := observability.NewLogger(cfg.Log.Level)
	ctx := context.Background()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	fmt.Printf("%+v\n", app.Index.Stats())
	return nil
}

func runSources(args []string) error {
	fs := flag.NewFlagSet("sources", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	fs.Parse(args)
	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	logger := observability.NewLogger(cfg.Log.Level)
	ctx := context.Background()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	sources, err := app.Ingestor.ListSources(ctx)
	if err != nil {
		return err
	}
	for _, source := range sources {
		fmt.Printf("%s\t%s\t%s\t%s\n", source.ID, source.Kind, source.Status, source.Location)
	}
	return nil
}

func runDoctor(args []string) error {
	fs := flag.NewFlagSet("doctor", flag.ExitOnError)
	configPath := fs.String("config", "", "path to config file")
	fs.Parse(args)
	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}
	logger := observability.NewLogger(cfg.Log.Level)
	ctx := context.Background()
	app, err := buildApp(ctx, cfg, logger)
	if err != nil {
		return err
	}
	return app.Doctor(ctx)
}

type application struct {
	Server   *api.Server
	Index    *rag.Index
	Ingestor *ingest.Service
}

func (a *application) Doctor(ctx context.Context) error {
	return a.Server.Doctor(ctx)
}

func buildApp(ctx context.Context, cfg *config.Config, logger *slog.Logger) (*application, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	metaStore, err := storage.NewSQLiteStore(cfg.Storage.SQLitePath)
	if err != nil {
		return nil, err
	}
	docStore, err := storage.NewDocumentStore(cfg.Storage.DocumentsDir)
	if err != nil {
		return nil, err
	}
	index, err := rag.NewIndex(rag.Options{
		DataDir:         cfg.Storage.IndexDir,
		DocumentStore:   docStore,
		MetaStore:       metaStore,
		Synonyms:        rag.NewSynonymGraph(cfg.RAG.QueryAliases, cfg.RAG.QueryStopwords),
		ProximityWindow: cfg.RAG.ProximityWindow,
	})
	if err != nil {
		return nil, err
	}
	providers := model.NewRegistry()
	providers.Register(model.NewExtractiveProvider("extractive"))
	if cfg.Providers.OpenAI.BaseURL != "" || cfg.Providers.OpenAI.APIKey != "" {
		providers.Register(model.NewOpenAIProvider("openai", cfg.Providers.OpenAI))
	}
	if cfg.Providers.Anthropic.BaseURL != "" || cfg.Providers.Anthropic.APIKey != "" {
		providers.Register(model.NewAnthropicProvider("anthropic", cfg.Providers.Anthropic))
	}
	providers.Register(model.NewLocalProvider("local-gguf", cfg.Providers.Local))
	inferenceEngine := inference.NewEngine(cfg.Inference, providers)

	auth, err := security.NewAuthStore(metaStore, cfg.Security)
	if err != nil {
		return nil, err
	}
	toolRegistry := tools.NewRegistry(index, metaStore, cfg)
	sessions := session.NewStore(metaStore)
	chat := session.NewService(session.Options{
		Inference: inferenceEngine,
		Index:     index,
		Sessions:  sessions,
		Tools:     toolRegistry,
		Logger:    logger,
		Config:    cfg,
	})
	ingestor := ingest.NewService(ingest.Options{
		Config:    cfg,
		Index:     index,
		MetaStore: metaStore,
		Logger:    logger,
	})
	server := api.New(api.Options{
		Config:    cfg,
		Logger:    logger,
		Chat:      chat,
		Index:     index,
		Ingestor:  ingestor,
		Auth:      auth,
		Providers: providers,
		Inference: inferenceEngine,
	})
	_ = ctx
	return &application{Server: server, Index: index, Ingestor: ingestor}, nil
}

func must(err error) {
	if err == nil {
		return
	}
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
