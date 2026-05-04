package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type Config struct {
	Server    ServerConfig    `json:"server"`
	Log       LogConfig       `json:"log"`
	Storage   StorageConfig   `json:"storage"`
	Inference InferenceConfig `json:"inference"`
	Prompts   PromptConfig    `json:"prompts"`
	RAG       RAGConfig       `json:"rag"`
	Providers Providers       `json:"providers"`
	Security  SecurityConfig  `json:"security"`
	Features  FeatureFlags    `json:"features"`
	Sources   []SourceConfig  `json:"sources"`
}

type ServerConfig struct {
	Addr           string        `json:"addr"`
	ReadTimeout    time.Duration `json:"read_timeout"`
	WriteTimeout   time.Duration `json:"write_timeout"`
	ShutdownWait   time.Duration `json:"shutdown_wait"`
	MaxRequestBody int64         `json:"max_request_body"`
	AutoReload     bool          `json:"auto_reload"`
	ReloadInterval time.Duration `json:"reload_interval"`
}

type LogConfig struct {
	Level string `json:"level"`
}

type StorageConfig struct {
	Root         string `json:"root"`
	SQLitePath   string `json:"sqlite_path"`
	IndexDir     string `json:"index_dir"`
	DocumentsDir string `json:"documents_dir"`
}

type Providers struct {
	DefaultTaskProvider string         `json:"default_task_provider"`
	OpenAI              ProviderConfig `json:"openai"`
	Anthropic           ProviderConfig `json:"anthropic"`
	Local               LocalConfig    `json:"local"`
}

type InferenceConfig struct {
	DefaultProvider     string        `json:"default_provider"`
	MaxConcurrent       int           `json:"max_concurrent"`
	QueueTimeout        time.Duration `json:"queue_timeout"`
	RequestTimeout      time.Duration `json:"request_timeout"`
	DefaultMaxTokens    int           `json:"default_max_tokens"`
	MaxPromptCharacters int           `json:"max_prompt_characters"`
	Temperature         float64       `json:"temperature"`
}

type PromptConfig struct {
	System        string `json:"system"`
	ContextHeader string `json:"context_header"`
}

type RAGConfig struct {
	QueryAliases           map[string][]string   `json:"query_aliases"`
	QueryStopwords         []string              `json:"query_stopwords"`
	AnswerAliases          map[string][]string   `json:"answer_aliases"`
	AnswerStopwords        []string              `json:"answer_stopwords"`
	AnswerJudgeProvider    string                `json:"answer_judge_provider"`
	AnswerJudgeMode        string                `json:"answer_judge_mode"`
	MaxEvidenceLoops       int                   `json:"max_evidence_loops"`
	CandidateSentenceLimit int                   `json:"candidate_sentence_limit"`
	TopK                   int                   `json:"top_k"`
	MaxContextChars        int                   `json:"max_context_chars"`
	ProximityWindow        int                   `json:"proximity_window"`
	LowConfidenceThreshold float64               `json:"low_confidence_threshold"`
	IntentRules            map[string]IntentRule `json:"intent_rules"`
}

type IntentRule struct {
	Prefixes        []string `json:"prefixes"`
	Contains        []string `json:"contains"`
	TopK            int      `json:"top_k"`
	AnswerType      string   `json:"answer_type"`
	FallbackQueries []string `json:"fallback_queries"`
}

type ProviderConfig struct {
	BaseURL string            `json:"base_url"`
	APIKey  string            `json:"api_key"`
	Model   string            `json:"model"`
	Headers map[string]string `json:"headers"`
	Timeout time.Duration     `json:"timeout"`
}

type LocalConfig struct {
	BaseURL string        `json:"base_url"`
	Model   string        `json:"model"`
	Timeout time.Duration `json:"timeout"`
}

type SecurityConfig struct {
	BootstrapAPIKey string `json:"bootstrap_api_key"`
	AdminAPIKey     string `json:"admin_api_key"`
}

type FeatureFlags struct {
	OCR    bool `json:"ocr"`
	Vision bool `json:"vision"`
}

type SourceConfig struct {
	ID          string            `json:"id"`
	Kind        string            `json:"kind"`
	Location    string            `json:"location"`
	DatasetID   string            `json:"dataset_id"`
	DatasetName string            `json:"dataset_name"`
	Enabled     bool              `json:"enabled"`
	Options     map[string]string `json:"options"`
}

func Load(path string) (*Config, error) {
	cfg := defaults()
	if path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(data, cfg); err != nil {
			return nil, fmt.Errorf("decode config: %w", err)
		}
	}
	applyEnv(cfg)
	cfg.normalize()
	return cfg, nil
}

func (c *Config) Validate() error {
	if c.Server.Addr == "" {
		return errors.New("server addr is required")
	}
	if c.Storage.Root == "" {
		return errors.New("storage root is required")
	}
	return nil
}

func defaults() *Config {
	root := "./data"
	return &Config{
		Server: ServerConfig{
			Addr:           ":8080",
			ReadTimeout:    15 * time.Second,
			WriteTimeout:   2 * time.Minute,
			ShutdownWait:   10 * time.Second,
			MaxRequestBody: 10 << 20,
			AutoReload:     true,
			ReloadInterval: 2 * time.Second,
		},
		Log: LogConfig{Level: "INFO"},
		Storage: StorageConfig{
			Root:         root,
			SQLitePath:   filepath.Join(root, "meta.db"),
			IndexDir:     filepath.Join(root, "index"),
			DocumentsDir: filepath.Join(root, "documents"),
		},
		Inference: InferenceConfig{
			DefaultProvider:     "extractive",
			MaxConcurrent:       4,
			QueueTimeout:        5 * time.Second,
			RequestTimeout:      2 * time.Minute,
			DefaultMaxTokens:    1024,
			MaxPromptCharacters: 96 * 1024,
			Temperature:         0.2,
		},
		RAG: RAGConfig{
			TopK:                   5,
			MaxContextChars:        8000,
			ProximityWindow:        30,
			LowConfidenceThreshold: 1.2,
			MaxEvidenceLoops:       2,
			CandidateSentenceLimit: 32,
		},
		Providers: Providers{
			DefaultTaskProvider: "extractive",
			OpenAI: ProviderConfig{
				BaseURL: "https://api.openai.com/v1",
				Timeout: time.Minute,
			},
			Anthropic: ProviderConfig{
				BaseURL: "https://api.anthropic.com/v1",
				Timeout: time.Minute,
			},
			Local: LocalConfig{
				BaseURL: "http://127.0.0.1:8081/v1",
				Model:   "local",
				Timeout: time.Minute,
			},
		},
		Security: SecurityConfig{
			BootstrapAPIKey: "dev-user-key",
			AdminAPIKey:     "dev-admin-key",
		},
	}
}

func applyEnv(c *Config) {
	if v := os.Getenv("GPT_ADDR"); v != "" {
		c.Server.Addr = v
	}
	if v := os.Getenv("GPT_STORAGE_ROOT"); v != "" {
		c.Storage.Root = v
		c.Storage.SQLitePath = filepath.Join(v, "meta.db")
		c.Storage.IndexDir = filepath.Join(v, "index")
		c.Storage.DocumentsDir = filepath.Join(v, "documents")
	}
	if v := os.Getenv("OPENAI_API_KEY"); v != "" {
		c.Providers.OpenAI.APIKey = v
	}
	if v := os.Getenv("OPENAI_MODEL"); v != "" {
		c.Providers.OpenAI.Model = v
	}
	if v := os.Getenv("ANTHROPIC_API_KEY"); v != "" {
		c.Providers.Anthropic.APIKey = v
	}
	if v := os.Getenv("ANTHROPIC_MODEL"); v != "" {
		c.Providers.Anthropic.Model = v
	}
	if v := os.Getenv("GPT_BOOTSTRAP_API_KEY"); v != "" {
		c.Security.BootstrapAPIKey = v
	}
	if v := os.Getenv("GPT_ADMIN_API_KEY"); v != "" {
		c.Security.AdminAPIKey = v
	}
	if v := os.Getenv("GPT_DEFAULT_PROVIDER"); v != "" {
		c.Inference.DefaultProvider = v
	}
}

func (c *Config) normalize() {
	if c.Storage.Root == "" {
		c.Storage.Root = "./data"
	}
	if c.Storage.SQLitePath == "" {
		c.Storage.SQLitePath = filepath.Join(c.Storage.Root, "meta.db")
	}
	if c.Storage.IndexDir == "" {
		c.Storage.IndexDir = filepath.Join(c.Storage.Root, "index")
	}
	if c.Storage.DocumentsDir == "" {
		c.Storage.DocumentsDir = filepath.Join(c.Storage.Root, "documents")
	}
	if c.Inference.DefaultProvider == "" {
		c.Inference.DefaultProvider = c.Providers.DefaultTaskProvider
	}
	if c.Providers.DefaultTaskProvider == "" {
		c.Providers.DefaultTaskProvider = c.Inference.DefaultProvider
	}
	if c.Inference.MaxConcurrent <= 0 {
		c.Inference.MaxConcurrent = 1
	}
	if c.Inference.QueueTimeout <= 0 {
		c.Inference.QueueTimeout = 5 * time.Second
	}
	if c.Inference.RequestTimeout <= 0 {
		c.Inference.RequestTimeout = 2 * time.Minute
	}
	if c.Inference.DefaultMaxTokens <= 0 {
		c.Inference.DefaultMaxTokens = 1024
	}
	if c.Inference.MaxPromptCharacters <= 0 {
		c.Inference.MaxPromptCharacters = 96 * 1024
	}
	if c.Server.ReloadInterval <= 0 {
		c.Server.ReloadInterval = 2 * time.Second
	}
	if c.RAG.TopK <= 0 {
		c.RAG.TopK = 5
	}
	if c.RAG.MaxContextChars <= 0 {
		c.RAG.MaxContextChars = 8000
	}
	if c.RAG.ProximityWindow <= 0 {
		c.RAG.ProximityWindow = 30
	}
	if c.RAG.LowConfidenceThreshold <= 0 {
		c.RAG.LowConfidenceThreshold = 1.2
	}
	if c.RAG.MaxEvidenceLoops <= 0 {
		c.RAG.MaxEvidenceLoops = 2
	}
	if c.RAG.CandidateSentenceLimit <= 0 {
		c.RAG.CandidateSentenceLimit = 32
	}
	c.RAG.AnswerJudgeMode = strings.ToLower(strings.TrimSpace(c.RAG.AnswerJudgeMode))
	if c.RAG.AnswerJudgeMode == "" {
		if strings.TrimSpace(c.RAG.AnswerJudgeProvider) != "" {
			c.RAG.AnswerJudgeMode = "ambiguous"
		} else {
			c.RAG.AnswerJudgeMode = "off"
		}
	}
	switch c.RAG.AnswerJudgeMode {
	case "off", "ambiguous", "always":
	default:
		c.RAG.AnswerJudgeMode = "off"
	}
	c.Log.Level = strings.ToUpper(c.Log.Level)
}
