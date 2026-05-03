package ingest

func Vendors() []Vendor {
	return []Vendor{
		{
			Kind:        "file",
			DisplayName: "Local files",
			Status:      "implemented",
			Options:     []string{"extensions", "acl"},
		},
		{
			Kind:        "http",
			DisplayName: "HTTP/REST",
			Status:      "implemented",
			Options:     []string{"headers", "method"},
		},
		{
			Kind:        "sqlite",
			DisplayName: "SQLite",
			Status:      "implemented",
			Options:     []string{"query", "table", "columns", "id_column", "title_column", "uri_column", "content_columns"},
		},
		{
			Kind:        "postgres",
			DisplayName: "PostgreSQL",
			Status:      "implemented",
			Options:     []string{"query", "table", "columns", "id_column", "title_column", "uri_column", "content_columns"},
		},
		{
			Kind:        "mysql",
			DisplayName: "MySQL/MariaDB",
			Status:      "implemented",
			Options:     []string{"query", "table", "columns", "id_column", "title_column", "uri_column", "content_columns"},
		},
		{
			Kind:        "redis",
			DisplayName: "Redis",
			Status:      "implemented",
			Options:     []string{"addr", "username", "password", "db", "pattern", "count", "list_limit", "zset_limit"},
		},
		{
			Kind:        "s3",
			DisplayName: "S3-compatible object storage",
			Status:      "planned",
			Options:     []string{"bucket", "prefix", "region", "endpoint"},
		},
		{
			Kind:        "git",
			DisplayName: "Git repositories",
			Status:      "planned",
			Options:     []string{"branch", "include", "exclude"},
		},
		{
			Kind:        "pdf",
			DisplayName: "PDF documents",
			Status:      "planned",
			Options:     []string{"ocr"},
		},
		{
			Kind:        "badger",
			DisplayName: "BadgerDB",
			Status:      "planned",
			Options:     []string{"path", "prefix"},
		},
		{
			Kind:        "velocity",
			DisplayName: "oarkflow/velocity",
			Status:      "planned",
			Options:     []string{"path", "bucket", "prefix"},
		},
	}
}
