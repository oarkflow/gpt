package storage

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite"

	"github.com/oarkflow/gpt/internal/domain"
)

type SQLiteStore struct {
	db *sql.DB
}

func NewSQLiteStore(path string) (*SQLiteStore, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	store := &SQLiteStore{db: db}
	if err := store.migrate(); err != nil {
		return nil, err
	}
	return store, nil
}

func (s *SQLiteStore) migrate() error {
	stmts := []string{
		`create table if not exists sources (
			id text primary key,
			kind text not null,
			location text not null,
			dataset_id text not null default '',
			dataset_name text not null default '',
			status text not null,
			last_sync_at text,
			last_error text not null default '',
			document_count integer not null default 0,
			skipped_count integer not null default 0,
			checkpoint blob,
			description text,
			options_json text not null default '{}'
		);`,
		`create table if not exists sessions (
			id text primary key,
			payload_json text not null,
			updated_at text not null
		);`,
		`create table if not exists api_keys (
			id integer primary key autoincrement,
			name text not null,
			hash text not null,
			is_admin integer not null,
			created_at text not null
		);`,
		`create table if not exists checkpoints (
			source_id text primary key,
			payload blob not null,
			updated_at text not null
		);`,
		`create table if not exists audits (
			id integer primary key autoincrement,
			action text not null,
			subject text not null,
			payload_json text not null,
			created_at text not null
		);`,
	}
	for _, stmt := range stmts {
		if _, err := s.db.Exec(stmt); err != nil {
			return err
		}
	}
	for _, stmt := range []string{
		`alter table sources add column dataset_id text not null default '';`,
		`alter table sources add column dataset_name text not null default '';`,
		`alter table sources add column last_error text not null default '';`,
		`alter table sources add column document_count integer not null default 0;`,
		`alter table sources add column skipped_count integer not null default 0;`,
	} {
		if _, err := s.db.Exec(stmt); err != nil && !isDuplicateColumn(err) {
			return err
		}
	}
	return nil
}

func (s *SQLiteStore) UpsertSource(ctx context.Context, src domain.Source) error {
	optionsJSON, _ := json.Marshal(src.Options)
	var lastSync any
	if src.LastSyncAt != nil {
		lastSync = src.LastSyncAt.Format(time.RFC3339Nano)
	}
	_, err := s.db.ExecContext(ctx, `insert into sources(id,kind,location,dataset_id,dataset_name,status,last_sync_at,last_error,document_count,skipped_count,checkpoint,description,options_json)
		values(?,?,?,?,?,?,?,?,?,?,?,?,?)
		on conflict(id) do update set kind=excluded.kind, location=excluded.location, dataset_id=excluded.dataset_id, dataset_name=excluded.dataset_name, status=excluded.status, last_sync_at=excluded.last_sync_at, last_error=excluded.last_error, document_count=excluded.document_count, skipped_count=excluded.skipped_count, checkpoint=excluded.checkpoint, description=excluded.description, options_json=excluded.options_json`,
		src.ID, src.Kind, src.Location, src.DatasetID, src.DatasetName, src.Status, lastSync, src.LastError, src.DocumentCount, src.SkippedCount, src.Checkpoint, src.Description, string(optionsJSON))
	return err
}

func (s *SQLiteStore) ListSources(ctx context.Context) ([]domain.Source, error) {
	rows, err := s.db.QueryContext(ctx, `select id, kind, location, dataset_id, dataset_name, status, last_sync_at, last_error, document_count, skipped_count, checkpoint, description, options_json from sources order by id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []domain.Source
	for rows.Next() {
		var src domain.Source
		var lastSync sql.NullString
		var optionsJSON string
		if err := rows.Scan(&src.ID, &src.Kind, &src.Location, &src.DatasetID, &src.DatasetName, &src.Status, &lastSync, &src.LastError, &src.DocumentCount, &src.SkippedCount, &src.Checkpoint, &src.Description, &optionsJSON); err != nil {
			return nil, err
		}
		if lastSync.Valid {
			t, _ := time.Parse(time.RFC3339Nano, lastSync.String)
			src.LastSyncAt = &t
		}
		_ = json.Unmarshal([]byte(optionsJSON), &src.Options)
		out = append(out, src)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) LoadSource(ctx context.Context, id string) (domain.Source, error) {
	var src domain.Source
	var lastSync sql.NullString
	var optionsJSON string
	err := s.db.QueryRowContext(ctx, `select id, kind, location, dataset_id, dataset_name, status, last_sync_at, last_error, document_count, skipped_count, checkpoint, description, options_json from sources where id=?`, id).
		Scan(&src.ID, &src.Kind, &src.Location, &src.DatasetID, &src.DatasetName, &src.Status, &lastSync, &src.LastError, &src.DocumentCount, &src.SkippedCount, &src.Checkpoint, &src.Description, &optionsJSON)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return src, ErrNotFound
		}
		return src, err
	}
	if lastSync.Valid {
		t, _ := time.Parse(time.RFC3339Nano, lastSync.String)
		src.LastSyncAt = &t
	}
	_ = json.Unmarshal([]byte(optionsJSON), &src.Options)
	return src, nil
}

func (s *SQLiteStore) SaveSession(ctx context.Context, sess domain.Session) error {
	payload, _ := json.Marshal(sess)
	_, err := s.db.ExecContext(ctx, `insert into sessions(id,payload_json,updated_at) values(?,?,?)
		on conflict(id) do update set payload_json=excluded.payload_json, updated_at=excluded.updated_at`,
		sess.ID, string(payload), sess.UpdatedAt.Format(time.RFC3339Nano))
	return err
}

func (s *SQLiteStore) LoadSession(ctx context.Context, id string) (domain.Session, error) {
	var payload string
	var sess domain.Session
	err := s.db.QueryRowContext(ctx, `select payload_json from sessions where id=?`, id).Scan(&payload)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return sess, ErrNotFound
		}
		return sess, err
	}
	if err := json.Unmarshal([]byte(payload), &sess); err != nil {
		return sess, err
	}
	return sess, nil
}

func (s *SQLiteStore) UpsertAPIKey(ctx context.Context, name, hash string, isAdmin bool) error {
	_, err := s.db.ExecContext(ctx, `insert into api_keys(name,hash,is_admin,created_at) values(?,?,?,?)`,
		name, hash, boolToInt(isAdmin), time.Now().UTC().Format(time.RFC3339Nano))
	return err
}

func (s *SQLiteStore) LookupAPIKey(ctx context.Context, name string) (hash string, isAdmin bool, err error) {
	var admin int
	err = s.db.QueryRowContext(ctx, `select hash, is_admin from api_keys where name=? order by id desc limit 1`, name).Scan(&hash, &admin)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", false, ErrNotFound
		}
		return "", false, err
	}
	return hash, admin == 1, nil
}

func (s *SQLiteStore) SaveCheckpoint(ctx context.Context, sourceID string, payload []byte) error {
	_, err := s.db.ExecContext(ctx, `insert into checkpoints(source_id,payload,updated_at) values(?,?,?)
		on conflict(source_id) do update set payload=excluded.payload, updated_at=excluded.updated_at`,
		sourceID, payload, time.Now().UTC().Format(time.RFC3339Nano))
	return err
}

func (s *SQLiteStore) LoadCheckpoint(ctx context.Context, sourceID string) ([]byte, error) {
	var payload []byte
	err := s.db.QueryRowContext(ctx, `select payload from checkpoints where source_id=?`, sourceID).Scan(&payload)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, err
	}
	return payload, nil
}

func (s *SQLiteStore) Audit(ctx context.Context, action, subject string, payload any) error {
	body, _ := json.Marshal(payload)
	_, err := s.db.ExecContext(ctx, `insert into audits(action,subject,payload_json,created_at) values(?,?,?,?)`,
		action, subject, string(body), time.Now().UTC().Format(time.RFC3339Nano))
	return err
}

func (s *SQLiteStore) Ping(ctx context.Context) error {
	return s.db.PingContext(ctx)
}

func boolToInt(v bool) int {
	if v {
		return 1
	}
	return 0
}

var ErrNotFound = fmt.Errorf("not found")

func isDuplicateColumn(err error) bool {
	return strings.Contains(strings.ToLower(err.Error()), "duplicate column")
}
