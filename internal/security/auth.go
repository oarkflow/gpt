package security

import (
	"context"
	"crypto/subtle"
	"encoding/base64"
	"errors"
	"strings"

	"golang.org/x/crypto/argon2"

	"github.com/oarkflow/gpt/internal/config"
	"github.com/oarkflow/gpt/internal/storage"
)

type AuthStore struct {
	meta *storage.SQLiteStore
}

func NewAuthStore(meta *storage.SQLiteStore, cfg config.SecurityConfig) (*AuthStore, error) {
	store := &AuthStore{meta: meta}
	ctx := context.Background()
	if cfg.BootstrapAPIKey != "" {
		if err := store.EnsureKey(ctx, "default", cfg.BootstrapAPIKey, false); err != nil {
			return nil, err
		}
	}
	if cfg.AdminAPIKey != "" {
		if err := store.EnsureKey(ctx, "admin", cfg.AdminAPIKey, true); err != nil {
			return nil, err
		}
	}
	return store, nil
}

func (a *AuthStore) EnsureKey(ctx context.Context, name, key string, isAdmin bool) error {
	hash, _, err := a.meta.LookupAPIKey(ctx, name)
	if err == nil && hash != "" {
		return nil
	}
	return a.meta.UpsertAPIKey(ctx, name, hashKey(key), isAdmin)
}

func (a *AuthStore) AuthorizeHeader(ctx context.Context, auth string) (name string, isAdmin bool, err error) {
	auth = strings.TrimSpace(auth)
	if auth == "" {
		return "", false, errors.New("missing authorization")
	}
	key := strings.TrimSpace(strings.TrimPrefix(auth, "Bearer"))
	if key == "" {
		return "", false, errors.New("missing bearer token")
	}
	for _, name := range []string{"admin", "default"} {
		hash, admin, lookupErr := a.meta.LookupAPIKey(ctx, name)
		if lookupErr != nil {
			continue
		}
		if subtle.ConstantTimeCompare([]byte(hash), []byte(hashKey(key))) == 1 {
			return name, admin, nil
		}
	}
	return "", false, errors.New("invalid api key")
}

func hashKey(key string) string {
	sum := argon2.IDKey([]byte(key), []byte("oarkflow-gpt"), 1, 64*1024, 2, 32)
	return base64.RawStdEncoding.EncodeToString(sum)
}
