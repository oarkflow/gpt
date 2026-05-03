package storage

import (
	"compress/gzip"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/oarkflow/gpt/internal/domain"
)

type DocumentStore struct {
	root string
}

func NewDocumentStore(root string) (*DocumentStore, error) {
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}
	return &DocumentStore{root: root}, nil
}

func (s *DocumentStore) Save(doc domain.Document) error {
	path := filepath.Join(s.root, doc.ID+".json.gz")
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	zw := gzip.NewWriter(f)
	defer zw.Close()
	return json.NewEncoder(zw).Encode(doc)
}

func (s *DocumentStore) Load(id string) (domain.Document, error) {
	var doc domain.Document
	path := filepath.Join(s.root, id+".json.gz")
	f, err := os.Open(path)
	if err != nil {
		return doc, err
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		return doc, err
	}
	defer zr.Close()
	err = json.NewDecoder(zr).Decode(&doc)
	return doc, err
}

func (s *DocumentStore) ListLatest() ([]domain.Document, error) {
	entries, err := os.ReadDir(s.root)
	if err != nil {
		return nil, err
	}
	latest := map[string]domain.Document{}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json.gz") {
			continue
		}
		id := strings.TrimSuffix(entry.Name(), ".json.gz")
		doc, err := s.Load(id)
		if err != nil {
			return nil, err
		}
		key := doc.SourceID + "\x00" + doc.URI
		if key == "\x00" {
			key = doc.ID
		}
		prior, ok := latest[key]
		if !ok || doc.UpdatedAt.After(prior.UpdatedAt) || (doc.UpdatedAt.Equal(prior.UpdatedAt) && doc.CreatedAt.After(prior.CreatedAt)) {
			latest[key] = doc
		}
	}
	docs := make([]domain.Document, 0, len(latest))
	for _, doc := range latest {
		docs = append(docs, doc)
	}
	sort.Slice(docs, func(i, j int) bool {
		if docs[i].SourceID == docs[j].SourceID {
			return docs[i].URI < docs[j].URI
		}
		return docs[i].SourceID < docs[j].SourceID
	})
	return docs, nil
}
