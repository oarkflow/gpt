package storage

import (
	"compress/gzip"
	"encoding/json"
	"os"
	"path/filepath"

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
