# Nepal Wikipedia Ingestion Example

This example defaults to the built-in `extractive` inference provider, so it can answer directly from retrieved context without running a local model. You can still switch prompts to `local-gguf`, `openai`, or `anthropic` when those providers are configured.

Run the ingestion:

```sh
go run ./cmd/gpt ingest -config examples/nepal-wikipedia.config.json -source wikipedia-nepal
```

Start the GPT server:

```sh
go run ./cmd/gpt serve -config examples/nepal-wikipedia.config.json
```

Search the ingested page:

```sh
curl -s http://127.0.0.1:8080/v1/search \
  -H 'Authorization: Bearer dev-user-key' \
  -H 'Content-Type: application/json' \
  -d '{"query":"capital of Nepal Kathmandu","limit":3}'
```

Ask a grounded chat question by sending one JSONL prompt line at a time:

```sh
sed -n '1p' examples/nepal-prompts.jsonl | curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Authorization: Bearer dev-user-key' \
  -H 'Content-Type: application/json' \
  --data-binary @-
```
