# GPT Platform Task List

## Now

- [x] Bootstrap single-binary CLI and server entrypoint.
- [x] Add typed config, logging, auth, metadata storage, document storage, and health endpoints.
- [x] Add vectorless BM25-style retrieval with citations.
- [x] Add OpenAI-compatible, Anthropic, and local-provider abstractions.
- [x] Add file and HTTP ingestion.
- [x] Implement real DBMS ingestion beginning with SQLite.
- [x] Add tests for ingestion and retrieval behavior.
- [x] Add Fiber v3 server core and oarkflow/sse streaming.
- [x] Add bounded inference engine with routing, defaults, context trimming, streaming, and stats.
- [x] Add ingestion vendor catalog endpoint.
- [x] Add PostgreSQL, MySQL, and Redis connector implementations.
- [x] Add API compatibility tests.

## Next

- [x] Implement PostgreSQL connector with configured query/table scan and checkpoint hooks.
- [x] Implement Redis connector with SCAN ingestion and metadata options.
- [x] Add true SSE provider streaming instead of single-chunk streaming.
- [x] Normalize provider-native tool calling into the internal tool registry.
- [x] Add source ACL propagation from config and request auth context.
- [x] Add persisted retrieval/index stats for `/metrics` and admin status.
- [x] Add index segment compaction and WAL replay tests.

## Later

- [ ] Add MySQL, S3-compatible storage, Git, PDF, DOCX, XML, YAML/TOML, Badger, and velocity connectors.
- [ ] Add OCR and vision provider interfaces behind feature flags.
- [ ] Add query rewrite, reranking hooks, and answer faithfulness evaluation.
- [ ] Add richer session memory, summarization, and per-source prompt-injection filtering.
- [ ] Add containerized integration tests for external services.
