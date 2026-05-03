# Nepal Wikipedia Grounded Response Example

This project can provide source-grounded answers after ingesting `http://en.wikipedia.org/wiki/Nepal`. It should not claim mathematical certainty for arbitrary prompts; instead, the answer should be constrained to retrieved citations.

Example prompt:

```json
{
  "model": "local-gguf",
  "messages": [
    {
      "role": "user",
      "content": "Using only the indexed source context, what is the capital of Nepal? Include a citation."
    }
  ],
  "stream": false
}
```

Expected answer shape:

```text
The capital of Nepal is Kathmandu. Source: wikipedia-nepal.
```

The API response should also include a `citations` array with source id `wikipedia-nepal` and a snippet from the ingested Wikipedia page.
