# Beijing Attractions Langx App

This is an isolated LangChain and LangGraph reference implementation. It does
not import the handwritten `rag` package or share its Qdrant data.

## Two entrypoints

The package exposes two orchestration implementations side by side:

```text
src/langx_app/
├── chain.py    # LangChain LCEL: fixed retrieve -> generate pipeline
├── graph.py    # LangGraph: explicit state graph, ready for branches and loops
└── cli.py      # selects --mode chain or --mode graph
```

Both entrypoints reuse the same settings, embeddings, Qdrant collection,
retriever configuration, prompt, chat model, and LangSmith configuration.

The current graph is deliberately minimal:

```text
START -> retrieve -> generate -> END
```

Conditional evidence grading, rewrite retries, and refusal will be added in
later LangGraph lessons.

## Setup

```bash
cd apps/langx_app
uv sync
```

The app reads the repository root `.env` first and can override values with
`apps/langx_app/.env`. The local Qdrant data is stored under
`apps/langx_app/.qdrant/data`.

The persisted collection name (`langchain_attractions_v1`) and the UUID
namespace used for point IDs remain unchanged across the package rename so the
existing local index can be reused without another embedding build.

## Build the local index

Only run this when the source corpus, splitter, embedding model, or collection
needs to be rebuilt:

```bash
cd apps/langx_app
uv run python -m langx_app.build_index
```

This command calls the configured embedding API.

## Run

From the repository root, pass the root `.env` explicitly when LangSmith
tracing is enabled because the LangSmith SDK reads process environment
variables:

```bash
# LangChain LCEL
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" --mode chain

# LangGraph
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" --mode graph
```

The provider settings are also loaded by `pydantic-settings`; `--env-file` is
required so `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` are
visible to the LangSmith SDK.

## Tests

The test suite uses in-memory fake retrievers and chat models and does not call
real model APIs:

```bash
cd apps/langx_app
uv run --frozen python -m unittest discover -s tests -v
```
