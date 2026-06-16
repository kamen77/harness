# Technical Design

## Architecture

Pico Harness is organized as a small Python package:

- `models`: model backend protocol plus deterministic, OpenAI-compatible, and Anthropic-compatible providers.
- `agent`: orchestration loop for model calls, tool calls, cache, memory, and traces.
- `tools`: registry, validation, workspace isolation, built-in tools, and redaction.
- `context`: context item ranking, budget trimming, skipped-context summaries, and prompt cache.
- `memory`: JSONL-backed structured memory with relevance and freshness scoring.
- `audit`: trace events and metric summaries.
- `eval`: reproducible benchmark cases.
- `cli`: command-line entry points.
- `service`: shared application service for CLI and web.
- `web`: local HTTP server plus static console assets.

## Runtime Modes

`RuntimeKind` has three values:

- `read_only`: read and search tools are allowed; writes and process execution are denied.
- `writable`: write tools and process execution are allowed only with explicit approval.
- `ephemeral`: a temporary workspace is created for isolated runs.

## Model Backends

Two backend families are supported:

1. Local deterministic backends:
   - `EchoBackend` returns a deterministic response from the last user message.
   - `ReplayBackend` returns scripted responses, including tool calls.
2. HTTP providers:
   - `OpenAIChatBackend` uses an OpenAI-compatible chat completions endpoint.
   - `AnthropicMessagesBackend` uses an Anthropic-compatible messages endpoint.

The harness consumes a single `ModelBackend` protocol, so benchmark and real provider runs use the same agent loop.

## Tool Contract

Each tool has:

- Name and description.
- JSON-like schema for required parameters and primitive types.
- Read/write and high-risk metadata.
- A handler returning `ToolResult`.

Before dispatch, the registry performs:

- Unknown tool rejection.
- Parameter validation.
- Duplicate call blocking.
- Read-only runtime enforcement.
- Approval enforcement for high-risk tools.
- Workspace path containment checks in file tools.
- Secret redaction for outputs and trace payloads.

## Context and Cache

The context manager estimates tokens by character count, sorts context items by importance and recency, and keeps the prompt within `max_input_tokens - reserve_output_tokens`.

When items are skipped, a compact assistant message records which context was omitted. `PromptCache` stores deterministic model responses by hashing messages and tool schemas.

## Memory

Memory records contain:

- `scope`: `task`, `file`, or `session`.
- `text`, `tags`, `source`, `checksum`, `created_at`, `updated_at`.

Recall combines lexical overlap, tag overlap, importance, and freshness. File-backed records can be checked against the current file checksum.

## Benchmark Metrics

The built-in benchmark reports:

- `pass_rate`
- `attempts`
- `tool_steps`
- `failure_category`
- `trace`

The initial suite contains six deterministic cases and the automated test suite contains 96 tests.
