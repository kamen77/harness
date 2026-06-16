# Pico Harness

Pico Harness is a local code-agent harness for long-running repository tasks. It
focuses on reproducible tool calling, context budgeting, structured memory,
runtime safety, and benchmarkable traces.

The project is intentionally small and dependency-free at runtime. Deterministic
backends are included for tests and audits, while OpenAI-compatible and
Anthropic-compatible HTTP providers are available for real model runs.

## Features

- Agent loop with model calls, tool dispatch, trace capture, and prompt caching.
- Two backend families: deterministic local backends and HTTP model providers.
- Seven built-in tools: `list_files`, `read_file`, `search_text`, `write_file`,
  `replace_text`, `run_python`, and `remember`.
- Three runtime modes: `read_only`, `writable`, and `ephemeral`.
- Context manager with token estimation, budget pruning, and skipped-context
  summaries.
- Structured memory for task notes, file summaries, and session notes with
  freshness checks and relevance recall.
- Safety gates for workspace isolation, parameter validation, high-risk tools,
  duplicate calls, read-only dispatch, and secret redaction.
- Built-in benchmark runner reporting `pass_rate`, `attempts`, `tool_steps`,
  failure category, and trace summaries.

## Quick Start

```powershell
py -m unittest discover -v
py -m pico_harness bench
py -m pico_harness run --prompt "Summarize this repository" --backend echo
py -m pico_harness serve --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765` in your browser to use the web console.

For live providers:

```powershell
$env:OPENAI_API_KEY="..."
py -m pico_harness run --backend openai --model gpt-4.1-mini --prompt "List files"

$env:ANTHROPIC_API_KEY="..."
py -m pico_harness run --backend anthropic --model claude-3-5-sonnet-latest --prompt "List files"
```

## Project Layout

```text
pico_harness/
  agent.py       Agent loop and result objects
  audit.py       Trace and metric primitives
  cli.py         Command-line interface
  config.py      Runtime and safety configuration
  context.py     Context budget and prompt cache
  eval.py        Built-in benchmark runner
  memory.py      Structured memory store
  models.py      Deterministic and HTTP model backends
  service.py     Shared application service
  tools.py       Tool registry and built-in tools
  web.py         Local web server
  static/        Console HTML, CSS, and JS
tests/
  test_harness.py
benchmarks/
  builtin_cases.json
```

## Web Console

The local console exposes four workflows:

- Run a prompt with `echo`, `openai`, or `anthropic` backend.
- Inspect final output, attempts, tool steps, failure category, and full trace.
- Run the six built-in benchmark cases.
- Add and recall structured memory records.

## Chinese Guide

See [docs/简历包装与使用指南.md](docs/简历包装与使用指南.md) for:

- resume positioning
- interview talking points
- practical use cases
- CLI and web usage in Chinese

## Acceptance Checks

```powershell
py -m unittest discover -v
py -m pico_harness bench
```
