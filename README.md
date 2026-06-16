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
```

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
  tools.py       Tool registry and built-in tools
tests/
  test_harness.py
benchmarks/
  builtin_cases.json
```

## Acceptance Checks

```powershell
py -m unittest discover -v
py -m pico_harness bench
```

