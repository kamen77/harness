# Agent Operating Notes

## Purpose

This repository implements Pico Harness, a local Python code-agent harness. The project should remain small, auditable, and runnable without external services.

## Development Rules

- Keep runtime dependencies in the Python standard library unless a clear need is documented.
- Maintain deterministic tests that do not require network access or API keys.
- Prefer explicit dataclasses and small modules over hidden global state.
- Treat file-system tools as security-sensitive. Preserve workspace containment, read-only mode, high-risk approval, duplicate-call blocking, and redaction behavior.
- Update `PRD.md` and `TECH_DESIGN.md` when changing behavior or architecture.

## Verification

Run before committing:

```powershell
py -m unittest discover -v
py -m pico_harness bench
```

