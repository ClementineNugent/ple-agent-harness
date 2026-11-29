# ple-agent-harness (`ple-minimal-opus`)

An agent harness for the Kaggle competition **Google — Agent Harness on
Physical-Engineering's Last Exam** (PLE), built on the official PLE kit
([google-research/ple](https://github.com/google-research/ple)). It calls the
Google-sponsored `google-cloud/claude-opus-5-5` model, so it needs no API key
at evaluation time.

## How it works

`serve.py` runs a plan–work–verify loop across three specialised agent roles,
each in its own conversation, on a 6-hour task budget:

1. **Planner** (read-only tools, first 10% of the time) inspects the task's
   files and writes a plan: each deliverable with its exact path and format,
   the data and method to use, and how to check it.
2. **Worker** (all tools, until 25% of the time remains) executes the plan,
   computes with code rather than by hand, writes each deliverable exactly
   where and in the format the task asks, and re-opens it to check it. Its
   summary becomes the `final_message`.
3. **Verifier** (read-only tools, fresh conversation) opens every deliverable
   and checks it against the task — path, format, every part asked for, and
   the key numbers recomputed. It replies `PASS` or a numbered list of gaps,
   which go back to the worker for up to two fix rounds while time remains.

### What it adds over the kit's `minimal` / `plan-verify` samples

- **`read_document` tool** (`extract.py`, stdlib only): extracts text from
  PDF, Word (`.docx`), Excel (`.xlsx`), and CAD (`.ifc` / `.step` / `.iges`)
  files, which the plain `read_file` tool cannot make sense of. PDF uses
  `pdftotext` when present, else `pypdf` / `PyPDF2` / `pdfminer`, else a
  built-in best-effort stream reader. DOCX/XLSX are read via `zipfile` + XML.
  STEP / IFC / IGES are ASCII, so the extractor returns an entity-count
  summary plus the file head. It runs from stdin in the task container and
  writes no file there.
- **Domain checklists**: the harness infers the task's domain — mechanical,
  civil, electrical, or structural — from the instruction and hands the
  matching checklist to the planner and the verifier (units, capacities, load
  path, voltage drop, settlement, diaphragm shear, and the other usual
  failure modes). The dev set's 29 tasks split 7 mechanical / 9 civil /
  9 electrical / 4 structural; on their titles the detector matches 27/29
  exactly and falls back to a general checklist for the other two.
- **`mcp_call` tool**: calls the task's MCP servers (project applications
  such as documents, spreadsheets, and CAD) through `taskbridge.MCPClient`.
  It is offered to the worker only, and only when the task actually has MCP
  servers, so `kit check` no longer warns about the missing `mcp` stage.

The loop keeps the `minimal` / `plan-verify` behaviour otherwise: Claude
prompt caching, retries with backoff on transient API failures, context-full
trimming of old tool results, a wrap-up call 4 minutes before the deadline,
and usage reporting after each model call.

| File | Purpose |
|---|---|
| `serve.py` | Agent loop, roles, tools, domain checklists |
| `extract.py` | Stdlib document reader used by `read_document` |
| `taskbridge.py` | Serve protocol implementation (from the PLE kit) |
| `requirements.txt` | Pinned `openai` and `websockets` dependencies |
| `submission.yaml` | Model declaration, build command, server startup |

## Checking and running it

From the root of a clone of the PLE kit, with Docker and a model proxy
available:

```bash
uv run python -m kit validate ../ple-agent-harness   # submission.yaml only
uv run python -m kit check ../ple-agent-harness      # build + smoke + mcp + cancel
uv run python eval/run.py ../ple-agent-harness        # full 29-task dev set -> artifacts/
```

`artifacts/` (the dev-set output) is committed into this repository alongside
the harness when a run finishes, as the competition's entry format requires.

## Provenance and license

`serve.py` and `taskbridge.py` are derived from the PLE kit's samples
(Copyright 2026 Google LLC, Apache License 2.0). The additions in this
repository — the document reader, the domain checklists, and the MCP tool —
are MIT licensed; see `LICENSE`.
