# HW13 — MCP leave management

The two tools are implemented in `server.py`; business rules live in
`leave_service.py`. **The supplied DEMO-12 archive does not contain the employee
dataset or holiday_calendar. Current executions use `data/fixture.json`, explicitly
synthetic data, not official SJSU records.** See [REPORT.md](REPORT.md) for evidence
and remaining assignment gaps.

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/verify.py
```

The last command reports pass/fail for exactly 12 test methods, runs a vulnerable
baseline regression replay, and checks the actual MCP stdio protocol. Nonzero exit
means failure. Evidence is saved under `outputs/`.

```sh
.venv/bin/python server.py
```

This launches a stdio server, not a terminal chatbot. Connect using the generated
`client_config.json` (absolute paths for this machine). Antigravity uses
`~/.gemini/config/mcp_config.json`; Claude Desktop uses
`~/Library/Application Support/Claude/claude_desktop_config.json`. Merge the
`mcpServers` entry with existing entries. Restart/reload the client if necessary.

## Replace the missing source data

Set `LEAVE_DATA` to a JSON file with this shape:

```json
{
  "provenance": "Describe the actual source here",
  "employees": [
    {"id": "E001", "name": "Alice Johnson", "balance": 3, "history": []}
  ],
  "holiday_calendar": {"2026-12-25": "Holiday name from supplied calendar"}
}
```

The example is schema documentation, not a claim about the missing dataset. The
loader copies records into memory once. No application changes the source file;
each server process has its own ledger and restarting resets all bookings. The
fixture tests deliberately use a fixed independent dataset for repeatability.

## Semantics

- Exact full name or ID, ignoring case and surrounding whitespace.
- Each date costs one day. Inclusive ranges include weekends; the assignment
  supplies no weekend, past-date, accrual, or leave-year policy.
- Only dates in the loaded `holiday_calendar` are holidays. No invented official
  calendar or inferred holiday aliases are stored.
- Date formats: ISO `YYYY-MM-DD`, US `MM/DD/YYYY`, full English `Month D, YYYY`.
  Other formats and impossible dates are rejected. The host's English locale is
  assumed for month names.
- Validate the entire request, then commit once. Failures leave state unchanged.
- The lock protects one shared process. This is not a persistent multi-worker
  database, and employee name lookup is not authentication.
- Optional `LEAVE_AUDIT` records calls/results to JSONL for coursework observation;
  it is not database persistence. Only synthetic records were configured for it.

SDK reference: [official Python MCP SDK v1](https://py.sdk.modelcontextprotocol.io/v1/).

## Tested Antigravity connection

Stdio discovery timed out in the desktop client although the protocol smoke test
passed. Local Streamable HTTP successfully exposed both tools:

```sh
LEAVE_TRANSPORT=streamable-http LEAVE_AUDIT="$PWD/outputs/client_audit.jsonl" .venv/bin/python server.py
```

Keep that process running. Merge `client_config_http.json` into Antigravity's MCP
configuration, then use Customizations → Installed → MCP Servers → Restart.
The server binds `127.0.0.1:8765` only. A new server process resets the fixture.
Client query execution is still incomplete; see the report's evidence limitations.
