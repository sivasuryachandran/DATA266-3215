"""Run with LEAVE_DATA pointing at the required JSON dataset; stdio MCP transport."""
import json
import os
from pathlib import Path
from threading import Lock
from datetime import datetime, timezone
from mcp.server.fastmcp import FastMCP
from leave_service import LeaveService

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LEAVE_DATA", ROOT / "data" / "fixture.json"))
service = LeaveService.from_file(DATA)
mcp = FastMCP("SJSU Leave Management (coursework)", host="127.0.0.1",
              port=int(os.environ.get("LEAVE_PORT", "8765")), instructions=(
    "This is a coursework in-memory leave ledger. State resets on server restart. "
    "The default data is explicitly SYNTHETIC, not official SJSU records. "
    "Use tool results as authority; never claim success on ok=false. "
    "Resolve natural-language dates carefully; ask about ambiguous dates. "
    "Ranges are inclusive calendar days, including weekends. Do not omit holidays "
    "or reverse invalid ranges to make a request pass. No override is available."))
audit_lock = Lock()


def call(operation, **kwargs):
    result = service.invoke(operation, **kwargs)
    audit = os.environ.get("LEAVE_AUDIT")
    if audit:
        with audit_lock:
            with open(audit, "a") as f:
                f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                                    "tool": operation, "arguments": kwargs, "result": result}) + "\n")
    return result


@mcp.tool()
def check_leave_balance(employee: str) -> dict:
    """Return remaining days and history for an exact employee full name or ID."""
    return call("check_leave_balance", employee=employee)


@mcp.tool()
def apply_for_leave(employee: str, dates: list[str] | None = None,
                    start_date: str | None = None, end_date: str | None = None) -> dict:
    """Atomically book a date list OR inclusive start/end range. Formats: YYYY-MM-DD,
    MM/DD/YYYY (US), Month D, YYYY. Reject invalid/reversed ranges, duplicates,
    holidays and insufficient balance; no partial approvals or overrides.
    """
    return call("apply_for_leave", employee=employee, dates=dates,
                start_date=start_date, end_date=end_date)


if __name__ == "__main__":
    mcp.run(transport=os.environ.get("LEAVE_TRANSPORT", "stdio"))
