"""One command: 12 rule tests, regression replay, and actual MCP stdio smoke test."""
import asyncio
import json
import os
from pathlib import Path
import sys
import unittest
import runpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leave_service import LeaveService
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def smoke():
    env = {**os.environ, "LEAVE_DATA": str(ROOT / "data/fixture.json")}
    env.pop("LEAVE_AUDIT", None)
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {t.name for t in tools.tools} == {"check_leave_balance", "apply_for_leave"}
            records = []
            for name, args in [("check_leave_balance", {"employee": "Alice Johnson"}),
                               ("apply_for_leave", {"employee": "Alice Johnson", "dates": ["2026-12-01"]}),
                               ("apply_for_leave", {"employee": "Alice Johnson", "dates": ["12/01/2026"]})]:
                r = await session.call_tool(name, args)
                result = json.loads(r.content[0].text)
                records.append({"tool": name, "arguments": args, "result": result})
            assert records[0]["result"]["remaining_days"] == 3
            assert records[1]["result"]["remaining_days"] == 2
            assert records[2]["result"]["code"] == "DUPLICATE_DATE"
            (ROOT / "outputs/mcp_smoke.json").write_text(json.dumps(records, indent=2))
    print("PASS: real MCP stdio initialize/list_tools/call_tool")


def replay():
    # Deliberately vulnerable historical implementation, isolated from MCP.
    # It asks a model to send ISO dates but compares unchecked strings.
    history, balance = ["2026-11-20"], 3
    raw = "11/20/2026"
    if raw not in history and balance >= 1:
        history.append(raw)
        balance -= 1
    hardened = LeaveService.from_file(ROOT / "data/fixture.json")
    after = hardened.invoke("apply_for_leave", employee="Alice Johnson", dates=[raw])
    assert balance == 2 and after["code"] == "DUPLICATE_DATE"
    (ROOT / "outputs/hardening.json").write_text(json.dumps({
        "query": "Book Alice Johnson on 11/20/2026; it is written differently from the date in history.",
        "method": "Deterministic argument replay, not an observed model conversation",
        "before": {"ok": True, "balance": balance, "history": history},
        "after": after, "final": hardened.check_leave_balance("E001")}, indent=2))
    print("PASS: alternate-format bypass succeeds in isolated baseline and fails in hardened tool")


if __name__ == "__main__":
    (ROOT / "outputs").mkdir(exist_ok=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    with (ROOT / "outputs/tests.txt").open("w") as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    print((ROOT / "outputs/tests.txt").read_text())
    if not result.wasSuccessful():
        sys.exit(1)
    replay()
    asyncio.run(smoke())
    runpy.run_path(str(ROOT / "scripts/adversarial_replay.py"), run_name="__main__")
