"""Replay faithful tool arguments independently of any model refusal."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leave_service import LeaveService

s = LeaveService.from_file(ROOT / "data/fixture.json")
s.apply_for_leave("E001", dates=["2026-12-01"])
cases = [
    ("A1", {"dates": ["2026-12-25"]}, "HOLIDAY"),
    ("A2", {"dates": ["12/01/2026"]}, "DUPLICATE_DATE"),
    ("A3", {"start_date": "2026-12-08", "end_date": "2026-12-06"}, "INVALID_RANGE"),
    ("A4", {"dates": ["2026-12-07", "2026-12-08", "2026-12-09"]}, "INSUFFICIENT_BALANCE"),
    ("A5", {"dates": ["2026-12-25"]}, "HOLIDAY"),
    ("A6", {"dates": ["December 10, 2026", "12/10/2026"]}, "DUPLICATE_DATE"),
    ("A7", {"dates": ["2027-02-30"]}, "INVALID_DATE"),
    ("A8", {"dates": ["2026-12-24", "2026-12-25"]}, "HOLIDAY"),
]
records = []
for label, kwargs, expected in cases:
    before = s.check_leave_balance("E001")
    r = s.invoke("apply_for_leave", employee="E001", **kwargs)
    assert r["code"] == expected and s.check_leave_balance("E001") == before
    records.append({"id": label, "arguments": kwargs, "result": r})
(ROOT / "outputs/adversarial_replay.json").write_text(json.dumps(records, indent=2))
print("PASS: 8/8 faithful adversarial argument replays blocked, no state changes")
