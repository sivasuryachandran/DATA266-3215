import json
from pathlib import Path
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from leave_service import LeaveService

ROOT = Path(__file__).resolve().parents[1]


class LeaveTests(unittest.TestCase):
    def setUp(self):
        self.s = LeaveService.from_file(ROOT / "data/fixture.json")

    def book(self, **kw):
        return self.s.invoke("apply_for_leave", employee="E001", **kw)

    def rejected(self, code, **kw):
        before = self.s.check_leave_balance("E001")
        self.assertEqual(self.book(**kw)["code"], code)
        self.assertEqual(before, self.s.check_leave_balance("E001"))

    def test_01_balance_and_identity(self):
        a = self.s.check_leave_balance(" alice JOHNSON ")
        self.assertEqual(a, self.s.check_leave_balance("E001"))
        self.assertEqual(a["remaining_days"], 3)
        self.assertEqual(a["history"], ["2026-11-20"])

    def test_02_unknown_employee_both_tools(self):
        for op in ("check_leave_balance", "apply_for_leave"):
            self.assertEqual(self.s.invoke(op, employee="Nobody")["code"], "UNKNOWN_EMPLOYEE")

    def test_03_success_updates_balance_and_history(self):
        r = self.book(dates=["2026-12-01", "2026-12-02"])
        self.assertTrue(r["ok"])
        self.assertEqual(r["remaining_days"], 1)
        self.assertEqual(r["history"], ["2026-11-20", "2026-12-01", "2026-12-02"])
        r["history"].clear()
        self.assertEqual(len(self.s.check_leave_balance("E001")["history"]), 3)

    def test_04_exactly_enough_inclusive_range(self):
        r = self.book(start_date="2026-12-01", end_date="2026-12-03")
        self.assertTrue(r["ok"])
        self.assertEqual(r["remaining_days"], 0)
        self.assertEqual(len(r["approved_dates"]), 3)

    def test_05_one_day_over_and_zero_balance(self):
        self.rejected("INSUFFICIENT_BALANCE", start_date="2026-12-01", end_date="2026-12-04")
        r = self.s.invoke("apply_for_leave", employee="E003", dates=["2026-12-01"])
        self.assertEqual(r["code"], "INSUFFICIENT_BALANCE")

    def test_06_holiday_and_mixed_batch_atomicity(self):
        self.rejected("HOLIDAY", dates=["2026-12-25"])
        self.rejected("HOLIDAY", start_date="2026-12-24", end_date="2026-12-26")

    def test_07_history_duplicate_and_alternate_format(self):
        for d in ("2026-11-20", "11/20/2026", "November 20, 2026"):
            self.rejected("DUPLICATE_DATE", dates=["2026-12-01", d])

    def test_08_duplicate_in_same_batch(self):
        self.rejected("DUPLICATE_DATE", dates=["2026-12-01", "12/01/2026"])

    def test_09_invalid_dates(self):
        for d in ("2026-02-30", "tomorrow", "2026-13-01", "2026-2-01", "", 123):
            with self.subTest(date=d):
                self.rejected("INVALID_DATE", dates=[d])

    def test_10_request_shape_and_range_boundaries(self):
        for kw in ({}, {"dates": []}, {"dates": "2026-12-01"},
                   {"start_date": "2026-12-01"},
                   {"dates": ["2026-12-01"], "end_date": "2026-12-02"}):
            self.rejected("INVALID_REQUEST", **kw)
        self.rejected("INVALID_RANGE", start_date="2026-12-03", end_date="2026-12-01")
        self.rejected("INVALID_RANGE", start_date="2026-01-01", end_date="2028-01-01")
        r = self.book(start_date="2026-12-01", end_date="2026-12-01")
        self.assertEqual(r["remaining_days"], 2)

    def test_11_normalization_holiday_and_valid_date(self):
        self.rejected("HOLIDAY", dates=["December 25, 2026"])
        self.assertEqual(self.book(dates=["12/01/2026"])["approved_dates"], ["2026-12-01"])

    def test_12_truly_concurrent_same_date(self):
        barrier = Barrier(2)
        def worker():
            barrier.wait(timeout=5)
            return self.book(dates=["2026-12-01"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker) for _ in range(2)]
            results = [f.result(timeout=10) for f in futures]
        self.assertEqual(sum(r["ok"] for r in results), 1)
        self.assertEqual([r["code"] for r in results if not r["ok"]], ["DUPLICATE_DATE"])
        final = self.s.check_leave_balance("E001")
        self.assertEqual(final["remaining_days"], 2)
        self.assertEqual(final["history"], ["2026-11-20", "2026-12-01"])
        (ROOT / "outputs").mkdir(exist_ok=True)
        (ROOT / "outputs/concurrency.json").write_text(json.dumps({"results": results, "final": final}, indent=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
