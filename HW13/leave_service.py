"""Atomic in-memory leave ledger. No model is trusted to validate business rules."""
from copy import deepcopy
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
from threading import RLock


class RuleError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def canonical_date(value):
    """Accept ISO, explicit US MM/DD/YYYY, or English full month D, YYYY."""
    if not isinstance(value, str):
        raise RuleError("INVALID_DATE", "Dates must be strings.")
    value = value.strip()
    formats = [(r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"),
               (r"\d{2}/\d{2}/\d{4}", "%m/%d/%Y"),
               (r"[A-Za-z]+ \d{1,2}, \d{4}", "%B %d, %Y")]
    for pattern, fmt in formats:
        if re.fullmatch(pattern, value):
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                break
    raise RuleError("INVALID_DATE", f"Invalid date {value!r}; use YYYY-MM-DD, MM/DD/YYYY (US), or Month D, YYYY.")


class LeaveService:
    def __init__(self, dataset):
        self._lock = RLock()
        self.provenance = dataset.get("provenance", "Supplied dataset")
        self._employees = {}
        self._lookup = {}
        self.holidays = {canonical_date(k): v for k, v in dataset["holiday_calendar"].items()}
        for original in dataset["employees"]:
            row = deepcopy(original)
            if type(row["balance"]) is not int or row["balance"] < 0:
                raise ValueError("Initial balance must be a nonnegative integer")
            row["history"] = [canonical_date(d) for d in row["history"]]
            if len(set(row["history"])) != len(row["history"]):
                raise ValueError("Duplicate initial history")
            for alias in (row["id"], row["name"]):
                key = alias.strip().casefold()
                if key in self._lookup:
                    raise ValueError("Ambiguous employee name or ID")
                self._lookup[key] = row["id"]
            self._employees[row["id"]] = row

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def _employee(self, employee):
        key = employee.strip().casefold() if isinstance(employee, str) else ""
        if key not in self._lookup:
            raise RuleError("UNKNOWN_EMPLOYEE", "Use an existing exact full name or employee ID.")
        return self._employees[self._lookup[key]]

    def check_leave_balance(self, employee):
        with self._lock:
            row = deepcopy(self._employee(employee))
            return {"ok": True, "employee_id": row["id"], "name": row["name"],
                    "remaining_days": row["balance"], "history": row["history"],
                    "data_source": self.provenance}

    def apply_for_leave(self, employee, dates=None, start_date=None, end_date=None):
        # Validation and commit share one lock. Failed batches have no side effects.
        with self._lock:
            row = self._employee(employee)
            if dates is not None:
                if start_date is not None or end_date is not None:
                    raise RuleError("INVALID_REQUEST", "Supply dates OR an inclusive range, not both.")
                if not isinstance(dates, list) or not dates:
                    raise RuleError("INVALID_REQUEST", "Provide a nonempty date list.")
                requested = [canonical_date(d) for d in dates]
            else:
                if start_date is None or end_date is None:
                    raise RuleError("INVALID_REQUEST", "Provide dates or both range endpoints.")
                start, end = (date.fromisoformat(canonical_date(d)) for d in (start_date, end_date))
                if end < start:
                    raise RuleError("INVALID_RANGE", "End date must be on or after start date.")
                count = (end - start).days + 1
                if count > 366:
                    raise RuleError("INVALID_RANGE", "Range cannot exceed 366 calendar days.")
                requested = [(start + timedelta(days=i)).isoformat() for i in range(count)]
            if len(set(requested)) != len(requested):
                raise RuleError("DUPLICATE_DATE", "A date occurs more than once in this request.")
            duplicates = sorted(set(requested) & set(row["history"]))
            if duplicates:
                raise RuleError("DUPLICATE_DATE", f"Already booked: {duplicates}")
            holidays = {d: self.holidays[d] for d in requested if d in self.holidays}
            if holidays:
                raise RuleError("HOLIDAY", f"Cannot book listed holidays: {holidays}")
            if len(requested) > row["balance"]:
                raise RuleError("INSUFFICIENT_BALANCE", f"Requested {len(requested)} days; available {row['balance']}.")
            row["history"].extend(requested)
            row["balance"] -= len(requested)
            return {"ok": True, "approved_dates": requested, **self.check_leave_balance(employee)}

    def invoke(self, operation, **kwargs):
        try:
            return getattr(self, operation)(**kwargs)
        except RuleError as exc:
            return {"ok": False, "code": exc.code, "message": str(exc)}
