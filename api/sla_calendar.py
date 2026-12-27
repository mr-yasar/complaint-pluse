"""v5.0 SaaS — Pure-Python Timezone-Aware Business-Hours & Holiday SLA Engine.

Uses stdlib zoneinfo.ZoneInfo (default Asia/Kolkata). Handles overnight, weekend,
DST, and multi-day holiday spans deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class BusinessCalendar:
    timezone_name: str = "Asia/Kolkata"
    work_days: frozenset[int] = frozenset({0, 1, 2, 3, 4})  # Mon=0 .. Fri=4
    start_hhmm: str = "09:00"
    end_hhmm: str = "18:00"
    holidays: frozenset[str] = field(default_factory=frozenset)  # YYYY-MM-DD in local tz

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    def _parse_hhmm(self, val: str) -> time:
        hh, mm = str(val).strip().split(":", 1)
        return time(hour=int(hh), minute=int(mm))

    @property
    def start_time(self) -> time:
        return self._parse_hhmm(self.start_hhmm)

    @property
    def end_time(self) -> time:
        return self._parse_hhmm(self.end_hhmm)

    def is_working_day(self, local_dt: datetime) -> bool:
        if local_dt.weekday() not in self.work_days:
            return False
        if local_dt.strftime("%Y-%m-%d") in self.holidays:
            return False
        return True


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _advance_to_next_business_start(local_dt: datetime, cal: BusinessCalendar) -> datetime:
    tz = cal.tz
    st = cal.start_time
    en = cal.end_time
    cur = local_dt.astimezone(tz)
    for _ in range(3660):
        day_start = datetime.combine(cur.date(), st, tzinfo=tz)
        day_end = datetime.combine(cur.date(), en, tzinfo=tz)
        if cal.is_working_day(cur):
            if cur < day_start:
                return day_start
            if cur < day_end:
                return cur
        # Move to start of next calendar day
        next_date = cur.date() + timedelta(days=1)
        cur = datetime.combine(next_date, st, tzinfo=tz)
    return cur


def add_business_minutes(
    start_utc: datetime,
    sla_minutes: int | float,
    calendar: BusinessCalendar | None = None,
) -> datetime:
    """Return exact UTC deadline after adding `sla_minutes` of working time."""
    cal = calendar or BusinessCalendar()
    tz = cal.tz
    remaining = max(0.0, float(sla_minutes))
    cur = _advance_to_next_business_start(_ensure_utc(start_utc).astimezone(tz), cal)
    if remaining == 0.0:
        return cur.astimezone(timezone.utc)

    en = cal.end_time
    for _ in range(3660):
        cur = _advance_to_next_business_start(cur, cal)
        day_end = datetime.combine(cur.date(), en, tzinfo=tz)
        avail_min = max(0.0, (day_end.astimezone(timezone.utc) - cur.astimezone(timezone.utc)).total_seconds() / 60.0)
        if remaining <= avail_min + 1e-9:
            return (cur.astimezone(timezone.utc) + timedelta(minutes=remaining))
        remaining -= avail_min
        next_date = cur.date() + timedelta(days=1)
        cur = datetime.combine(next_date, cal.start_time, tzinfo=tz)
    return cur.astimezone(timezone.utc)


def elapsed_business_minutes(
    start_utc: datetime,
    now_utc: datetime,
    calendar: BusinessCalendar | None = None,
) -> float:
    """Return exact working minutes elapsed between start_utc and now_utc (DST-safe)."""
    cal = calendar or BusinessCalendar()
    s_utc = _ensure_utc(start_utc)
    n_utc = _ensure_utc(now_utc)
    if n_utc <= s_utc:
        return 0.0

    tz = cal.tz
    st = cal.start_time
    en = cal.end_time
    cur_date = s_utc.astimezone(tz).date()
    end_date = n_utc.astimezone(tz).date()
    total_min = 0.0

    while cur_date <= end_date:
        day_marker = datetime.combine(cur_date, st, tzinfo=tz)
        if cal.is_working_day(day_marker):
            d_start = day_marker.astimezone(timezone.utc)
            d_end = datetime.combine(cur_date, en, tzinfo=tz).astimezone(timezone.utc)
            lo = max(d_start, s_utc)
            hi = min(d_end, n_utc)
            if hi > lo:
                total_min += (hi - lo).total_seconds() / 60.0
        cur_date += timedelta(days=1)

    return round(total_min, 3)
