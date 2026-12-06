"""date + time bits used all over the place.

all datetimes are naive local time - there's only ever one person / one machine
so timezones would just be extra pain. LIFEOS_NOW (or --now) freezes the clock,
which is the only way the tests and the demo stay reproducible.
"""
import os
import re
from datetime import date, datetime, time, timedelta

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
ISO = "%Y-%m-%d %H:%M"   # format used in the db


def now():
    env = os.environ.get("LIFEOS_NOW")
    if env:
        return parse_datetime(env, datetime.now())
    return datetime.now().replace(second=0, microsecond=0)


def parse_datetime(text, ref=None):
    # things people actually type:
    #   2026-12-05 / 2026-12-05 17:00 / 2026-12-05T17:00
    #   today, tomorrow, +3d, +2w, +5h, fri, "fri 18:00"
    # a date on its own = end of that day (23:59), so "due fri" means by friday night
    ref = ref or now()
    s = re.sub(r"^(\d{4}-\d\d-\d\d)t", r"\1 ", text.strip().lower())

    m = re.fullmatch(r"\+(\d+)([hdw])", s)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        if unit == "h":
            return ref + timedelta(hours=n)
        days = n * (7 if unit == "w" else 1)
        return datetime.combine(ref.date() + timedelta(days=days), time(23, 59))

    bits = s.split()
    word = bits[0]
    clock = bits[1] if len(bits) > 1 else None
    if word == "today":
        d = ref.date()
    elif word == "tomorrow":
        d = ref.date() + timedelta(days=1)
    elif word[:3] in WEEKDAYS and not word[0].isdigit():
        # next occurrence of that weekday, today counts
        d = ref.date() + timedelta(days=(WEEKDAYS.index(word[:3]) - ref.weekday()) % 7)
    else:
        try:
            d = date.fromisoformat(word)
        except ValueError as exc:
            raise ValueError(f"Can't understand date '{text}'. Try 2026-12-05, fri, +3d.") from exc
    t = parse_clock(clock) if clock else time(23, 59)
    return datetime.combine(d, t)


def parse_clock(s):
    h, _, m = s.partition(":")
    return time(int(h), int(m or 0))


def fmt_dt(dt, ref=None):
    # ref isn't used any more (used to print "tomorrow" etc), left so old calls don't break
    if dt is None:
        return "-"
    if dt == datetime.max:
        return "beyond horizon"
    out = dt.strftime("%a %d %b")
    if dt.time() != time(23, 59):
        out += dt.strftime(" %H:%M")
    return out


def fmt_minutes(m):
    if m != m or m == float("inf"):   # nan check without importing math
        return "-"
    m = int(round(m))
    if m < 60:
        return f"{m}m"
    h, r = divmod(m, 60)
    if r:
        return f"{h}h{r:02d}"
    return f"{h}h"


def to_iso(dt):
    return dt.strftime(ISO) if dt else None


def from_iso(s):
    return datetime.strptime(s, ISO) if s else None
