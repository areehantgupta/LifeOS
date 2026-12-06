"""When can I actually work?

Availability = the human version: weekly windows ("Mon 17:00-19:00, 20:00-21:00"),
per-date overrides, and a reliability number (on average you only really get ~80%
of the time you planned).

Timeline = what the engine uses. Lists every window from now to the horizon and
keeps the CUMULATIVE work minutes at each window edge. That makes it a "work clock":
    capacity(t) = minutes of work possible between now and t
and then the two questions asked millions of times in the simulation are one
numpy call each:
    capacity(t)  -> np.interp(t, xs, cum)
    inverse(c)   -> when will I have done c minutes?  (searchsorted)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import numpy as np

from .timeutil import parse_clock


def parse_windows(text):
    """'17:00-19:00,20:00-21:30' -> [(17:00, 19:00), (20:00, 21:30)]   ('' / 'off' -> [])"""
    text = (text or "").strip().lower()
    if text in ("", "off", "none", "-"):
        return []
    out = []
    for chunk in text.split(","):
        a, _, b = chunk.strip().partition("-")
        start = parse_clock(a)
        end = parse_clock(b)
        if end <= start:
            raise ValueError(f"Window '{chunk}' must end after it starts.")
        out.append((start, end))
    out.sort()
    for (s1, e1), (s2, e2) in zip(out, out[1:]):
        if s2 < e1:
            # NB reports the last chunk, not necessarily the overlapping one. good enough
            raise ValueError(f"Windows overlap: {chunk}")
    return out


@dataclass
class Availability:
    weekly: dict[int, list[tuple[time, time]]]     # 0 = monday
    overrides: dict[date, list[tuple[time, time]]] = field(default_factory=dict)
    reliability_mean: float = 0.8   # share of planned time you really get
    reliability_conc: float = 8.0   # beta concentration, bigger = days are more predictable

    @classmethod
    def from_store(cls, store):
        weekly = {d: parse_windows(w) for d, w in store.weekly().items()}
        overrides = {}
        for d, w in store.overrides().items():
            overrides[date.fromisoformat(d)] = parse_windows(w)
        return cls(weekly, overrides, float(store.setting("reliability_mean")),
                   float(store.setting("reliability_conc")))

    def windows_on(self, d):
        return self.overrides.get(d, self.weekly.get(d.weekday(), []))

    def windows_between(self, start, end):
        out = []
        d = start.date()
        while d <= end.date():
            for a, b in self.windows_on(d):
                ws = max(datetime.combine(d, a), start)
                we = min(datetime.combine(d, b), end)
                if we > ws:
                    out.append((ws, we))
            d += timedelta(days=1)
        return out

    def minutes_between(self, start, end):
        return sum((b - a).total_seconds() / 60 for a, b in self.windows_between(start, end))


class Timeline:
    # work clock over [origin, origin + horizon_days]

    def __init__(self, avail, origin, horizon_days, loss_minutes=0.0, loss_from=None):
        self.avail = avail
        self.origin = origin
        self.horizon_days = horizon_days
        wins = avail.windows_between(origin, origin + timedelta(days=horizon_days))
        if loss_minutes > 0:
            wins = _apply_loss(wins, loss_minutes, loss_from or origin)
        if not wins:
            raise ValueError("No available time in the planning horizon. Set your availability first.")
        self.windows = wins
        starts = np.array([(a - origin).total_seconds() for a, _ in wins])
        ends = np.array([(b - origin).total_seconds() for _, b in wins])
        self.win_minutes = (ends - starts) / 60.0
        # xs = s0, e0, s1, e1, ...  (seconds after origin)
        self.xs = np.empty(2 * len(wins))
        self.xs[0::2] = starts
        self.xs[1::2] = ends
        # which day each window is on - windows on the same day share one reliability draw
        day0 = origin.date()
        self.win_day = np.array([(a.date() - day0).days for a, _ in wins])
        self.planned = self.cumulative(np.ones(len(wins)))

    def cumulative(self, factors):
        # cumulative minutes at every boundary if window w gives factors[w] of its length.
        # works for 1-D (one future) or 2-D (runs x windows), hence the ... indexing
        got = self.win_minutes * factors
        ends = np.cumsum(got, axis=-1)
        out = np.empty(ends.shape[:-1] + (2 * ends.shape[-1],))
        out[..., 1::2] = ends
        out[..., 0::2] = ends - got
        return out

    def believed(self, reliability=None):
        # what a planner expects: planned time * average reliability
        r = self.avail.reliability_mean if reliability is None else reliability
        return self.planned * r

    def sample(self, rng, n_runs):
        # random capacity curves, (n_runs, 2W).
        # reliability is drawn per DAY not per window: when you're ill / have a late
        # practice the whole day goes. per-window draws would make bad days far too rare
        m = self.avail.reliability_mean
        k = self.avail.reliability_conc
        n_days = int(self.win_day.max()) + 1
        per_day = rng.beta(m * k, (1 - m) * k, size=(n_runs, n_days))
        return self.cumulative(per_day[:, self.win_day])

    def at(self, t_sec, cum=None):
        if cum is None:
            cum = self.planned
        return np.interp(t_sec, self.xs, cum)

    def inverse(self, cum, c):
        """earliest time (secs after origin) by which c minutes of work fit. inf past the horizon"""
        c = np.asarray(c, dtype=float)
        idx = np.searchsorted(cum, c, side="left")
        j = np.clip(idx, 1, len(cum) - 1)
        lo_c, hi_c = cum[j - 1], cum[j]
        # gaps between windows have hi_c == lo_c, avoid the divide by zero
        frac = np.where(hi_c > lo_c, (c - lo_c) / np.where(hi_c > lo_c, hi_c - lo_c, 1), 0.0)
        t = self.xs[j - 1] + frac * (self.xs[j] - self.xs[j - 1])
        t = np.where(idx == 0, self.xs[0], t)
        return np.where(idx >= len(cum), np.inf, t)

    def to_datetime(self, t_sec):
        if not np.isfinite(t_sec):
            return datetime.max
        return self.origin + timedelta(seconds=float(t_sec))

    def seconds(self, dt):
        if dt is None:
            return np.inf
        return (dt - self.origin).total_seconds()


def _apply_loss(wins, minutes, start):
    # take `minutes` out of the windows, earliest first, from `start` on (for whatif)
    out = []
    left = minutes
    for a, b in wins:
        if left <= 0 or b <= start:
            out.append((a, b))
            continue
        a2 = max(a, start)
        cut = min((b - a2).total_seconds() / 60, left)
        left -= cut
        if a2 > a:
            out.append((a, a2))
        resume = a2 + timedelta(minutes=cut)
        if b > resume:
            out.append((resume, b))
    return out
