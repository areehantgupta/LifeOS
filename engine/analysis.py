"""
glue between the policy/simulation code and the commands. roughly one function
per command:

  next N       next_up()
  risk         forecast()
  bottlenecks  bottlenecks()
  contention   contention()
  plan         plan()
  whatif       whatif()
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from . import graph
from .policies import DynamicPolicy, Policy, Ranked, SimState, beliefs
from .problem import Problem, problem_from_store
from .simulation import draw, monte_carlo, run_once


def initial_state(prob):
    return SimState(np.zeros(prob.n, dtype=bool), 0.0, 0.0)


def ready_now(prob):
    return np.where(prob.ready_mask(np.zeros(prob.n, dtype=bool)))[0]


def ranking(prob):
    pol = DynamicPolicy()
    pol.reset(prob)
    st = initial_state(prob)
    ranked = pol.rank(ready_now(prob), st, explain=True)
    return pol, ranked, pol.analyse(st)


def _own_deadline(prob, i):
    # task i has a deadline of its own that's EARLIER than its project's.
    # same or later = the project deadline covers it already (else every task in a
    # project shows up twice in risk)
    if not np.isfinite(prob.deadline_sec[i]):
        return False
    pd = prob.project_deadline_sec[prob.project[i]] if prob.project[i] >= 0 else np.inf
    return prob.deadline_sec[i] < pd


def _dt(prob, secs):
    return prob.timeline.to_datetime(secs)


@dataclass
class Suggestion:
    task: int
    p50: float
    p80: float
    fits: str      # yes = fits at P80, likely = only at P50, no
    mode: str
    reason: str


def knapsack(weights, utils, capacity):
    # plain 0/1 knapsack. tbl[i, w] = best utility from the first i items in w units of room.
    # units are 5 min chunks so the table is tiny
    n = len(weights)
    tbl = np.zeros((n + 1, capacity + 1))
    for i in range(1, n + 1):
        w, u = weights[i - 1], utils[i - 1]
        tbl[i] = tbl[i - 1]
        if w <= capacity:
            # skip-or-take for every w at once
            tbl[i, w:] = np.maximum(tbl[i - 1, w:], tbl[i - 1, :capacity + 1 - w] + u)
    # walk back to see what got taken
    picked = []
    room = capacity
    for i in range(n, 0, -1):
        if tbl[i, room] != tbl[i - 1, room]:
            picked.append(i - 1)
            room -= weights[i - 1]
    return picked[::-1]


def next_up(prob, minutes):
    pol, ranked, a = ranking(prob)
    p50, p80 = a["p_mid"], a["p_q"]
    sugg = []
    for r in ranked:
        t = r.task
        if p80[t] <= minutes:
            fits = "yes"
        elif p50[t] <= minutes:
            fits = "likely"
        else:
            fits = "no"
        sugg.append(Suggestion(t, p50[t], p80[t], fits, r.mode, r.reason))

    top = sugg[0]
    # protect mode = a deadline's in danger -> do the top one even if it won't finish in the slot
    if top.mode != "protect":
        fitting = [s for s in sugg if s.fits != "no"]
        if fitting:
            top = fitting[0]

    # "or fill the slot": knapsack over things that fit at P80
    unit = 5
    cands = [(s, r) for s, r in zip(sugg, ranked) if s.fits == "yes"]
    w = [max(1, int(np.ceil(s.p80 / unit))) for s, _ in cands]
    u = [r.score * s.p50 * (2.0 if r.mode == "protect" else 1.0) for s, r in cands]  # protect counts double
    bundle = [cands[k][0] for k in knapsack(w, u, int(minutes // unit))]
    return dict(top=top, ranked=sugg, bundle=bundle, mode=ranked[0].mode, analysis=a)


# ----------- risk / forecasting

@dataclass
class Commitment:
    # a project with a deadline, or a task whose own deadline is earlier than its project's
    label: str
    deadline: datetime
    p_on_time: float
    finish: tuple[datetime, datetime, datetime]   # P50 P80 P95
    project: int | None = None
    task: int | None = None


@dataclass
class Forecast:
    commitments: list[Commitment]
    p_all: float
    expected_missed: float
    start_options: list = field(default_factory=list)   # (task, P(all on time), E[missed])
    result: object = None


def commitments_of(prob, res):
    out = []
    for p, name in enumerate(prob.project_names):
        if np.isfinite(prob.project_deadline_sec[p]):
            q = np.percentile(res.project_finish_sec[:, p], [50, 80, 95])
            out.append(Commitment(name, _dt(prob, prob.project_deadline_sec[p]),
                                  float(res.project_on_time[:, p].mean()),
                                  tuple(_dt(prob, s) for s in q), project=p))
    for i in range(prob.n):
        if _own_deadline(prob, i):
            q = np.percentile(res.finish_sec[:, i], [50, 80, 95])
            out.append(Commitment(prob.labels[i], _dt(prob, prob.deadline_sec[i]),
                                  float(res.task_on_time[:, i].mean()),
                                  tuple(_dt(prob, s) for s in q), task=i))
    return sorted(out, key=lambda c: c.deadline)


def _missed(prob, res):
    # runs x commitments, True = missed. same column order as commitments_of before its sort
    cols = []
    for p in range(len(prob.project_names)):
        if np.isfinite(prob.project_deadline_sec[p]):
            cols.append(~res.project_on_time[:, p])
    for i in range(prob.n):
        if _own_deadline(prob, i):
            cols.append(~res.task_on_time[:, i])
    if not cols:
        return np.zeros((len(res.first_task), 0), dtype=bool)
    return np.column_stack(cols)


class ForcedStart(Policy):
    # do `first` first whatever happens, then act like DynamicPolicy. for "what if I start with X"

    def __init__(self, first):
        self.first = first
        self.inner = DynamicPolicy()
        self.started = False

    def reset(self, prob):
        self.inner.reset(prob)
        self.started = False

    def choose(self, ready, state):
        if not self.started:
            self.started = True
            return self.first
        return self.inner.choose(ready, state)

    def observe(self, i, actual):
        self.inner.observe(i, actual)


def forecast(prob, runs=1000, seed=7, compare_starts=5):
    scen = draw(prob, runs, seed)
    res = monte_carlo(prob, DynamicPolicy, scenarios=scen)
    missed = _missed(prob, res)
    # print('forecast', runs, missed.shape, (~missed.any(axis=1)).mean())
    fc = Forecast(commitments_of(prob, res), float((~missed.any(axis=1)).mean()),
                  float(missed.sum(axis=1).mean()), result=res)
    if not compare_starts or not missed.shape[1]:
        return fc
    # same futures for every candidate first move so the comparison is about the
    # choice, not luck. a quarter of the runs (min 200) is enough to rank them
    k = max(200, runs // 4)
    sub = (scen[0][:k], scen[1][:k])
    _, ranked, _ = ranking(prob)
    for r in ranked[:compare_starts]:
        alt = monte_carlo(prob, lambda t=r.task: ForcedStart(t), scenarios=sub)
        m = _missed(prob, alt)
        fc.start_options.append((r.task, float((~m.any(axis=1)).mean()), float(m.sum(axis=1).mean())))
    return fc


@dataclass
class TaskBottleneck:
    task: int
    ready: bool
    unlocks: int
    blocked_value: float
    slack_hours: float
    betweenness: float
    on_critical_chain: bool
    score: float


@dataclass
class ProjectBottleneck:
    project: int
    remaining_p50: float
    remaining_p80: float
    capacity: float            # believed minutes before the deadline, inf if none
    chain: float               # longest dependency chain (P50 minutes)
    blocks_other_value: float  # value in other projects waiting on this one
    blocked_by: list           # other projects' tasks this one waits for
    p_on_time: float | None
    trend: float | None        # change in P(on time) since the last snapshot


def bottlenecks(prob, fc=None, previous=None):
    _, _, a = ranking(prob)
    p50, p80 = a["p_mid"], a["p_q"]
    ready = prob.ready_mask(np.zeros(prob.n, dtype=bool))
    bc = graph.betweenness(prob.preds, prob.n)
    _, chain = graph.longest_path(prob.preds, p50, prob.order)
    slack_h = a["task_slack"] / 60

    tasks = []
    for i in range(prob.n):
        down = prob.desc[i]
        bv = float(prob.value[down].sum())
        # urgency = 1 with no buffer, ~0.37 with 6h of buffer, -> 0 after that
        urg = np.exp(-max(slack_h[i], 0) / 6.0) if np.isfinite(slack_h[i]) else 0.0
        score = (prob.value[i] + bv) * (0.5 + urg) * (1 + bc[i])
        tasks.append(TaskBottleneck(i, bool(ready[i]), int(down.sum()), bv, float(slack_h[i]),
                                    float(bc[i]), i in chain, float(score)))
    tasks.sort(key=lambda t: -t.score)

    believed = prob.timeline.believed()
    p_by_proj = {}
    if fc:
        p_by_proj = {c.project: c.p_on_time for c in fc.commitments if c.project is not None}
    projects = []
    for p, name in enumerate(prob.project_names):
        mine = prob.project == p
        needs = prob.anc[mine].any(axis=0)          # everything it needs, other projects included
        foreign = needs & ~mine
        length, _ = graph.longest_path(prob.preds, p50, prob.order, needs)
        waiting = prob.desc[mine].any(axis=0) & ~mine
        d = prob.project_deadline_sec[p]
        cap = float(np.interp(d, prob.timeline.xs, believed)) if np.isfinite(d) else np.inf
        pid = prob.project_ids[p] if prob.project_ids else p
        trend = None
        if previous and pid in previous and p in p_by_proj:
            trend = p_by_proj[p] - previous[pid][1]
        projects.append(ProjectBottleneck(
            p, float(p50[needs].sum()), float(p80[needs].sum()), cap, length,
            float(prob.value[waiting].sum()),
            [prob.labels[j] for j in np.where(foreign)[0]], p_by_proj.get(p), trend))
    return tasks, projects


# contention

@dataclass
class Window:
    label: str
    deadline: datetime
    capacity: float          # believed minutes from now to the deadline
    own: float               # P80 work this needs on its own
    cumulative: float        # P80 work of this + everything due before it (shared work once)
    members: np.ndarray      # bool mask of tasks it needs


def contention(prob):
    p80 = beliefs(prob, 0.8)
    believed = prob.timeline.believed()
    comms = []    # (name, deadline, tasks needed, owner project)
    for p, name in enumerate(prob.project_names):
        if np.isfinite(prob.project_deadline_sec[p]):
            comms.append((name, prob.project_deadline_sec[p], prob.anc[prob.project == p].any(axis=0), p))
    for i in range(prob.n):
        if _own_deadline(prob, i):
            comms.append((prob.labels[i], prob.deadline_sec[i], prob.anc[i].copy(), prob.project[i]))
    comms.sort(key=lambda c: c[1])

    windows, owners = [], []
    acc = np.zeros(prob.n, dtype=bool)
    for name, d, need, owner in comms:
        owners.append(owner)
        acc = acc | need
        cap = float(np.interp(d, prob.timeline.xs, believed))
        windows.append(Window(name, _dt(prob, d), cap, float(p80[need].sum()), float(p80[acc].sum()), need))

    # pairs that each fit alone but not together = fighting over the same hours
    conflicts = []
    for x in range(len(windows)):
        for y in range(x + 1, len(windows)):
            A, B = windows[x], windows[y]
            joint = float(p80[A.members | B.members].sum())
            if A.own <= A.capacity and B.own <= B.capacity and joint > B.capacity:
                conflicts.append((A.label, B.label, joint, B.capacity))

    # hidden deadlines: a task needed by a commitment in ANOTHER project. its own
    # project might not have a deadline at all but it inherits that one
    hidden = []
    for i in range(prob.n):
        users = sorted({w.label for w, o in zip(windows, owners) if w.members[i] and o != prob.project[i]})
        if users:
            hidden.append((i, users))
    return windows, conflicts, hidden


@dataclass
class Block:
    task: int
    start: datetime
    minutes: float
    finishes: bool


def plan(prob, days=7, policy=None):
    # one deterministic run: median durations, all planned windows. then chop the
    # work-clock result back into calendar blocks
    tl = prob.timeline
    dur = beliefs(prob, 0.5)
    cum = tl.planned
    finish, seq = run_once(prob, policy or DynamicPolicy(), dur, cum)
    starts_c, ends_c = cum[0::2], cum[1::2]
    limit = prob.origin + timedelta(days=days)
    blocks = []
    for i in seq:
        c0, c1 = finish[i] - dur[i], finish[i]
        k = int(np.searchsorted(ends_c, c0, side="right"))
        while k < len(ends_c) and starts_c[k] < c1:    # can spill over several windows
            lo, hi = max(c0, starts_c[k]), min(c1, ends_c[k])
            if hi > lo:
                start = tl.windows[k][0] + timedelta(minutes=lo - starts_c[k])
                if start >= limit:
                    return blocks
                blocks.append(Block(i, start, hi - lo, hi >= c1 - 1e-9))
            k += 1
    return blocks


# what if

@dataclass
class WhatIf:
    before: Forecast
    after: Forecast
    deferred: list
    pulled_in: list
    shortfalls: list     # (commitment, P80 minutes over capacity)
    droppable: list      # (soft task in the window, minutes)
    prob_after: Problem


def whatif(store, now, lose, start=None, days=7, runs=600):
    base = problem_from_store(store, now)
    lossy = problem_from_store(store, now, loss_minutes=lose, loss_from=start or now)
    fb = forecast(base, runs, compare_starts=0)
    fa = forecast(lossy, runs, compare_starts=0)
    plan_after = plan(lossy, days)
    before = {base.labels[b.task] for b in plan(base, days)}
    after = {lossy.labels[b.task] for b in plan_after}
    windows, _, _ = contention(lossy)
    short = [(w.label, w.cumulative - w.capacity) for w in windows if w.cumulative > w.capacity]
    # anything in the new plan that no deadline needs could be dropped
    needed = np.zeros(lossy.n, dtype=bool)
    for w in windows:
        needed |= w.members
    p50 = beliefs(lossy, 0.5)
    drop = {(lossy.labels[b.task], float(p50[b.task])) for b in plan_after if not needed[b.task]}
    drop = sorted(drop, key=lambda x: -x[1])
    return WhatIf(fb, fa, sorted(before - after), sorted(after - before), short, drop, lossy)
