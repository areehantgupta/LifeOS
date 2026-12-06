"""
Problem = one numeric snapshot of everything still to do.

the db deals in Task/Project objects, the algorithms want arrays, so this turns
the open tasks into indices 0..n-1:

  preds[i]          indices that must finish before i
  anc[i, j]         j needed for i (transitive closure)
  value[i]          what finishing i is worth
  deadline_sec[i]   effective deadline, secs after origin (inf = none)
  durations         DurationModel
  timeline          Timeline

experiment.py builds these from fake data, the cli builds them from sqlite.
everything after this point doesn't care which.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from . import graph
from .availability import Availability, Timeline
from .estimation import Calibration, DurationModel

MAX_HORIZON = 1460   # 4 years. if the work doesn't fit in that, more horizon won't help


@dataclass
class Problem:
    labels: list[str]
    preds: list[list[int]]
    value: np.ndarray
    deadline_sec: np.ndarray
    durations: DurationModel
    timeline: Timeline
    origin: datetime
    project: np.ndarray                 # project index per task, -1 = none
    project_names: list[str]
    project_values: np.ndarray
    project_deadline_sec: np.ndarray
    strict: np.ndarray | None = None    # per task: is its deadline all-or-nothing
    task_ids: list[int] = field(default_factory=list)
    project_ids: list[int] = field(default_factory=list)
    calibration: Calibration | None = None

    def __post_init__(self):
        n = self.n = len(self.labels)
        self.succ = graph.successors(n, self.preds)
        self.order = graph.topo_order(n, self.preds)
        self.anc = graph.closure(n, self.preds, self.order)
        self.desc = self.anc.T & ~np.eye(n, dtype=bool)      # desc[i, j]: j waits on i
        self.indeg = np.array([len(p) for p in self.preds])
        if not self.task_ids:
            self.task_ids = list(range(n))
        if self.strict is None:
            self.strict = np.zeros(n, dtype=bool)

    def ready_mask(self, done):
        # not done yet, and all preds done
        blocked = np.array([any(not done[p] for p in ps) for ps in self.preds], dtype=bool)
        return ~done & ~blocked

    def index_of(self, task_id):
        return self.task_ids.index(task_id)


def problem_from_store(store, now, loss_minutes=0.0, loss_from=None):
    tasks = store.tasks()     # todo only
    if not tasks:
        raise ValueError("No open tasks. Add some with `add`.")
    projects = {p.id: p for p in store.projects()}
    idx = {t.id: i for i, t in enumerate(tasks)}
    used = sorted({t.project_id for t in tasks if t.project_id in projects})
    pidx = {pid: k for k, pid in enumerate(used)}

    # each task gets the posterior of its best-known tag; tasks sharing a posterior
    # are one "group" so they share a bias draw in the simulation
    calib = Calibration(store.history())
    groups, posts, gnames = [], [], {}
    for t in tasks:
        name, post = calib.for_tags(t.tags)
        groups.append(gnames.setdefault(name, len(gnames)))
        posts.append(post)

    durations = DurationModel(
        likely=[t.est_likely for t in tasks],
        low=[t.est_low if t.est_low else np.nan for t in tasks],
        high=[t.est_high if t.est_high else np.nan for t in tasks],
        progress=[t.progress for t in tasks],
        posteriors=posts, groups=groups)

    avail = Availability.from_store(store)
    dls = [t.deadline for t in tasks if t.deadline] + [p.deadline for p in projects.values() if p.deadline]
    last = max(dls, default=now)
    horizon = max(90, (last - now).days + 60)
    p95 = durations.quantile(0.95).sum()
    # horizon has to hold all the work with room to spare, otherwise late tasks
    # fall off the end and show up as "beyond horizon". double until it does
    while True:
        timeline = Timeline(avail, now, horizon, loss_minutes, loss_from)
        if timeline.believed()[-1] >= 2 * p95 or horizon >= MAX_HORIZON:
            break
        horizon *= 2

    proj_dl = np.array([timeline.seconds(projects[pid].deadline) for pid in used])
    eff_dl = []
    for t in tasks:
        own = timeline.seconds(t.deadline)
        proj = proj_dl[pidx[t.project_id]] if t.project_id in pidx else np.inf
        eff_dl.append(min(own, proj))

    # a task's deadline is only "strict" if it's really the project's deadline - a task
    # with its own EARLIER date (e.g. asking for a reference) isn't all-or-nothing
    strict = []
    for t in tasks:
        p = projects.get(t.project_id) if t.project_id in pidx else None
        if p is None:
            strict.append(False)
        elif t.deadline is None or p.deadline is not None and p.deadline <= t.deadline:
            strict.append(bool(p.strict))
        else:
            strict.append(False)

    weight = {pid: projects[pid].value / 5.0 for pid in used}
    return Problem(
        labels=[t.title for t in tasks],
        preds=[[idx[d] for d in t.depends_on if d in idx] for t in tasks],
        value=np.array([t.value * weight.get(t.project_id, 1.0) for t in tasks]),
        deadline_sec=np.array(eff_dl),
        durations=durations, timeline=timeline, origin=now,
        project=np.array([pidx.get(t.project_id, -1) for t in tasks]),
        project_names=[projects[pid].name for pid in used],
        project_values=np.array([projects[pid].value for pid in used]),
        project_deadline_sec=proj_dl,
        strict=np.array(strict),
        task_ids=[t.id for t in tasks], project_ids=used, calibration=calib)


def horizon_end(prob):
    return prob.origin + timedelta(days=prob.timeline.horizon_days)
