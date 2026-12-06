"""
Policies = "given what's ready right now, which task next?"

a policy only gets what a real person would know: estimates, deadlines, the dep
graph, the clock, and the REAL durations of tasks already finished. never the future.

baselines (= what normal to-do apps do):
  priority   highest value first
  edf        earliest deadline first
  wspt       best value per minute (Smith's rule)
dependency-aware:
  lawler     earliest propagated deadline first (Lawler 1973)
  dynamic    the Life OS one (see DynamicPolicy)
ablations for the experiment:
  dynamic-static, dynamic-notriage, slack-naive
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import graph


def beliefs(prob, q):
    # q-quantile of remaining minutes per task. cached on the problem because every
    # policy instance in every monte carlo run asks for the same thing
    cache = prob.__dict__.setdefault("_quantiles", {})
    if q not in cache:
        cache[q] = prob.durations.quantile(q)
    return cache[q]


@dataclass
class SimState:
    done: np.ndarray    # bool per task
    t_sec: float        # calendar time now (secs after origin)
    clock: float        # work minutes done so far


class Policy:
    name = "base"

    def reset(self, prob):
        self.prob = prob
        self.p50 = beliefs(prob, 0.5)

    def choose(self, ready, state):
        raise NotImplementedError

    def observe(self, i, actual_minutes):
        # called when task i finishes with its true total duration. most policies don't learn
        pass


class PriorityPolicy(Policy):
    name = "priority"

    def choose(self, ready, state):
        # lexsort's LAST key is the primary one -> highest value, ties to shortest
        return int(ready[np.lexsort((self.p50[ready], -self.prob.value[ready]))[0]])


class EDFPolicy(Policy):
    name = "edf"

    def choose(self, ready, state):
        dl = self.prob.deadline_sec[ready]
        return int(ready[np.lexsort((-self.prob.value[ready], dl))[0]])


class WSPTPolicy(Policy):
    name = "wspt"

    def choose(self, ready, state):
        return int(ready[np.argmax(self.prob.value[ready] / self.p50[ready])])


class LawlerPolicy(Policy):
    name = "lawler"

    def reset(self, prob):
        super().reset(prob)
        tl = prob.timeline
        cum = tl.believed()
        dcap = np.where(np.isfinite(prob.deadline_sec), np.interp(prob.deadline_sec, tl.xs, cum), np.inf)
        self.dprime = graph.lawler_deadlines(prob.order, prob.succ, dcap, self.p50)

    def choose(self, ready, state):
        dens = self.prob.value[ready] / self.p50[ready]
        return int(ready[np.lexsort((-dens, self.dprime[ready]))[0]])


@dataclass
class Ranked:
    task: int
    mode: str       # "protect" / "value"
    score: float
    reason: str


class DynamicPolicy(Policy):
    """The Life OS policy. Every single decision it:

    1. re-estimates durations (bias learned from what's finished so far)
    2. propagates deadlines back through the graph (Lawler d')
    3. checks single-worker feasibility: for each deadline D_k the work that MUST be
       done by D_k is everything needed by anything due by D_k (union, so shared
       prerequisites count once).  slack_k = capacity until D_k - that work at P(q)
    4. some slack under margin * capacity -> PROTECT that group, in d' order.
       otherwise VALUE: best value/minute task that won't push any deadline into
       the danger zone (the look-ahead)
    plus triage of deadlines that are already lost (_triage)
    """

    def __init__(self, q=0.8, learn=True, reliability=None, margin=0.15, beta=0.5,
                 prior_strength=3.0, triage=True, name="dynamic"):
        self.q = q
        self.learn = learn
        self.reliability = reliability
        self.triage = triage
        self.margin = margin            # 0.15 isn't tuned, just felt like a sensible buffer. TODO sweep it
        self.beta = beta                # weight on downstream work in the score
        self.prior_strength = prior_strength
        self.name = name

    def reset(self, prob):
        super().reset(prob)
        tl = prob.timeline
        rel = tl.avail.reliability_mean if self.reliability is None else self.reliability
        self.cum = tl.planned * rel
        dl = prob.deadline_sec
        self.has_dl = np.isfinite(dl)
        self.dcap = np.where(self.has_dl, np.interp(dl, tl.xs, self.cum), np.inf)   # deadlines on the work clock
        self.pq_base = beliefs(prob, self.q)
        self.median_full = np.exp(prob.durations.log_median)
        self.log_ratios = []
        self.shift = 1.0

    def observe(self, i, actual_minutes):
        if not self.learn:
            return
        self.log_ratios.append(np.log(actual_minutes / self.median_full[i]))
        # shrink towards 0 (normal-normal): 1 slow task shouldn't move everything.
        # otherwise the very first overrun makes it panic about every deadline
        delta = sum(self.log_ratios) / (len(self.log_ratios) + self.prior_strength)
        self.shift = float(np.exp(delta))

    def analyse(self, state):
        prob = self.prob
        rem = ~state.done
        p_mid = self.p50 * self.shift
        p_q = self.pq_base * self.shift
        bnow = float(np.interp(state.t_sec, prob.timeline.xs, self.cum))
        dprime = graph.lawler_deadlines(prob.order, prob.succ, self.dcap, p_mid)

        if self.triage:
            lost = self._triage(rem, p_mid, bnow)
        else:
            lost = np.zeros(prob.n, dtype=bool)
        a = dict(p_mid=p_mid, p_q=p_q, dprime=dprime, rem=rem, groups=None, lost=lost,
                 task_slack=np.full(prob.n, np.inf), crit=None)
        dl_idx = np.where(rem & self.has_dl & ~lost)[0]
        if len(dl_idx) == 0:
            return a

        order_k = dl_idx[np.argsort(self.dcap[dl_idx], kind="stable")]
        # cumulative OR down the rows: row k = everything needed by deadlines 0..k
        need = np.logical_or.accumulate(prob.anc[order_k], axis=0) & rem
        demand = need @ p_q
        avail = self.dcap[order_k] - bnow
        slack = avail - demand
        # tasks with the same deadline are ONE group. take the last row of each run of
        # ties - it's cumulative so it already includes the others
        dk = self.dcap[order_k]
        last = np.searchsorted(dk, dk, side="right") - 1
        slack = slack[last]
        demand = demand[last]
        avail = avail[last]
        need = need[last]
        danger = self.margin * np.maximum(avail, 0.0)
        at_risk = slack < danger
        needed = need.any(axis=0)
        first = np.argmax(need, axis=0)     # earliest group that needs each task
        a["task_slack"] = np.where(needed, slack[first], np.inf)
        a.update(groups=order_k, need=need, demand=demand, avail=avail, slack=slack,
                 danger=danger, crit=int(np.argmax(at_risk)) if at_risk.any() else None)
        return a

    def _triage(self, rem, p_mid, bnow):
        """which deadlines are already lost?  (Moore-Hodgson style greedy)

        only STRICT deadlines can be given up - an application that closes is worth
        nothing late, coursework handed in late still counts for something.

        walk the deadline groups in order keeping a set. whenever the kept set can't
        fit before the current deadline even with MEDIAN durations, drop the kept one
        with the worst value per minute of work only it needs. dropped deadlines stop
        steering anything, their tasks just compete on value.
        returns bool mask of deadline tasks whose deadline got dropped
        """
        prob = self.prob
        idx = np.where(rem & self.has_dl)[0]
        lost = np.zeros(prob.n, dtype=bool)
        if len(idx) < 2:
            return lost
        dls = np.unique(self.dcap[idx])
        groups = [idx[self.dcap[idx] == d] for d in dls]
        needs = [prob.anc[g].any(axis=0) & rem for g in groups]
        vals = [prob.value[needs[k] & (self.dcap >= dls[k])].sum() for k in range(len(groups))]
        can_drop = [bool(prob.strict[g].all()) for g in groups]

        def ratio(c, kept):
            others = [needs[o] for o in kept if o != c]
            if others:
                mine = needs[c] & ~np.logical_or.reduce(others)
            else:
                mine = needs[c]
            return vals[c] / max(p_mid[mine].sum(), 1.0)

        kept = []
        for k in range(len(groups)):
            kept.append(k)
            while any(can_drop[c] for c in kept):
                union = np.logical_or.reduce([needs[c] for c in kept])
                if p_mid[union].sum() <= dls[k] - bnow:
                    break
                worst = min((c for c in kept if can_drop[c]), key=lambda c: ratio(c, kept))
                kept.remove(worst)
                lost[groups[worst]] = True
        return lost

    def rank(self, ready, state, explain=False):
        a = self.analyse(state)
        prob = self.prob
        p_mid = a["p_mid"]
        rem = a["rem"]
        # score = value density of the "sub-project" a task opens up:
        # itself + beta * everything still waiting on it
        down = prob.desc[ready] & rem
        score = (prob.value[ready] + self.beta * (down @ prob.value)) / \
                (p_mid[ready] + self.beta * (down @ p_mid))

        protect = None
        crit = a["crit"]
        if a["groups"] is not None:
            need, slack, danger = a["need"], a["slack"], a["danger"]
            # look-ahead: doing i (if group k doesn't need it) eats p_q[i] of k's capacity
            m = need[:, ready]
            slack_if = np.where(m, slack[:, None], slack[:, None] - a["p_q"][ready][None, :])
            safe = (slack_if >= danger[:, None]).all(axis=0)
            if crit is None and not safe.any():
                # nothing formally at risk but every option eats a buffer -> protect the tightest one
                crit = int(np.argmin(slack / np.maximum(a["avail"], 1.0)))
            if crit is not None:
                protect = need[crit, ready]
        else:
            safe = np.ones(len(ready), dtype=bool)

        out = []
        if protect is not None and protect.any():
            cand = np.where(protect)[0]
            for j in cand[np.lexsort((-score[cand], a["dprime"][ready][cand]))]:
                why = self._why_protect(int(ready[j]), a, crit) if explain else ""
                out.append(Ranked(int(ready[j]), "protect", float(score[j]), why))
        taken = {r.task for r in out}
        rest = [j for j in np.argsort(-score) if int(ready[j]) not in taken]
        for j in sorted(rest, key=lambda j: (not safe[j], -score[j])):
            why = ""
            if explain:
                why = "best value per minute" if safe[j] else "would eat into a deadline buffer"
                needers = prob.anc[:, ready[j]] & self.has_dl & rem
                if needers.any() and not (needers & ~a["lost"]).any():
                    why = "its deadline looks lost - renegotiate it; now ranked on value only"
            out.append(Ranked(int(ready[j]), "value", float(score[j]), why))
        return out

    def _why_protect(self, i, a, crit):
        # name the earliest commitment that needs task i + the buffer left
        prob = self.prob
        needers = np.where(prob.anc[:, i] & self.has_dl & a["rem"])[0]
        if len(needers):
            j = needers[np.argmin(self.dcap[needers])]
        else:
            j = a["groups"][crit]
        p = prob.project[j]
        whole_project = p >= 0 and prob.deadline_sec[j] >= prob.project_deadline_sec[p]
        label = prob.project_names[p] if whole_project else prob.labels[j]
        return f"needed for '{label}' · buffer {a['slack'][crit] / 60:.1f}h at P{int(self.q * 100)}"

    def choose(self, ready, state):
        return self.rank(ready, state)[0].task


class StaticPlanPolicy(Policy):
    # ablation: make ONE plan at the start with expected durations and follow it no matter what

    def __init__(self, inner_factory=DynamicPolicy, name="dynamic-static"):
        self.inner_factory = inner_factory
        self.name = name

    def reset(self, prob):
        super().reset(prob)
        from .simulation import run_once    # circular otherwise
        _, seq = run_once(prob, self.inner_factory(), self.p50, prob.timeline.believed())
        self.rank_of = np.empty(prob.n, dtype=int)
        self.rank_of[seq] = np.arange(prob.n)

    def choose(self, ready, state):
        return int(ready[np.argmin(self.rank_of[ready])])


POLICIES = {
    "priority": PriorityPolicy,
    "edf": EDFPolicy,
    "wspt": WSPTPolicy,
    "lawler": LawlerPolicy,
    "slack-naive": lambda: DynamicPolicy(q=0.5, learn=False, reliability=1.0, margin=0.0, name="slack-naive"),
    "dynamic-static": StaticPlanPolicy,
    "dynamic-notriage": lambda: DynamicPolicy(triage=False, name="dynamic-notriage"),
    "dynamic": DynamicPolicy,
}
