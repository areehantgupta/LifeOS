"""Monte Carlo of me working through the list.

why it's fast enough: one person, one task at a time, never idle while something's
ready, finishes what they start -> a whole run is just an ORDER of tasks. finish
times on the work clock are cumulative sums of durations, and the timeline turns
work-clock minutes into calendar time:

    work clock c  --(timeline.inverse with that run's capacity curve)-->  calendar time

a task is on time if its work-clock finish <= the work that run's capacity curve
allows before its deadline.

each run draws random true durations + a random capacity curve, then lets the
policy pick one task at a time. policy sees time passing and finished tasks'
real durations, never the future.
"""
from dataclasses import dataclass

import numpy as np

from .policies import SimState


def run_once(prob, policy, dur, cum):
    """one future. returns (finish on the work clock per task, order done in)"""
    n = prob.n
    tl = prob.timeline
    done = np.zeros(n, dtype=bool)
    indeg = prob.indeg.copy()
    ready = [i for i in range(n) if indeg[i] == 0]
    state = SimState(done, 0.0, 0.0)
    policy.reset(prob)
    clock = 0.0
    finish = np.empty(n)
    seq = []
    progress = prob.durations.progress
    for _ in range(n):
        state.t_sec = float(tl.inverse(cum, clock))
        state.clock = clock
        i = policy.choose(np.array(ready), state)
        ready.remove(i)
        clock += dur[i]
        finish[i] = clock
        done[i] = True
        seq.append(i)
        for s in prob.succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                ready.append(s)
        # dur is what's LEFT, the policy learns from the whole thing
        policy.observe(i, dur[i] + progress[i])
    return finish, seq


@dataclass
class SimResult:
    finish_clock: np.ndarray        # (runs, n) work minutes
    finish_sec: np.ndarray          # (runs, n) calendar secs after origin, inf = past the horizon
    task_on_time: np.ndarray        # (runs, n) True if on time or no deadline
    project_finish_sec: np.ndarray  # (runs, P)
    project_on_time: np.ndarray     # (runs, P)
    first_task: np.ndarray          # (runs,) what it started with
    durations: np.ndarray           # (runs, n)


def draw(prob, runs, seed):
    # random futures: durations (runs, n) + capacity curves (runs, 2W)
    rng = np.random.default_rng(seed)
    return prob.durations.sample(rng, runs), prob.timeline.sample(rng, runs)


def monte_carlo(prob, policy_factory, runs=1000, seed=0, scenarios=None):
    # pass the same `scenarios` to compare policies fairly = common random numbers,
    # every policy faces exactly the same luck
    if scenarios is not None:
        dur, cums = scenarios
    else:
        dur, cums = draw(prob, runs, seed)
    runs = len(dur)
    tl = prob.timeline
    finish = np.empty((runs, prob.n))
    first = np.empty(runs, dtype=int)
    for r in range(runs):
        finish[r], seq = run_once(prob, policy_factory(), dur[r], cums[r])
        first[r] = seq[0]
    finish_sec = np.vstack([tl.inverse(cums[r], finish[r]) for r in range(runs)])
    has_dl = np.isfinite(prob.deadline_sec)
    dl_cum = np.vstack([np.interp(np.where(has_dl, prob.deadline_sec, 0), tl.xs, cums[r])
                        for r in range(runs)])
    on_time = ~has_dl | (finish <= dl_cum + 1e-6)

    P = len(prob.project_names)
    pf = np.full((runs, P), -np.inf)
    for p in range(P):
        members = prob.project == p
        if members.any():
            pf[:, p] = finish_sec[:, members].max(axis=1)
    p_on = pf <= prob.project_deadline_sec[None, :] + 1e-6
    return SimResult(finish, finish_sec, on_time, pf, p_on, first, dur)
