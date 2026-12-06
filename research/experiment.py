"""
Q: can a dynamic, dependency-aware scheduler make better decisions than plain
priority ordering when durations and availability are uncertain?

how:
 - make lots of random but believable "lives": 2-4 projects with hard deadlines,
   1-3 without, random dependency graphs (incl. hidden cross-project ones),
   three-point estimates
 - hide a TRUTH the policies never see: a per-scenario estimation bias (planning
   fallacy), per-task noise, day-to-day availability
 - run every policy against exactly the same truths (common random numbers) so
   any difference is down to decisions, not luck
 - one utility score: hard projects' value if on time + soft projects' value
   decaying with how long they took
 - paired comparisons: bootstrap CIs + wilcoxon signed-rank

scenarios run on several processes (asyncio + ProcessPoolExecutor), it's slow
on just one
"""
import asyncio
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
from scipy import stats

from engine.availability import Availability, Timeline, parse_windows
from engine.estimation import NIG, Z90, DurationModel
from engine.graph import closure, topo_order
from engine.policies import POLICIES
from engine.problem import Problem
from engine.simulation import monte_carlo

ORIGIN = datetime(2027, 1, 4, 8, 0)     # a monday morning
WEEK = {d: parse_windows("17:00-19:30") for d in range(5)}
WEEK[5] = parse_windows("10:00-13:00,14:00-16:00")
WEEK[6] = parse_windows("10:00-13:00")
TRUE_BIAS = (0.15, 0.20)     # bias ~ N(0.15, 0.20): usually ~16% over, varies a lot between people
TRUE_NOISE = 0.35            # per-task log noise
SOFT_HALF_LIFE_DAYS = 14     # soft project loses half its value every 2 weeks it waits
LATE_HALF_LIFE_DAYS = 3      # only for the sensitivity check: late hard work halves every 3 days
NEUTRAL_PRIOR = NIG(mu=0.0, kappa=1.0, alpha=2.0, beta=0.12)


def make_scenario(seed):
    """one random life -> (problem as the planner sees it, true bias, metadata)

    NB the order of rng calls matters, changing it changes every scenario
    """
    rng = np.random.default_rng(seed)
    n_hard = int(rng.integers(2, 5))
    n_soft = int(rng.integers(1, 4))
    labels, preds, likely, value, project, kinds = [], [], [], [], [], []
    proj_values, proj_tasks = [], []
    for p in range(n_hard + n_soft):
        k = int(rng.integers(3, 9))
        lik = np.clip(np.round(np.exp(rng.normal(np.log(60), 0.6, size=k)) / 5) * 5, 15, 300)
        V = float(rng.uniform(3, 10))
        base = len(labels)
        for j in range(k):
            ps = []
            if j > 0 and rng.random() < 0.75:
                ps.append(base + int(rng.integers(0, j)))
            if j > 1 and rng.random() < 0.3:
                ps.append(base + int(rng.integers(0, j)))
            labels.append(f"P{p}.T{j}")
            preds.append(sorted(set(ps)))
            likely.append(float(lik[j]))
            value.append(V * lik[j] / lik.sum())
            project.append(p)
        proj_values.append(V)
        proj_tasks.append(list(range(base, base + k)))
        kinds.append("hard" if p < n_hard else "soft")

    # hidden deadlines: a hard project needs some task from a soft one
    for h in range(n_hard):
        if n_soft and rng.random() < 0.5:
            s = n_hard + int(rng.integers(0, n_soft))
            a, b = int(rng.choice(proj_tasks[s])), int(rng.choice(proj_tasks[h]))
            preds[b] = sorted(set(preds[b]) | {a})
    # earlier hard projects sometimes feed later ones. always forwards so no cycles
    for h in range(1, n_hard):
        if rng.random() < 0.3:
            a, b = int(rng.choice(proj_tasks[h - 1])), int(rng.choice(proj_tasks[h]))
            preds[b] = sorted(set(preds[b]) | {a})

    likely = np.array(likely)
    spread = np.exp(Z90 * TRUE_NOISE)
    durations = DurationModel(likely, likely / spread, likely * spread, posteriors=[NEUTRAL_PRIOR] * len(likely))
    avail = Availability(WEEK, reliability_mean=0.8, reliability_conc=8.0)

    # deadlines from a target load U = nominal work due by D_k / expected capacity until D_k
    # U < 1 fits on paper, U > 1 doesn't
    U = float(rng.uniform(0.5, 1.3))
    probe = Timeline(avail, ORIGIN, 400)
    believed = probe.believed()
    anc = closure(len(preds), preds, topo_order(len(preds), preds))
    needed = np.zeros(len(likely), dtype=bool)
    proj_dl = []
    prev = 0.0
    for h in range(n_hard):
        needed |= anc[proj_tasks[h]].any(axis=0)
        cap = likely[needed].sum() / (U * rng.uniform(0.8, 1.0))
        t = float(probe.inverse(believed, cap))
        t = max(t, prev + 6 * 3600)     # at least 6h between deadlines
        proj_dl.append(t)
        prev = t
    proj_dl += [np.inf] * n_soft
    horizon = int(max(proj_dl[:n_hard]) / 86400) + 120
    timeline = Timeline(avail, ORIGIN, horizon)
    project = np.array(project)
    prob = Problem(labels, preds, np.array(value), np.array([proj_dl[p] for p in project]), durations,
                   timeline, ORIGIN, project, [f"P{p}" for p in range(n_hard + n_soft)],
                   np.array(proj_values), np.array(proj_dl),
                   strict=np.array([kinds[p] == "hard" for p in project]))
    bias = float(rng.normal(*TRUE_BIAS))
    return prob, bias, dict(load=U, n_tasks=len(labels), n_hard=n_hard, n_soft=n_soft)


def true_world(prob, bias, reps, seed):
    # what actually happens: durations + capacity curves the policies will face
    rng = np.random.default_rng(seed + 10_000)
    eps = rng.normal(0, TRUE_NOISE, size=(reps, prob.n))
    dur = prob.durations.likely * np.exp(bias + eps)
    cums = prob.timeline.sample(rng, reps)
    return dur, cums


def score(prob, res):
    hard = np.isfinite(prob.project_deadline_sec)
    V = prob.project_values
    fin = res.project_finish_sec            # (reps, P)
    end = prob.timeline.horizon_days * 86400
    on_time = res.project_on_time[:, hard]
    late_days = np.clip(np.minimum(fin[:, hard], end) - prob.project_deadline_sec[hard], 0, None) / 86400
    soft_days = fin[:, ~hard] / 86400
    soft_val = np.where(np.isfinite(soft_days), 0.5 ** (soft_days / SOFT_HALF_LIFE_DAYS), 0.0)
    utility = (on_time @ V[hard] + soft_val @ V[~hard]) / V.sum()
    # sensitivity version: late hard work still earns something, halving every 3 days late
    late_credit = np.where(on_time, 1.0, 0.5 ** (late_days / LATE_HALF_LIFE_DAYS))
    utility_late = (late_credit @ V[hard] + soft_val @ V[~hard]) / V.sum()
    return dict(utility=utility, utility_late_credit=utility_late, hard_on_time=on_time.mean(axis=1),
                hard_value_on_time=(on_time @ V[hard]) / V[hard].sum(),
                lateness_days=late_days.mean(axis=1),
                soft_score=(soft_val @ V[~hard]) / V[~hard].sum())


def run_scenario(seed, reps=4):
    prob, bias, meta = make_scenario(seed)
    world = true_world(prob, bias, reps, seed)
    rows = []
    for name, factory in POLICIES.items():
        res = monte_carlo(prob, factory, scenarios=world)
        sc = score(prob, res)
        for r in range(reps):
            row = dict(scenario=seed, rep=r, policy=name, load=round(meta["load"], 3),
                       n_tasks=meta["n_tasks"], bias=round(bias, 3))
            for k, v in sc.items():
                row[k] = float(v[r])
            rows.append(row)
    return rows


async def run_all(seeds, reps, workers, progress=True):
    loop = asyncio.get_running_loop()
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [loop.run_in_executor(pool, run_scenario, s, reps) for s in seeds]
        for k, fut in enumerate(asyncio.as_completed(futs), 1):
            rows.extend(await fut)
            if progress and (k % 10 == 0 or k == len(futs)):
                print(f"\r  {k}/{len(futs)} scenarios  ({time.time() - t0:.0f}s)", end="", flush=True)
    if progress:
        print()
    return rows


# stats

def per_scenario(rows, metric):
    # average the reps inside each scenario -> {policy: {scenario: value}}
    acc = {}
    for r in rows:
        acc.setdefault(r["policy"], {}).setdefault(r["scenario"], []).append(r[metric])
    return {p: {s: float(np.mean(v)) for s, v in d.items()} for p, d in acc.items()}


def bootstrap_ci(x, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(rows, metric="utility", ours="dynamic"):
    data = per_scenario(rows, metric)
    seeds = sorted(data[ours])
    out = []
    for p in data:
        if p == ours:
            continue
        diff = np.array([data[ours][s] - data[p][s] for s in seeds])
        lo, hi = bootstrap_ci(diff)
        nz = diff[np.abs(diff) > 1e-9]
        # wilcoxon on <10 non-zero pairs isn't worth reporting
        pval = float(stats.wilcoxon(nz).pvalue) if len(nz) > 10 else float("nan")
        out.append(dict(policy=p, mean_diff=float(diff.mean()), ci=(lo, hi), p=pval,
                        wins=int((diff > 1e-9).sum()), ties=int((np.abs(diff) <= 1e-9).sum()),
                        losses=int((diff < -1e-9).sum())))
    out.sort(key=lambda d: d["mean_diff"])
    return out


def summary(rows, single=None):
    if single:
        return {p: (float(np.mean(list(v.values()))),) for p, v in per_scenario(rows, single).items()}
    out = {}
    for p in POLICIES:
        out[p] = {}
        for m in ("utility", "hard_on_time", "lateness_days", "soft_score"):
            vals = list(per_scenario(rows, m)[p].values())   # recomputed per policy, slow-ish but who cares
            out[p][m] = (float(np.mean(vals)), *bootstrap_ci(vals))
    return out


def by_load(rows, edges=(0.0, 0.75, 1.0, 9.0), names=("light (<0.75)", "busy (0.75-1)", "overloaded (>1)")):
    out = {}
    loads = {r["scenario"]: r["load"] for r in rows}
    data = per_scenario(rows, "utility")
    for lo, hi, name in zip(edges, edges[1:], names):
        seeds = [s for s, l in loads.items() if lo <= l < hi]
        out[name] = (len(seeds), {p: float(np.mean([data[p][s] for s in seeds])) for p in POLICIES})
    return out


def run_cli(args):
    from app.render import heading, style, table
    seeds = list(range(args.seed, args.seed + args.scenarios))
    heading("Experiment", f"{args.scenarios} random lives × {args.reps} futures × {len(POLICIES)} policies "
                          f"on {args.workers} processes")
    rows = asyncio.run(run_all(seeds, args.reps, args.workers))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    s = summary(rows)
    heading("Results by policy", "mean over scenarios [95% bootstrap CI]")
    order = sorted(POLICIES, key=lambda p: -s[p]["utility"][0])
    tbl = []
    for p in order:
        u = s[p]["utility"]
        tbl.append([style(p, "bold") if p == "dynamic" else p,
                    f"{u[0]:.3f} [{u[1]:.3f}, {u[2]:.3f}]",
                    f"{s[p]['hard_on_time'][0] * 100:.1f}%",
                    f"{s[p]['lateness_days'][0]:.2f}",
                    f"{s[p]['soft_score'][0]:.3f}"])
    table(["Policy", "Utility", "Hard deadlines met", "Mean lateness (days)", "Soft value kept"], tbl, "lrrrr")

    heading("Paired comparison: dynamic minus baseline (utility)", "positive = dynamic better")
    tbl = [[c["policy"], f"{c['mean_diff']:+.4f}", f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]",
            f"{c['p']:.2g}", f"{c['wins']} / {c['ties']} / {c['losses']}"] for c in compare(rows)]
    table(["Baseline", "Mean diff", "95% CI", "Wilcoxon p", "Win / tie / loss"], tbl, "lrrrr")

    heading("Sensitivity: late work keeps partial value",
            "deadlines not strict, so Life OS does not triage: dynamic-notriage minus baseline")
    sl = summary(rows, "utility_late_credit")
    tbl = []
    for c in compare(rows, "utility_late_credit", ours="dynamic-notriage"):
        tbl.append([c["policy"], f"{sl[c['policy']][0]:.3f}", f"{c['mean_diff']:+.4f}",
                    f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]",
                    f"{c['p']:.2g}", f"{c['wins']} / {c['ties']} / {c['losses']}"])
    table(["Baseline", "Its utility", "Mean diff", "95% CI", "Wilcoxon p", "Win / tie / loss"], tbl, "lrrrrr")
    print(f"  dynamic-notriage utility: {sl['dynamic-notriage'][0]:.3f}")

    heading("Utility by workload")
    bl = by_load(rows)
    table(["Workload", "n"] + order,
          [[name, n] + [f"{vals[p]:.3f}" for p in order] for name, (n, vals) in bl.items()],
          "lr" + "r" * len(order))
    print(style(f"\nRaw results: {args.out}", "grey"))
