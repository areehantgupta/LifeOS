from datetime import datetime, timedelta

import numpy as np
import pytest

from conftest import MONDAY, simple_problem
from engine import graph
from engine.analysis import knapsack
from engine.availability import Availability, Timeline, parse_windows
from engine.estimation import NIG, PRIOR, Calibration, DurationModel, parse_estimate
from engine.policies import DynamicPolicy, EDFPolicy, LawlerPolicy, POLICIES, PriorityPolicy, SimState
from engine.simulation import draw, monte_carlo, run_once


def every_day(w):
    return {d: parse_windows(w) for d in range(7)}


# availability / work clock

def test_windows_and_capacity():
    av = Availability(every_day("17:00-19:00,20:00-21:00"))
    start = datetime(2026, 11, 30, 18, 0)     # halfway into the first window
    # mon 18-19, mon 20-21, tue 17-18
    assert av.minutes_between(start, start + timedelta(days=1)) == 180
    tl = Timeline(av, start, 10)
    assert tl.at(0) == 0
    assert tl.at(3600) == pytest.approx(60)        # 19:00
    assert tl.at(7200) == pytest.approx(60)        # 20:00, gap so nothing extra
    # when will 90 minutes be done? 20:30
    assert tl.to_datetime(float(tl.inverse(tl.planned, 90))) == datetime(2026, 11, 30, 20, 30)
    assert np.isinf(tl.inverse(tl.planned, 1e9))


def test_overrides_and_loss():
    av = Availability(every_day("17:00-19:00"), overrides={datetime(2026, 12, 1).date(): []})
    tl = Timeline(av, MONDAY, 3)
    assert tl.planned[-1] == pytest.approx(240)    # mon + wed (tue off)
    assert Timeline(av, MONDAY, 3, loss_minutes=150).planned[-1] == pytest.approx(90)


def test_reliability_sampling_mean():
    av = Availability(every_day("17:00-19:00"), reliability_mean=0.7, reliability_conc=10)
    tl = Timeline(av, MONDAY, 30)
    cums = tl.sample(np.random.default_rng(0), 4000)
    assert cums[:, -1].mean() / tl.planned[-1] == pytest.approx(0.7, abs=0.01)


# estimation

def test_nig_update():
    xs = np.array([0.2, 0.4, 0.1, 0.5])
    post = PRIOR.update(xs)
    assert post.kappa == PRIOR.kappa + 4
    assert post.mu == pytest.approx((PRIOR.kappa * PRIOR.mu + xs.sum()) / post.kappa)
    assert post.alpha == PRIOR.alpha + 2
    # conjugate, so updating in two halves = updating all at once
    two = PRIOR.update(xs[:2]).update(xs[2:])
    assert two.mu == pytest.approx(post.mu)
    assert two.beta == pytest.approx(post.beta)


def test_calibration_learns_and_pools():
    hist = [(60, 90, ["code"])] * 20 + [(60, 60, ["writing"])] * 3
    cal = Calibration(hist)
    assert np.exp(cal.tags["code"].mu) > 1.35            # code really takes ~1.5x
    assert 0 < cal.tags["writing"].mu < cal.tags["code"].mu    # only 3 points, pulled towards global
    assert cal.for_tags(["writing", "code"])[0] == "code"
    assert cal.for_tags(["unknown"])[0] == "*"


def test_three_point_quantiles():
    dm = DurationModel([60], [30], [120], posteriors=[NIG(0, 1e6, 1e6, 1e-6)])
    # P10 / P50 / P90 should give back low / likely / high
    for q, want in [(0.1, 30), (0.5, 60), (0.9, 120)]:
        assert dm.quantile(q)[0] == pytest.approx(want, rel=0.01)


def test_progress_truncates():
    dm = DurationModel([60, 60], progress=[0, 50])
    rem = dm.sample(np.random.default_rng(1), 5000)
    assert (rem > 0).all()
    # 50 min in -> less left than a fresh one, but still something
    assert rem[:, 1].mean() < rem[:, 0].mean()
    assert dm.quantile(0.5)[1] < dm.quantile(0.5)[0]


def test_shared_bias_correlates():
    dm = DurationModel([60] * 10, groups=[0] * 10)
    logs = np.log(dm.sample(np.random.default_rng(2), 5000))
    assert np.corrcoef(logs[:, 0], logs[:, 1])[0, 1] > 0.2


def test_parse_estimate():
    assert parse_estimate("45") == (None, 45, None)
    assert parse_estimate("30-120")[1] == pytest.approx(60)    # geometric mean
    assert parse_estimate("1h/1.5h/3h") == (60, 90, 180)
    with pytest.raises(ValueError):
        parse_estimate("90/45/30")


# graph

def test_topo_closure_cycle():
    preds = [[], [0], [1], [0]]
    order = graph.topo_order(4, preds)
    assert order.index(0) < order.index(1) < order.index(2)
    assert graph.closure(4, preds, order)[2].tolist() == [True, True, True, False]
    with pytest.raises(ValueError, match="cycle"):
        graph.topo_order(2, [[1], [0]])


def test_longest_path():
    length, path = graph.longest_path([[], [0], [0], [1, 2]], np.array([1.0, 5, 2, 1]), [0, 1, 2, 3])
    assert length == 7
    assert path == [0, 1, 3]


def test_lawler_deadlines():
    # 0 -> 1 -> 2, only 2 has a deadline (100), each takes 10
    d = graph.lawler_deadlines([0, 1, 2], [[1], [2], []], np.array([np.inf, np.inf, 100.0]),
                               np.array([10.0, 10.0, 10.0]))
    assert d.tolist() == [80.0, 90.0, 100.0]


def test_knapsack():
    assert sorted(knapsack([3, 4, 5], [4.0, 5.0, 6.0], 8)) == [0, 2]


# policies

def test_hidden_dependency_edf_vs_lawler():
    # task 0 has no deadline but blocks task 2 (due in 34h). EDF goes for task 1
    # (has its own deadline) and misses; lawler/dynamic see it through the graph
    prob = simple_problem([[], [], [0]], [120, 120, 120], deadline_hours=[None, 80, 34], projects=[0, 1, 2])
    cum = prob.timeline.planned
    dur = np.array([120.0, 120, 120])
    for policy, ok in [(EDFPolicy(), False), (LawlerPolicy(), True), (DynamicPolicy(), True)]:
        fin, _ = run_once(prob, policy, dur, cum)
        dl_cum = np.interp(prob.deadline_sec[2], prob.timeline.xs, cum)
        assert (fin[2] <= dl_cum) == ok, policy.name


def _ranked(prob):
    pol = DynamicPolicy()
    pol.reset(prob)
    return pol.rank(np.array([0, 1]), SimState(np.zeros(2, bool), 0.0, 0.0), explain=True)


def test_dynamic_value_mode_when_safe():
    # far-off deadline + a valuable soft task -> do the valuable one
    r = _ranked(simple_problem([[], []], [60, 60], deadline_hours=[24 * 20, None], values=[1, 9], projects=[0, 1]))
    assert r[0].task == 1 and r[0].mode == "value"


def test_dynamic_protects_when_tight():
    r = _ranked(simple_problem([[], []], [100, 60], deadline_hours=[10, None], values=[1, 9], projects=[0, 1]))
    # doing the valuable one first would eat the buffer (look-ahead) so it goes last
    assert r[0].task == 0
    assert r[1].task == 1 and "buffer" in r[1].reason


def test_triage_only_drops_strict():
    # each fits alone but not both together; task 1 is worth more
    kw = dict(preds=[[], []], likely=[110, 110], deadline_hours=[10, 33], values=[1, 9], projects=[0, 1])
    for strict, first in [([True, True], 1), ([False, False], 0)]:
        pol = DynamicPolicy()
        pol.reset(simple_problem(strict=strict, **kw))
        assert pol.choose(np.array([0, 1]), SimState(np.zeros(2, bool), 0.0, 0.0)) == first


def test_learning_shift():
    pol = DynamicPolicy()
    pol.reset(simple_problem([[], []], [60, 60], exact=False))
    for _ in range(5):
        pol.observe(0, 120)     # twice as long every time
    assert pol.shift > 1.4      # but shrunk, so not the full 2x


# simulation

def test_sim_precedence_and_reproducible():
    prob = simple_problem([[], [0], [0, 1], []], [30, 40, 50, 60], deadline_hours=[None, None, 48, None], exact=False)
    a = monte_carlo(prob, DynamicPolicy, runs=50, seed=3)
    b = monte_carlo(prob, DynamicPolicy, runs=50, seed=3)
    assert np.array_equal(a.finish_clock, b.finish_clock)
    for f in a.finish_clock:
        assert f[0] < f[1] < f[2]


def test_sim_by_hand():
    prob = simple_problem([[], [0]], [60, 90], deadline_hours=[None, 33])
    res = monte_carlo(prob, PriorityPolicy, scenarios=(np.array([[60.0, 90.0]]), prob.timeline.planned[None, :]))
    # mon 17-18 task 0, then mon 18-19 + tue 17-17:30 task 1
    assert prob.timeline.to_datetime(res.finish_sec[0, 1]) == datetime(2026, 12, 1, 17, 30)
    assert res.task_on_time[0, 1]     # due tue 18:00


def test_all_policies_run():
    prob = simple_problem([[], [0], [], [2]], [30, 60, 45, 20], deadline_hours=[None, 50, None, 30],
                          projects=[0, 0, 1, 1], exact=False)
    scen = draw(prob, 20, 0)
    for name, f in POLICIES.items():
        assert monte_carlo(prob, f, scenarios=scen).finish_clock.shape == (20, 4), name
