# storage, the analyses and the cli end to end
from datetime import datetime, timedelta

import pytest

from app.cli import main
from app.demo import load_demo
from engine import analysis
from engine.problem import problem_from_store
from engine.storage import CycleError
from engine.timeutil import parse_datetime
from research.experiment import make_scenario, run_scenario

NOW = datetime(2026, 11, 30, 16, 30)


def test_store_basics(store):
    p = store.add_project("Essay", NOW + timedelta(days=3), 6, NOW, strict=True)
    a = store.add_task("Read", (30, 45, 90), NOW, project_id=p, tags=["reading"])
    b = store.add_task("Write", (None, 60, None), NOW, project_id=p, depends_on=[a])
    assert store.task(b).depends_on == [a]
    assert store.projects()[0].strict
    with pytest.raises(CycleError):
        store.add_dep(a, b)
    store.log_work(a, 20, NOW)
    store.complete_task(a, NOW, took=50)
    assert store.history() == [(45, 50, ["reading"])]
    assert [t.id for t in store.tasks()] == [b]


def test_dates():
    assert parse_datetime("2026-12-05", NOW) == datetime(2026, 12, 5, 23, 59)
    assert parse_datetime("fri 17:00", NOW) == datetime(2026, 12, 4, 17, 0)
    assert parse_datetime("+3d", NOW) == datetime(2026, 12, 3, 23, 59)
    assert parse_datetime("tomorrow", NOW).date() == datetime(2026, 12, 1).date()


@pytest.fixture
def demo(store):
    load_demo(store, NOW)
    return store


def test_demo_analyses(demo):
    prob = problem_from_store(demo, NOW)
    assert prob.n == 20
    # RSI application needs the chess engine's alpha-beta
    rsi = prob.project_names.index("RSI application")
    assert prob.anc[prob.project == rsi].any(axis=0)[prob.labels.index("Alpha-beta search")]

    out = analysis.next_up(prob, 40)
    assert out["top"].task in analysis.ready_now(prob)
    assert sum(s.p80 for s in out["bundle"]) <= 40

    fc = analysis.forecast(prob, runs=200, compare_starts=2)
    assert len(fc.commitments) == 5
    assert 0 <= fc.p_all <= 1
    assert len(fc.start_options) == 2

    windows, conflicts, hidden = analysis.contention(prob)
    assert any(prob.labels[i] == "Alpha-beta search" for i, _ in hidden)
    for w in windows:
        assert w.cumulative >= w.own - 1e-9

    tasks, projects = analysis.bottlenecks(prob, fc)
    chess = [p for p in projects if prob.project_names[p.project] == "Chess engine"][0]
    assert chess.blocks_other_value > 0

    blocks = analysis.plan(prob, 3)
    assert blocks and all(b.minutes > 0 for b in blocks)


def test_losing_time_never_helps(demo):
    w = analysis.whatif(demo, NOW, lose=600, days=7, runs=300)
    assert w.after.p_all <= w.before.p_all + 0.02


def test_cli_smoke(tmp_path, capsys):
    base = ["--db", str(tmp_path / "cli.db"), "--now", "2026-11-30 16:30"]
    assert main(base + ["demo"]) == 0
    cmds = [["ls"], ["project"], ["next", "40"], ["risk", "--runs", "150"], ["bottlenecks", "--runs", "100"],
            ["contention"], ["plan", "--days", "2"], ["calibration"], ["avail"], ["show", "15"],
            ["whatif", "--lose", "180", "--from", "tomorrow", "--runs", "150"]]
    for c in cmds:
        assert main(base + c) == 0, c
    assert main(base + ["add", "New task", "-e", "20/30/60", "-p", "Maths", "-a", "7"]) == 0
    assert main(base + ["log", "21", "15"]) == 0
    assert main(base + ["done", "21", "--took", "40"]) == 0
    assert main(base + ["dep", "1", "--on", "4"]) == 1     # cycle
    assert "cycle" in capsys.readouterr().err


def test_experiment_scenario():
    prob, bias, meta = make_scenario(5)
    assert prob.n == meta["n_tasks"]
    assert prob.strict.any()
    a = run_scenario(5, reps=2)
    assert a == run_scenario(5, reps=2)     # same seed, same answer
    assert {r["policy"] for r in a} >= {"dynamic", "priority", "lawler"}
    assert all(0 <= r["utility"] <= 1 for r in a)
