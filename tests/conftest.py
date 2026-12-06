# shared bits for the tests (pytest picks this file up automatically)
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

# so `import engine` etc works no matter where pytest gets started from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.availability import Availability, Timeline, parse_windows
from engine.estimation import NIG, DurationModel
from engine.problem import Problem

MONDAY = datetime(2026, 11, 30, 9, 0)

# basically no uncertainty -> deterministic problems
TIGHT = NIG(mu=0.0, kappa=1e6, alpha=1e6, beta=1e-6)


def simple_problem(preds, likely, deadline_hours=None, values=None, projects=None,
                   windows="17:00-19:00", strict=None, exact=True):
    # 2h every evening, every day
    n = len(likely)
    av = Availability({d: parse_windows(windows) for d in range(7)}, reliability_mean=0.999,
                      reliability_conc=1e6)
    tl = Timeline(av, MONDAY, 60)
    if deadline_hours is None:
        dl = np.full(n, np.inf)
    else:
        dl = np.array([np.inf if h is None else h * 3600 for h in deadline_hours])
    projects = np.zeros(n, dtype=int) if projects is None else np.array(projects)
    P = int(projects.max()) + 1
    pdl = np.array([dl[projects == p].min() for p in range(P)])
    lik = np.array(likely, dtype=float)
    if exact:
        dm = DurationModel(lik, lik * 0.999, lik * 1.001, posteriors=[TIGHT] * n)
    else:
        dm = DurationModel(lik)
    vals = np.ones(n) * 5 if values is None else np.array(values, dtype=float)
    return Problem([f"t{i}" for i in range(n)], preds, vals, dl, dm, tl, MONDAY, projects,
                   [f"P{p}" for p in range(P)], np.ones(P) * 5, pdl,
                   strict=None if strict is None else np.array(strict))


@pytest.fixture
def store(tmp_path):
    from engine.storage import Store
    return Store(tmp_path / "t.db")
