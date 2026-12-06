"""example data - a student juggling coursework, an application, a competition
and a side project.

the interesting bit: the RSI application needs a write-up of the chess engine,
so a project with NO deadline is quietly blocking the most important deadline.
spotting that kind of thing is the whole point.
"""
from datetime import timedelta


def load_demo(store, now):
    store.set_setting("demo_loaded", "1")

    def day_end(days):
        return (now + timedelta(days=days)).replace(hour=23, minute=59)

    def P(name, days, value, strict=False):
        return store.add_project(name, day_end(days) if days else None, value, now, strict)

    def T(title, est, project, value=5, tags=(), after=(), due_days=None):
        return store.add_task(title, est, now, project_id=project, value=value, tags=list(tags),
                              depends_on=list(after), deadline=day_end(due_days) if due_days else None)

    hist = P("History essay", 4, 6)
    maths = P("Maths coursework", 7, 7)
    rsi = P("RSI application", 11, 10, strict=True)
    phys = P("Physics Olympiad prep", 24, 8, strict=True)
    chess = P("Chess engine", None, 7)

    h1 = T("Read primary sources", (60, 90, 150), hist, 6, ["reading"])
    h2 = T("Outline the argument", (20, 30, 60), hist, 6, ["writing"], [h1])
    h3 = T("Write first draft", (90, 120, 240), hist, 7, ["writing"], [h2])
    T("Edit and add references", (30, 45, 90), hist, 5, ["writing"], [h3])

    m1 = T("Problems 1-5", (60, 80, 140), maths, 6, ["maths"])
    m2 = T("Problems 6-10", (60, 90, 180), maths, 6, ["maths"], [m1])
    T("Write up solutions", (40, 60, 100), maths, 5, ["writing"], [m2])

    c1 = T("Move generator tests", (45, 60, 120), chess, 5, ["code"])
    c2 = T("Alpha-beta search", (90, 120, 300), chess, 8, ["code"], [c1])
    c3 = T("Transposition table", (60, 120, 240), chess, 6, ["code"], [c2])
    T("Benchmark against a weak engine", (30, 45, 90), chess, 5, ["code"], [c3])

    r1 = T("Ask teacher for recommendation", (10, 15, 30), rsi, 9, ["admin"], due_days=3)
    r2 = T("Brainstorm research interests", (30, 45, 90), rsi, 7, ["writing"])
    r3 = T("Describe the chess-engine project", (40, 60, 120), rsi, 8, ["writing"], [r2, c2])
    r4 = T("Personal statement draft", (90, 150, 300), rsi, 9, ["writing"], [r2])
    T("Polish and submit", (40, 60, 120), rsi, 10, ["admin"], [r1, r3, r4])

    p1 = T("Past paper 2023", (120, 150, 200), phys, 7, ["physics"])
    p2 = T("Review 2023 mistakes", (30, 45, 90), phys, 7, ["physics"], [p1])
    T("Past paper 2024", (120, 150, 200), phys, 7, ["physics"], [p2])
    T("Mechanics revision", (60, 90, 150), phys, 6, ["physics"])

    store.log_work(h1, 30, now - timedelta(hours=20))

    # finished tasks with real timings, so calibration has something to learn from
    # (title, likely, actual, tags)
    done = [
        ("Set up repo and CI", 45, 70, ["code"]),
        ("Board representation", 90, 140, ["code"]),
        ("FEN parser", 40, 55, ["code"]),
        ("Perft debugging", 60, 110, ["code"]),
        ("UCI protocol", 60, 75, ["code"]),
        ("English essay draft", 120, 150, ["writing"]),
        ("Lab report", 90, 100, ["writing"]),
        ("Cover letter", 45, 60, ["writing"]),
        ("Book review", 60, 65, ["writing"]),
        ("Algebra worksheet", 60, 55, ["maths"]),
        ("Integration problems", 90, 95, ["maths"]),
        ("Probability sheet", 45, 50, ["maths"]),
        ("Optics past paper", 150, 165, ["physics"]),
        ("Circuits revision", 60, 70, ["physics"]),
        ("Email club organiser", 10, 10, ["admin"]),
    ]
    for k, (title, likely, actual, tags) in enumerate(done):
        tid = store.add_task(title, (None, likely, None), now - timedelta(days=30 - k), tags=tags)
        store.update_task(tid, status="done", actual=actual, completed_at=now - timedelta(days=29 - k))
