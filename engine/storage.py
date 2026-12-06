"""
SQLite layer.

Rule I'm sticking to: the db only stores facts (what was typed in, what actually
happened). Anything computed - priorities, risk, plans - gets rebuilt from those
facts on every command, so nothing derived can go out of date.
"""
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .timeutil import from_iso, to_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id         INTEGER PRIMARY KEY,
    name       TEXT UNIQUE NOT NULL,
    deadline   TEXT,                       -- every task in the project is due by then
    value      REAL NOT NULL DEFAULT 5,    -- 1..10, how much the project matters
    strict     INTEGER NOT NULL DEFAULT 0, -- 1 = all-or-nothing deadline (late is worthless)
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id           INTEGER PRIMARY KEY,
    project_id   INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    title        TEXT NOT NULL,
    est_low      REAL,                     -- optimistic minutes   (~10th percentile)
    est_likely   REAL NOT NULL,            -- most likely minutes  (median)
    est_high     REAL,                     -- pessimistic minutes  (~90th percentile)
    deadline     TEXT,                     -- optional task-level deadline
    value        REAL NOT NULL DEFAULT 5,  -- 1..10
    tags         TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'todo' CHECK (status IN ('todo', 'done', 'dropped')),
    progress     REAL NOT NULL DEFAULT 0,  -- minutes already spent
    actual       REAL,                     -- total minutes it really took (learning signal)
    created_at   TEXT NOT NULL,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS deps (
    task_id    INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    depends_on INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    PRIMARY KEY (task_id, depends_on),
    CHECK (task_id != depends_on)
);
CREATE TABLE IF NOT EXISTS sessions (           -- every chunk of logged work
    id        INTEGER PRIMARY KEY,
    task_id   INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    minutes   REAL NOT NULL,
    logged_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS availability (weekday INTEGER PRIMARY KEY, windows TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS overrides    (day TEXT PRIMARY KEY, windows TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings     (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots (          -- forecast history, for trends
    id         INTEGER PRIMARY KEY,
    taken_at   TEXT NOT NULL,
    project_id INTEGER NOT NULL,
    p_on_time  REAL NOT NULL
);
"""

# what a new db starts with. weekday 0 = monday
_EVENINGS = "17:00-19:00,20:00-21:00"
DEFAULT_WEEK = {0: _EVENINGS, 1: _EVENINGS, 2: _EVENINGS, 3: _EVENINGS, 4: "17:00-19:00",
                5: "10:00-13:00,15:00-17:00", 6: "10:00-12:00,15:00-17:00"}
DEFAULT_SETTINGS = {"reliability_mean": "0.8", "reliability_conc": "8"}


@dataclass
class Project:
    id: int
    name: str
    deadline: Optional[datetime]
    value: float
    strict: bool = False


@dataclass
class Task:
    id: int
    project_id: Optional[int]
    title: str
    est_low: Optional[float]
    est_likely: float
    est_high: Optional[float]
    deadline: Optional[datetime]
    value: float
    tags: List[str]
    status: str
    progress: float
    actual: Optional[float]
    created_at: datetime
    completed_at: Optional[datetime]
    depends_on: List[int] = field(default_factory=list)


class CycleError(ValueError):
    pass


def _tags(s):
    return [t for t in s.split(",") if t]


class Store:

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")   # off by default in sqlite!! cascades silently didn't work without this
        self.db.executescript(SCHEMA)
        # old dbs from before I added 'strict'
        cols = [r["name"] for r in self.db.execute("PRAGMA table_info(projects)")]
        if "strict" not in cols:
            self.db.execute("ALTER TABLE projects ADD COLUMN strict INTEGER NOT NULL DEFAULT 0")
        if not self.db.execute("SELECT 1 FROM availability").fetchone():
            self.db.executemany("INSERT INTO availability VALUES (?, ?)", DEFAULT_WEEK.items())
        for k, v in DEFAULT_SETTINGS.items():
            self.db.execute("INSERT OR IGNORE INTO settings VALUES (?, ?)", (k, v))
        self.db.commit()

    # projects

    def add_project(self, name, deadline, value, now, strict=False):
        cur = self.db.execute(
            "INSERT INTO projects (name, deadline, value, strict, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, to_iso(deadline), value, int(strict), to_iso(now)))
        self.db.commit()
        return cur.lastrowid

    def update_project(self, pid, **fields):
        if "deadline" in fields:
            fields["deadline"] = to_iso(fields["deadline"])
        self._update("projects", pid, fields)

    def projects(self) -> List[Project]:
        out = []
        for r in self.db.execute("SELECT * FROM projects ORDER BY id").fetchall():
            out.append(Project(r["id"], r["name"], from_iso(r["deadline"]), r["value"], bool(r["strict"])))
        return out

    def project_by_name(self, name):
        # exact (case-insensitive) match first, otherwise a unique prefix - so "maths" finds "Maths coursework"
        name = name.lower()
        for p in self.projects():
            if p.name.lower() == name:
                return p
        hits = [p for p in self.projects() if p.name.lower().startswith(name)]
        if len(hits) == 1:
            return hits[0]
        return None

    def project(self, pid):
        for p in self.projects():
            if p.id == pid:
                return p
        return None

    def delete_project(self, pid):
        self.db.execute("DELETE FROM projects WHERE id = ?", (pid,))
        self.db.commit()

    # tasks

    def add_task(self, title, est, now, project_id=None, deadline=None, value=5, tags=None, depends_on=None):
        low, likely, high = est
        cur = self.db.execute(
            "INSERT INTO tasks (project_id, title, est_low, est_likely, est_high, deadline, value, tags, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, title, low, likely, high, to_iso(deadline), value, ",".join(tags or []), to_iso(now)))
        tid = cur.lastrowid
        for d in depends_on or []:
            self.add_dep(tid, d, commit=False)
        self.db.commit()
        return tid

    def update_task(self, tid, **fields):
        for k in ("deadline", "completed_at"):
            if k in fields:
                fields[k] = to_iso(fields[k])
        if isinstance(fields.get("tags"), list):
            fields["tags"] = ",".join(fields["tags"])
        self._update("tasks", tid, fields)

    def delete_task(self, tid):
        self.db.execute("DELETE FROM tasks WHERE id = ?", (tid,))
        self.db.commit()

    def task(self, tid) -> Optional[Task]:
        # lazy but fine, never more than a few hundred tasks
        for t in self.tasks(include_closed=True):
            if t.id == tid:
                return t
        return None

    def tasks(self, include_closed=False) -> List[Task]:
        sql = "SELECT * FROM tasks"
        if not include_closed:
            sql += " WHERE status = 'todo'"
        sql += " ORDER BY id"
        deps: Dict[int, List[int]] = {}
        for r in self.db.execute("SELECT task_id, depends_on FROM deps"):
            deps.setdefault(r["task_id"], []).append(r["depends_on"])
        res = []
        for r in self.db.execute(sql):
            res.append(Task(r["id"], r["project_id"], r["title"], r["est_low"], r["est_likely"], r["est_high"],
                            from_iso(r["deadline"]), r["value"], _tags(r["tags"]), r["status"], r["progress"],
                            r["actual"], from_iso(r["created_at"]), from_iso(r["completed_at"]),
                            sorted(deps.get(r["id"], []))))
        return res

    # deps

    def add_dep(self, task_id, depends_on, commit=True):
        """task_id can't start until depends_on is done.

        adding depends_on -> task_id makes a cycle iff task_id can already reach
        depends_on, so walk forward from task_id first (DFS, order doesn't matter)
        """
        if task_id == depends_on:
            raise CycleError("A task cannot depend on itself.")
        kids = {}
        for r in self.db.execute("SELECT task_id, depends_on FROM deps"):
            kids.setdefault(r["depends_on"], []).append(r["task_id"])
        stack = [task_id]
        seen = {task_id}
        while stack:
            node = stack.pop()
            if node == depends_on:
                raise CycleError(f"#{task_id} -> #{depends_on} would create a dependency cycle.")
            for k in kids.get(node, []):
                if k not in seen:
                    seen.add(k)
                    stack.append(k)
        self.db.execute("INSERT OR IGNORE INTO deps VALUES (?, ?)", (task_id, depends_on))
        if commit:
            self.db.commit()

    def remove_dep(self, task_id, depends_on):
        self.db.execute("DELETE FROM deps WHERE task_id = ? AND depends_on = ?", (task_id, depends_on))
        self.db.commit()

    # logging work / learning

    def log_work(self, tid, minutes, now):
        self.db.execute("INSERT INTO sessions (task_id, minutes, logged_at) VALUES (?, ?, ?)",
                        (tid, minutes, to_iso(now)))
        self.db.execute("UPDATE tasks SET progress = progress + ? WHERE id = ?", (minutes, tid))
        self.db.commit()

    def complete_task(self, tid, now, took=None):
        t = self.task(tid)
        if took is not None:
            actual = took
        elif t.progress > 0:
            actual = t.progress     # no --took given, logged time is the best guess we have
        else:
            actual = None
        self.update_task(tid, status="done", completed_at=now, actual=actual)

    def history(self):
        # (likely estimate, actual, tags) for finished tasks that have a real timing
        rows = self.db.execute("SELECT est_likely, actual, tags FROM tasks WHERE status = 'done' AND actual > 0")
        return [(r["est_likely"], r["actual"], _tags(r["tags"])) for r in rows]

    # availability + settings

    def weekly(self):
        return {r["weekday"]: r["windows"] for r in self.db.execute("SELECT * FROM availability")}

    def set_weekday(self, weekday, windows):
        self.db.execute("INSERT OR REPLACE INTO availability VALUES (?, ?)", (weekday, windows))
        self.db.commit()

    def overrides(self):
        return {r["day"]: r["windows"] for r in self.db.execute("SELECT * FROM overrides")}

    def set_override(self, day, windows):
        # windows=None removes the override, "" means the whole day is off
        if windows is None:
            self.db.execute("DELETE FROM overrides WHERE day = ?", (day,))
        else:
            self.db.execute("INSERT OR REPLACE INTO overrides VALUES (?, ?)", (day, windows))
        self.db.commit()

    def setting(self, key):
        return self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()["value"]

    def setting_or(self, key, default):
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if row:
            return row["value"]
        return default

    def set_setting(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))
        self.db.commit()

    # forecast snapshots (for the up/down arrows in risk)

    def save_snapshot(self, now, p_by_project):
        rows = [(to_iso(now), pid, p) for pid, p in p_by_project.items()]
        self.db.executemany("INSERT INTO snapshots (taken_at, project_id, p_on_time) VALUES (?, ?, ?)", rows)
        self.db.commit()

    def previous_snapshot(self, before, min_age_hours=6):
        # latest forecast per project that's at least min_age_hours old. without the
        # age limit running `risk` twice in a row always showed "=" which is useless
        out = {}
        for r in self.db.execute("SELECT * FROM snapshots ORDER BY taken_at"):
            ts = from_iso(r["taken_at"])
            if (before - ts).total_seconds() >= min_age_hours * 3600:
                out[r["project_id"]] = (ts, r["p_on_time"])
        return out

    def _update(self, table, row_id, fields):
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.db.execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*fields.values(), row_id))
        self.db.commit()
