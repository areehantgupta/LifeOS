"""guided flows with scripted answers.

each answer is paired with a bit of the question it's meant for, so if a prompt
gets added/removed/moved the test fails at that question instead of quietly
feeding answers to the wrong ones
"""
import builtins

import pytest

from app.cli import main
from engine.storage import Store

NOW = ["--now", "2026-11-30 09:00"]     # a monday


def script(monkeypatch, pairs):
    it = iter(pairs)

    def fake_input(prompt=""):
        try:
            expect, answer = next(it)
        except StopIteration:
            raise AssertionError(f"unexpected question: {prompt!r}") from None
        assert expect.lower() in prompt.lower(), f"expected a question about {expect!r}, got {prompt!r}"
        return answer

    monkeypatch.setattr(builtins, "input", fake_input)
    return it


def run(db, *argv):
    return main(["--db", str(db), *NOW, *argv])


def test_wizard(tmp_path, monkeypatch, capsys):
    db = tmp_path / "me.db"
    left = script(monkeypatch, [
        ("Weekdays", "17:00-19:00"), ("Weekends", "10:00-13:00"), ("different", "n"), ("actually get", "75"),
        ("Add a project", "y"),
        ("Name", "EPQ"), ("Deadline", "2026-12-18"), ("worthless", "n"), ("matter", "8"),
        ("Task", "Research sources"), ("How long", "2h-4h"), ("Own deadline", ""), ("matter", "7"), ("Tags", "reading"),
        ("Task", "Write draft"), ("How long", "3h-6h"), ("Own deadline", ""), ("matter", ""), ("Tags", "writing"),
        ("start after", ""),     # Enter = default = the previous step
        ("Task", ""),            # blank ends the steps
        ("another project", "n"),
        ("Task", "Buy notebook"), ("How long", "ten"), ("How long", "10"),   # bad answer gets re-asked
        ("Own deadline", "wed"), ("matter", ""), ("Tags", ""), ("start after", ""),
        ("Task", ""),
        ("lifeos›", "quit"),     # and then the shell
    ])
    assert run(db) == 0
    assert next(left, None) is None
    st = Store(db)
    tasks = {t.title: t for t in st.tasks()}
    assert set(tasks) == {"Research sources", "Write draft", "Buy notebook"}
    assert tasks["Write draft"].depends_on == [tasks["Research sources"].id]
    assert (tasks["Research sources"].est_low, tasks["Research sources"].est_high) == (120, 240)
    assert tasks["Buy notebook"].project_id is None
    assert tasks["Buy notebook"].deadline.weekday() == 2
    assert st.weekly()[0] == "17:00-19:00" and st.weekly()[6] == "10:00-13:00"
    assert float(st.setting("reliability_mean")) == 0.75
    out = capsys.readouterr().out
    assert "Do now" in out and "Deadline forecast" in out


def test_wizard_clears_demo_with_backup(tmp_path, monkeypatch):
    db = tmp_path / "me.db"
    assert run(db, "demo", "--force") == 0
    script(monkeypatch, [
        ("Clear it", "y"),
        ("Weekdays", ""), ("Weekends", ""), ("different", ""), ("actually get", ""),
        ("Add a project", "n"), ("Task", ""), ("lifeos›", "quit"),
    ])
    assert run(db) == 0
    assert Store(db).tasks(include_closed=True) == []
    assert list(tmp_path.glob("me.backup-*.db"))


def test_demo_has_its_own_db(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    import app.cli as cli
    monkeypatch.setattr(cli, "DEFAULT_DB", str(tmp_path / "real.db"))
    monkeypatch.setattr(cli, "DEMO_DB", str(tmp_path / "demo.db"))
    assert main([*NOW, "demo"]) == 0
    assert main([*NOW, "demo"]) == 0      # again just rebuilds
    assert Store(tmp_path / "demo.db").tasks()
    assert not (tmp_path / "real.db").exists()


def test_checkin(tmp_path, monkeypatch, capsys):
    db = tmp_path / "me.db"
    run(db, "add", "Essay plan", "-e", "30-60", "--due", "fri", "-t", "writing")
    run(db, "add", "Maths sheet", "-e", "45", "--due", "thu")
    script(monkeypatch, [
        ("finish anything", "y"), ("Which did you finish", "1"), ("take in total", "1h15"),
        ("haven't finished", "y"), ("which task", "2"), ("how long", "20"), ("another", "n"),
        ("today as usual", "n"), ("instead", "19:00-20:00"),
        ("take time away", "y"), ("Which day", "wed"), ("Free time", "off"), ("Which day", ""),
        ("new tasks", "y"), ("new project", "n"),
        ("Task", "Revise chemistry"), ("Project", "0"), ("How long", "1h"), ("Own deadline", ""),
        ("matter", "6"), ("Tags", ""), ("start after", ""), ("Add more", "n"),
    ])
    assert run(db, "today") == 0
    st = Store(db)
    assert [t.actual for t in st.tasks(include_closed=True) if t.status == "done"] == [75]
    assert st.task(2).progress == 20
    assert st.overrides() == {"2026-11-30": "19:00-20:00", "2026-12-02": ""}
    assert st.setting("last_checkin") == "2026-11-30"
    assert "Do now" in capsys.readouterr().out


def test_guided_add_edit_cancel(tmp_path, monkeypatch, capsys):
    db = tmp_path / "me.db"
    script(monkeypatch, [
        ("Task", "Lab report"), ("Project", "n"),
        ("Name", "Chemistry"), ("Deadline", "fri"), ("worthless", "n"), ("matter", "7"),
        ("How long", "90"), ("Own deadline", ""), ("matter", ""), ("Tags", "writing"),
        ("Add another", "n"),
    ])
    assert run(db, "add") == 0
    st = Store(db)
    t = st.tasks()[0]
    assert t.title == "Lab report"
    assert st.project(t.project_id).name == "Chemistry"

    script(monkeypatch, [("Title", ""), ("Estimate", "60/90/150"), ("Deadline", ""), ("Value", "9"),
                         ("Tags", ""), ("Project", "")])
    assert run(db, "edit", str(t.id)) == 0
    t = Store(db).task(t.id)
    assert (t.est_low, t.est_likely, t.est_high, t.value) == (60, 90, 150, 9)
    assert t.title == "Lab report" and t.tags == ["writing"]

    def ctrl_c(prompt=""):
        raise KeyboardInterrupt
    monkeypatch.setattr(builtins, "input", ctrl_c)
    assert run(db, "add") == 1       # clean exit, nothing saved
    assert len(Store(db).tasks()) == 1
    assert "Stopped" in capsys.readouterr().out


def test_flags_never_prompt(tmp_path, monkeypatch):
    def nope(prompt=""):
        raise AssertionError("flag commands must not prompt")
    monkeypatch.setattr(builtins, "input", nope)
    db = tmp_path / "me.db"
    assert run(db, "project", "add", "Essay", "--due", "fri") == 0
    assert run(db, "add", "Draft", "-e", "60", "-p", "Essay") == 0
    assert run(db, "log", "1", "30") == 0
    assert run(db, "done", "1", "--took", "70") == 0
    assert Store(db).task(1).actual == 70


@pytest.mark.parametrize("text,mins", [("45", 45), ("1h", 60), ("1h30", 90), ("1.5h", 90), ("20m", 20)])
def test_minutes(text, mins):
    from app.interactive import minutes
    assert minutes(text) == mins
