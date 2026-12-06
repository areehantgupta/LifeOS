"""
The question-by-question versions of everything, so nobody has to remember
`add "Essay" -e 30-90 --due fri`.

  run main.py     -> first time: setup wizard. after that: daily check-in, then shell
  setup           redo the wizard
  today           check-in
  add / project add / done / log / edit <id>   ask questions when args are missing

rules for every prompt:
 - default in [brackets], Enter takes it
 - bad input -> say why, ask again. never crash
 - ctrl-c / ctrl-d -> Cancelled, nothing half-typed gets saved
 - writes go through the same Store methods as the flag commands
"""
import shutil
from datetime import datetime

from engine.availability import parse_windows
from engine.estimation import parse_estimate
from engine.storage import Store
from engine.timeutil import WEEKDAYS, fmt_dt, fmt_minutes, parse_datetime

from . import render
from .render import heading, style

# if the only projects are these, it's the demo db, not someone's real data
DEMO_PROJECTS = {"History essay", "Maths coursework", "RSI application", "Physics Olympiad prep", "Chess engine"}


class Cancelled(Exception):
    pass


def ask(label, default=None, parse=None, hint="", optional=False):
    """keep asking until parse() accepts the answer. blank + optional -> None"""
    has_default = default not in (None, "")
    if has_default:
        suffix = f" [{default}]"
    elif optional:
        suffix = " (Enter to skip)"
    else:
        suffix = ""
    if hint:
        print(style("  " + hint, "grey"))
    while True:
        try:
            raw = input(style("? ", "cyan") + label + style(suffix, "grey") + " ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise Cancelled from None
        if not raw:
            if has_default:
                raw = str(default)
            elif optional:
                return None
            else:
                print(style("  Please type an answer.", "yellow"))
                continue
        if parse is None:
            return raw
        try:
            return parse(raw)
        except (ValueError, IndexError) as e:
            print(style(f"  {e}", "yellow"))


def yes(label, default=True):
    def yn(s):
        s = s.lower()
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        raise ValueError("Answer y or n.")
    return ask(label + style(" (y/n)", "grey"), "y" if default else "n", yn)


def number(lo, hi):
    def check(s):
        v = float(s.rstrip("%"))
        if not lo <= v <= hi:
            raise ValueError(f"Enter a number from {lo:g} to {hi:g}.")
        return v
    return check


def minutes(s):
    # '45', '45m', '1.5h', '1h30' -> minutes
    s = s.strip().lower().replace(" ", "")
    if "h" in s:
        h, _, m = s.partition("h")
        v = float(h or 0) * 60 + float(m.rstrip("m") or 0)
    else:
        v = float(s.rstrip("m"))
    if v <= 0:
        raise ValueError("Must be more than 0 minutes.")
    return v


def estimate(s):
    try:
        return parse_estimate(s.replace(" ", ""))
    except ValueError as e:
        if "low <= likely" in str(e):     # that message is already helpful, keep it
            raise
        raise ValueError("Try 45, 1.5h, a range like 30-90, or 30/45/90.") from None


def windows(s):
    if s.lower() in ("off", "none", "0", "-"):
        return ""
    parse_windows(s)    # just to validate, raises with a decent message
    return s.replace(" ", "")


def ids_parser(valid):
    def parse_ids(s):
        got = [int(x.strip().lstrip("#")) for x in s.replace(" ", ",").split(",") if x.strip()]
        bad = [i for i in got if i not in valid]
        if bad:
            raise ValueError(f"No open task with id {', '.join(map(str, bad))}.")
        return got
    return parse_ids


def window_minutes(text):
    ref = datetime(2000, 1, 3)   # any date works, only need the difference
    total = 0
    for a, b in parse_windows(text):
        total += (datetime.combine(ref, b) - datetime.combine(ref, a)).total_seconds() / 60
    return total


def show_open_tasks(st, title="Open tasks", only=None):
    tasks = st.tasks() if only is None else only
    names = {p.id: p.name for p in st.projects()}
    if not tasks:
        return []
    print(style(f"  {title}:", "grey"))
    for t in tasks:
        extra = []
        if t.project_id in names:
            extra.append(names[t.project_id])
        if t.progress:
            extra.append(f"{fmt_minutes(t.progress)} done")
        tail = style(f"  ({', '.join(extra)})" if extra else "", "grey")
        print(f"   {style('#' + str(t.id), 'bold'):>6} {t.title}" + tail)
    return tasks


def pick_project(st, now, default_id=None):
    projects = st.projects()
    if projects:
        listing = "  ".join(f"{i + 1}) {p.name}" for i, p in enumerate(projects))
        print(style("  Projects: " + listing + "   n) new   0) none", "grey"))
    else:
        print(style("  No projects yet:  n) create one   0) none", "grey"))
    default = "0"
    for i, p in enumerate(projects):
        if p.id == default_id:
            default = str(i + 1)

    def which(s):
        s = s.strip().lower()
        if s in ("0", "none", "-"):
            return None
        if s in ("n", "new"):
            return "new"
        if s.isdigit() and 1 <= int(s) <= len(projects):
            return projects[int(s) - 1].id
        hit = st.project_by_name(s)
        if hit:
            return hit.id
        raise ValueError("Type a number from the list, n for new, or 0 for none.")

    choice = ask("Project", default, which)
    if choice == "new":
        return add_project_flow(st, now)
    return choice


def add_project_flow(st, now):
    heading("New project")

    def unique(s):
        if st.project_by_name(s) and st.project_by_name(s).name.lower() == s.lower():
            raise ValueError(f"You already have a project called '{s}'.")
        return s

    name = ask("Name", parse=unique)
    due = ask("Deadline", parse=lambda s: parse_datetime(s, now), optional=True,
              hint="e.g. fri, 'fri 17:00', +2w, 2026-12-18 — leave blank if it has none")
    strict = False
    if due:
        strict = yes("Is it worthless if it's late? (an application that closes = yes; homework that "
                     "loses marks = no)", False)
    value = ask("How much does it matter, 1-10", "5", number(1, 10))
    pid = st.add_project(name, due, value, now, strict=strict)
    msg = f"Project '{name}'"
    if due:
        msg += f" due {fmt_dt(due)}"
    if strict:
        msg += " (strict)"
    render.ok(msg)
    return pid


def add_task_flow(st, now, project_id="ask", after_default=None, title=None):
    # returns the new id, or None if the title was left blank (that's how the step loops end)
    asking = project_id == "ask"
    if title is None:
        title = ask("Task", optional=not asking,
                    hint="" if asking else "one concrete step — blank when you're done")
        if not title:
            return None
    if asking:
        project_id = pick_project(st, now)
    est = ask("How long will it take?", parse=estimate,
              hint="minutes or hours: 45 · 1.5h · a range 30-90 · or best/likely/worst 30/45/90 (ranges are better)")
    proj = None
    for p in st.projects():
        if p.id == project_id:
            proj = p
            break
    if proj and proj.deadline:
        dl_hint = f"blank = the project's ({fmt_dt(proj.deadline)})"
    else:
        dl_hint = "blank = no deadline"
    due = ask("Own deadline", parse=lambda s: parse_datetime(s, now), optional=True, hint=dl_hint)
    value = ask("How much does it matter, 1-10", "5", number(1, 10))
    tags = ask("Tags", optional=True, parse=lambda s: [t.strip().lower() for t in s.split(",") if t.strip()],
               hint="kinds of work, e.g. writing, maths, code — used to learn how long *you* take for each") or []
    open_ids = {t.id for t in st.tasks()}
    after = []
    if open_ids:
        show_open_tasks(st, "Open tasks this could depend on")
        dflt = ",".join(map(str, after_default)) if after_default else None
        after = ask("Can only start after (ids, e.g. 3,4)", dflt, ids_parser(open_ids), optional=True) or []
    # brand new task -> nothing depends on it yet -> these edges can't make a cycle
    tid = st.add_task(title, est, now, project_id=project_id, deadline=due, value=value, tags=tags,
                      depends_on=after)
    render.ok(f"Added #{tid} {title}")
    return tid


def add_steps_for_project(st, now, pid, name):
    print(style(f"\n  Break '{name}' into steps. Each new step defaults to coming after the previous one.", "grey"))
    prev = None
    while True:
        tid = add_task_flow(st, now, pid, after_default=[prev] if prev else None)
        if tid is None:
            break
        prev = tid


def done_flow(st, now, ids_=None):
    tasks = st.tasks()
    if not tasks:
        print("No open tasks.")
        return []
    if ids_ is None:
        show_open_tasks(st)
        ids_ = ask("Which did you finish? (ids)", parse=ids_parser({t.id for t in tasks}), optional=True) or []
    for tid in ids_:
        t = st.task(tid)
        took = ask(f"How long did '{t.title}' take in total?",
                   fmt_minutes(t.progress) if t.progress else None, minutes, optional=True,
                   hint=f"you estimated {fmt_minutes(t.est_likely)} — the honest number teaches the estimator")
        st.complete_task(tid, now, took)
        t = st.task(tid)
        msg = f"Done #{tid} {t.title}"
        if t.actual:
            msg += f" — {t.actual / t.est_likely:.2f}x your estimate"
        render.ok(msg)
    return ids_


def log_flow(st, now):
    tasks = st.tasks()
    if not tasks:
        print("No open tasks.")
        return
    show_open_tasks(st)
    valid = {t.id for t in tasks}
    while True:
        picked = ask("Worked on which task? (id)", parse=ids_parser(valid), optional=True)
        if not picked:
            return
        m = ask("For how long?", parse=minutes, hint="e.g. 25, 1h, 1h15")
        st.log_work(picked[0], m, now)
        t = st.task(picked[0])
        render.ok(f"#{t.id}: {fmt_minutes(t.progress)} of ~{fmt_minutes(t.est_likely)}")
        if t.progress >= t.est_likely and yes("That's at least your estimate — is it finished?", False):
            done_flow(st, now, [t.id])
        if not yes("Log another?", False):
            return


def edit_flow(st, now, tid):
    t = st.task(tid)
    if not t:
        raise ValueError(f"No task #{tid}")
    heading(f"Edit #{t.id}", "Enter keeps the current value")
    if t.est_low and t.est_high:
        est_now = f"{t.est_low:g}/{t.est_likely:g}/{t.est_high:g}"
    else:
        est_now = f"{t.est_likely:g}"
    f = {"title": ask("Title", t.title)}
    f["est_low"], f["est_likely"], f["est_high"] = ask("Estimate (minutes)", est_now, estimate)
    due = ask("Deadline ('none' to clear)", t.deadline.strftime("%Y-%m-%d %H:%M") if t.deadline else None,
              lambda s: "none" if s.lower() == "none" else parse_datetime(s, now), optional=True)
    f["deadline"] = None if due in (None, "none") else due
    f["value"] = ask("Value 1-10", f"{t.value:g}", number(1, 10))
    f["tags"] = ask("Tags", ",".join(t.tags) or None,
                    lambda s: [x.strip().lower() for x in s.split(",") if x.strip()], optional=True) or []
    f["project_id"] = pick_project(st, now, t.project_id)
    st.update_task(tid, **f)
    render.ok(f"Updated #{tid}")


def availability_flow(st):
    heading("When can you work?", "the hours you could realistically spend on this list")
    print(style("  Format: 17:00-19:00,20:00-21:00   ·   'off' for none   ·   Enter keeps what's shown", "grey"))
    weekly = st.weekly()
    wd = ask("Weekdays (Mon-Fri)", weekly.get(0) or "off", windows)
    we = ask("Weekends (Sat-Sun)", weekly.get(5) or "off", windows)
    for d in range(7):
        st.set_weekday(d, wd if d < 5 else we)
    if yes("Are any days different from that? (e.g. Friday evenings off)", False):
        for d in range(7):
            cur = wd if d < 5 else we
            st.set_weekday(d, ask(f"  {WEEKDAYS[d].title()}", cur or "off", windows))
    total = sum(window_minutes(w) for w in st.weekly().values())
    print(style(f"  = {fmt_minutes(total)} a week", "grey"))
    rel = ask("Of the time you plan, how much do you usually actually get? (%)",
              f"{float(st.setting('reliability_mean')) * 100:.0f}", number(10, 100),
              hint="interruptions, tiredness, things coming up — 80 is typical; be honest")
    st.set_setting("reliability_mean", str(rel / 100))


def looks_like_demo(st):
    if st.setting_or("demo_loaded", "") == "1":
        return True
    names = {p.name for p in st.projects()}
    return bool(names) and names <= DEMO_PROJECTS


def backup_and_reset(st):
    # move the db out of the way (never delete it!) and return where it went
    path = st.path
    st.db.close()
    backup = path.with_name(f"{path.stem}.backup-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}")
    shutil.move(path, backup)
    return str(backup)


def setup_wizard(st, now):
    # first run. returns the store (it gets reopened if the demo data was cleared)
    heading("Welcome to Life OS", "setup takes about five minutes; you can change everything later")
    print("I'll ask when you can work, then what you're working towards.\n"
          "Every answer has a default in [brackets] — press Enter to accept it, Ctrl-C to stop.")
    if looks_like_demo(st):
        print()
        render.warn("This database holds the demo data.")
        if yes("Clear it and start with your own? (it's backed up, not deleted)", True):
            print(style(f"  backup: {backup_and_reset(st)}", "grey"))
            st = Store(st.path)
    availability_flow(st)

    heading("Projects", "anything with several steps or a deadline: coursework, an application, a side project")
    more = yes("Add a project?", True)
    while more:
        pid = add_project_flow(st, now)
        add_steps_for_project(st, now, pid, st.project(pid).name)
        more = yes("Add another project?", False)

    heading("One-off tasks", "things that don't belong to a project (blank to finish)")
    while add_task_flow(st, now, None) is not None:
        pass

    st.set_setting("setup_done", "1")
    st.set_setting("last_checkin", now.date().isoformat())
    heading("All set", f"{len(st.projects())} projects · {len(st.tasks())} tasks")
    print("From now on, just run " + style("main.py", "bold") + " each day: it checks in, then opens the shell.\n"
          "Useful commands: " + style("next 40 · risk · plan · add · done · log · today · help", "cyan") + "\n"
          "Want to see an example first? Type " + style("demo", "bold") + " in the shell, then "
          + style("mydata", "bold") + " to come back.")
    return st


def checkin_flow(st, now):
    # once a day: close the loop on yesterday, fix up today, catch anything new
    last = st.setting_or("last_checkin", "")
    heading(f"Check-in · {now:%A %d %B}", f"last check-in {last}" if last else "")

    if st.tasks():
        if yes("Did you finish anything since last time?", True):
            done_flow(st, now)
        if st.tasks() and yes("Did you work on anything you haven't finished?", False):
            log_flow(st, now)

    today = now.date().isoformat()
    usual = st.overrides().get(today, st.weekly().get(now.weekday(), ""))
    print(style(f"  Today's usual time: {usual or 'off'}", "grey"))
    if not yes("Is today as usual?", True):
        w = ask("Today's free time instead", "off", windows, hint="e.g. 19:00-21:00, or off")
        st.set_override(today, w)
        render.ok(f"Today: {w or 'off'}")
    if yes("Anything coming up this week that will take time away? (a trip, an exam, a late shift)", False):
        while True:
            d = ask("Which day?", parse=lambda s: parse_datetime(s, now).date(), optional=True,
                    hint="e.g. thu, tomorrow, 2026-12-04 — blank to finish")
            if not d:
                break
            w = ask(f"Free time on {d:%a %d %b}", "off", windows)
            st.set_override(d.isoformat(), w)
            render.ok(f"{d:%a %d %b}: {w or 'off'}")

    if yes("Any new tasks or deadlines?", False):
        while True:
            if yes("Is it a new project (several steps)?", False):
                pid = add_project_flow(st, now)
                add_steps_for_project(st, now, pid, st.project(pid).name)
            else:
                add_task_flow(st, now)
            if not yes("Add more?", False):
                break
    st.set_setting("last_checkin", today)

    for t in st.tasks():
        if t.deadline and t.deadline < now:
            render.warn(f"#{t.id} {t.title} was due {fmt_dt(t.deadline)} — finish it, move the date "
                        f"(`edit {t.id}`), or `drop {t.id}`.")


def needs_checkin(st, now):
    # dates as iso strings compare correctly as plain strings
    return st.setting_or("last_checkin", "") < now.date().isoformat()


def is_fresh(st):
    return st.setting_or("setup_done", "") != "1" and not st.tasks(include_closed=True)
