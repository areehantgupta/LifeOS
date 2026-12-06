"""
All the commands. main.py calls main() in here.

no command (= clicking Run on main.py) gives the guided routine + the shell.
from a terminal you can do one command at a time: python main.py next 40

nearly every command is the same 4 steps:
  Store -> problem_from_store -> analysis.something -> print it
"""
import argparse
import os
import shlex
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from engine import analysis
from engine.availability import parse_windows
from engine.estimation import Calibration, parse_estimate
from engine.policies import beliefs
from engine.problem import problem_from_store
from engine.storage import CycleError, Store
from engine.timeutil import WEEKDAYS, fmt_dt, fmt_minutes, now as clock_now, parse_datetime

from . import interactive as ui, render
from .render import bar, heading, style, table

ROOT = Path(__file__).resolve().parent.parent     # lifeos folder (where main.py lives)
DATA = ROOT / "data"
DEFAULT_DB = os.environ.get("LIFEOS_DB", str(DATA / "lifeos.db"))
DEMO_DB = str(DATA / "demo.db")         # demo data never goes near the real db
OLD_DB = "~/.lifeos/lifeos.db"          # where older versions kept it


def get_now(args):
    if args.now:
        return parse_datetime(args.now, datetime.now())
    return clock_now()


def open_store(args):
    return Store(args.db)


def ids(text):
    # "3,4" / "#3, #4" -> [3, 4]
    return [int(x.strip().lstrip("#")) for x in text.split(",") if x.strip()]


def task_label(prob, i, width=0):
    return f"#{prob.task_ids[i]} {prob.labels[i]}"


def proj_label(prob, i):
    p = prob.project[i]
    return prob.project_names[p] if p >= 0 else "-"


def build(args, store, **kw):
    return problem_from_store(store, get_now(args), **kw)


def _project(st, name):
    p = st.project_by_name(name)
    if not p:
        raise ValueError(f"No project matching '{name}'.")
    return p


def _tag_list(text):
    return [t.strip() for t in text.split(",") if t.strip()]


# ---- adding / changing things

def cmd_project(args):
    st = open_store(args)
    now = get_now(args)
    act = args.action
    if act == "add" and not args.name:
        pid = ui.add_project_flow(st, now)
        if ui.yes("Add its steps now?", True):
            ui.add_steps_for_project(st, now, pid, st.project(pid).name)
    elif act == "add":
        due = parse_datetime(args.due, now) if args.due else None
        value = 5.0 if args.value is None else args.value
        pid = st.add_project(args.name, due, value, now, strict=bool(args.strict))
        msg = f"Project #{pid} '{args.name}'"
        if due:
            msg += f", due {fmt_dt(due)}"
        if args.strict:
            msg += " (strict: late = worthless)"
        render.ok(msg)
    elif act == "edit":
        p = _project(st, args.name)
        changes = {}
        if args.due:
            changes["deadline"] = None if args.due == "none" else parse_datetime(args.due, now)
        if args.value is not None:
            changes["value"] = args.value
        if args.strict is not None:
            changes["strict"] = int(args.strict)
        st.update_project(p.id, **changes)
        render.ok(f"Updated project '{p.name}'")
    elif act == "rm":
        p = _project(st, args.name)
        st.delete_project(p.id)
        render.ok(f"Removed project '{p.name}' (its tasks are kept, without a project)")
    else:   # ls
        tasks = st.tasks()
        rows = []
        for p in st.projects():
            mine = [t for t in tasks if t.project_id == p.id]
            left = sum(max(t.est_likely - t.progress, 0) for t in mine)
            rows.append([p.id, p.name, fmt_dt(p.deadline), "strict" if p.strict else "-", f"{p.value:g}",
                         len(mine), fmt_minutes(left)])
        heading("Projects")
        table(["ID", "Project", "Due", "Deadline", "Value", "Open", "Work left"], rows, "rllllrr", flex=1)


def cmd_add(args):
    st = open_store(args)
    now = get_now(args)
    if not args.title or not args.est:
        # something missing -> just ask for all of it
        ui.add_task_flow(st, now, title=args.title or None)
        while ui.yes("Add another?", False):
            ui.add_task_flow(st, now)
        return
    pid = _project(st, args.project).id if args.project else None
    tags = [t.strip() for t in args.tags.split(",")] if args.tags else []
    tid = st.add_task(args.title, parse_estimate(args.est), now, project_id=pid,
                      deadline=parse_datetime(args.due, now) if args.due else None,
                      value=5.0 if args.value is None else args.value, tags=tags,
                      depends_on=ids(args.after) if args.after else [])
    render.ok(f"Added task #{tid}: {args.title}")


def cmd_edit(args):
    st = open_store(args)
    now = get_now(args)
    if not any([args.title, args.est, args.due, args.value is not None, args.tags is not None, args.project]):
        ui.edit_flow(st, now, args.id)
        return
    f = {}
    if args.title:
        f["title"] = args.title
    if args.est:
        f["est_low"], f["est_likely"], f["est_high"] = parse_estimate(args.est)
    if args.due:
        f["deadline"] = None if args.due == "none" else parse_datetime(args.due, now)
    if args.value is not None:
        f["value"] = args.value
    if args.tags is not None:
        f["tags"] = _tag_list(args.tags)
    if args.project:
        f["project_id"] = None if args.project == "none" else _project(st, args.project).id
    st.update_task(args.id, **f)
    render.ok(f"Updated #{args.id}")


def cmd_dep(args):
    st = open_store(args)
    for d in ids(args.on):
        if args.remove:
            st.remove_dep(args.id, d)
        else:
            st.add_dep(args.id, d)
    verb = "no longer depends" if args.remove else "now depends"
    render.ok(f"#{args.id} {verb} on {args.on}")


def cmd_log(args):
    st = open_store(args)
    if args.id is None or args.minutes is None:
        ui.log_flow(st, get_now(args))
        return
    st.log_work(args.id, args.minutes, get_now(args))
    t = st.task(args.id)
    render.ok(f"Logged {fmt_minutes(args.minutes)} on #{t.id} (total {fmt_minutes(t.progress)} of ~{fmt_minutes(t.est_likely)})")


def cmd_done(args):
    st = open_store(args)
    if not args.id:
        ui.done_flow(st, get_now(args))
        return
    for tid in ids(args.id):
        st.complete_task(tid, get_now(args), args.took)
        t = st.task(tid)
        msg = f"Done #{tid} {t.title}"
        if t.actual:
            ratio = t.actual / t.est_likely
            msg += f" — took {fmt_minutes(t.actual)} vs estimate {fmt_minutes(t.est_likely)} ({ratio:.2f}x). Learned."
        render.ok(msg)


def cmd_drop(args):
    st = open_store(args)
    for tid in ids(args.id):
        if args.delete:
            st.delete_task(tid)
        else:
            st.update_task(tid, status="dropped")
    render.ok(("Deleted " if args.delete else "Dropped ") + args.id)


# ---- looking at things

def cmd_ls(args):
    st = open_store(args)
    now = get_now(args)
    tasks = st.tasks(include_closed=args.all)
    projects = {p.id: p for p in st.projects()}
    open_ids = {t.id for t in tasks if t.status == "todo"}
    if args.project:
        pid = _project(st, args.project).id
        tasks = [t for t in tasks if t.project_id == pid]

    def sort_key(t):
        # by project name, tasks without a project last ("~" sorts after letters)
        return (projects[t.project_id].name if t.project_id in projects else "~", t.id)

    rows = []
    for t in sorted(tasks, key=sort_key):
        p = projects.get(t.project_id)
        due = min([d for d in (t.deadline, p.deadline if p else None) if d], default=None)
        if t.est_low and t.est_high:
            est = f"{fmt_minutes(t.est_low)}–{fmt_minutes(t.est_high)}"
        else:
            est = fmt_minutes(t.est_likely)
        blockers = [d for d in t.depends_on if d in open_ids]
        if t.status != "todo":
            state = style(t.status, "grey")
        elif blockers:
            state = style("blocked", "yellow")
        elif t.progress > 0:
            state = style(f"{min(99, t.progress / t.est_likely * 100):.0f}% done", "cyan")
        else:
            state = style("ready", "green")
        overdue = due and due < now and t.status == "todo"
        rows.append([t.id, t.title, p.name if p else "-", est,
                     style(fmt_dt(due), "red") if overdue else fmt_dt(due), f"{t.value:g}",
                     ",".join(f"#{d}" for d in t.depends_on) or "-", state])
    heading("Tasks", f"{len(open_ids)} open")
    table(["ID", "Task", "Project", "Estimate", "Due", "Val", "After", "State"], rows, "rlllllll", flex=1)


def cmd_show(args):
    st = open_store(args)
    t = st.task(args.id)
    if not t:
        raise ValueError(f"No task #{args.id}")
    heading(f"#{t.id} {t.title}", t.status)
    print(f"Estimate   low {fmt_minutes(t.est_low or 0)} · likely {fmt_minutes(t.est_likely)} · high {fmt_minutes(t.est_high or 0)}")
    print(f"Progress   {fmt_minutes(t.progress)}" + (f" · actual {fmt_minutes(t.actual)}" if t.actual else ""))
    print(f"Due        {fmt_dt(t.deadline)}   value {t.value:g}   tags {','.join(t.tags) or '-'}")
    print(f"After      {', '.join(f'#{d}' for d in t.depends_on) or '-'}")
    if t.status != "todo":
        return
    prob = build(args, st)
    i = prob.index_of(t.id)
    q10, q50, q80, q95 = (beliefs(prob, q)[i] for q in (0.1, 0.5, 0.8, 0.95))
    print(f"Belief     remaining P10 {fmt_minutes(q10)} · P50 {fmt_minutes(q50)} · "
          f"P80 {fmt_minutes(q80)} · P95 {fmt_minutes(q95)}")
    unlocks = [task_label(prob, j) for j in np.where(prob.desc[i])[0]]
    print(f"Unlocks    {', '.join(unlocks) or '-'}")


FIT_WORDS = {"yes": ("fits", "green"), "likely": ("probably", "yellow"), "no": ("too long", "grey")}


def cmd_next(args):
    st = open_store(args)
    prob = build(args, st)
    out = analysis.next_up(prob, args.minutes)
    top = out["top"]
    if out["mode"] == "protect":
        sub = "mode: PROTECT DEADLINES"
    else:
        sub = "mode: MAXIMISE VALUE (deadlines are safe)"
    heading(f"Next {fmt_minutes(args.minutes)}", sub)
    print(style("→ Do now: ", "bold") + style(task_label(prob, top.task), "bold", "green")
          + style(f"  ({proj_label(prob, top.task)})", "grey"))
    print(f"  P50 {fmt_minutes(top.p50)} · P80 {fmt_minutes(top.p80)} — {top.reason}")
    if top.fits == "no":
        pct_done = min(99, args.minutes / top.p50 * 100)
        print(style(f"  It won't finish in {fmt_minutes(args.minutes)}: expect ~{pct_done:.0f}% done. "
                    f"Log progress with `log {prob.task_ids[top.task]} <minutes>`.", "yellow"))
    rows = []
    for s in out["ranked"][:8]:
        word, col = FIT_WORDS[s.fits]
        rows.append([prob.task_ids[s.task], prob.labels[s.task], proj_label(prob, s.task),
                     fmt_minutes(s.p50), fmt_minutes(s.p80), style(word, col), s.reason])
    print()
    table(["ID", "Ready task", "Project", "P50", "P80", "Window", "Why"], rows, "rllrrll", flex=6)
    bundle = out["bundle"]
    if bundle and [b.task for b in bundle] != [top.task]:
        total = sum(s.p80 for s in bundle)
        names = " + ".join(f"#{prob.task_ids[s.task]}" for s in bundle)
        print(style(f"\nOr fill the slot: {names} (≤ {fmt_minutes(total)} at P80) — best combination by knapsack.", "cyan"))


def _trend(d):
    if d > 0.02:
        return style(f"▲{d * 100:.0f}", "green")
    if d < -0.02:
        return style(f"▼{-d * 100:.0f}", "red")
    return "="


def cmd_risk(args):
    st = open_store(args)
    prob = build(args, st)
    now = get_now(args)
    fc = analysis.forecast(prob, args.runs)
    prev = st.previous_snapshot(now)
    heading("Deadline forecast", f"{args.runs} simulations of you working with the Life OS policy")
    rows = []
    for c in fc.commitments:
        pid = prob.project_ids[c.project] if c.project is not None else None
        trend = _trend(c.p_on_time - prev[pid][1]) if pid in prev else ""
        p80_late = c.finish[1] > c.deadline
        rows.append([c.label, fmt_dt(c.deadline), bar(c.p_on_time), trend, fmt_dt(c.finish[0]),
                     style(fmt_dt(c.finish[1]), "red") if p80_late else fmt_dt(c.finish[1]),
                     fmt_dt(c.finish[2])])
    if rows:
        table(["Commitment", "Due", "P(on time)", "Δ", "P50 done", "P80 done", "P95 done"], rows, "lllllll", flex=0)
        print(f"\nAll deadlines met in {fc.p_all * 100:.0f}% of simulations · expected misses {fc.expected_missed:.2f}")
    else:
        print("No deadlines — everything is about value. Try `next`.")

    if fc.start_options:
        heading("Which task to start now", "same simulated futures, different first move")
        best = max(fc.start_options, key=lambda o: (o[1], -o[2]))
        rows = []
        for opt in fc.start_options:
            t, p, m = opt
            rows.append([task_label(prob, t), bar(p), f"{m:.2f}", style("← start this", "green") if opt == best else ""])
        table(["Start with", "P(all deadlines met)", "E[missed]", ""], rows, "llrl", flex=0)

    snap = {prob.project_ids[c.project]: c.p_on_time for c in fc.commitments if c.project is not None}
    st.save_snapshot(now, snap)
    for c in fc.commitments:
        if c.p_on_time < 0.5:
            render.warn(f"'{c.label}' is more likely late than not — cut scope or renegotiate the deadline now, not later.")


def cmd_bottlenecks(args):
    st = open_store(args)
    prob = build(args, st)
    fc = analysis.forecast(prob, args.runs, compare_starts=0)
    tasks, projects = analysis.bottlenecks(prob, fc, st.previous_snapshot(get_now(args)))

    heading("Task bottlenecks", "what is holding the most valuable or urgent work hostage")
    rows = []
    for t in tasks[:8]:
        buf = f"{t.slack_hours:+.1f}h" if np.isfinite(t.slack_hours) else "-"
        rows.append([prob.task_ids[t.task], prob.labels[t.task], proj_label(prob, t.task),
                     style("ready", "green") if t.ready else style("blocked", "yellow"), t.unlocks,
                     f"{t.blocked_value:.0f}", buf, f"{t.betweenness:.2f}", "●" if t.on_critical_chain else ""])
    table(["ID", "Task", "Project", "State", "Unlocks", "Blocked value", "Buffer", "Betweenness", "Crit"],
          rows, "rlllrrrrl", flex=1)

    heading("Project bottlenecks")
    rows = []
    notes = []
    for p in projects:
        name = prob.project_names[p.project]
        has_cap = np.isfinite(p.capacity)
        util = p.remaining_p80 / p.capacity if has_cap and p.capacity > 0 else None
        if util is None:
            load = "-"
        else:
            load = style(f"{util * 100:.0f}%", "red" if util > 1 else "yellow" if util > 0.8 else "green")
        rows.append([name, fmt_minutes(p.remaining_p50), fmt_minutes(p.remaining_p80),
                     fmt_minutes(p.capacity) if has_cap else "no deadline", load,
                     fmt_minutes(p.chain), f"{p.blocks_other_value:.0f}",
                     "-" if p.p_on_time is None else bar(p.p_on_time, 6),
                     "" if p.trend is None else f"{p.trend * 100:+.0f}"])
        if p.blocked_by:
            notes.append(f"'{name}' waits on other projects: {', '.join(p.blocked_by)}")
        if p.blocks_other_value > 0:
            notes.append(f"'{name}' holds up {p.blocks_other_value:.0f} value of work in other projects")
        if p.trend is not None and p.trend < -0.05:
            notes.append(f"'{name}' is slipping: P(on time) fell {-p.trend * 100:.0f} points since the last forecast")
        if util is not None and util > 0.85:
            notes.append(f"'{name}' needs {util * 100:.0f}% of the time left before its deadline (alone)")
    table(["Project", "Left P50", "Left P80", "Time to due", "Load", "Chain", "Blocks", "P(on time)", "Δ"],
          rows, "lrrrrrrll", flex=0)
    for n in notes:
        render.warn(n)


def cmd_contention(args):
    st = open_store(args)
    prob = build(args, st)
    windows, conflicts, shared = analysis.contention(prob)
    heading("Commitments competing for the same time", "P80 work vs expected available time")
    if not windows:
        print("No deadlines, so nothing competes.")
        return
    rows = []
    for w in windows:
        load = w.cumulative / w.capacity if w.capacity > 0 else np.inf
        col = "red" if load > 1 else "yellow" if load > 0.8 else "green"
        rows.append([w.label, fmt_dt(w.deadline), fmt_minutes(w.capacity), fmt_minutes(w.own),
                     fmt_minutes(w.cumulative), style(f"{load * 100:.0f}%", col)])
    table(["Commitment", "Due", "Time available", "Needs alone", "Needs incl. earlier", "Load"], rows, "llrrrr", flex=0)
    print(style("\n'Needs incl. earlier' = this deadline plus everything due before it: you are one person.", "grey"))
    for a, b, joint, cap in conflicts:
        render.warn(f"'{a}' and '{b}' each fit alone, but together need {fmt_minutes(joint)} "
                    f"in {fmt_minutes(cap)} — they are competing.")
    for i, users in shared:
        print(style("◆ hidden deadline: ", "cyan") + f"{task_label(prob, i)} ({proj_label(prob, i)}) "
              f"is needed by {', '.join(users)}")


def cmd_plan(args):
    st = open_store(args)
    prob = build(args, st)
    blocks = analysis.plan(prob, args.days)
    heading(f"Plan for the next {args.days} days", "median durations, all planned windows used")
    day = None
    for b in blocks:
        if b.start.date() != day:
            day = b.start.date()
            print(style("\n" + b.start.strftime("%a %d %b"), "bold"))
        tail = style(" ✓ finishes", "green") if b.finishes else style(" …continues", "grey")
        print(f"  {b.start:%H:%M}  {fmt_minutes(b.minutes):>5}  {task_label(prob, b.task)}"
              + style(f" ({proj_label(prob, b.task)})", "grey") + tail)
    if not blocks:
        print("Nothing scheduled in this period.")


def cmd_whatif(args):
    st = open_store(args)
    now = get_now(args)
    start = now
    if args.start:
        start = parse_datetime(args.start, now)
        if len(args.start.split()) == 1 and not args.start.startswith("+"):
            start = start.replace(hour=0, minute=0)    # bare day = from the start of that day, not 23:59
    w = analysis.whatif(st, now, args.lose, start, args.days, args.runs)
    heading(f"What if you lose {fmt_minutes(args.lose)} from {fmt_dt(start)}?")
    after = {c.label: c for c in w.after.commitments}
    rows = []
    for c in w.before.commitments:
        a = after.get(c.label)
        if not a:
            continue
        d = a.p_on_time - c.p_on_time
        rows.append([c.label, fmt_dt(c.deadline), bar(c.p_on_time, 6), bar(a.p_on_time, 6),
                     style(f"{d * 100:+.0f}", "red" if d < -0.05 else "grey")])
    if rows:
        table(["Commitment", "Due", "Before", "After", "Δ pts"], rows, "lllll", flex=0)
        print(f"\nAll deadlines met: {w.before.p_all * 100:.0f}% → {w.after.p_all * 100:.0f}%")

    heading("How the plan rearranges", f"next {args.days} days")
    for name in w.deferred:
        print(style("  ↓ pushed out  ", "yellow") + name)
    for name in w.pulled_in:
        print(style("  ↑ pulled in   ", "cyan") + name)
    if not w.deferred and not w.pulled_in:
        print("  The same tasks still happen this period, just later in it.")

    if not w.shortfalls:
        render.ok("Every deadline still fits at P80 — the plan absorbs the loss by moving less urgent work later.")
        return
    heading("Still short (P80 work over expected capacity)")
    for label, m in w.shortfalls:
        render.warn(f"'{label}': {fmt_minutes(m)} short — cut that much scope, find time, or move the deadline.")
    if w.droppable:
        print("  Soft tasks in this period you could drop to free time:")
        for name, m in w.droppable[:5]:
            print(f"    - {name} ({fmt_minutes(m)})")


def cmd_calibration(args):
    st = open_store(args)
    hist = st.history()
    cal = Calibration(hist)
    heading("How good are your estimates?", f"{len(hist)} finished tasks with timings")

    def row(name, post):
        f = np.exp(post.mu)
        s = np.sqrt(post.sigma2)
        lo = np.exp(post.mu - 1.2816 * s)    # 10th / 90th percentile
        hi = np.exp(post.mu + 1.2816 * s)
        col = "red" if f > 1.15 else "green" if f < 1.05 else "yellow"
        return [name, post.n, style(f"{f:.2f}x", col), f"{lo:.2f}x – {hi:.2f}x"]

    rows = [row("all tasks", cal.global_post)]
    for tag, post in sorted(cal.tags.items(), key=lambda kv: -kv[1].n):
        rows.append(row(tag, post))
    table(["Group", "n", "Typical actual/estimate", "80% of tasks between"], rows, "lrrr")
    print(style("\nWith few data points the numbers lean on the prior (≈1.1x). They sharpen as you finish tasks "
                "with `done --took` or `log`.", "grey"))


def cmd_avail(args):
    st = open_store(args)
    now = get_now(args)
    act = args.action
    if act == "set":
        if args.day == "all":
            days = range(7)
        elif args.day == "weekdays":
            days = range(5)
        elif args.day == "weekend":
            days = range(5, 7)
        else:
            days = [WEEKDAYS.index(args.day[:3].lower())]
        parse_windows(args.windows)
        for d in days:
            st.set_weekday(d, args.windows)
        render.ok(f"Set {args.day}: {args.windows or 'off'}")
    elif act == "off":
        st.set_override(parse_datetime(args.day, now).date().isoformat(), "")
        render.ok(f"{args.day} marked as unavailable")
    elif act == "on":
        parse_windows(args.windows)
        st.set_override(parse_datetime(args.day, now).date().isoformat(), args.windows)
        render.ok(f"{args.day}: {args.windows}")
    elif act == "clear":
        st.set_override(parse_datetime(args.day, now).date().isoformat(), None)
        render.ok(f"{args.day} back to the weekly template")
    elif act == "reliability":
        st.set_setting("reliability_mean", str(args.mean))
        if args.conc:
            st.set_setting("reliability_conc", str(args.conc))
        render.ok(f"Reliability set to {args.mean:.0%}")

    heading("Availability")
    weekly = st.weekly()
    total = 0
    for d in range(7):
        mins = ui.window_minutes(weekly.get(d, ""))
        total += mins
        print(f"  {WEEKDAYS[d].title()}  {weekly.get(d) or 'off':<28} {fmt_minutes(mins)}")
    rel = float(st.setting("reliability_mean"))
    print(f"  {'':5}{'':28} {fmt_minutes(total)}/week planned · ~{fmt_minutes(total * rel)} expected "
          f"(reliability {rel:.0%})")
    for day, w in sorted(st.overrides().items()):
        print(f"  {day}  {w or 'off'}")


def cmd_demo(args):
    from .demo import load_demo
    if os.path.expanduser(args.db) == os.path.expanduser(DEMO_DB):
        # demo db is throwaway, always rebuild it from scratch
        path = os.path.expanduser(DEMO_DB)
        if os.path.exists(path):
            os.remove(path)
    st = open_store(args)
    if st.tasks(include_closed=True) and not args.force:
        raise ValueError(f"{args.db} already has tasks. Use --force or a different --db.")
    load_demo(st, get_now(args))
    render.ok(f"Demo data loaded into {args.db} (separate from your own data).")
    if not getattr(args, "from_shell", False):
        print("Explore it with " + style("python main.py --demo next 40", "bold") + " or "
              + style("python main.py --demo shell", "bold") + ". Inside the shell, type "
              + style("demo", "bold") + " to switch to it and " + style("mydata", "bold") + " to switch back.")


def cmd_setup(args):
    st = ui.setup_wizard(open_store(args), get_now(args))
    if st.tasks():
        _summary(args)


def cmd_today(args):
    ui.checkin_flow(open_store(args), get_now(args))
    _summary(args)


def _summary(args):
    # the two things you need every day: what to do now + how the deadlines look
    st = open_store(args)
    if not st.tasks():
        print("\nNo open tasks. Add one with " + style("add", "bold") + ".")
        return
    cmd_next(argparse.Namespace(**{**vars(args), "minutes": getattr(args, "minutes", None) or 40}))
    if any(t.deadline for t in st.tasks()) or any(p.deadline for p in st.projects()):
        cmd_risk(argparse.Namespace(**{**vars(args), "runs": 500}))


def cmd_reset(args):
    st = open_store(args)
    if not args.yes and not ui.yes(f"Move {st.path} aside and start empty? (a backup is kept)", False):
        print("Nothing changed.")
        return
    render.ok(f"Backed up to {ui.backup_and_reset(st)}. Type `setup` (or run main.py again) to start over.")


def cmd_home(args):
    # no command: first time -> wizard, new day -> check-in, then the shell either way
    st = open_store(args)
    now = get_now(args)
    first_time = st.setting_or("setup_done", "") != "1"
    if first_time and (not st.tasks(include_closed=True) or ui.looks_like_demo(st)):
        cmd_setup(args)
    elif ui.needs_checkin(st, now) and st.tasks(include_closed=True):
        if now.hour < 12:
            greet = "morning"
        elif now.hour < 18:
            greet = "afternoon"
        else:
            greet = "evening"
        if ui.yes(f"Good {greet} — do today's check-in?", True):
            cmd_today(args)
        else:
            st.set_setting("last_checkin", now.date().isoformat())
    cmd_shell(args)


def cmd_experiment(args):
    from research.experiment import run_cli
    run_cli(args)


SHELL_HELP = """
  Adding things (each asks you questions; flags are optional shortcuts)
    add                    a task                 project add      a project and its steps
    done                   finish tasks           log              record time spent
    edit <id>              change a task          drop <id>        abandon a task
    avail                  your weekly hours      avail off fri    a day you can't work
    today                  daily check-in         setup            redo the first-run setup

  Asking questions
    next 40                best use of the next 40 minutes
    risk                   deadline odds + which task to start to avoid a disaster
    bottlenecks            what's holding everything up
    whatif --lose 180      if I lose 3 hours, what should change?
    contention             commitments fighting for the same time
    plan                   day-by-day plan        ls / show <id>   your tasks
    calibration            how accurate your estimates are

  Example data
    demo                   switch to the demo data (a student's coursework and applications)
    mydata                 switch back to your own data

  help all = every option · quit = leave
"""


def _same_file(a, b):
    return os.path.abspath(os.path.expanduser(a)) == os.path.abspath(os.path.expanduser(b))


def cmd_shell(args):
    print(style("Life OS shell", "bold", "cyan") + style("  — type a command (e.g. `next 40`), `help`, or `quit`", "grey"))
    parser = make_parser()
    mine = DEFAULT_DB if _same_file(args.db, DEMO_DB) else args.db
    current = args.db
    while True:
        prompt = "lifeos(demo)› " if _same_file(current, DEMO_DB) else "lifeos› "
        try:
            line = input(style(prompt, "cyan")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line in ("quit", "exit", "q"):
            break
        if not line:
            continue
        if line in ("help", "?"):
            print(SHELL_HELP)
            continue
        if line == "help all":
            parser.print_help()
            continue
        try:
            words = shlex.split(line)
        except ValueError as e:
            render.err(f"{e} (check your quotes)")
            continue
        cmd = words[0]
        if cmd == "demo":
            cmd_demo(argparse.Namespace(db=DEMO_DB, now=args.now, force=True, from_shell=True))
            current = DEMO_DB
            print(style("Now using the demo data. Type `mydata` to go back to your own.", "cyan"))
        elif cmd == "mydata":
            current = mine
            print(style("Back to your own data.", "cyan"))
        elif cmd not in COMMANDS:
            render.err(f"Unknown command '{cmd}'. Type help to see what's available.")
        else:
            argv = ["--db", current]
            if args.now:
                argv += ["--now", args.now]
            main(argv + words)


def make_parser():
    p = argparse.ArgumentParser(prog="main.py", description="Life OS — a personal decision engine.")
    p.add_argument("--db", default=None, help=f"SQLite file (default {DEFAULT_DB} or $LIFEOS_DB)")
    p.add_argument("--demo", action="store_true", help=f"use the example database ({DEMO_DB})")
    p.add_argument("--now", default=os.environ.get("LIFEOS_NOW"), help="pretend it is this time, e.g. '2026-12-01 17:00'")
    sub = p.add_subparsers(dest="cmd")
    p.set_defaults(func=cmd_home)

    s = sub.add_parser("project", help="add / edit / rm / ls projects")
    s.add_argument("action", choices=["add", "edit", "rm", "ls"], nargs="?", default="ls")
    s.add_argument("name", nargs="?")
    s.add_argument("--due")
    s.add_argument("--value", type=float, default=None)
    s.add_argument("--strict", action=argparse.BooleanOptionalAction, default=None,
                   help="all-or-nothing deadline (an application that closes): may be given up if lost")
    s.set_defaults(func=cmd_project)

    # add and edit share these
    def task_opts(s, required_est):
        s.add_argument("-e", "--est", required=required_est,
                       help="minutes: '45', range '30-90', or low/likely/high '30/45/90' (h suffix ok)")
        s.add_argument("-p", "--project")
        s.add_argument("--due", help="2026-12-05, fri, '+3d', 'fri 17:00'")
        s.add_argument("-v", "--value", type=float, default=None, help="1..10 (default 5)")
        s.add_argument("-t", "--tags", help="comma separated, e.g. code,maths")

    s = sub.add_parser("add", help="add a task (no arguments = guided)")
    s.add_argument("title", nargs="?")
    task_opts(s, False)
    s.add_argument("-a", "--after", help="ids this task depends on, e.g. 3,4")
    s.set_defaults(func=cmd_add)

    s = sub.add_parser("edit", help="change a task")
    s.add_argument("id", type=int)
    s.add_argument("--title")
    task_opts(s, False)
    s.set_defaults(func=cmd_edit)

    s = sub.add_parser("dep", help="make a task depend on others (or --remove)")
    s.add_argument("id", type=int)
    s.add_argument("--on", required=True)
    s.add_argument("--remove", action="store_true")
    s.set_defaults(func=cmd_dep)

    s = sub.add_parser("log", help="log minutes worked on a task")
    s.add_argument("id", type=int, nargs="?")
    s.add_argument("minutes", type=float, nargs="?")
    s.set_defaults(func=cmd_log)

    s = sub.add_parser("done", help="mark tasks done (use --took to teach the estimator)")
    s.add_argument("id", nargs="?")
    s.add_argument("--took", type=float)
    s.set_defaults(func=cmd_done)

    s = sub.add_parser("drop", help="drop (or --delete) tasks")
    s.add_argument("id")
    s.add_argument("--delete", action="store_true")
    s.set_defaults(func=cmd_drop)

    s = sub.add_parser("ls", help="list tasks")
    s.add_argument("-p", "--project")
    s.add_argument("--all", action="store_true")
    s.set_defaults(func=cmd_ls)

    s = sub.add_parser("show", help="details and beliefs for one task")
    s.add_argument("id", type=int)
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("next", help="best use of the next N minutes")
    s.add_argument("minutes", type=float, nargs="?", default=40)
    s.set_defaults(func=cmd_next)

    s = sub.add_parser("risk", help="Monte Carlo deadline forecast + what to start now")
    s.add_argument("--runs", type=int, default=1000)
    s.set_defaults(func=cmd_risk)

    s = sub.add_parser("bottlenecks", help="tasks and projects holding things up")
    s.add_argument("--runs", type=int, default=400)
    s.set_defaults(func=cmd_bottlenecks)

    s = sub.add_parser("contention", help="commitments competing for the same time")
    s.set_defaults(func=cmd_contention)

    s = sub.add_parser("plan", help="day-by-day plan")
    s.add_argument("--days", type=int, default=7)
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("whatif", help="what if I lose N minutes?")
    s.add_argument("--lose", type=float, required=True, help="minutes lost")
    s.add_argument("--from", dest="start", help="when the loss starts (default now), e.g. tomorrow")
    s.add_argument("--days", type=int, default=7)
    s.add_argument("--runs", type=int, default=600)
    s.set_defaults(func=cmd_whatif)

    s = sub.add_parser("calibration", help="how accurate your estimates are")
    s.set_defaults(func=cmd_calibration)

    s = sub.add_parser("avail", help="show / set availability")
    s.add_argument("action", nargs="?", default="show", choices=["show", "set", "off", "on", "clear", "reliability"])
    s.add_argument("day", nargs="?", help="mon..sun, weekdays, weekend, all — or a date for off/on/clear")
    s.add_argument("windows", nargs="?", default="", help="'17:00-19:00,20:00-21:00'")
    s.add_argument("--mean", type=float, default=0.8)
    s.add_argument("--conc", type=float)
    s.set_defaults(func=cmd_avail)

    s = sub.add_parser("demo", help="load example data")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("experiment", help="run the research experiment")
    s.add_argument("--scenarios", type=int, default=300)
    s.add_argument("--reps", type=int, default=4, help="random futures per scenario")
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    s.add_argument("--out", default=str(ROOT / "research" / "experiment_results.csv"))
    s.set_defaults(func=cmd_experiment)

    s = sub.add_parser("shell", help="interactive prompt")
    s.set_defaults(func=cmd_shell)

    s = sub.add_parser("setup", help="guided setup: your hours, projects and tasks")
    s.set_defaults(func=cmd_setup)

    s = sub.add_parser("today", help="daily check-in, then what to do now")
    s.set_defaults(func=cmd_today)

    s = sub.add_parser("reset", help="back up your database and start empty")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_reset)
    return p


# names the shell accepts. a bit hacky (private argparse attrs) but saves keeping a second list
COMMANDS = set(make_parser()._subparsers._group_actions[0].choices)


def _bring_over_old_data(db):
    # older versions kept the db in ~/.lifeos. copy (not move!) it into data/ the first time
    old = Path(OLD_DB).expanduser()
    if _same_file(db, DEFAULT_DB) and not Path(db).exists() and old.exists():
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, db)
        render.ok(f"Copied your existing data from {old} into {db}.")


def main(argv=None):
    parser = make_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    if args.db is None:
        args.db = DEMO_DB if (args.demo or args.cmd == "demo") else DEFAULT_DB
    _bring_over_old_data(args.db)
    try:
        args.func(args)
    except ui.Cancelled:
        render.warn("Stopped. Everything you finished entering is saved; the half-typed item is not.")
        return 1
    except (ValueError, CycleError) as e:
        render.err(str(e))
        return 1
    except BrokenPipeError:      # e.g. `python main.py ls | head`
        return 0
    return 0
