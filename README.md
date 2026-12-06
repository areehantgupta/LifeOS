# LifeOS

A personal task manager that actually thinks about your time. It knows your projects, deadlines, what depends on what, and when you're free — and uses that to tell you what to work on right now.

```
$ python3 main.py next 40
  3  Polish and submit essay   due fri   40 min   utility 9.1
  7  Read ch4 + notes          due mon   35 min   utility 6.4
```

## What it can answer

| question | command |
|---|---|
| best thing to do in the next 40 min? | `next 40` |
| what do I start now so next week isn't a disaster? | `risk` |
| which project is becoming a bottleneck? | `bottlenecks` |
| lose 3 hours this week — what moves? | `whatif --lose 180` |
| which deadlines are fighting over the same time? | `contention` |
| is any of this better than a plain priority list? | `experiment` |

## Setup

Needs Python 3.9+. Run `python3 --version` to check. The [python.org installer](https://python.org/downloads) is the least hassle.

Install the three dependencies (once):

```
python3 -m pip install --user numpy scipy networkx
```

If pip refuses with "externally-managed-environment" (Homebrew Python does this), either add `--break-system-packages` or switch to [python.org Python](https://python.org/downloads). The packages need to go into whichever Python `main.py` actually runs — if they don't, the program tells you the exact command to fix it.

For tests, also install pytest:

```
python3 -m pip install --user pytest
```

## Running it

```
python3 main.py
```

or open `main.py` in IDLE and press F5. Nothing to build or compile.

**First time:** walks you through setup — when you can work, how much of that you actually get, your projects broken into steps, any one-off tasks.

**Every new day:** starts with a check-in — what finished, how long things really took (this is how it corrects for your estimation bias), anything new or coming up.

**Then:** tells you what to do now, shows how the deadlines look, and opens the shell.

## The shell

`help` lists everything. The main commands:

| command | does |
|---|---|
| `next [mins]` | best task for the time you have |
| `add` | add a task (asks questions one by one) |
| `project add` | add a project |
| `done <id>` | mark done |
| `log <id> <mins>` | log time without finishing |
| `edit <id>` | change anything about a task |
| `risk` | what's most likely to blow up |
| `bottlenecks` | which projects are stuck |
| `contention` | deadlines competing for the same days |
| `whatif` | what shifts if you lose/gain time |
| `experiment` | benchmark against other policies |
| `demo` | load example data to look around |
| `mydata` | go back to your own data |

Enter accepts the `[default]`. Ctrl-C cancels without saving a half-entered thing.

## Command-line flags

Everything works as a one-liner too — handy for scripts or aliases:

```
python3 main.py next 40
python3 main.py --demo risk

python3 main.py avail set weekdays "17:00-19:00,20:00-21:00"
python3 main.py avail off 2026-12-24

python3 main.py project add "RSI application" --due 2026-12-11 --value 10 --strict
