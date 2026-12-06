# terminal output - colours, tables, the little probability bars. no dependencies.
# colour switches itself off when piped, in IDLE, or with NO_COLOR set

import os
import re
import shutil
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
CODES = {"bold": "1", "dim": "2", "under": "4", "red": "31", "green": "32", "yellow": "33",
         "blue": "34", "magenta": "35", "cyan": "36", "grey": "90"}


def color_on():
    # IDLE says it's a tty but prints the escape codes as junk
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR") and "idlelib" not in sys.modules


def style(text, *names):
    text = str(text)
    if not names or not color_on():
        return text
    return "\x1b[" + ";".join(CODES[n] for n in names) + "m" + text + "\x1b[0m"


def vlen(s):
    # visible length, ignoring colour codes (otherwise the table columns go wonky)
    return len(ANSI.sub("", s))


def heading(title, sub=""):
    print()
    line = style(title, "bold", "cyan")
    if sub:
        line += style("  " + sub, "grey")
    print(line)
    print(style("─" * min(78, max(vlen(title) + vlen(sub) + 2, 20)), "grey"))


def table(headers, rows, align=None, flex=None):
    # align = one char per column, l or r. flex = index of the column that gets
    # squashed (and cut with …) if the table is wider than the terminal
    rows = [[str(c) for c in r] for r in rows]
    align = align or "l" * len(headers)
    widths = []
    for i, h in enumerate(headers):
        widths.append(max([vlen(h)] + [vlen(r[i]) for r in rows]))
    term = shutil.get_terminal_size((100, 24)).columns
    total = sum(widths) + 2 * (len(widths) - 1)
    if flex is not None and total > term:
        widths[flex] = max(12, widths[flex] - (total - term))
        rows = [[_cut(c, widths[flex]) if i == flex else c for i, c in enumerate(r)] for r in rows]

    def line(cells):
        out = []
        for i, c in enumerate(cells):
            pad = " " * (widths[i] - vlen(c))
            out.append(pad + c if align[i] == "r" else c + pad)
        return "  ".join(out).rstrip()

    print(style(line(headers), "bold"))
    for r in rows:
        print(line(r))


def _cut(s, w):
    plain = ANSI.sub("", s)
    if len(plain) <= w:
        return s
    return plain[:w - 1] + "…"


def bar(p, width=10):
    filled = int(round(p * width))
    if p >= 0.8:
        col = "green"
    elif p >= 0.5:
        col = "yellow"
    else:
        col = "red"
    return style("█" * filled, col) + style("░" * (width - filled), "grey") + f" {p * 100:3.0f}%"


def pct(p):
    return f"{p * 100:.0f}%"


def ok(msg):
    print(style("✓ ", "green") + msg)


def warn(msg):
    print(style("! ", "yellow") + msg)


def err(msg):
    print(style("✗ ", "red") + msg, file=sys.stderr)
