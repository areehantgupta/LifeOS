# Life OS - click Run on this file.
#
# first time: short setup (free time, projects, tasks). after that it does a quick
# check-in each day and opens the shell (try `next 40`, `risk`, `help`).
#
# or one command from a terminal:
#   python3 main.py next 40
#   python3 main.py --demo risk
#
# engine/ = maths, app/ = what you see, research/ = the experiment,
# tests/ = run tests/run_tests.py, data/ = the database (made on first run)

import sys

if sys.version_info < (3, 9):
    sys.exit("Life OS needs Python 3.9 or newer; this is Python " + sys.version.split()[0] + ".")

# check these up front, otherwise a missing module is a scary traceback from deep inside engine/
try:
    import networkx  # noqa: F401
    import numpy  # noqa: F401
    import scipy  # noqa: F401
except ModuleNotFoundError as e:
    sys.exit(f"Life OS needs the '{e.name}' module, which this Python doesn't have.\n"
             f"Install all three in a terminal with:\n\n"
             f"    {sys.executable} -m pip install --user numpy scipy networkx\n\n"
             f"If that still fails (externally-managed-environment), add --break-system-packages:\n\n"
             f"    {sys.executable} -m pip install --user --break-system-packages numpy scipy networkx\n")

from app.cli import main

if __name__ == "__main__":
    code = main()
    if code:    # a clean finish just ends, only exit when there's an error code
        sys.exit(code)
