# click Run on this to run all the tests.
# needs pytest (separate from numpy/scipy/networkx):  python3 -m pip install pytest
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

try:
    import pytest
except ModuleNotFoundError:
    sys.exit(f"The tests need pytest. Install it in a terminal with:\n\n"
             f"    {sys.executable} -m pip install pytest\n")

if __name__ == "__main__":
    # no:cacheprovider = don't leave a .pytest_cache folder lying around
    code = pytest.main([str(HERE), "-q", "-p", "no:cacheprovider"])
    if code:
        sys.exit(int(code))
