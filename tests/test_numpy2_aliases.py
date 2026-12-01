# =============================================================================
# test_numpy2_aliases.py
# guards against numpy aliases removed in numpy 2.0 in the repo's scripts.
#
# - test_no_removed_numpy_aliases: every top-level .py file is free of
#   np.infty / np.Inf / np.NINF / np.PINF / np.NaN / np.float_ (code lines;
#   comments ignored). the v1 lensed lnprobfn read np.infty on every call.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n p-dev-bw python -m pytest tests/test_numpy2_aliases.py
# =============================================================================
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
REMOVED = re.compile(r'\bnp\.(infty|Inf|NINF|PINF|NaN|float_)\b')


def code_part(line):
    return line.split('#', 1)[0]


def test_no_removed_numpy_aliases():
    hits = []
    for path in sorted(REPO.glob('*.py')):
        for ii, line in enumerate(path.read_text().splitlines(), start=1):
            if REMOVED.search(code_part(line)):
                hits.append('{}:{}: {}'.format(path.name, ii, line.strip()))
    assert hits == [], '\n'.join(hits)
