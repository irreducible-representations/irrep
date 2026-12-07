from packaging.version import parse, Version
from pathlib import Path
import os

# GPAW is an optional dependency, but conftest.py is imported before anything is
# collected, so importing it here unconditionally hides the WHOLE suite when it is
# missing -- not only the tests that need it. The modules that do need it skip
# themselves with pytest.importorskip.
try:
    import gpaw
except ImportError:
    gpaw = None

TEST_FILES_PATH = Path(__file__).parents[2] / "examples"
REF_DATA_PATH = Path(__file__).parents[0] / "ref_data"
TMP_DATA_PATH = Path(__file__).parents[0] / "tmp_data"
if not os.path.exists(TMP_DATA_PATH):
    os.makedirs(TMP_DATA_PATH)


if gpaw is None:
    GPAW_VERSION = None
elif parse(gpaw.__version__) >= Version("26.0.0"):
    GPAW_VERSION = 26
else:
    GPAW_VERSION = 25


CALC_TYPE_LIST = [] if GPAW_VERSION is None else ["OLD"]
if GPAW_VERSION == 26:
    CALC_TYPE_LIST += ["NEW", "LEGACY"]
