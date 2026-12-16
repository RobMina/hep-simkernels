"""Where the photoelectric tests find the Livermore data: $G4LEDATA/epics2017/phot (Geant4's default directory) when
set, else the argon fixture in tests/data/epics2017_phot/ (G4EMLOW 8.8, Z = 18; see its README). Either must hold the
argon files. EPICS2014 is the non-default livermore/phot_epics2014 under $G4LEDATA, used only by the tests of the
spline it enables (skipped without it)."""
import os
from pathlib import Path

import pytest

Z_AR = 18


def _with_argon(cands):
    for d in cands:
        if (d / f"pe-cs-{Z_AR}.dat").is_file():
            return d
    return None


def find_data():
    """epics2017/phot directory holding the argon files, or None."""
    cands = []
    if os.environ.get("G4LEDATA"):
        cands.append(Path(os.environ["G4LEDATA"]) / "epics2017" / "phot")
    cands.append(Path(__file__).resolve().parent / "data" / "epics2017_phot")
    return _with_argon(cands)


def find_epics2014():
    """$G4LEDATA/livermore/phot_epics2014 holding the argon files, or None."""
    root = os.environ.get("G4LEDATA")
    return _with_argon([Path(root) / "livermore" / "phot_epics2014"]) if root else None


DATA = find_data()
EPICS2014 = find_epics2014()
needs_data = pytest.mark.skipif(
    DATA is None, reason="Livermore photoelectric data not found: set G4LEDATA (with epics2017/phot) or restore the "
                         "argon fixture in tests/data/epics2017_phot/")
needs_epics2014 = pytest.mark.skipif(
    EPICS2014 is None, reason="the spline path needs $G4LEDATA/livermore/phot_epics2014 (Z=18), the non-default "
                              "EPICS2014 directory; not found")
