"""Where the photoelectric tests find the Livermore data: $G4LEDATA/livermore/phot_epics2014 when set, else the argon
fixture in tests/data/phot_epics2014/ (G4EMLOW 8.8, Z = 18; see its README). Either must hold the argon files."""
import os
from pathlib import Path

import pytest

Z_AR = 18


def find_data():
    """phot_epics2014 directory holding the argon files, or None."""
    cands = []
    if os.environ.get("G4LEDATA"):
        cands.append(Path(os.environ["G4LEDATA"]) / "livermore" / "phot_epics2014")
    cands.append(Path(__file__).resolve().parent / "data" / "phot_epics2014")
    for d in cands:
        if (d / f"pe-cs-{Z_AR}.dat").is_file():
            return d
    return None


DATA = find_data()
needs_data = pytest.mark.skipif(
    DATA is None, reason="Livermore photoelectric data not found: set G4LEDATA (with livermore/phot_epics2014) or "
                         "copy the phot_epics2014 files of Z=18 into tests/data/phot_epics2014/")
