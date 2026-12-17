"""Print the mudedx kinetic-energy grid [MeV], one per line: 10 per decade from 0.3 MeV (56 points, top 94.9 GeV), plus 240, 249,
251 and 260 MeV (either side of the Kokoulin threshold at 250 MeV, which the grid itself avoids: Geant4 tests T > 250
MeV) and 950 and 1050 MeV."""
import numpy as np

T = np.unique(np.r_[0.3 * 10 ** (np.arange(56) / 10), 240.0, 249.0, 251.0, 260.0, 950.0, 1050.0])
print("\n".join(f"{t:.6g}" for t in T if t <= 1.0e5 * (1 + 1e-9)))
