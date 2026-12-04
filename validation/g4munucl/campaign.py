"""Task list of the muonNuclear Geant4 references: one line per shard, `PARTICLE Z T_MeV N SEED OUT`.

    python validation/g4munucl/campaign.py TASKS.txt [--campaign validation/g4munucl/campaign.json] [--scale 0.01]
        [--set train|heldout|all]

Each shard runs `munucl vertex <physics_list> PARTICLE Z T_MeV N SEED OUT [PMIN_MeV]` (munucl.cc, one Geant4 thread).
The training set builds the library (hepsimkernels.munuclear build); the held-out set (other muon energies, other seeds)
is used only by compare.py. Seeds: seed_base + 1e7 * particle index + 1e6 * set + 1e4 * element index
+ 100 * energy index + shard (shards per point below 100, elements below 100, energies below 100).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tasks(campaign: dict, scale: float = 1.0, which: str = "all") -> list[str]:
    out = []
    sets = [("train", 0), ("heldout", 1)] if which == "all" else [(which, 0 if which == "train" else 1)]
    for name, si in sets:
        block = campaign[name]
        for pi, part in enumerate(campaign.get("particles", ["mu-"])):
            tag = {"mu-": "mum", "mu+": "mup"}[part]
            for zi, z in enumerate(campaign["elements_z"]):
                for ti, t_gev in enumerate(block["T_GeV"]):
                    events = max(1, int(round(block["events"] * scale)))
                    per = campaign["shard_events"]
                    shards = [per] * (events // per) + ([events % per] if events % per else [])
                    assert len(shards) < 100 and zi < 100 and ti < 100
                    for s, n in enumerate(shards):
                        seed = campaign["seed_base"] + 10_000_000 * pi + 1_000_000 * si + 10_000 * zi + 100 * ti + s
                        stem = f"{name}_{tag}_z{z:03d}_t{t_gev:g}GeV_{s:03d}"
                        out.append(f"{part} {z} {t_gev * 1e3:.10g} {n} {seed} {stem}.txt")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--campaign", type=Path, default=HERE / "campaign.json")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--set", default="all", choices=("train", "heldout", "all"))
    a = ap.parse_args()
    lines = tasks(json.loads(a.campaign.read_text()), a.scale, a.set)
    a.tasks.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} shards -> {a.tasks}")


if __name__ == "__main__":
    main()
