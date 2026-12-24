"""Geant4 reference of magnetised-iron muon stepping: the fieldslab.cc command line of every case and shard,
and the geometry and field of a case for the analysis.

    python validation/g4fieldslab/campaign.py RUN_DIR [--campaign validation/g4fieldslab/campaign.json] [--scale 0.05]

Writes RUN_DIR/commands.txt (one `fieldslab key=value ...` per shard, run from RUN_DIR) and RUN_DIR/campaign.json (the
cases as run). Shards alternate between halves A (even) and B (odd) with independent seeds, so B against A is the null.
--scale shrinks every case (the pilot runs 0.05: 2 x 5k per case).

Geometry (z the beam axis, y the field, x the bend plane): layers from z = 0, a "slab" case one iron plate, a "stack"
case iron plates each followed by vinyltoluene and air (the public dunendggd TMS pitch: 34 x 15 mm, 22 x 40 mm,
24 x 80 mm of iron). Fields (field.UniformRegions): "uniform", B_y = field_T over the whole box; "tms3", the TMS
simulation's layout, +field_T for |x| <= tms3_half_x_mm and -field_T outside; "none", no field (fieldslab.cc runs
without a field manager; validation/g4straightslab, whose cases have no field regions).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BIG = 1.0e5   # mm: the field regions' extent along the axes they do not limit


def plates(camp: dict, case: dict) -> list[float]:
    if case["layout"] == "slab":
        return [float(camp["slab"]["plate_mm"])]
    return [float(t) for n, t in camp["stack"]["plates"] for _ in range(int(n))]


def layers(camp: dict, case: dict) -> list[tuple[str, float, float]]:
    """(material, z0, z1) [mm] of the solid layers in z order; the rest of the box is the envelope material (air)."""
    m = camp["materials"]
    out, z = [], 0.0
    for t in plates(camp, case):
        out.append((m["plate"], z, z + t))
        z += t
        if case["layout"] == "stack":
            out.append((m["scint"], z, z + camp["stack"]["scint_mm"]))
            z += camp["stack"]["scint_mm"] + camp["stack"]["air_mm"]
    return out


def z_end(camp: dict, case: dict) -> float:
    """Back face of the box: the last plate's back face (slab) or the end of the last layer's air (stack)."""
    if case["layout"] == "slab":
        return float(camp["slab"]["plate_mm"])
    st = camp["stack"]
    return sum(plates(camp, case)) + len(plates(camp, case)) * (st["scint_mm"] + st["air_mm"])


def box(camp: dict, case: dict):
    hw = float(camp["halfwidth_mm"])
    return [-hw, -hw, float(camp["front_mm"])], [hw, hw, z_end(camp, case)]


def scint_planes(camp: dict, case: dict) -> list[float]:
    """Entry faces (z) of the scintillator layers, in order (empty for a slab case)."""
    return [z0 for name, z0, _ in layers(camp, case) if name == camp["materials"]["scint"]]


def regions(camp: dict, case: dict):
    """(lo, hi, b) of the case's field.UniformRegions."""
    b = float(camp["field_T"])
    if case["field"] == "uniform":
        return [[-BIG, -BIG, -BIG]], [[BIG, BIG, BIG]], [[0.0, b, 0.0]]
    if case["field"] == "tms3":
        hx = float(camp["tms3_half_x_mm"])
        return ([[-hx, -BIG, -BIG], [-BIG, -BIG, -BIG]], [[hx, BIG, BIG], [BIG, BIG, BIG]],
                [[0.0, b, 0.0], [0.0, -b, 0.0]])
    raise ValueError(f"unknown field layout {case['field']!r}")


def charge(case: dict) -> float:
    return {"mu-": -1.0, "mu+": 1.0}[case["particle"]]


def write(run: Path, campaign: dict, scale: float = 1.0) -> int:
    run.mkdir(parents=True, exist_ok=True)
    lines = []
    for ci, c in enumerate(campaign["cases"]):
        n = max(2, int(round(2 * c["events"] * scale)))          # both halves
        per = campaign["shard_events"]
        shards = [per] * (n // per) + ([n % per] if n % per else [])
        shards = shards if len(shards) >= 2 else [max(1, n // 2), max(1, n - n // 2)]
        if len(shards) % 2:
            shards.append(shards[-1])
        st = campaign["stack"]
        for s, k in enumerate(shards):
            args = [f"physics={campaign['physics_list']}", f"layout={c['layout']}", f"field={c['field']}",
                    f"B_T={campaign['field_T']}", f"half_x_mm={campaign['tms3_half_x_mm']}",
                    f"particle={c['particle']}", f"p_MeV={c['p_MeV']:.6g}", f"x0_mm={c['x0_mm']:.6g}",
                    f"gun_z_mm={campaign['gun_z_mm']}", f"front_mm={campaign['front_mm']}",
                    f"halfwidth_mm={campaign['halfwidth_mm']}", f"slab_mm={campaign['slab']['plate_mm']}",
                    "plates=" + ",".join(f"{int(nn)}x{t:g}" for nn, t in st["plates"]),
                    f"scint_mm={st['scint_mm']}", f"air_mm={st['air_mm']}",
                    f"events={k}", f"seed={campaign['seed_base'] + 1000 * ci + s}",
                    f"muhad_disp={int(bool(campaign.get('muhad_lateral_displacement', False)))}"]
            if float(campaign.get("max_step_mm", 0)) > 0:       # the step limit in iron (amendment 4)
                args.append(f"max_step_mm={float(campaign['max_step_mm']):g}")
            args.append(f"out={c['case']}_{'AB'[s % 2]}_{s:03d}")
            lines.append(" ".join(args))
    (run / "commands.txt").write_text("\n".join(lines) + "\n")
    (run / "campaign.json").write_text(json.dumps({**campaign, "scale": scale}, indent=1))
    return len(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--campaign", type=Path, default=Path(__file__).with_name("campaign.json"))
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args(argv)
    n = write(a.run, json.loads(a.campaign.read_text()), a.scale)
    print(f"{n} shards in {a.run}/commands.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
