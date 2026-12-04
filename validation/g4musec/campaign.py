"""Geant4 references for musecondaries and gammasec: the musec.cc command line of every case and shard.

    python validation/g4musec/campaign.py RUN_DIR [--campaign validation/g4musec/campaign.json] [--scale 0.01]

Writes RUN_DIR/commands.txt (one `musec key=value ...` per shard, run from RUN_DIR) and RUN_DIR/campaign.json (the
cases as run). Shards alternate between halves A (even) and B (odd), with independent seeds, so B against A is the
null. --scale shrinks every case for a pilot. Decay cases get the lifetime that makes the mean decay length equal
to the slab thickness at the case's energy (about 63 % of the muons decay inside it).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MMU = 105.6583755
C_MM_PER_NS = 299.792458


def expand(campaign: dict) -> list[dict]:
    cases = []
    for c in campaign["cases"]:
        for T in c["T_MeV"]:
            case = {k: v for k, v in c.items() if k not in ("T_MeV", "thickness_mm", "events", "bias")}
            case["T_MeV"] = float(T)
            th = c["thickness_mm"]
            case["thickness_mm"] = float(th[str(int(T))] if isinstance(th, dict) else th)
            ev = c["events"]
            case["events"] = int(ev[str(int(T))] if isinstance(ev, dict) else ev)
            b = c.get("bias", "")
            case["bias"] = b.get(str(int(T)), "") if isinstance(b, dict) else b
            if c["mode"] == "decay":
                gb = (T * (T + 2 * MMU)) ** 0.5 / MMU
                case["lifetime_ns"] = case["thickness_mm"] / (gb * C_MM_PER_NS)
            tag = {"G4_Al": "al", "G4_Cu": "cu", "G4_STAINLESS-STEEL": "ss", "G4_Galactic": "vac"}[c["material"]]
            case["case"] = f"{c['mode']}_{tag}_{c['particle']}_{int(T)}"
            cases.append(case)
    return cases


def write(run: Path, campaign: dict, scale: float = 1.0) -> int:
    run.mkdir(parents=True, exist_ok=True)
    cases = expand(campaign)
    lines = []
    for ci, c in enumerate(cases):
        n = max(1, int(round(c["events"] * scale)))
        per = campaign["shard_events"]
        shards = [per] * (n // per) + ([n % per] if n % per else [])
        shards = shards if len(shards) >= 2 else [max(1, n // 2), max(1, n - n // 2)]
        if len(shards) % 2:
            shards.append(shards[-1])
        for s, k in enumerate(shards):
            args = [f"mode={c['mode']}", f"physics={campaign['physics_list']}", f"material={c['material']}",
                    f"thickness_mm={c['thickness_mm']:.6g}", f"particle={c['particle']}", f"T_MeV={c['T_MeV']:.6g}",
                    f"cut_mm={campaign['range_cut_mm']}", f"pmin={c.get('pmin', campaign['pmin_MeV'])}",
                    f"events={k}", f"seed={campaign['seed_base'] + 1000 * ci + s}", f"out={c['case']}_{s:03d}"]
            if c.get("lifetime_ns"):
                args.append(f"lifetime_ns={c['lifetime_ns']:.10g}")
            if c.get("bias"):
                args.append(f"bias={c['bias']}")
            lines.append(" ".join(args))
    (run / "commands.txt").write_text("\n".join(lines) + "\n")
    (run / "campaign.json").write_text(json.dumps({**campaign, "scale": scale, "cases": cases}, indent=1))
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
