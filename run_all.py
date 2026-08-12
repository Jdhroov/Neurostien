"""
run_all.py — reproduce every scientific result and figure with one command.

    python run_all.py

Runs, in order:
    1. run_experiment.py      learning vs both ablation controls  -> fig1
    2. measure_findings.py    raster / LFP / synchrony            -> fig2
    3. energy_analysis.py     five-substrate energy comparison    -> fig3
    4. finalspark_analysis.py real neuronal recordings            -> fig4 (skips cleanly
                                                                   if data absent)

Each step's full stdout+stderr is saved to logs/<step>.log, and a summary is printed at
the end. A step that fails does not abort the others -- the failure is reported and the
final exit status is non-zero, so a partial run can never be mistaken for a clean one.

NOT run by default (it deliberately loads the machine, and takes a few minutes):

    python energy_analysis.py --isolation-test

which is the section 4a verification that the energy measurement reflects our process
rather than the whole machine. Its result is recorded in VERIFICATION.md.

DETERMINISM. Steps 1, 2 and 4, and the operation counts in step 3, are fully determined
by the fixed seeds in neuron_pong.SEEDS and must reproduce identically on any machine.
The MEASURED ENERGY in step 3 is machine- and load-dependent and will differ between
computers -- that is expected and is stated wherever it appears. Energy variability never
feeds back into the deterministic scientific figures; the two are kept separate in code.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

LOGS = Path("logs")
OUT = Path("outputs")

STEPS = [
    ("run_experiment.py", "learning vs ablation controls", ["fig1_learning_curve.png",
                                                            "results_learning.json"]),
    ("measure_findings.py", "raster / LFP / synchrony", ["fig2_findings.png",
                                                         "results_findings.json"]),
    ("energy_analysis.py", "five-substrate energy comparison",
     ["fig3_energy_comparison.png", "results_energy.json"]),
    ("finalspark_analysis.py", "real neuronal recordings (optional data)", []),
]


def main() -> int:
    LOGS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    print("=" * 78)
    print("NEURON-PONG — reproducing every result")
    print("=" * 78)
    print(f"  python {sys.version.split()[0]} · {len(STEPS)} steps · logs in {LOGS}/\n")

    results = []
    t_all = time.time()
    for i, (script, description, artefacts) in enumerate(STEPS, 1):
        log_path = LOGS / (Path(script).stem + ".log")
        print(f"[{i}/{len(STEPS)}] {script:24s} {description}")
        t0 = time.time()
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True)
        elapsed = time.time() - t0
        log_path.write_text(proc.stdout + ("\n--- stderr ---\n" + proc.stderr
                                           if proc.stderr.strip() else ""))
        ok = proc.returncode == 0
        missing = [a for a in artefacts if not (OUT / a).exists()]
        if ok and missing:
            ok = False
        status = "ok" if ok else "FAILED"
        print(f"        {status:6s} {elapsed:6.1f}s   -> {log_path}")
        if not ok:
            if missing:
                print(f"        missing expected outputs: {', '.join(missing)}")
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
            for line in tail:
                print(f"        | {line}")
        results.append((script, ok, elapsed))

    print("\n" + "-" * 78)
    print(f"TOTAL {time.time() - t_all:.1f}s")
    print("-" * 78)
    for script, ok, elapsed in results:
        print(f"  {'ok    ' if ok else 'FAILED'} {script:24s} {elapsed:6.1f}s")

    produced = sorted(p.name for p in OUT.glob("*.png"))
    print(f"\n  figures in {OUT}/: {', '.join(produced) if produced else '(none)'}")
    print(f"  results  in {OUT}/: "
          f"{', '.join(sorted(p.name for p in OUT.glob('*.json')))}")

    failed = [s for s, ok, _ in results if not ok]
    if failed:
        print(f"\n  {len(failed)} step(s) FAILED: {', '.join(failed)}")
        print("  This run is INCOMPLETE. Do not quote its numbers.")
        return 1

    print("\n  All steps completed.")
    print("  Reminder: the energy figure is ONE measurement (this Python simulation on")
    print("  this laptop) and FOUR literature projections. It does not show that the")
    print("  simulation saves energy — it shows the simulation is the worst of the five.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
