r"""
energy_analysis.py — the five-substrate energy comparison.

    energy per decision = (operations the decision needs) x (energy per operation)
                          \_______  MEASURED  _______/     \___ SEE BELOW ___/

The two factors come from different places and this file never lets them blur:

  * OPERATIONS PER DECISION is MEASURED here, by counting synaptic events in the running
    simulation. Any substrate executing THIS workload performs this many synaptic events,
    so the count carries across substrates unchanged. This is the honest half we own.
    It is NOT, however, a constant of the task: a trained network keeps the paddle near
    the ball, |error| falls, and sensory drive falls with it -- so the count differs by
    ~1.8x between the trained condition and the ablation controls. The figure prices the
    learning condition's workload and prints the per-condition spread on every run.

  * ENERGY PER OPERATION is TAKEN FROM PUBLISHED SOURCES for CPU-native, GPU, neuromorphic
    and biological (see citations.py, where each figure sits beside its source, a verbatim
    quote, and its derivation). We measured none of them.

  * For the Python simulation only, energy per decision is MEASURED end-to-end on this
    laptop (section 4a method below).

So: ONE substrate is measured, FOUR are projections. Nothing here shows that this
simulation saves energy -- it shows the opposite, and that is the point. Running spiking
neurons in a Python interpreter is the worst case, and it is included precisely so the
comparison is not flattering to itself.

Commands
--------
    python energy_analysis.py                  full analysis + figure   (fast)
    python energy_analysis.py --isolation-test section 4a verification: rerun the
                                               measurement under heavy background load and
                                               check the per-operation figure holds  (slow)

Optional dependency: psutil (better CPU-time and process accounting). Absent -> falls back
to time.process_time, which is in the standard library. Nothing here is required for the
scientific results.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import citations
import figstyle
from neuron_pong import DECISION_WINDOW_MS, NetworkConfig, run_session

OUT = Path("outputs")

N_TRIALS = 7               # >= 5 required by section 4a
DECISIONS_PER_TRIAL = 400  # long enough to dominate setup cost, short enough to repeat
MEASURE_SEED = 101         # fixed: the WORKLOAD is deterministic even though its ENERGY is not

#: Fallback power assumption, used ONLY when no hardware energy counter is available.
#: Stated as a RANGE and labelled an estimate everywhere it appears. This bracket is for
#: one active core of a modern laptop-class CPU under sustained load.
ASSUMED_CORE_POWER_W_LOW = 2.0
ASSUMED_CORE_POWER_W_HIGH = 8.0


# ======================================================================================
# Section 4a — measuring OUR process, not the whole machine
# ======================================================================================

def detect_energy_counter() -> tuple[str, str]:
    """
    Pick the best available energy measurement path and say plainly which one it is.

    Returns (method_key, human_readable_note).

    Tier 1  intel_rapl    Linux + Intel/AMD RAPL via powercap. A real package-energy
                          counter in joules. Preferred.
    Tier 2  powermetrics  macOS with root. Reports real CPU package power.
    Tier 3  cpu_time      Everywhere else. Process CPU-time multiplied by a STATED power
                          assumption. This is an ESTIMATE, not a measurement, and is
                          labelled as such in every output.
    """
    rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    if rapl.exists():
        try:
            int(rapl.read_text().strip())
            return "intel_rapl", f"Intel RAPL package counter at {rapl} (real joules)"
        except (OSError, ValueError):
            pass

    if platform.system() == "Darwin":
        try:
            r = subprocess.run(["powermetrics", "--samplers", "cpu_power", "-n", "1",
                                "-i", "200"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and "Package" in r.stdout:
                return "powermetrics", "macOS powermetrics CPU package power (real watts)"
        except (OSError, subprocess.SubprocessError):
            pass
        return ("cpu_time",
                "no hardware energy counter available: Intel RAPL does not exist on Apple "
                "silicon, and macOS `powermetrics` requires root. Falling back to process "
                "CPU-time x a stated power assumption -- an ESTIMATE, not a measurement.")

    return ("cpu_time",
            "no hardware energy counter available on this platform. Falling back to process "
            "CPU-time x a stated power assumption -- an ESTIMATE, not a measurement.")


def pin_cpu_affinity() -> str:
    """
    Reduce scheduling noise by pinning to fixed cores (section 4a). Not available on
    macOS, which does not expose thread-to-core affinity to user processes -- we say so
    rather than pretending it happened.
    """
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {0})
            return "pinned to CPU 0 via os.sched_setaffinity"
        except OSError:
            return "os.sched_setaffinity present but failed; not pinned"
    return ("CPU affinity NOT pinned: os.sched_setaffinity is unavailable on this platform "
            "(macOS does not expose it). Contention is mitigated by using process CPU-time "
            "and by reporting the MINIMUM over trials instead of the mean.")


def process_cpu_seconds() -> float:
    """CPU seconds consumed by THIS process only -- never wall-clock."""
    try:
        import psutil
        t = psutil.Process().cpu_times()
        return float(t.user + t.system)
    except Exception:
        return float(time.process_time())


def _read_rapl_uj() -> int:
    return int(Path("/sys/class/powercap/intel-rapl:0/energy_uj").read_text().strip())


def run_workload(n_decisions: int) -> tuple[float, int]:
    """
    The thing being measured: n_decisions of the real closed loop.

    Returns (cpu_seconds_consumed, synaptic_ops_performed). The workload is fixed by
    MEASURE_SEED, so the OPERATION COUNT is identical on every machine and every run even
    though the ENERGY is not.
    """
    t0 = process_cpu_seconds()
    r = run_session(n_decisions, seed=MEASURE_SEED)
    t1 = process_cpu_seconds()
    return t1 - t0, int(r.synaptic_ops.sum())


def measure_simulation_energy(method: str, n_trials: int = N_TRIALS,
                              verbose: bool = True) -> dict:
    """
    Measure the marginal energy this simulation costs on THIS machine.

    Implements every requirement of section 4a that this hardware permits:
      * CPU-time, not wall-clock, so a busy machine does not inflate the number
      * a null-workload baseline is subtracted, removing import and setup cost
      * a warm-up run before timing
      * N >= 5 trials; MINIMUM and MEDIAN both reported (contention only ever adds cost,
        so the minimum is the cleanest estimate of the true isolated cost)
      * the result is normalised per synaptic operation
      * every assumption is printed beside the number
    """
    if verbose:
        print("  warm-up (not timed) ...")
    run_workload(60)

    # ---- baseline: the same harness doing (almost) no decisions. Subtracting this
    # ---- removes interpreter start-up, imports and allocation from the figure.
    base_trials = [run_workload(1)[0] for _ in range(3)]
    baseline_cpu_s = min(base_trials)

    trials = []
    for i in range(n_trials):
        if method == "intel_rapl":
            e0 = _read_rapl_uj()
            cpu_s, ops = run_workload(DECISIONS_PER_TRIAL)
            e1 = _read_rapl_uj()
            joules = (e1 - e0) / 1e6
        else:
            cpu_s, ops = run_workload(DECISIONS_PER_TRIAL)
            joules = float("nan")   # filled in from the power assumption below
        net_cpu_s = max(cpu_s - baseline_cpu_s, 1e-9)
        trials.append({"cpu_seconds": net_cpu_s, "ops": ops, "joules": joules})
        if verbose:
            print(f"    trial {i+1}/{n_trials}: {net_cpu_s*1000:8.1f} ms CPU, {ops:,} ops")

    ops = trials[0]["ops"]
    assert all(t["ops"] == ops for t in trials), \
        "workload is not deterministic across trials -- this must never happen"

    cpu_times = [t["cpu_seconds"] for t in trials]
    cpu_min, cpu_med = min(cpu_times), statistics.median(cpu_times)

    if method == "intel_rapl":
        js = [t["joules"] for t in trials]
        j_min, j_med = min(js), statistics.median(js)
        j_low_min, j_high_min = j_min, j_min
        energy_note = "measured with Intel RAPL package counters"
    else:
        # ESTIMATE: process CPU-seconds x an assumed active-core power, carried as a range
        j_low_min = cpu_min * ASSUMED_CORE_POWER_W_LOW
        j_high_min = cpu_min * ASSUMED_CORE_POWER_W_HIGH
        j_min = math.sqrt(j_low_min * j_high_min)
        j_med = math.sqrt((cpu_med * ASSUMED_CORE_POWER_W_LOW)
                          * (cpu_med * ASSUMED_CORE_POWER_W_HIGH))
        energy_note = (f"ESTIMATED as process CPU-time x an assumed {ASSUMED_CORE_POWER_W_LOW}"
                       f"-{ASSUMED_CORE_POWER_W_HIGH} W active-core power (no hardware counter "
                       f"available)")

    return {
        "method": method,
        "energy_note": energy_note,
        "n_trials": n_trials,
        "decisions_per_trial": DECISIONS_PER_TRIAL,
        "baseline_cpu_seconds_subtracted": baseline_cpu_s,
        "synaptic_ops_total": ops,
        "cpu_seconds_min": cpu_min,
        "cpu_seconds_median": cpu_med,
        "joules_min": j_min,
        "joules_median": j_med,
        "joules_per_op_low": j_low_min / ops,
        "joules_per_op_high": j_high_min / ops,
        "joules_per_op_min": j_min / ops,
        "joules_per_op_median": j_med / ops,
        "cpu_seconds_per_op": cpu_min / ops,
    }


# ======================================================================================
# Section 4a verification — does background load move the number?
# ======================================================================================

_BURNER = (
    "import time\n"
    "t=time.time()\n"
    "x=0.0\n"
    "while time.time()-t < 120:\n"
    "    x += sum(i*i for i in range(20000))\n"
)


def _spawn_burners(n: int) -> list:
    return [subprocess.Popen([sys.executable, "-c", _BURNER],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(n)]


def _kill(procs: list) -> None:
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


def isolation_test() -> dict:
    """
    Section 4a verification: deliberately contend for the CPU and see whether the
    per-operation figure holds.

    We sweep the background load rather than running a single pass/fail, because the
    single-load version answers the wrong question. What a reader needs to know is not
    "did it survive one arbitrary stress level" but "how far does the number move, and at
    what point does it start to move". The sweep answers both.

    TWO verdicts are reported, and both are declared BEFORE the numbers are seen:

      STRICT     drift <= 25% at every load level, including full saturation. This is the
                 test the brief asks for.
      MATERIAL   the drift, expressed in orders of magnitude, is small compared with the
                 gap between this substrate and its nearest neighbour in the comparison.
                 This is the test that decides whether any CONCLUSION changes.

    A STRICT failure is reported as a failure. It is not tuned away.
    """
    tolerance = 0.25
    n_cores = os.cpu_count() or 4
    load_levels = [0, 2, n_cores // 2, n_cores]
    method, note = detect_energy_counter()

    print("=" * 78)
    print("SECTION 4a ISOLATION TEST — is the measurement really OUR process only?")
    print("=" * 78)
    print(f"  energy path : {note}")
    print(f"  machine     : {n_cores} cores; sweeping background load over {load_levels}")
    print(f"  criterion   : STRICT = drift <= {tolerance*100:.0f}% at every load level\n")

    levels = []
    for n_burners in load_levels:
        procs = _spawn_burners(n_burners)
        try:
            if n_burners:
                time.sleep(2.0)   # let the load ramp up
            print(f"  {n_burners:>2d} background CPU burners:")
            m = measure_simulation_energy(method, n_trials=5, verbose=False)
        finally:
            _kill(procs)
        levels.append({"n_burners": n_burners, **m})
        print(f"      {m['cpu_seconds_per_op']*1e9:7.2f} ns CPU/op   "
              f"{m['joules_per_op_min']:.3e} J/op (min over 5 trials)")

    quiet = levels[0]
    base = quiet["cpu_seconds_per_op"]
    drifts = [abs(l["cpu_seconds_per_op"] - base) / base for l in levels]
    worst = max(drifts)
    strict_pass = worst <= tolerance

    # materiality: how big is the drift next to the gap to the nearest substrate?
    drift_orders = math.log10(1.0 + worst)
    gap_orders = math.log10(
        citations.SUBSTRATES_BY_KEY["cpu_native"].energy_per_op_high
        and (quiet["joules_per_op_min"]
             / citations.SUBSTRATES_BY_KEY["cpu_native"].energy_per_op_high))
    material = drift_orders >= 0.5 * gap_orders

    print("\n" + "-" * 78)
    for l, d in zip(levels, drifts):
        print(f"  {l['n_burners']:>2d} burners : {l['cpu_seconds_per_op']*1e9:7.2f} ns/op   "
              f"drift {d*100:+6.1f}%")
    print("-" * 78)
    print(f"  STRICT   : {'PASS' if strict_pass else 'FAIL'} — worst drift {worst*100:.1f}% "
          f"vs {tolerance*100:.0f}% tolerance")
    print(f"  MATERIAL : {'AFFECTS' if material else 'does NOT affect'} any conclusion — the "
          f"drift is {drift_orders:.2f} orders of\n             magnitude, against a "
          f"{gap_orders:.2f}-order gap to the next substrate (CPU-native).")
    print("-" * 78)
    print("  Perfect per-process energy isolation is impossible on a shared consumer OS.")
    print("  This method yields a defensible MARGINAL estimate, not an absolute truth.")
    if not strict_pass:
        print("\n  HOW THIS IS HANDLED (not hidden): the worst-case drift is folded into the")
        print("  reported uncertainty of the Python-simulation bar in fig3, and the failure is")
        print("  recorded in VERIFICATION.md. The measured figure is reported as a range that")
        print("  already contains the contention effect.")

    result = {
        "tolerance": tolerance, "load_levels": load_levels, "levels": levels,
        "drifts": drifts, "worst_drift_fraction": worst,
        "strict_pass": bool(strict_pass),
        "drift_orders_of_magnitude": drift_orders,
        "gap_orders_to_next_substrate": gap_orders,
        "material_to_conclusions": bool(material),
        "interpretation": (
            "Process CPU-time is not perfectly contention-immune: under full saturation the "
            "same instruction stream takes more CPU-seconds because of shared cache and "
            "memory-bandwidth pressure and SoC frequency management. The drift is bounded and "
            "small relative to the order-of-magnitude gaps the comparison actually claims."),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "results_isolation_test.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT/'results_isolation_test.json'}")
    return result


# ======================================================================================
# Main analysis
# ======================================================================================

def main() -> int:
    OUT.mkdir(exist_ok=True)
    if "--isolation-test" in sys.argv:
        r = isolation_test()
        # Exit non-zero only if the drift would actually change a conclusion. A strict
        # failure is still printed, recorded, and carried into VERIFICATION.md.
        return 1 if r["material_to_conclusions"] else 0
    if "--figure-only" in sys.argv:
        # redraw from saved results without re-measuring, so the figure can never drift
        # away from the numbers in results_energy.json
        make_figure(json.loads((OUT / "results_energy.json").read_text()))
        print(f"redrew {OUT/'fig3_energy_comparison.png'} from saved results")
        return 0

    net = NetworkConfig()
    method, note = detect_energy_counter()
    affinity = pin_cpu_affinity()

    print("=" * 78)
    print("EXPERIMENT 2 — energy per decision across five substrates")
    print("=" * 78)
    print("  energy per decision = (ops per decision, MEASURED here)")
    print("                      x (energy per op, FROM PUBLISHED SOURCES)\n")
    print(f"  machine     : {platform.platform()}")
    print(f"  processor   : {platform.processor() or platform.machine()}, "
          f"{os.cpu_count()} cores")
    print(f"  python      : {platform.python_version()}")
    print(f"  energy path : {note}")
    print(f"  affinity    : {affinity}\n")

    # ---------------------------------------------------- 1. MEASURED workload ------
    # The operation count is the workload of the ACTUAL REPORTED EXPERIMENT: the mean
    # over the 8 seeds of the learning condition in results_learning.json. It is read
    # from that file rather than re-simulated, so the energy figure prices exactly the
    # run that fig1 reports.
    #
    # IMPORTANT AND EASY TO OVERSTATE: this count is substrate-independent in the sense
    # that any substrate executing THIS workload performs this many synaptic events. It
    # is NOT a constant of the task -- it depends on the network's state and on the
    # condition, because sensory drive scales with |ball - paddle| and a trained network
    # keeps the paddle closer to the ball. The spread across conditions is reported below
    # so nobody mistakes it for a fixed property.
    print("  [1/3] operations per decision (measured; workload of the reported run)")
    learn_path = OUT / "results_learning.json"
    ops_by_condition, ops_source = {}, ""
    if learn_path.exists():
        L = json.loads(learn_path.read_text())
        for cond, d in L["conditions"].items():
            ops_by_condition[cond] = float(np.mean(d["mean_synaptic_ops_per_decision"]))
        ops_per_decision = ops_by_condition["learning"]
        ops_std = float(np.std(L["conditions"]["learning"]["mean_synaptic_ops_per_decision"],
                               ddof=1))
        ops_source = (f"mean over {len(L['config']['seeds'])} seeds of the learning "
                      f"condition in results_learning.json")
    else:
        r = run_session(600, seed=MEASURE_SEED)
        ops_per_decision = float(r.synaptic_ops.mean())
        ops_std = float(r.synaptic_ops.std(ddof=1))
        ops_source = ("single session, seed %d (results_learning.json not found -- run "
                      "run_experiment.py first for the reported workload)" % MEASURE_SEED)
    print(f"        {ops_per_decision:,.0f} +/- {ops_std:,.0f} synaptic operations per decision")
    print(f"        source: {ops_source}")
    if ops_by_condition:
        spread = ", ".join(f"{k} {v:,.0f}" for k, v in ops_by_condition.items())
        lo, hi = min(ops_by_condition.values()), max(ops_by_condition.values())
        print(f"        NOT a constant of the task — per condition: {spread}")
        print(f"        ({hi/lo:.2f}x spread; a trained paddle tracks the ball, so |error| "
              f"and therefore sensory drive fall)")
    print(f"        (network: {net.n_total} neurons, {net.n_sensory}x{net.n_motor} plastic "
          f"synapses, T = {DECISION_WINDOW_MS:.0f} ms)\n")

    # ---------------------------------------------------- 2. MEASURED sim energy ----
    print(f"  [2/3] measuring this simulation's own energy ({N_TRIALS} trials)")
    sim = measure_simulation_energy(method)
    print(f"        min    {sim['joules_per_op_min']:.3e} J per synaptic operation")
    print(f"        median {sim['joules_per_op_median']:.3e} J per synaptic operation")
    print(f"        {sim['energy_note']}\n")

    # ---------------------------------------------------- 3. PROJECTIONS ------------
    # If the section 4a isolation test has been run, fold its worst-case drift into the
    # measured bar's uncertainty. The isolation test FAILED its strict tolerance on this
    # machine (see VERIFICATION.md), so the honest response is to widen the measured
    # range by the drift actually observed rather than to report a tighter number.
    iso_path = OUT / "results_isolation_test.json"
    contention_drift = 0.0
    if iso_path.exists():
        try:
            contention_drift = float(json.loads(iso_path.read_text())["worst_drift_fraction"])
            print(f"\n  folding in measured contention drift of {contention_drift*100:.1f}% "
                  f"from the section 4a isolation test\n")
        except (OSError, KeyError, ValueError):
            contention_drift = 0.0
    if contention_drift == 0.0:
        print("\n  NOTE: results_isolation_test.json is absent, so NO contention drift is")
        print("  folded into the measured bar's upper bound. run_all.py does not run the")
        print("  isolation test (it deliberately loads the machine), so this is the normal")
        print("  state after a clean `python run_all.py`. Run")
        print("      python energy_analysis.py --isolation-test && python energy_analysis.py")
        print("  to get the wider, contention-aware upper bound.\n")

    print("  [3/3] pricing the same workload on each substrate")
    rows = []
    for s in citations.SUBSTRATES:
        if s.measured:
            per_op_lo = sim["joules_per_op_low"]
            per_op_hi = sim["joules_per_op_high"] * (1.0 + contention_drift)
            lo = per_op_lo * ops_per_decision
            hi = per_op_hi * ops_per_decision
        else:
            per_op_lo, per_op_hi = s.energy_per_op_low, s.energy_per_op_high
            lo = per_op_lo * ops_per_decision
            hi = per_op_hi * ops_per_decision
        rows.append({
            "key": s.key,
            "label": s.label.replace("\n", " "),
            "measured": s.measured,
            "energy_per_op_low": per_op_lo, "energy_per_op_high": per_op_hi,
            "energy_per_decision_low": lo, "energy_per_decision_high": hi,
            "energy_per_decision_mid": math.sqrt(lo * hi),
            "refs": list(s.refs), "derivation": s.derivation, "caveat": s.caveat,
        })
        tag = "MEASURED " if s.measured else "projected"
        print(f"        {tag} {s.label.replace(chr(10),' '):34s} "
              f"{fmt_j(lo):>10s} .. {fmt_j(hi):>10s} per decision")

    # ---- the honest ordering check: do any ranges overlap? -------------------------
    print("\n  ordering check (the claim is the ORDERING, so test it):")
    overlaps = []
    for a, b in zip(rows, rows[1:]):
        if a["energy_per_decision_low"] <= b["energy_per_decision_high"]:
            overlaps.append((a["key"], b["key"]))
            print(f"        OVERLAP: {a['key']} and {b['key']} ranges intersect — "
                  f"their order is NOT resolved by this analysis")
    if not overlaps:
        print("        no overlaps: every substrate's range is strictly below the previous")
    span = rows[0]["energy_per_decision_mid"] / rows[-1]["energy_per_decision_mid"]
    print(f"        span, Python-sim to biological: {span:.3g}x "
          f"({math.log10(span):.1f} orders of magnitude)")

    payload = {
        "measured": {
            "ops_per_decision_mean": ops_per_decision,
            "ops_per_decision_std": ops_std,
            "ops_per_decision_source": ops_source,
            "ops_per_decision_by_condition": ops_by_condition,
            "decision_window_ms": DECISION_WINDOW_MS,
            "n_neurons": net.n_total,
            "simulation_energy": sim,
            "machine": {"platform": platform.platform(),
                        "processor": platform.processor() or platform.machine(),
                        "cores": os.cpu_count(),
                        "python": platform.python_version()},
            "energy_counter": {"method": method, "note": note, "affinity": affinity},
        },
        "substrates": rows,
        "overlapping_pairs": overlaps,
        "contention_drift_folded_into_measured_bar": contention_drift,
        "sources_checked_on": citations.CHECKED_ON,
    }
    (OUT / "results_energy.json").write_text(json.dumps(payload, indent=2))
    make_figure(payload)
    print(f"\nwrote {OUT/'results_energy.json'} and {OUT/'fig3_energy_comparison.png'}")
    print("\n  REMINDER printed on every run: this analysis does NOT show that the "
          "simulation\n  saves energy. It shows the simulation is the most expensive option "
          "of the five.\n  The biological figure is a projection and stays one until real "
          "neuron access\n  turns it into a measurement -- which is the entire reason for the "
          "request.")
    return 0


def fmt_j(x: float) -> str:
    """Format joules with an SI prefix."""
    if not math.isfinite(x) or x <= 0:
        return "n/a"
    for unit, scale in (("J", 1), ("mJ", 1e-3), ("uJ", 1e-6), ("nJ", 1e-9),
                        ("pJ", 1e-12), ("fJ", 1e-15), ("aJ", 1e-18)):
        if x >= scale:
            return f"{x/scale:.3g} {unit}"
    return f"{x:.2e} J"


def make_figure(payload: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figstyle.apply()
    rows = payload["substrates"]
    labels = [dict((s.key, s.label) for s in citations.SUBSTRATES)[r["key"]] for r in rows]
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(10.6, 4.9))

    for i, (row, yy) in enumerate(zip(rows, y)):
        lo, hi, mid = (row["energy_per_decision_low"], row["energy_per_decision_high"],
                       row["energy_per_decision_mid"])
        colour = figstyle.SUBSTRATE_RAMP[i]
        # a RANGE bar, not a single value: none of these figures is known to one number
        ax.barh(yy, hi - lo, left=lo, height=0.46, color=colour,
                edgecolor=figstyle.SURFACE, linewidth=2,
                hatch=figstyle.MEASURED_HATCH if row["measured"] else None, zorder=3)
        ax.plot([mid], [yy], "o", ms=5, color=figstyle.SURFACE,
                markeredgecolor=colour, markeredgewidth=1.8, zorder=4)
        tag = ("measured workload,\n est. energy" if row["measured"] else "projected")
        ax.text(hi * 1.5, yy, f"{fmt_j(lo)} – {fmt_j(hi)}   ·  {tag}",
                va="center", ha="left", fontsize=8.2,
                color=figstyle.INK if row["measured"] else figstyle.INK_SOFT,
                fontweight="bold" if row["measured"] else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_yticks(y)
    ax.set_xscale("log")
    ax.set_xlim(3e-12, 3e3)
    ax.set_xlabel("energy per decision  (joules, log scale)")
    ax.set_title("Energy to make one Pong decision, priced on five substrates",
                 loc="left", fontweight="bold", fontsize=12)
    ax.grid(axis="y", visible=False)

    # State the two claims the ranges actually support -- and the one they do not.
    sim_mid = rows[0]["energy_per_decision_mid"]
    cpu_hi = rows[1]["energy_per_decision_high"]
    neuro_lo = rows[3]["energy_per_decision_low"]
    bio_hi = rows[4]["energy_per_decision_high"]
    gap_top = math.log10(sim_mid / cpu_hi)
    gap_bot = math.log10(neuro_lo / bio_hi)
    ax.text(0.0, 1.055,
            f"Supported: the Python simulation is ~{gap_top:.0f} orders of magnitude worse "
            f"than any optimised digital substrate, and biology is ~{gap_bot:.0f} orders "
            f"below the best neuromorphic silicon.\n"
            f"NOT supported: the CPU / GPU / neuromorphic ordering — those three ranges "
            f"overlap, so this analysis does not resolve which of them wins.",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
            color=figstyle.INK_SOFT)

    # The tag must not say "MEASURED energy" when no hardware energy counter existed --
    # on a machine without RAPL the energy is process CPU-time x an ASSUMED power, and a
    # figure gets screenshotted away from its caption.
    ops = payload["measured"]["ops_per_decision_mean"]
    method = payload["measured"]["energy_counter"]["method"]
    if method == "cpu_time":
        figstyle.projected_tag(
            ax, f"MEASURED workload: {ops:,.0f} synaptic ops/decision\n"
                f"ESTIMATED energy: CPU-time × assumed power (no hardware counter)",
            loc="lower right")
    else:
        figstyle.measured_tag(
            ax, f"MEASURED here: {ops:,.0f} synaptic ops/decision  ·  "
                f"energy from {method}", loc="lower right")

    fig.text(
        0.5, -0.10,
        "Each bar spans the full plausible range; the dot is its geometric mid-point. Only the "
        "hatched top bar was run on this laptop; its OPERATION COUNT is measured and its "
        "ENERGY is estimated as process CPU-time x an assumed 2-8 W (this machine exposes no "
        "hardware energy counter). The other four are "
        "PROJECTIONS: our measured operation count multiplied by a published per-operation "
        "energy (Horowitz 2014; NVIDIA H100 datasheet; Merolla 2014 / Davies 2018 / Rajendran "
        "2019; Attwell & Laughlin 2001).\n"
        "This figure does NOT show that the simulation saves energy — it shows the simulation "
        "is the WORST of the five. No biological neuron was measured for this work; the "
        "biological bar prices OUR workload at the literature's per-synaptic-event rate for "
        "idealised in-vivo grey matter, and a cultured dish on an electrode array — with its "
        "incubator and perfusion — is far less efficient than that.",
        ha="center", va="top", fontsize=7.3, color=figstyle.INK_SOFT, wrap=True)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_energy_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
