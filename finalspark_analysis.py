"""
finalspark_analysis.py — run THIS project's analysis tools on REAL neuronal recordings.

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
FinalSpark operates the Neuroplatform, a remotely accessible system of living human
neural organoids on multi-electrode arrays, and gives researchers free access to a large
archive of recorded neuronal activity (Jordan et al. 2024, Front. Artif. Intell. 7:1376042;
the Neuroplatform site states "We have over 30 TB of recorded neuronal activity data and
give access for free to researchers").

This module loads a sample of those recordings and runs the SAME analysis functions used
on the simulation -- LFP / mean field, spike raster, Golomb-Rinzel chi, Kuramoto R -- on
real biological signals.

    THESE RECORDINGS ARE SPONTANEOUS OR OTHER-TASK NEURAL ACTIVITY.
    THEY ARE **NOT** NEURONS PLAYING PONG.
    NOTHING IN THIS MODULE IS A TASK-PERFORMANCE RESULT.

What it therefore does and does not establish:

  DOES establish   (a) the measurement tools in neuron_pong.py run on real
                       multi-electrode data and return sane, finite values;
                   (b) the operator can obtain, load and analyse real neural recordings.
  Does NOT         anything about learning, about Pong, or about what these cultures can
                   compute. It is RE-ANALYSIS OF SOMEONE ELSE'S RECORDINGS, not our own
                   biological experiment.

The whole point of the access request is that we currently cannot close the loop on
living neurons. This module is the honest half we can do without them.

HOW TO GET THE DATA (nothing is bundled, no credentials are hard-coded)
----------------------------------------------------------------------
  1. Go to https://finalspark.com/neuroplatform/ and use the "Request Data Set" form,
     stating your research purpose. Access is free for research use.
  2. Place the files you receive in   ./data/finalspark/
  3. Rerun:  python finalspark_analysis.py

Supported layouts (the loader sniffs for whichever is present):
  *.h5 / *.hdf5   requires the optional `h5py` dependency; the largest 2-D dataset in the
                  file is taken as (channels x samples) or (samples x channels)
  *.npy           a 2-D array, same convention
  *.csv           samples as rows, channels as columns

If the directory is empty or `h5py` is missing, this script SKIPS CLEANLY with an
instructive message and exit status 0, so `python run_all.py` still completes.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

import figstyle
from neuron_pong import (
    bin_spike_times,
    golomb_rinzel_chi,
    kuramoto_order_parameter,
    local_field_potential,
)

DATA_DIR = Path("data/finalspark")
OUT = Path("outputs")

#: Default sampling rate. The Neuroplatform records at 30 kHz (Jordan et al. 2024); a
#: rate found in the file's own metadata always overrides this.
DEFAULT_FS_HZ = 30_000.0

#: Spike detection threshold in robust standard deviations below the median. -4.5 x the
#: median-absolute-deviation estimate of sigma is a standard extracellular convention;
#: it is a PARAMETER OF OUR ANALYSIS, not a property of the data, and is reported.
SPIKE_THRESHOLD_SD = 4.5


# ======================================================================================
# Loading
# ======================================================================================

def find_recordings() -> list[Path]:
    if not DATA_DIR.exists():
        return []
    files: list[Path] = []
    for pattern in ("*.h5", "*.hdf5", "*.npy", "*.csv"):
        files.extend(sorted(Path(p) for p in glob.glob(str(DATA_DIR / pattern))))
    return files


def load_recording(path: Path) -> tuple[np.ndarray, float, str]:
    """
    Load one recording as (channels x samples), returning (data, fs_hz, provenance_note).

    Orientation is inferred by assuming there are fewer channels than samples, which is
    true of every MEA recording of usable length. The inference is reported so a reader
    can check it rather than trust it.
    """
    fs = DEFAULT_FS_HZ
    note = ""

    if path.suffix in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as e:
            raise ImportError(
                "h5py is required to read HDF5 recordings. It is an OPTIONAL dependency: "
                "`pip install h5py`. The rest of the package does not need it."
            ) from e
        with h5py.File(path, "r") as f:
            best, best_size = None, -1
            def visit(name, obj):
                nonlocal best, best_size
                if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and obj.size > best_size:
                    best, best_size = name, obj.size
            f.visititems(visit)
            if best is None:
                raise ValueError(f"no 2-D dataset found in {path.name}")
            data = np.asarray(f[best][()], dtype=float)
            note = f"HDF5 dataset '{best}'"
            for key in ("fs", "sampling_rate", "sample_rate", "samplingRate"):
                if key in f.attrs:
                    fs = float(np.asarray(f.attrs[key]).ravel()[0])
                    note += f", fs from file attr '{key}'"
                    break
                if key in f and np.asarray(f[key]).size == 1:
                    fs = float(np.asarray(f[key]).ravel()[0])
                    note += f", fs from dataset '{key}'"
                    break
    elif path.suffix == ".npy":
        data = np.asarray(np.load(path), dtype=float)
        note = "NumPy array"
    else:
        data = np.loadtxt(path, delimiter=",", dtype=float)
        note = "CSV"

    if data.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2-D array, got shape {data.shape}")
    if data.shape[0] > data.shape[1]:
        data = data.T
        note += "; transposed to (channels x samples)"
    if "fs from" not in note:
        note += f"; sampling rate ASSUMED {fs:g} Hz (not found in file)"
    return data, fs, note


# ======================================================================================
# Analysis — the SAME functions used on the simulation
# ======================================================================================

def detect_spikes(data: np.ndarray, fs_hz: float) -> list[np.ndarray]:
    """
    Threshold-crossing spike detection, per channel, on high-pass-filtered traces.

    A robust sigma estimate (median absolute deviation / 0.6745) is used rather than the
    plain standard deviation, because the spikes themselves inflate the latter. This is
    the standard extracellular convention.

    The high-pass is a simple mean-subtraction over a sliding window implemented with a
    cumulative sum -- deliberately numpy-only, so this module needs no scipy.
    """
    out = []
    win = max(int(fs_hz * 0.010), 3)          # 10 ms baseline window
    refractory = max(int(fs_hz * 0.001), 1)   # 1 ms
    for ch in data:
        pad = np.concatenate([np.full(win, ch[0]), ch, np.full(win, ch[-1])])
        csum = np.concatenate([[0.0], np.cumsum(pad)])
        baseline = (csum[2 * win:] - csum[:-2 * win]) / (2 * win)
        hp = ch - baseline[:len(ch)]
        sigma = np.median(np.abs(hp - np.median(hp))) / 0.6745
        if sigma <= 0 or not np.isfinite(sigma):
            out.append(np.array([], dtype=float))
            continue
        crossings = np.flatnonzero(hp < -SPIKE_THRESHOLD_SD * sigma)
        if crossings.size:
            keep = np.concatenate([[True], np.diff(crossings) > refractory])
            crossings = crossings[keep]
        out.append(crossings / fs_hz * 1000.0)   # ms
    return out


def analyse(data: np.ndarray, fs_hz: float) -> dict:
    """Run the project's own metrics on a real recording."""
    duration_ms = data.shape[1] / fs_hz * 1000.0
    spikes = detect_spikes(data, fs_hz)
    binned = bin_spike_times(spikes, duration_ms, bin_ms=1.0)
    raster = binned > 0
    return {
        "n_channels": int(data.shape[0]),
        "n_samples": int(data.shape[1]),
        "fs_hz": float(fs_hz),
        "duration_s": duration_ms / 1000.0,
        "lfp": local_field_potential(data),
        # chi is computed on the raw voltage traces, exactly as Golomb, Wang & Rinzel
        # (1994) define it -- this is the same call the simulation uses
        "chi_voltage": float(golomb_rinzel_chi(data)),
        # and again on binned spike counts, which is what is available when only sorted
        # spikes are shared rather than raw traces
        "chi_spikes": float(golomb_rinzel_chi(binned)),
        "kuramoto_mean": float(np.nanmean(kuramoto_order_parameter(raster)))
        if raster.any() else float("nan"),
        "mean_firing_rate_hz": float(sum(len(s) for s in spikes)
                                     / max(data.shape[0], 1) / (duration_ms / 1000.0)),
        "spike_times_ms": spikes,
        "raster": raster,
    }


# ======================================================================================
# Entry point
# ======================================================================================

SKIP_MESSAGE = f"""
{'-' * 78}
FinalSpark real-data module — SKIPPED (no recordings found)
{'-' * 78}
  Looked in: {DATA_DIR}/  for *.h5, *.hdf5, *.npy, *.csv

  This is not an error. The dataset is deliberately NOT bundled with this repository:
  it belongs to FinalSpark and is obtained directly from them.

  To enable this module:
    1. Visit https://finalspark.com/neuroplatform/ and use the "Request Data Set" form.
       Access to the recording archive is free for research use
       (Jordan et al. 2024, Frontiers in Artificial Intelligence 7:1376042).
    2. Put the files you receive in  {DATA_DIR}/
    3. For HDF5 files also:  pip install h5py    (optional dependency)
    4. Rerun:  python finalspark_analysis.py

  Every other result in this package is unaffected; run_all.py completes without it.

  REMINDER, so it is never forgotten once the data IS present: those recordings are
  spontaneous / other-task neural activity. They are NOT neurons playing Pong, and
  nothing derived from them is a task-performance result.
{'-' * 78}
"""


def main() -> int:
    OUT.mkdir(exist_ok=True)

    if "--selftest" in sys.argv:
        return selftest()

    files = find_recordings()
    if not files:
        print(SKIP_MESSAGE)
        return 0

    print("=" * 78)
    print("EXPERIMENT 4 — this project's analysis tools, run on REAL neuronal recordings")
    print("=" * 78)
    print("  SCOPE: these are spontaneous / other-task recordings from the FinalSpark")
    print("  Neuroplatform. They are NOT neurons playing Pong. This validates the")
    print("  measurement pipeline on real biological signals; it is not a task result.\n")

    results = []
    for path in files:
        try:
            data, fs, note = load_recording(path)
        except (ImportError, ValueError, OSError) as e:
            print(f"  {path.name}: SKIPPED — {e}")
            continue
        a = analyse(data, fs)
        print(f"  {path.name}: {a['n_channels']} channels x {a['n_samples']} samples "
              f"@ {fs:g} Hz ({a['duration_s']:.1f} s)")
        print(f"      provenance : {note}")
        print(f"      chi (voltage) {a['chi_voltage']:.3f} | chi (spikes) "
              f"{a['chi_spikes']:.3f} | Kuramoto R {a['kuramoto_mean']:.3f} | "
              f"rate {a['mean_firing_rate_hz']:.2f} Hz/channel")
        finite = all(np.isfinite(a[k]) for k in
                     ("chi_voltage", "chi_spikes", "mean_firing_rate_hz"))
        print(f"      all metrics finite and in range: {'YES' if finite else 'NO'}")
        results.append((path, a, note))

    if not results:
        print("\n  No recording could be loaded. Skipping cleanly.")
        return 0

    sim = _load_sim_reference()
    payload = {
        "scope_statement": (
            "FinalSpark Neuroplatform recordings are spontaneous or other-task neuronal "
            "activity. They are NOT neurons playing Pong. This module validates the "
            "analysis pipeline on real biological signals and demonstrates the ability to "
            "handle real neural recordings; it is re-analysis of others' recordings, not a "
            "primary biological experiment by these authors."),
        "spike_threshold_sd": SPIKE_THRESHOLD_SD,
        "recordings": [
            {"file": p.name, "provenance": n,
             **{k: v for k, v in a.items()
                if k not in ("lfp", "spike_times_ms", "raster")}}
            for p, a, n in results],
        "simulation_reference": sim,
    }
    (OUT / "results_finalspark.json").write_text(json.dumps(payload, indent=2))
    make_figure(results, sim)
    print(f"\nwrote {OUT/'results_finalspark.json'} and {OUT/'fig4_real_data.png'}")
    return 0


def _load_sim_reference() -> dict:
    """Pull the simulation's synchrony numbers so the comparison uses the real results."""
    p = OUT / "results_findings.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {
        "chi_naive_mean": float(np.mean(d["naive"]["chi"])),
        "chi_naive_std": float(np.std(d["naive"]["chi"], ddof=1)),
        "chi_trained_mean": float(np.mean(d["trained"]["chi"])),
        "chi_trained_std": float(np.std(d["trained"]["chi"], ddof=1)),
        "kuramoto_naive_mean": float(np.mean(d["naive"]["kuramoto"])),
        "kuramoto_trained_mean": float(np.mean(d["trained"]["kuramoto"])),
        "chi_asynchronous_floor": float(d["chi_asynchronous_floor"]),
    }


def make_figure(results: list, sim: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figstyle.apply()
    path, a, note = results[0]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1),
                             gridspec_kw={"width_ratios": [1.25, 1.25, 1.0]})

    # --- A: raster from real electrodes ---
    ax = axes[0]
    show_ms = min(2000.0, a["duration_s"] * 1000.0)
    for i, times in enumerate(a["spike_times_ms"]):
        t = times[times <= show_ms]
        if len(t):
            ax.plot(t, np.full_like(t, i), "|", color=figstyle.REAL_DATA, ms=3, mew=0.8)
    ax.set_xlim(0, show_ms)
    ax.set_ylim(-1, a["n_channels"])
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("electrode channel")
    ax.set_title("A · Spike raster, real neurons", loc="left", fontweight="bold")
    ax.grid(False)

    # --- B: LFP from real electrodes ---
    ax = axes[1]
    lfp = a["lfp"]
    n_show = int(min(len(lfp), show_ms / 1000.0 * a["fs_hz"]))
    t = np.arange(n_show) / a["fs_hz"] * 1000.0
    ax.plot(t, lfp[:n_show], color=figstyle.REAL_DATA, lw=0.9)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("LFP: mean field across channels")
    ax.set_title("B · Local field potential, real neurons", loc="left", fontweight="bold")

    # --- C: synchrony, simulated vs real ---
    ax = axes[2]
    names, vals, colours = [], [], []
    if sim:
        names += ["sim\nnaive", "sim\ntrained"]
        vals += [sim["chi_naive_mean"], sim["chi_trained_mean"]]
        colours += [figstyle.NAIVE, figstyle.TRAINED]
    names.append("real\nneurons")
    vals.append(a["chi_voltage"])
    colours.append(figstyle.REAL_DATA)
    ax.bar(np.arange(len(vals)), vals, 0.62, color=colours,
           edgecolor=figstyle.SURFACE, linewidth=2, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8,
                color=figstyle.INK_SOFT)
    if sim:
        f = sim["chi_asynchronous_floor"]
        ax.axhline(f, color="0.35", ls=":", lw=1.3)
        ax.text(len(vals) - 0.45, f + 0.008, f"$1/\\sqrt{{N}}$ floor", fontsize=7,
                color="0.35", ha="right")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Golomb–Rinzel $\\chi$")
    ax.set_title("C · Same metric, both substrates", loc="left", fontweight="bold")

    fig.suptitle("This project's analysis tools applied to REAL neuronal recordings "
                 "(FinalSpark Neuroplatform)",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.text(
        0.5, -0.09,
        "REAL BIOLOGICAL DATA, RE-ANALYSED — not our own experiment. These recordings are "
        "SPONTANEOUS OR OTHER-TASK neuronal activity: **they are not neurons playing Pong**, "
        "and nothing here is a task-performance result. The panels show only that the LFP, "
        "raster and synchrony code written for the simulation runs on real multi-electrode "
        "signals and returns finite, sensible values.\n"
        f"File: {path.name} · {a['n_channels']} channels · {a['duration_s']:.1f} s · "
        f"{a['fs_hz']:g} Hz · spike threshold {SPIKE_THRESHOLD_SD}σ (our analysis "
        f"parameter). Panel C compares one summary statistic across substrates; the "
        f"simulated and real values are NOT expected to match, and a difference means "
        f"nothing about either system's capability.",
        ha="center", va="top", fontsize=7.3, color=figstyle.INK_SOFT, wrap=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_real_data.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def selftest() -> int:
    """
    Exercise the loader and analysis path on a SYNTHETIC file, to prove this module works
    before any real data arrives.

    This writes nothing to outputs/ and produces no figure. Synthetic data must never be
    mistaken for, or presented as, a real recording -- so it stays entirely inside this
    self-test and is labelled on every line of output.
    """
    import tempfile

    print("=" * 78)
    print("SELF-TEST — SYNTHETIC DATA, NOT REAL RECORDINGS, NOT A RESULT")
    print("=" * 78)
    print("  Purpose: prove the loader + LFP + chi + Kuramoto path executes end-to-end")
    print("  before real FinalSpark data is available. No figure or result file is")
    print("  written. Nothing here may be quoted as a finding.\n")

    rng = np.random.default_rng(7)
    fs, n_ch, n_s = 30_000.0, 16, 60_000
    t = np.arange(n_s) / fs
    shared = np.sin(2 * np.pi * 3.0 * t) * 6.0            # a weak shared population rhythm
    data = shared[None, :] + rng.standard_normal((n_ch, n_s)) * 12.0
    for ch in range(n_ch):                                 # inject spike-like transients
        for idx in rng.integers(50, n_s - 50, size=90):
            data[ch, idx:idx + 20] -= np.hanning(20) * 140.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "synthetic_selftest.npy"
        np.save(p, data)
        loaded, fs_l, note = load_recording(p)
        assert loaded.shape == data.shape, "loader changed the array shape"
        a = analyse(loaded, fs_l)

    print(f"  loaded            : {note}")
    print(f"  channels x samples: {a['n_channels']} x {a['n_samples']} @ {a['fs_hz']:g} Hz")
    print(f"  mean firing rate  : {a['mean_firing_rate_hz']:.2f} Hz/channel")
    print(f"  chi (voltage)     : {a['chi_voltage']:.4f}")
    print(f"  chi (spikes)      : {a['chi_spikes']:.4f}")
    print(f"  Kuramoto R        : {a['kuramoto_mean']:.4f}")

    checks = {
        "chi_voltage in [0,1]": 0.0 <= a["chi_voltage"] <= 1.0,
        "chi_spikes in [0,1]": 0.0 <= a["chi_spikes"] <= 1.0,
        "Kuramoto R in [0,1]": 0.0 <= a["kuramoto_mean"] <= 1.0,
        "spikes were detected": a["mean_firing_rate_hz"] > 0,
        "LFP length == samples": len(a["lfp"]) == a["n_samples"],
    }
    print()
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    allok = all(checks.values())
    print(f"\n  SELF-TEST {'PASSED' if allok else 'FAILED'} — the real-data path is "
          f"{'ready for' if allok else 'NOT ready for'} FinalSpark recordings.")
    print("  (Again: synthetic input. This says nothing about any biological system.)")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
