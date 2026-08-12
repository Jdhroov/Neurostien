"""
measure_findings.py — what the network's activity looks like, naive vs trained.

Produces outputs/fig2_findings.png and outputs/results_findings.json:

  A  spike raster, naive network       (what an electrode array would see, untrained)
  B  spike raster, trained network     (same, after learning)
  C  LFP -- the network mean field <v>(t) -- naive vs trained, over one decision window
  D  population synchrony chi and Kuramoto R, naive vs trained, mean +/- s.d. over seeds

WHY THESE MEASURES. They are chosen so that the SAME analysis code runs on real
multi-electrode recordings (see finalspark_analysis.py). A real experiment does not give
you the weight matrix or per-neuron ground truth -- it gives you extracellularly recorded
voltage and spike times. So every measure here is computed from mean-field signals and
spike rasters only, exactly as it would be on a dish:

  LFP        the population mean membrane potential. Budzinski et al. (2018) use the
             network mean field as the analogue of an experimentally recorded LFP, and
             Golomb, Wang & Rinzel (1994) likewise describe the population-averaged
             voltage as a "local field potential" of the population.
  chi        Golomb-Rinzel population synchrony, computed exactly as defined in
             Golomb, Wang & Rinzel (1994) -- see neuron_pong.golomb_rinzel_chi.
  R(t)       Kuramoto order parameter over per-neuron spike phases (Budzinski et al. 2018).

HONEST READING OF PANEL D. chi has a floor of 1/sqrt(N) for N independent neurons -- with
N = 60 that is 0.129, NOT zero. Both the naive and trained values are reported against
that floor, so a small chi is never presented as "perfectly asynchronous".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import figstyle
from neuron_pong import (
    DECISION_WINDOW_MS,
    SEEDS,
    NetworkConfig,
    PlasticityConfig,
    PongConfig,
    PongEnv,
    SimulatedSpikeSource,
    chi_asynchronous_floor,
    firing_rates_hz,
    golomb_rinzel_chi,
    kuramoto_order_parameter,
    local_field_potential,
    run_session,
)

OUT = Path("outputs")
TRAIN_DECISIONS = 3000
N_PROBE_WINDOWS = 40      # decision windows recorded per condition for the statistics
PROBE_ERROR = 0.25        # the fixed stimulus used for probing, in field units


def probe(source: SimulatedSpikeSource, rng: np.random.Generator,
          n_windows: int = N_PROBE_WINDOWS) -> dict:
    """
    Record activity from a network under a controlled, repeatable stimulus.

    The probe is deliberately IDENTICAL for the naive and trained networks (same |error|,
    alternating sign, no feedback stimulation), so that any difference in the raster, LFP
    or synchrony is attributable to the synaptic weights and not to a different input.
    """
    rasters_s, rasters_m, v_traces = [], [], []
    for k in range(n_windows):
        err = PROBE_ERROR if k % 2 == 0 else -PROBE_ERROR
        w = source.stimulate_and_record(err, feedback=None, record=True)
        rasters_s.append(w.sensory_raster)
        rasters_m.append(w.motor_raster)
        v_traces.append(w.v_trace)

    chis = [golomb_rinzel_chi(v) for v in v_traces]
    kur = [float(np.nanmean(kuramoto_order_parameter(r))) for r in rasters_m]
    rates = [float(np.mean(firing_rates_hz(r))) for r in rasters_m]
    return {
        "sensory_raster": rasters_s[0],
        "motor_raster": rasters_m[0],
        "v_trace": v_traces[0],
        "lfp": local_field_potential(v_traces[0]),
        "chi_per_window": chis,
        "kuramoto_per_window": kur,
        "motor_rate_hz_per_window": rates,
    }


def main() -> int:
    OUT.mkdir(exist_ok=True)
    net = NetworkConfig()

    if "--figure-only" in sys.argv:
        print("figure-only mode needs the recorded rasters, which are not serialised; "
              "rerunning the probes (this is fast).")

    print("=" * 78)
    print("EXPERIMENT 3 — network activity, naive vs trained")
    print("=" * 78)
    print(f"  probing {N_PROBE_WINDOWS} decision windows per condition per seed, at a fixed")
    print(f"  |error| = {PROBE_ERROR} so naive and trained see IDENTICAL input\n")

    naive_chi, trained_chi = [], []
    naive_kur, trained_kur = [], []
    naive_rate, trained_rate = [], []
    naive_sel, trained_sel = [], []
    example = {}

    for seed in SEEDS:
        ss = np.random.SeedSequence(seed + 9000)
        rng_naive, rng_trained, rng_probe = (np.random.default_rng(s) for s in ss.spawn(3))

        # --- naive: a freshly initialised network, never trained ---
        naive = SimulatedSpikeSource(net, PlasticityConfig(), rng_naive)
        pn = probe(naive, rng_probe)

        # --- trained: the SAME architecture after a full learning session ---
        trained_session = run_session(TRAIN_DECISIONS, seed=seed)
        trained = trained_session.source
        pt = probe(trained, rng_trained)

        naive_chi.append(float(np.mean(pn["chi_per_window"])))
        trained_chi.append(float(np.mean(pt["chi_per_window"])))
        naive_kur.append(float(np.mean(pn["kuramoto_per_window"])))
        trained_kur.append(float(np.mean(pt["kuramoto_per_window"])))
        naive_rate.append(float(np.mean(pn["motor_rate_hz_per_window"])))
        trained_rate.append(float(np.mean(pt["motor_rate_hz_per_window"])))
        naive_sel.append(float(naive.weight_selectivity()))
        trained_sel.append(float(trained.weight_selectivity()))

        if seed == SEEDS[0]:
            example = {"naive": pn, "trained": pt}
        print(f"  seed {seed}: chi {naive_chi[-1]:.3f} -> {trained_chi[-1]:.3f} | "
              f"R {naive_kur[-1]:.3f} -> {trained_kur[-1]:.3f} | "
              f"motor rate {naive_rate[-1]:.1f} -> {trained_rate[-1]:.1f} Hz | "
              f"selectivity {naive_sel[-1]:+.3f} -> {trained_sel[-1]:+.3f}")

    floor = chi_asynchronous_floor(net.n_motor)
    payload = {
        "config": {"n_motor": net.n_motor, "n_sensory": net.n_sensory,
                   "decision_window_ms": DECISION_WINDOW_MS,
                   "probe_error": PROBE_ERROR, "n_probe_windows": N_PROBE_WINDOWS,
                   "train_decisions": TRAIN_DECISIONS, "seeds": list(SEEDS)},
        "chi_asynchronous_floor": floor,
        "naive": {"chi": naive_chi, "kuramoto": naive_kur, "motor_rate_hz": naive_rate,
                  "weight_selectivity": naive_sel},
        "trained": {"chi": trained_chi, "kuramoto": trained_kur,
                    "motor_rate_hz": trained_rate, "weight_selectivity": trained_sel},
    }
    (OUT / "results_findings.json").write_text(json.dumps(payload, indent=2))

    print("\n" + "-" * 78)
    print(f"SUMMARY (mean +/- s.d. over {len(SEEDS)} seeds)")
    print("-" * 78)
    for name, a, b in (("Golomb-Rinzel chi", naive_chi, trained_chi),
                       ("Kuramoto R", naive_kur, trained_kur),
                       ("motor rate (Hz)", naive_rate, trained_rate),
                       ("weight selectivity", naive_sel, trained_sel)):
        print(f"  {name:20s} naive {np.mean(a):+.3f} +/- {np.std(a, ddof=1):.3f}"
              f"    trained {np.mean(b):+.3f} +/- {np.std(b, ddof=1):.3f}")
    print(f"\n  chi floor for {net.n_motor} INDEPENDENT neurons = 1/sqrt(N) = {floor:.3f}")
    print("  (both chi values are quoted against this floor, not against zero)")

    make_figure(payload, example)
    print(f"\nwrote {OUT/'results_findings.json'} and {OUT/'fig2_findings.png'}")
    return 0


def make_figure(payload: dict, example: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figstyle.apply()
    n_sens = payload["config"]["n_sensory"]
    fig = plt.figure(figsize=(12.4, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.52, wspace=0.26)

    # ---------------------------------------------------------------- A, B rasters ----
    for col, (key, title, colour) in enumerate(
            [("naive", "A · Naive network (untrained)", figstyle.NAIVE),
             ("trained", "B · Trained network", figstyle.TRAINED)]):
        ax = fig.add_subplot(gs[0, col])
        s_r = example[key]["sensory_raster"]
        m_r = example[key]["motor_raster"]
        for i in range(s_r.shape[0]):
            t = np.flatnonzero(s_r[i])
            ax.plot(t, np.full_like(t, i), "|", color=figstyle.INK_MUTED, ms=2.6, mew=0.7)
        for i in range(m_r.shape[0]):
            t = np.flatnonzero(m_r[i])
            ax.plot(t, np.full_like(t, i + n_sens), "|", color=colour, ms=2.6, mew=0.9)
        ax.axhline(n_sens - 0.5, color=figstyle.INK_SOFT, lw=0.8, ls="--")
        ax.axhline(n_sens + m_r.shape[0] / 2 - 0.5, color=figstyle.GRID, lw=0.8)
        ax.set_ylim(-1, n_sens + m_r.shape[0])
        ax.set_xlim(0, s_r.shape[1])
        ax.set_xlabel("time within one decision window (ms)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(False)
        if col == 0:
            ax.set_ylabel("neuron")
        ax.text(2, n_sens * 0.5, "sensory\n(Poisson)", fontsize=7, color=figstyle.INK_MUTED,
                va="center")
        ax.text(2, n_sens + m_r.shape[0] * 0.25, "motor: UP", fontsize=7, color=colour,
                va="center", fontweight="bold")
        ax.text(2, n_sens + m_r.shape[0] * 0.78, "motor: DOWN", fontsize=7, color=colour,
                va="center", fontweight="bold")

    # ---------------------------------------------------------------- C LFP -----------
    ax = fig.add_subplot(gs[1, 0])
    for key, label, colour in (("naive", "naive", figstyle.NAIVE),
                               ("trained", "trained", figstyle.TRAINED)):
        lfp = example[key]["lfp"]
        ax.plot(np.arange(len(lfp)), lfp, color=colour, lw=1.5, label=label)
        ax.text(len(lfp) + 1.5, lfp[-1], label, color=colour, fontsize=8.5,
                fontweight="bold", va="center")
    ax.set_xlim(0, len(example["naive"]["lfp"]) * 1.16)
    ax.set_xlabel("time within one decision window (ms)")
    ax.set_ylabel("LFP:  mean field $\\langle v \\rangle$  (mV)")
    ax.set_title("C · Local field potential (population mean membrane potential)",
                 loc="left", fontweight="bold")

    # ---------------------------------------------------------------- D synchrony -----
    ax = fig.add_subplot(gs[1, 1])
    metrics = [("chi", "Golomb–Rinzel $\\chi$"), ("kuramoto", "Kuramoto $R$")]
    x = np.arange(len(metrics))
    w = 0.34
    for off, key, colour, label in ((-w / 2, "naive", figstyle.NAIVE, "naive"),
                                    (+w / 2, "trained", figstyle.TRAINED, "trained")):
        means = [np.mean(payload[key][m]) for m, _ in metrics]
        stds = [np.std(payload[key][m], ddof=1) for m, _ in metrics]
        ax.bar(x + off, means, w, yerr=stds, capsize=3, color=colour, label=label,
               edgecolor=figstyle.SURFACE, linewidth=2, zorder=3,
               error_kw=dict(ecolor=figstyle.INK_SOFT, lw=1))
        for xi, m, s in zip(x + off, means, stds):
            ax.text(xi, m + s + 0.022, f"{m:.3f}", ha="center", fontsize=7.6,
                    color=figstyle.INK_SOFT)
    floor = payload["chi_asynchronous_floor"]
    ax.plot([-w, w], [floor, floor], color="0.35", ls=":", lw=1.4, zorder=4)
    ax.text(w + 0.04, floor, f"$1/\\sqrt{{N}}$ = {floor:.3f}\n(independent neurons)",
            fontsize=7, color="0.35", va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("synchrony index")
    ax.set_ylim(0, max(0.6, max(np.mean(payload["trained"][m]) for m, _ in metrics) * 1.5))
    ax.set_title("D · Population synchrony (mean ± s.d. over %d seeds)" % len(SEEDS),
                 loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Network activity before and after learning, measured the way an "
                 "electrode array would measure it",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.5, -0.035,
             "MEASURED from this simulation. Panels A–C show one representative decision "
             "window (seed %d); panel D aggregates %d windows per condition across %d seeds. "
             "Naive and trained networks were probed with an IDENTICAL stimulus (|error| = "
             "%.2f, no feedback), so differences reflect the learned synaptic weights, not "
             "different input. $\\chi$ is quoted against its %.3f floor for independent "
             "neurons, never against zero."
             % (SEEDS[0], payload["config"]["n_probe_windows"], len(SEEDS),
                payload["config"]["probe_error"], floor),
             ha="center", va="top", fontsize=7.4, color=figstyle.INK_SOFT, wrap=True)
    fig.savefig(OUT / "fig2_findings.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
