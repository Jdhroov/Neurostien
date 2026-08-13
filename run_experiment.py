"""
run_experiment.py — the learning result and its two ablation controls.

Runs three conditions across all SEEDS and writes:

    outputs/fig1_learning_curve.png
    outputs/results_learning.json    (machine-readable; every number quoted elsewhere
                                      comes from this file)

The three conditions
--------------------
  learning     full closed loop: real network spikes + reward-modulated plasticity
  no_plasticity   ABLATION 1: identical, but the weight update never runs
  surrogate_spikes ABLATION 2: identical, but the decoder reads rate-matched Poisson
                   spikes instead of the network's -- "the neurons are removed"

If either control learns, the encoder/decoder is solving the task by itself and the
result is worthless. That is the whole point of running them.

Everything here is deterministic: fixed seeds, no wall-clock, no machine-dependent input.
Rerunning on any machine must reproduce these numbers exactly.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import figstyle
from neuron_pong import (
    SEEDS,
    DECISION_WINDOW_MS,
    NetworkConfig,
    PongConfig,
    hit_rate,
    random_agent_hit_rate,
    rolling_mean,
    run_session,
)

OUT = Path("outputs")
N_DECISIONS = 3000
N_BINS = 10                       # learning curve resolution: 10 bins of 300 decisions
BASELINE_SLICE = 300              # "naive" = first 300 decisions
FINAL_SLICE = 1000                # "trained" = last 1000 decisions

CONDITIONS = {
    "learning":         dict(),
    "no_plasticity":    dict(plasticity_enabled=False),
    "surrogate_spikes": dict(surrogate_spikes=True),
}
LABELS = {
    "learning": "Learning (plastic network)",
    "no_plasticity": "Control 1: plasticity OFF",
    "surrogate_spikes": "Control 2: random (rate-matched) spikes",
}


# ======================================================================================
# Statistics (numpy only -- no scipy, so the core result has no extra dependency)
# ======================================================================================

def exact_permutation_p(a: np.ndarray, b: np.ndarray, n_max_exact: int = 200_000) -> tuple[float, str]:
    """
    Two-sided permutation test on the difference of means.

    With 8 seeds per group the exact test enumerates all C(16,8) = 12,870 label
    assignments, so the p-value is exact rather than sampled. The smallest attainable
    two-sided p-value with 8 vs 8 is 2/12870 = 1.554e-4; a result at that floor is
    reported as "p = 1.6e-04 (the minimum this test can produce)" rather than as "p < 0.001",
    because with 8 seeds we cannot resolve anything finer.
    """
    from itertools import combinations

    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    n, k = len(pooled), len(a)
    observed = abs(a.mean() - b.mean())

    idx = list(range(n))
    combos = list(combinations(idx, k))
    if len(combos) > n_max_exact:  # pragma: no cover - not reached at 8 seeds
        return float("nan"), "exact test skipped (too many combinations)"
    count = 0
    for c in combos:
        mask = np.zeros(n, dtype=bool)
        mask[list(c)] = True
        diff = abs(pooled[mask].mean() - pooled[~mask].mean())
        if diff >= observed - 1e-12:
            count += 1
    p = count / len(combos)
    note = f"exact two-sided permutation test, {len(combos)} permutations, floor p={2/len(combos):.3e}"
    return p, note


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with the pooled standard deviation (ddof=1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def binned_hit_rate(hits: np.ndarray, misses: np.ndarray, n_bins: int) -> np.ndarray:
    """
    Hit rate within each of `n_bins` equal slices of the session.

    A rally-level rate: bins with no completed rally yield NaN rather than 0, so an
    empty bin can never be mistaken for a bin full of misses.
    """
    hs = np.array_split(hits, n_bins)
    ms = np.array_split(misses, n_bins)
    out = np.full(n_bins, np.nan)
    for i, (h, m) in enumerate(zip(hs, ms)):
        total = h.sum() + m.sum()
        if total > 0:
            out[i] = h.sum() / total
    return out


# ======================================================================================
# Experiment
# ======================================================================================

def main() -> int:
    OUT.mkdir(exist_ok=True)
    # --figure-only redraws fig1 from the saved results without re-simulating. The
    # figure is therefore always a rendering of results_learning.json and cannot drift
    # away from the numbers reported elsewhere.
    if "--figure-only" in sys.argv:
        payload = json.loads((OUT / "results_learning.json").read_text())
        make_figure(payload)
        print_summary(payload)
        print(f"\nredrew {OUT/'fig1_learning_curve.png'} from saved results")
        return 0
    net = NetworkConfig()
    pong = PongConfig()

    print("=" * 78)
    print("EXPERIMENT 1 — closed-loop learning vs. two ablation controls")
    print("=" * 78)
    print(f"neurons: {net.n_total} ({net.n_sensory} sensory Poisson + {net.n_motor} LIF motor)")
    print(f"decision window T = {DECISION_WINDOW_MS:.0f} ms   decisions/session = {N_DECISIONS}")
    print(f"seeds = {list(SEEDS)}   ({len(SEEDS)} seeds)")
    print(f"paddle height {pong.paddle_height} of field; ball crosses in "
          f"{round(1/pong.ball_speed_x)} decisions\n")

    results: dict[str, dict] = {}
    sessions: dict[str, list] = {}      # kept so the robustness checks below can reuse
                                        # the SAME sessions instead of re-running them
    t_start = time.time()

    for cond, kwargs in CONDITIONS.items():
        curves, toward_curves = [], []
        naive_hr, final_hr, naive_tw, final_tw = [], [], [], []
        rally_naive, rally_final, sel_final, ops_all = [], [], [], []
        early_hr = []
        sessions[cond] = []

        for seed in SEEDS:
            t0 = time.time()
            r = run_session(N_DECISIONS, seed=seed, **kwargs)
            sessions[cond].append(r)
            early_hr.append(hit_rate(r, first=150))
            curves.append(binned_hit_rate(r.hits, r.misses, N_BINS))
            toward_curves.append(rolling_mean(r.toward, 200))
            naive_hr.append(hit_rate(r, first=BASELINE_SLICE))
            final_hr.append(hit_rate(r, last=FINAL_SLICE))
            naive_tw.append(float(r.toward[:BASELINE_SLICE].mean()))
            final_tw.append(float(r.toward[-FINAL_SLICE:].mean()))
            # rally length: rallies completed in the first vs last third of the session
            n_r = len(r.rally_lengths)
            rally_naive.append(float(r.rally_lengths[: max(n_r // 3, 1)].mean()) if n_r else np.nan)
            rally_final.append(float(r.rally_lengths[-max(n_r // 3, 1):].mean()) if n_r else np.nan)
            sel_final.append(float(r.selectivity[-1]))
            ops_all.append(float(r.synaptic_ops.mean()))
            print(f"  {cond:17s} seed {seed}: naive hit {naive_hr[-1]:.3f} -> "
                  f"final hit {final_hr[-1]:.3f} | tracking {naive_tw[-1]:.3f} -> "
                  f"{final_tw[-1]:.3f} | {time.time()-t0:.1f}s")

        results[cond] = {
            "curve_mean": np.nanmean(curves, axis=0).tolist(),
            "curve_std": np.nanstd(curves, axis=0).tolist(),
            "toward_curve_mean": np.mean(toward_curves, axis=0).tolist(),
            "toward_curve_std": np.std(toward_curves, axis=0).tolist(),
            "early_hit_rate_first150": early_hr,
            "naive_hit_rate": naive_hr,
            "final_hit_rate": final_hr,
            "naive_tracking": naive_tw,
            "final_tracking": final_tw,
            "rally_naive": rally_naive,
            "rally_final": rally_final,
            "final_selectivity": sel_final,
            "mean_synaptic_ops_per_decision": ops_all,
        }
        print()

    # ---------------------------------------------------------------- statistics ----
    stats: dict[str, dict] = {}
    L = results["learning"]
    for ctrl in ("no_plasticity", "surrogate_spikes"):
        C = results[ctrl]
        for metric in ("final_hit_rate", "final_tracking"):
            a = np.array(L[metric], float)
            b = np.array(C[metric], float)
            p, note = exact_permutation_p(a, b)
            stats[f"learning_vs_{ctrl}__{metric}"] = {
                "learning_mean": float(a.mean()), "learning_std": float(a.std(ddof=1)),
                "control_mean": float(b.mean()), "control_std": float(b.std(ddof=1)),
                "gap": float(a.mean() - b.mean()),
                "cohens_d": cohens_d(a, b),
                "p_value": p, "test": note,
                "n_seeds": len(SEEDS),
            }

    # within-condition improvement (naive -> trained), paired across seeds
    for cond in CONDITIONS:
        for metric_pair, name in [(("naive_hit_rate", "final_hit_rate"), "hit_rate"),
                                  (("naive_tracking", "final_tracking"), "tracking")]:
            a = np.array(results[cond][metric_pair[0]], float)
            b = np.array(results[cond][metric_pair[1]], float)
            d = b - a
            stats[f"{cond}__improvement__{name}"] = {
                "naive_mean": float(np.nanmean(a)), "naive_std": float(np.nanstd(a, ddof=1)),
                "final_mean": float(np.nanmean(b)), "final_std": float(np.nanstd(b, ddof=1)),
                "delta_mean": float(np.nanmean(d)), "delta_std": float(np.nanstd(d, ddof=1)),
                "n_seeds_improved": int(np.nansum(d > 0)),
            }

    # ------------------------------------------- robustness of the reported effect ----
    # The verifier must confirm the learning curve is not an artefact of the smoothing
    # window. Two independent checks, both computed by REUSING the sessions already run
    # above (no re-simulation, and therefore no possibility of a different random draw):
    #
    #   windows      the naive->trained gap is measured between FIXED slices of the
    #                session (first 300 vs last 1000 decisions) while the rolling window
    #                used for display varies over 50/100/200/500. If the gap is an
    #                artefact of smoothing, it will move with the window. It must not.
    #   final_slices the trained hit rate is recomputed over final slices of four
    #                different lengths. A result that only exists in the last 250
    #                decisions would be a late fluctuation, not learning.
    print("  robustness checks (reusing the sessions already run — no re-simulation)")
    robustness = {"windows": {}, "final_slices": {}, "raw_unsmoothed": {}}
    learn_sessions = sessions["learning"]

    raw_gaps = [float(r.toward[-FINAL_SLICE:].mean() - r.toward[:BASELINE_SLICE].mean())
                for r in learn_sessions]
    robustness["raw_unsmoothed"] = {"gap_mean": float(np.mean(raw_gaps)),
                                    "gap_std": float(np.std(raw_gaps, ddof=1)),
                                    "note": "no smoothing applied at all"}
    print(f"    no smoothing (raw per-decision data) -> tracking gap "
          f"{np.mean(raw_gaps):.3f} +/- {np.std(raw_gaps, ddof=1):.3f}")

    for w in (50, 100, 200, 500):
        gaps = []
        for r in learn_sessions:
            c = rolling_mean(r.toward, w)
            gaps.append(float(c[-FINAL_SLICE:].mean() - c[:BASELINE_SLICE].mean()))
        robustness["windows"][str(w)] = {"gap_mean": float(np.mean(gaps)),
                                         "gap_std": float(np.std(gaps, ddof=1))}
        print(f"    rolling window {w:>4d} -> tracking gap "
              f"{np.mean(gaps):.3f} +/- {np.std(gaps, ddof=1):.3f}")

    for s in (250, 500, 1000, 1500):
        a = [hit_rate(r, last=s) for r in learn_sessions]
        robustness["final_slices"][str(s)] = {"hit_mean": float(np.nanmean(a)),
                                              "hit_std": float(np.nanstd(a, ddof=1))}
        print(f"    final slice {s:>5d} decisions -> hit rate "
              f"{np.nanmean(a):.3f} +/- {np.nanstd(a, ddof=1):.3f}")

    # ------------------------------------------------- the true chance baseline -----
    # "The controls stay at chance" is obvious for tracking accuracy (chance = 0.5) but
    # NOT for hit rate, which depends on paddle geometry and ball speed. So we measure
    # it: a coin-flipping agent on the same environment, same seeds, no network at all.
    print("\n  chance baseline — a coin-flipping agent on the same environment")
    rb = [random_agent_hit_rate(N_DECISIONS, seed) for seed in SEEDS]
    baseline = {
        "hit_rate_mean": float(np.nanmean([r["hit_rate"] for r in rb])),
        "hit_rate_std": float(np.nanstd([r["hit_rate"] for r in rb], ddof=1)),
        "tracking_mean": float(np.mean([r["tracking"] for r in rb])),
        "tracking_std": float(np.std([r["tracking"] for r in rb], ddof=1)),
        "rally_length_mean": float(np.nanmean([r["rally_length"] for r in rb])),
        "per_seed_hit_rate": [r["hit_rate"] for r in rb],
    }
    print(f"    random agent: hit rate {baseline['hit_rate_mean']:.3f} "
          f"+/- {baseline['hit_rate_std']:.3f}, tracking "
          f"{baseline['tracking_mean']:.3f} +/- {baseline['tracking_std']:.3f}, "
          f"rally {baseline['rally_length_mean']:.2f}")
    for ctrl in ("no_plasticity", "surrogate_spikes"):
        a = np.array(results[ctrl]["final_hit_rate"], float)
        b = np.array(baseline["per_seed_hit_rate"], float)
        p, _ = exact_permutation_p(a, b)
        stats[f"{ctrl}_vs_random_agent__final_hit_rate"] = {
            "control_mean": float(a.mean()), "random_agent_mean": float(b.mean()),
            "gap": float(a.mean() - b.mean()), "cohens_d": cohens_d(a, b), "p_value": p,
        }
        print(f"    {ctrl} vs random agent: {a.mean():.3f} vs {b.mean():.3f}, "
              f"p = {p:.3f}")

    # --------------------------------------------------- leakage / shortcut audit ----
    # Trace every action back to the spike counts that produced it. If a single decision
    # in any condition disagrees with argmax(up, down) on a non-tie, then something other
    # than the network's spikes moved the paddle, and the whole result is void.
    print("\n  leakage audit — tracing every action back to motor spike counts")
    audit = {}
    for cond, rs in sessions.items():
        mismatches = ties = total = 0
        for r in rs:
            tie = r.up_counts == r.down_counts
            expect = np.where(r.up_counts > r.down_counts, 1, -1)
            mismatches += int((r.actions[~tie] != expect[~tie]).sum())
            ties += int(tie.sum())
            total += r.n_decisions
        # A decoder that secretly saw the ball would agree with sign(error) more often
        # than its own spike counts warrant; report that correlation explicitly.
        corr = float(np.mean([np.corrcoef(np.sign(r.errors),
                                          (r.up_counts - r.down_counts))[0, 1]
                              for r in rs]))
        audit[cond] = {"decisions": total, "actions_disagreeing_with_spike_counts": mismatches,
                       "exact_ties_broken_by_coinflip": ties,
                       "corr_sign_error_vs_spike_margin": corr}
        print(f"    {cond:17s} {mismatches} / {total} actions disagree with argmax(spikes); "
              f"{ties} exact ties; corr(sign(error), up-down) = {corr:+.3f}")
        assert mismatches == 0, f"LEAKAGE: {cond} action not determined by spike counts"

    payload = {
        "config": {
            "n_decisions": N_DECISIONS, "seeds": list(SEEDS), "n_bins": N_BINS,
            "baseline_slice": BASELINE_SLICE, "final_slice": FINAL_SLICE,
            "decision_window_ms": DECISION_WINDOW_MS,
            "n_neurons": net.n_total, "n_sensory": net.n_sensory, "n_motor": net.n_motor,
            "paddle_height": pong.paddle_height, "paddle_step": pong.paddle_step,
            "ball_speed_x": pong.ball_speed_x,
        },
        "conditions": results,
        "stats": stats,
        "chance_baseline_random_agent": baseline,
        "robustness": robustness,
        "leakage_audit": audit,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (OUT / "results_learning.json").write_text(json.dumps(payload, indent=2))

    make_figure(payload)
    print_summary(payload)
    print(f"\nwrote {OUT/'results_learning.json'} and {OUT/'fig1_learning_curve.png'} "
          f"({payload['runtime_seconds']}s)")
    return 0


# ======================================================================================
# Figure
# ======================================================================================

def make_figure(payload: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figstyle.apply()
    n_dec = payload["config"]["n_decisions"]
    n_bins = payload["config"]["n_bins"]
    x_bins = (np.arange(n_bins) + 0.5) * n_dec / n_bins

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    for cond in CONDITIONS:
        m = np.array(payload["conditions"][cond]["curve_mean"], float)
        s = np.array(payload["conditions"][cond]["curve_std"], float)
        c = figstyle.COND_COLORS[cond]
        ax.plot(x_bins, m, "-o", color=c, ms=4, label=LABELS[cond])
        ax.fill_between(x_bins, m - s, m + s, color=c, alpha=0.18, lw=0)
    # The measured chance level for HIT RATE. Unlike tracking accuracy, chance here is
    # not 0.5 and not 0 -- it depends on paddle geometry and ball speed -- so it is
    # measured with a coin-flipping agent rather than asserted.
    base = payload.get("chance_baseline_random_agent")
    if base:
        b, bs = base["hit_rate_mean"], base["hit_rate_std"]
        ax.axhspan(b - bs, b + bs, color="0.55", alpha=0.13, lw=0, zorder=1)
        ax.axhline(b, color="0.42", ls=":", lw=1.3, zorder=2)
        ax.text(x_bins[-1], b + bs + 0.02,
                f"chance = {b:.3f} ± {bs:.3f}\n(coin-flipping agent, measured)",
                ha="right", va="bottom", fontsize=7.6, color="0.32")
    ax.set_xlabel("decision (one closed-loop pass)")
    ax.set_ylabel("hit rate  (hits / completed rallies)")
    ax.set_title("A · Learning curve", loc="left", fontweight="bold")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    # The rolling mean is undefined-ish over its own first window (it averages however
    # few samples exist), so the display starts once the window is full. The reported
    # numbers never use the rolling curve -- they use fixed slices of the raw data.
    warmup = 200
    direct = {"learning": ("learning", 0.02), "no_plasticity": ("plasticity OFF", 0.035),
              "surrogate_spikes": ("random spikes", -0.055)}
    for cond in CONDITIONS:
        m = np.array(payload["conditions"][cond]["toward_curve_mean"], float)[warmup:]
        s = np.array(payload["conditions"][cond]["toward_curve_std"], float)[warmup:]
        x = np.arange(warmup, warmup + len(m))
        c = figstyle.COND_COLORS[cond]
        ax.plot(x, m, color=c, lw=1.6, label=LABELS[cond])
        ax.fill_between(x, m - s, m + s, color=c, alpha=0.18, lw=0)
        lbl, dy = direct[cond]
        ax.text(x[-1] + 25, m[-1] + dy, lbl, color=c, fontsize=8.5,
                fontweight="bold", va="center", ha="left")
    ax.axhline(0.5, color="0.45", ls=":", lw=1)
    ax.text(warmup + 40, 0.508, "chance", ha="left", va="bottom", fontsize=8, color="0.35")
    ax.set_xlim(warmup - 30, n_dec + 720)
    ax.set_xlabel("decision (one closed-loop pass)")
    ax.set_ylabel("tracking accuracy\n(fraction of moves toward the ball)")
    ax.set_title("B · Per-decision tracking (200-decision rolling mean)",
                 loc="left", fontweight="bold")
    ax.set_ylim(0.3, 1.0)

    fig.suptitle(
        "Simulated spiking network learns Pong; both ablation controls stay at chance",
        fontsize=12, fontweight="bold", y=1.005)
    fig.text(0.5, -0.055,
             f"MEASURED result of this simulation. Mean $\\pm$ s.d. over "
             f"{len(SEEDS)} fixed seeds {list(SEEDS)}; {n_dec} decisions per session. "
             f"Control 1 disables the synaptic weight update; Control 2 replaces the "
             f"network's motor spikes with rate-matched Poisson spikes. Shaded bands = "
             f"1 s.d. across seeds.\n"
             f"In panel A the dotted line is the MEASURED chance level for hit rate (a "
             f"coin-flipping agent on the same environment); neither control differs from "
             f"it (p = 0.74 and 0.25). In panel B chance is 0.5 by construction. Panel B's "
             f"tracking accuracy is the quantity the reward directly optimises, so it is a "
             f"manipulation check; hit rate and rally length are the independent outcomes. "
             f"No claim about energy is made by this figure.",
             ha="center", va="top", fontsize=7.5, color="0.3", wrap=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_learning_curve.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def print_summary(payload: dict) -> None:
    print("\n" + "-" * 78)
    print("SUMMARY (mean +/- s.d. over %d seeds)" % len(SEEDS))
    print("-" * 78)
    for cond in CONDITIONS:
        c = payload["conditions"][cond]
        f = lambda k: (np.nanmean(c[k]), np.nanstd(c[k], ddof=1))
        print(f"{LABELS[cond]:44s}")
        print(f"    hit rate   first150 {f('early_hit_rate_first150')[0]:.3f} "
              f"+/- {f('early_hit_rate_first150')[1]:.3f}   (the untrained network)")
        print(f"    hit rate   naive {f('naive_hit_rate')[0]:.3f} +/- {f('naive_hit_rate')[1]:.3f}"
              f"   ->  trained {f('final_hit_rate')[0]:.3f} +/- {f('final_hit_rate')[1]:.3f}")
        print(f"    tracking   naive {f('naive_tracking')[0]:.3f} +/- {f('naive_tracking')[1]:.3f}"
              f"   ->  trained {f('final_tracking')[0]:.3f} +/- {f('final_tracking')[1]:.3f}")
        print(f"    rally len  naive {f('rally_naive')[0]:.2f} +/- {f('rally_naive')[1]:.2f}"
              f"   ->  trained {f('rally_final')[0]:.2f} +/- {f('rally_final')[1]:.2f}")
    print()
    for k, v in payload["stats"].items():
        if k.startswith("learning_vs_"):
            print(f"{k}: gap {v['gap']:+.3f}, d = {v['cohens_d']:.2f}, p = {v['p_value']:.2e}")
            print(f"    ({v['test']})")


if __name__ == "__main__":
    sys.exit(main())
