"""
dashboard.py — watch the network learn, live.

    python dashboard.py                 live animated window
    python dashboard.py --save out.gif  write an animation instead of showing it
    python dashboard.py --seed 3 --decisions 2500

Four panels, updated as the closed loop runs:

    A  the Pong game            ball, paddle, and the current decision
    B  spike raster             the last decision window, sensory + both motor populations
    C  learning curve           rolling hit rate and tracking accuracy so far
    D  the weight matrix        sensory -> motor synapses, which is what actually changes

This is a VISUALISATION of the same engine used everywhere else -- it imports `neuron_pong`
and runs the identical closed loop, with the identical defaults. It produces no result and
no figure that is quoted anywhere; every number in the package comes from run_all.py. It
exists so the mechanism can be watched rather than only read about.

matplotlib only, no extra dependencies. If your matplotlib has no interactive backend
(common on a headless machine), use --save.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

import figstyle
from neuron_pong import (
    DECISION_WINDOW_MS,
    NetworkConfig,
    PlasticityConfig,
    PongConfig,
    PongEnv,
    SimulatedSpikeSource,
    rolling_mean,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--decisions", type=int, default=2000,
                   help="how many closed-loop decisions to run (default 2000)")
    p.add_argument("--save", metavar="PATH",
                   help="write the animation to PATH (.gif or .mp4) instead of showing it")
    p.add_argument("--frames", type=int, default=400,
                   help="animation frames when saving (default 400)")
    p.add_argument("--stride", type=int, default=5,
                   help="decisions simulated per displayed frame (default 5)")
    return p.parse_args()


class LiveLoop:
    """The closed loop from neuron_pong.run_session, stepped one decision at a time."""

    def __init__(self, seed: int):
        net_cfg, plast_cfg, pong_cfg = NetworkConfig(), PlasticityConfig(), PongConfig()
        ss = np.random.SeedSequence(seed)
        rng_env, rng_net, self.rng_dec = (np.random.default_rng(s) for s in ss.spawn(3))
        self.net_cfg = net_cfg
        self.env = PongEnv(pong_cfg, rng_env)
        self.source = SimulatedSpikeSource(net_cfg, plast_cfg, rng_net)
        self.feedback = None
        self.hits: list[int] = []
        self.misses: list[int] = []
        self.toward: list[int] = []
        self.window = None
        self.last_action = 1
        self.n = 0

    def step(self) -> None:
        error = self.env.error
        w = self.source.stimulate_and_record(error, self.feedback, record=True)
        up, down = self.source.motor_group_counts(w)
        if up > down:
            action = +1
        elif down > up:
            action = -1
        else:
            action = +1 if self.rng_dec.random() < 0.5 else -1

        event = self.env.step(action)
        reward = 1.0 if event["moved_toward"] else -1.0
        if event["hit"]:
            reward += 2.0
        elif event["miss"]:
            reward -= 2.0
        self.source.learn(w, reward)
        self.feedback = "calm" if reward > 0 else "chaotic"

        self.hits.append(int(event["hit"]))
        self.misses.append(int(event["miss"]))
        self.toward.append(int(event["moved_toward"]))
        self.window = w
        self.last_action = action
        self.n += 1

    def rolling_hit_rate(self, window: int = 400) -> np.ndarray:
        h = np.asarray(self.hits, float)
        m = np.asarray(self.misses, float)
        num = rolling_mean(h, window)
        den = rolling_mean(h + m, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)


def main() -> int:
    args = parse_args()
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    figstyle.apply()
    loop = LiveLoop(args.seed)
    net = loop.net_cfg
    pong = PongConfig()
    n_steps = int(round(DECISION_WINDOW_MS / 1.0))

    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.24)
    ax_game = fig.add_subplot(gs[0, 0])
    ax_rast = fig.add_subplot(gs[0, 1])
    ax_curve = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[1, 1])

    # ---- A: the game ----
    ax_game.set_xlim(0, 1); ax_game.set_ylim(0, 1)
    ax_game.set_xticks([]); ax_game.set_yticks([]); ax_game.grid(False)
    ax_game.set_title("A · Pong", loc="left", fontweight="bold")
    ball, = ax_game.plot([], [], "o", ms=11, color=figstyle.INK)
    paddle, = ax_game.plot([], [], "-", lw=7, color=figstyle.TRAINED,
                           solid_capstyle="round")
    # placed clear of the paddle, which lives at x ~ 0.012
    game_txt = ax_game.text(0.98, 0.03, "", fontsize=8.5, va="bottom", ha="right",
                            color=figstyle.INK_SOFT,
                            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                                      ec=figstyle.GRID, lw=0.7))

    # ---- B: raster ----
    ax_rast.set_xlim(0, n_steps); ax_rast.set_ylim(-1, net.n_total)
    ax_rast.set_xlabel("ms within the decision window")
    ax_rast.set_ylabel("neuron")
    ax_rast.set_title("B · Spikes in the current decision", loc="left", fontweight="bold")
    ax_rast.grid(False)
    ax_rast.axhline(net.n_sensory - 0.5, color=figstyle.INK_SOFT, lw=0.8, ls="--")
    ax_rast.axhline(net.n_sensory + net.n_motor_per_pop - 0.5, color=figstyle.GRID, lw=0.8)
    sens_pts, = ax_rast.plot([], [], "|", color=figstyle.INK_MUTED, ms=3, mew=0.7)
    mot_pts, = ax_rast.plot([], [], "|", color=figstyle.TRAINED, ms=3, mew=1.0)
    for y, lab in ((net.n_sensory * 0.5, "sensory"),
                   (net.n_sensory + net.n_motor_per_pop * 0.5, "motor UP"),
                   (net.n_sensory + net.n_motor_per_pop * 1.5, "motor DOWN")):
        ax_rast.text(1.5, y, lab, fontsize=7, va="center", color=figstyle.INK_MUTED)

    # ---- C: learning curve ----
    ax_curve.set_xlim(0, args.decisions); ax_curve.set_ylim(0, 1.02)
    ax_curve.set_xlabel("decision"); ax_curve.set_ylabel("rate")
    ax_curve.set_title("C · Learning so far", loc="left", fontweight="bold")
    ax_curve.axhline(0.5, color="0.45", ls=":", lw=1)
    hit_line, = ax_curve.plot([], [], color=figstyle.TRAINED, lw=1.8, label="hit rate")
    trk_line, = ax_curve.plot([], [], color=figstyle.NAIVE, lw=1.4,
                              label="tracking accuracy")
    ax_curve.legend(loc="lower right", fontsize=8)

    # ---- D: weights ----
    im = ax_w.imshow(loop.source.W.T, aspect="auto", cmap="Blues",
                     vmin=0, vmax=net.w_init * 2.2, origin="lower")
    ax_w.set_xlabel("sensory neuron   (0–29 = 'above',  30–59 = 'below')")
    ax_w.set_ylabel("motor   (0–29 UP, 30–59 DOWN)")
    ax_w.set_title("D · Sensory-to-motor weights (this is what learns)",
                   loc="left", fontweight="bold")
    ax_w.grid(False)
    ax_w.axvline(net.n_sensory_per_pop - 0.5, color="w", lw=1.1)
    ax_w.axhline(net.n_motor_per_pop - 0.5, color="w", lw=1.1)
    fig.colorbar(im, ax=ax_w, fraction=0.045, pad=0.02, label="synaptic weight")
    sel_txt = ax_w.text(0.98, 0.03, "", transform=ax_w.transAxes, ha="right",
                        fontsize=8, color=figstyle.INK, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=figstyle.GRID))

    fig.suptitle("Neuron-Pong — a spiking network learning in a closed loop "
                 f"(seed {args.seed})", fontsize=12, fontweight="bold", y=0.985)

    def update(_frame):
        for _ in range(args.stride):
            if loop.n >= args.decisions:
                break
            loop.step()

        e = loop.env
        ball.set_data([e.ball_x], [e.ball_y])
        paddle.set_data([0.012, 0.012],
                        [e.paddle_y - pong.paddle_height / 2,
                         e.paddle_y + pong.paddle_height / 2])
        hr = loop.rolling_hit_rate()
        cur = hr[-1] if len(hr) and np.isfinite(hr[-1]) else float("nan")
        game_txt.set_text(f"decision {loop.n}   hits {sum(loop.hits)}  misses "
                          f"{sum(loop.misses)}\nrolling hit rate "
                          f"{'—' if not np.isfinite(cur) else f'{cur:.2f}'}    "
                          f"action {'UP' if loop.last_action > 0 else 'DOWN'}")

        w = loop.window
        if w is not None and w.sensory_raster is not None:
            yi, ti = np.nonzero(w.sensory_raster)
            sens_pts.set_data(ti, yi)
            ym, tm = np.nonzero(w.motor_raster)
            mot_pts.set_data(tm, ym + net.n_sensory)

        x = np.arange(loop.n)
        hit_line.set_data(x, hr)
        trk_line.set_data(x, rolling_mean(np.asarray(loop.toward, float), 400))

        im.set_data(loop.source.W.T)
        sel_txt.set_text(f"selectivity {loop.source.weight_selectivity():+.3f}")
        return ball, paddle, sens_pts, mot_pts, hit_line, trk_line, im, game_txt, sel_txt

    n_frames = args.frames if args.save else max(args.decisions // args.stride, 1)
    anim = FuncAnimation(fig, update, frames=n_frames, interval=40, blit=False,
                         repeat=False)

    if args.save:
        print(f"rendering {n_frames} frames to {args.save} ...")
        writer = "pillow" if args.save.endswith(".gif") else "ffmpeg"
        try:
            anim.save(args.save, writer=writer, fps=25, dpi=100)
        except Exception as exc:
            print(f"could not save with writer '{writer}': {exc}")
            print("for .mp4 you need ffmpeg installed; try a .gif instead")
            return 1
        print(f"wrote {args.save}")
    else:
        try:
            plt.show()
        except Exception as exc:  # pragma: no cover - depends on the local backend
            print(f"no interactive display available ({exc}); use --save instead")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
