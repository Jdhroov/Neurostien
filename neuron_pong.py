"""
neuron_pong.py — Pong environment, spiking network, plasticity, closed loop, and analysis.

This is the scientific core of the package. Everything else (run_experiment.py,
measure_findings.py, energy_analysis.py, finalspark_analysis.py) imports from here.

Dependencies: numpy only. matplotlib is used by the figure scripts, never here.

--------------------------------------------------------------------------------------
WHAT THIS FILE IMPLEMENTS
--------------------------------------------------------------------------------------
A closed sensorimotor loop in the DishBrain style (Kagan et al. 2022, Neuron 110:3952):

    encode  ->  stimulate  ->  record  ->  decode  ->  act  ->  judge  ->  feedback + learn

  encode     ball position relative to paddle -> Poisson firing rates in two sensory
             populations ("ball above", "ball below")
  stimulate  those sensory spikes drive two motor populations ("move up", "move down")
             through PLASTIC all-to-all synapses; the two motor populations inhibit
             each other (fixed, non-plastic lateral inhibition)
  record     motor spike counts over one fixed T-millisecond decision window
  decode     argmax of the two motor populations' spike counts -> one paddle action
  judge      moving toward the ball, or a hit, is GOOD; moving away, or a miss, is BAD
  feedback   GOOD -> calm/predictable stimulation; BAD -> chaotic/unpredictable
             stimulation (the free-energy-principle teaching signal, Friston 2010)
  learn      reward-modulated Hebbian update of the sensory->motor weights, followed by
             homeostatic normalisation of each motor neuron's total input drive

--------------------------------------------------------------------------------------
WHICH MECHANISM ACTUALLY DRIVES LEARNING (do not conflate the two)
--------------------------------------------------------------------------------------
The process that changes the network over time is the PLASTICITY WEIGHT UPDATE, gated by
the reward sign. The calm-vs-chaotic stimulation is HOW that good/bad signal is physically
delivered to the neurons as input; it perturbs the dynamics but is not itself the memory.
Accordingly the ablation switches off the plasticity update (and, separately, replaces the
network's spikes with rate-matched random spikes). Under either ablation, measurable
learning must vanish. If it did not, the encoder/decoder would be solving the task by
itself; see VERIFICATION.md for the checks that this is not happening.

--------------------------------------------------------------------------------------
THE UNIT: ONE "DECISION"
--------------------------------------------------------------------------------------
One decision = one pass of the closed loop = encode the current ball state, run the
network for exactly DECISION_WINDOW_MS milliseconds of simulated time at DT_MS
resolution, and decode exactly one paddle action. The game advances one tick per
decision. "Operations per decision" and "energy per decision" both refer to this unit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np

# ======================================================================================
# Configuration
# ======================================================================================

DT_MS = 1.0                 # integration timestep (ms)
DECISION_WINDOW_MS = 100.0  # T: length of one decision window (ms). See "THE UNIT" above.

#: The fixed seeds used for every reported scientific result. Listed here, not generated,
#: so that anyone can rerun exactly what we ran. 8 seeds >= the 6 the brief requires.
SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)


@dataclass(frozen=True)
class NetworkConfig:
    """Parameters of the spiking network. Membrane units are mV, time units ms."""

    # ---- population sizes (total = 2*n_sensory_per_pop + 2*n_motor_per_pop) ----
    n_sensory_per_pop: int = 30
    n_motor_per_pop: int = 30

    # ---- leaky integrate-and-fire motor neurons ----
    v_rest: float = -65.0       # resting / reset potential (mV)
    v_threshold: float = -50.0  # spike threshold (mV)
    v_reset: float = -65.0      # post-spike reset (mV)
    tau_m: float = 20.0         # membrane time constant (ms)
    tau_syn: float = 5.0        # synaptic current decay (ms)
    refractory_ms: float = 2.0  # absolute refractory period (ms)
    v_noise_mv: float = 1.2     # per-step membrane noise sd (mV); makes the naive
                                # network genuinely undecided rather than deterministic

    # ---- sensory encoding (inhomogeneous Poisson) ----
    rate_baseline_hz: float = 5.0   # both sensory populations always fire at least this
    rate_max_hz: float = 45.0       # peak extra rate for the population signalling the
                                    # side the ball is on (saturating in |error|)
    encode_saturation: float = 0.35 # |error| (field units) at which rate_max is reached

    # ---- synapses ----
    w_total_per_motor: float = 200.0   # homeostatic target: total incoming plastic weight
                                       # per motor neuron is held at this value
    w_max_ratio: float = 3.0           # single-synapse ceiling, as a multiple of the
                                       # uniform initial weight
    w_init_jitter: float = 0.02        # relative sd of the symmetric initial weights
    w_lateral_inhibition: float = 1.1  # fixed motor<->motor cross-population inhibition

    # ---- feedback stimulation (the free-energy teaching signal) ----
    # The calm and chaotic conditions deliver the SAME MEAN drive and differ only in
    # PREDICTABILITY. That equality is the whole point of the free-energy framing, so it
    # is enforced by construction here rather than asserted in a comment:
    #   * the calm square wave's amplitude is derived as mean/duty, so its TIME-AVERAGE
    #     equals fb_mean_current_mv exactly;
    #   * the chaotic current is Normal(fb_mean_current_mv, sd), mean unchanged;
    #   * the chaotic sensory rate is Gamma-distributed, which is non-negative by
    #     construction and so needs no rectification -- an earlier version used a
    #     rectified Normal, whose clipping silently inflated the mean above the calm one.
    # `NetworkConfig.feedback_mean_check()` verifies the equality numerically.
    fb_mean_current_mv: float = 2.0     # MEAN extra current: identical for calm & chaotic
    fb_calm_period_ms: float = 20.0     # calm square-wave period (fixed -> predictable)
    fb_calm_duty: float = 0.25          # calm duty cycle; amplitude = mean / duty
    fb_chaos_sd_mv: float = 6.0         # chaotic current sd (same mean, far higher entropy)
    fb_mean_rate_hz: float = 3.0        # MEAN extra sensory rate: identical for both
    fb_chaos_rate_sd_hz: float = 12.0   # chaotic sensory-rate sd (per neuron)

    @property
    def n_sensory(self) -> int:
        return 2 * self.n_sensory_per_pop

    @property
    def n_motor(self) -> int:
        return 2 * self.n_motor_per_pop

    @property
    def n_total(self) -> int:
        return self.n_sensory + self.n_motor

    @property
    def w_init(self) -> float:
        """Uniform initial weight: total drive spread evenly over all sensory inputs."""
        return self.w_total_per_motor / self.n_sensory

    @property
    def fb_calm_amplitude_mv(self) -> float:
        """Square-wave amplitude whose time-average equals fb_mean_current_mv."""
        return self.fb_mean_current_mv / self.fb_calm_duty

    @property
    def _chaos_rate_gamma(self) -> tuple[float, float]:
        """
        (shape, scale) of a Gamma with mean fb_mean_rate_hz and sd fb_chaos_rate_sd_hz.

        Gamma is used rather than a rectified Normal because it is non-negative by
        construction, so the mean is exactly what we asked for. mean = k*theta,
        sd = theta*sqrt(k)  =>  k = (mean/sd)^2,  theta = sd^2/mean.
        """
        mean, sd = self.fb_mean_rate_hz, self.fb_chaos_rate_sd_hz
        return (mean / sd) ** 2, sd ** 2 / mean

    def feedback_mean_check(self, n: int = 400_000, seed: int = 0) -> dict:
        """
        Verify numerically that calm and chaotic feedback deliver the same MEAN drive.

        Returns the empirical means so the claim can be checked rather than believed.
        Used by the self-test in __main__ and quoted in VERIFICATION.md.
        """
        rng = np.random.default_rng(seed)
        steps = int(round(DECISION_WINDOW_MS / DT_MS))
        phase = (np.arange(steps) * DT_MS) % self.fb_calm_period_ms
        calm_current = float(np.where(phase < self.fb_calm_period_ms * self.fb_calm_duty,
                                      self.fb_calm_amplitude_mv, 0.0).mean())
        chaos_current = float(rng.normal(self.fb_mean_current_mv, self.fb_chaos_sd_mv,
                                         size=n).mean())
        k, theta = self._chaos_rate_gamma
        chaos_rate = float(rng.gamma(k, theta, size=n).mean())
        return {
            "calm_mean_current_mv": calm_current,
            "chaotic_mean_current_mv": chaos_current,
            "calm_mean_extra_rate_hz": self.fb_mean_rate_hz,
            "chaotic_mean_extra_rate_hz": chaos_rate,
            "chaotic_current_sd_mv": self.fb_chaos_sd_mv,
            "chaotic_rate_sd_hz": self.fb_chaos_rate_sd_hz,
        }


@dataclass(frozen=True)
class PlasticityConfig:
    """Reward-modulated Hebbian plasticity."""

    learning_rate: float = 0.05   # eta -- deliberately small so learning takes hundreds
                                  # of decisions and the learning CURVE is a real curve,
                                  # not a step change in the first few trials
    reward_hit: float = 2.0       # extra reward magnitude on a successful return
    reward_miss: float = 2.0      # extra penalty magnitude on a miss
    reward_toward: float = 1.0    # per-decision reward for moving toward the ball
    enabled: bool = True          # ABLATION SWITCH #1: False = plasticity off


@dataclass(frozen=True)
class PongConfig:
    """A minimal one-paddle Pong. Field coordinates are in [0, 1] on both axes."""

    paddle_height: float = 0.12   # full height; |error| <= paddle_height/2 counts as a hit
    paddle_step: float = 0.035    # distance the paddle moves per decision
    ball_speed_x: float = 0.050   # horizontal speed per tick -> 20 decisions per traverse
    ball_speed_y_max: float = 0.030
    max_ticks_per_traverse: int = 40   # safety cap; a traverse should take ~20 ticks


# ======================================================================================
# Pong environment
# ======================================================================================

class PongEnv:
    """
    One-paddle Pong. The ball travels right-to-left; the paddle lives on the left wall
    (x = 0) and may move up or down by `paddle_step` once per decision.

    The environment exposes exactly one observable to the encoder: `error`, the signed
    vertical offset of the ball from the paddle centre. Nothing else about the ball is
    visible to the agent, and the agent's ONLY channel back into the environment is a
    single binary action. This is the structural guarantee against a hidden shortcut.
    """

    def __init__(self, cfg: PongConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.paddle_y = 0.5
        self.hits = 0
        self.misses = 0
        self.rally_returns = 0   # consecutive successful returns in the current rally
        self.ticks = 0           # ticks since the ball last left the left wall
        self._launch()

    def _launch(self, *, new_rally: bool = True) -> None:
        """Send the ball off from the right wall at a random height and vertical speed."""
        self.ball_x = 1.0
        self.ball_y = float(self.rng.uniform(0.1, 0.9))
        self.ball_vy = float(self.rng.uniform(-1.0, 1.0) * self.cfg.ball_speed_y_max)
        self.ticks = 0
        if new_rally:
            self.rally_returns = 0

    @property
    def error(self) -> float:
        """Signed vertical offset of the ball from the paddle centre (+ = ball is above)."""
        return self.ball_y - self.paddle_y

    def step(self, action: int) -> dict:
        """
        Advance the game one tick.

        action: +1 = move paddle up, -1 = move paddle down.

        Returns an event dict with keys:
            moved_toward : bool   did the paddle move toward the ball's current height?
            hit          : bool   did this tick end a rally with a successful return?
            miss         : bool   did this tick end a rally with a miss?
        """
        assert action in (+1, -1), "action must be +1 (up) or -1 (down)"
        err_before = self.error

        # --- paddle moves (clamped to the field) ---
        self.paddle_y = float(np.clip(
            self.paddle_y + action * self.cfg.paddle_step,
            self.cfg.paddle_height / 2.0,
            1.0 - self.cfg.paddle_height / 2.0,
        ))
        moved_toward = (action > 0) == (err_before > 0)

        # --- ball moves, bouncing off the top and bottom walls ---
        self.ball_x -= self.cfg.ball_speed_x
        self.ball_y += self.ball_vy
        if self.ball_y < 0.0:
            self.ball_y = -self.ball_y
            self.ball_vy = -self.ball_vy
        elif self.ball_y > 1.0:
            self.ball_y = 2.0 - self.ball_y
            self.ball_vy = -self.ball_vy

        hit = miss = False
        rally_length: Optional[int] = None
        self.ticks += 1
        if self.ball_x <= 0.0:
            if abs(self.ball_y - self.paddle_y) <= self.cfg.paddle_height / 2.0:
                hit = True
                self.hits += 1
                self.rally_returns += 1
                self._launch(new_rally=False)   # return it; the rally continues
            else:
                miss = True
                self.misses += 1
                rally_length = self.rally_returns
                self._launch()
        elif self.ticks >= self.cfg.max_ticks_per_traverse:
            # safety valve; should never fire with the default speeds
            self._launch()

        return {"moved_toward": moved_toward, "hit": hit, "miss": miss,
                "rally_length": rally_length}


# ======================================================================================
# The spike-source seam
# ======================================================================================
#
# Everything the closed loop needs from "the neurons" is behind this interface. A future
# real-neuron backend (FinalSpark Neuroplatform API, Cortical Labs cl-sdk) implements the
# same three methods and drops into run_session() with NO change to the loop. See
# README.md section "The real-neuron seam" for what such a backend must provide.
# ======================================================================================

@dataclass
class WindowResult:
    """Everything one decision window produced."""

    sensory_counts: np.ndarray       # (n_sensory,) int   spikes per sensory neuron
    motor_counts: np.ndarray         # (n_motor,)   int   spikes per motor neuron
    synaptic_ops: int                # synaptic events delivered during this window
    sensory_raster: Optional[np.ndarray] = None  # (n_sensory, n_steps) bool, if recorded
    motor_raster: Optional[np.ndarray] = None    # (n_motor,   n_steps) bool, if recorded
    v_trace: Optional[np.ndarray] = None         # (n_motor,   n_steps) mV,   if recorded


class SpikeSource:
    """
    Abstract source of spikes for one decision window.

    A backend must implement:

        stimulate_and_record(error, feedback, record) -> WindowResult
            Drive the substrate with the encoded stimulus for one decision window and
            return the spikes it produced. `error` is the signed ball-paddle offset,
            `feedback` is None / "calm" / "chaotic" (the outcome of the PREVIOUS move,
            delivered as stimulation during this window), and `record` asks for the
            optional full raster/voltage traces.

        learn(window, reward) -> None
            Apply the plasticity update for the window just run. A real-neuron backend
            leaves this a no-op: biological synapses update themselves in response to the
            stimulation, so there is nothing for the host computer to do.

        motor_group_counts(window) -> (up_count, down_count)
            Collapse the per-neuron motor spike counts into the two population totals the
            decoder compares.
    """

    n_motor: int
    n_sensory: int

    def stimulate_and_record(self, error: float, feedback: Optional[str],
                             record: bool = False) -> WindowResult:
        raise NotImplementedError

    def learn(self, window: WindowResult, reward: float) -> None:
        raise NotImplementedError

    def motor_group_counts(self, window: WindowResult) -> tuple[int, int]:
        raise NotImplementedError


class SimulatedSpikeSource(SpikeSource):
    """
    The simulated substrate: Poisson sensory neurons projecting through plastic synapses
    onto leaky integrate-and-fire motor neurons with fixed lateral inhibition.

    Neuron model (per motor neuron i, Euler integration at DT_MS):

        tau_m dv_i/dt = (v_rest - v_i) + I_i(t) + xi_i(t)
        I_i(t)  = g_exc_i(t) - g_inh_i(t) + I_feedback(t)
        tau_syn dg/dt = -g,   g_exc_i += sum_j W[j, i] * s_j(t)  on presynaptic spikes
                              g_inh_i += w_lat * (spikes in the OTHER motor population)
        v_i >= v_threshold  ->  emit spike, v_i <- v_reset, hold for refractory_ms

    LIF is used (rather than the Rulkov map of Budzinski et al. 2018) because the reward-
    modulated synaptic learning rule is defined on conductance-based synaptic input, and
    LIF is the standard, minimal model with an explicit membrane potential -- which the
    LFP (mean field <v>) and the Golomb-Rinzel synchrony index both need. Deviation and
    justification recorded in README.md.
    """

    def __init__(self, cfg: NetworkConfig, plasticity: PlasticityConfig,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.plasticity = plasticity
        self.rng = rng
        self.n_sensory = cfg.n_sensory
        self.n_motor = cfg.n_motor
        self.n_steps = int(round(DECISION_WINDOW_MS / DT_MS))

        # --- plastic sensory -> motor weights, initialised small and SYMMETRIC ---
        # Nothing is pre-wired: every sensory neuron projects to every motor neuron with
        # the same weight (plus tiny jitter to break exact ties), so the naive network
        # cannot prefer either action and sits at chance.
        w0 = cfg.w_init
        self.W = w0 * (1.0 + cfg.w_init_jitter * rng.standard_normal((cfg.n_sensory,
                                                                      cfg.n_motor)))
        self.W = np.clip(self.W, 0.0, w0 * cfg.w_max_ratio)
        self._normalise_weights()
        self.W_initial = self.W.copy()

        # --- fixed lateral inhibition mask: motor pop A -> motor pop B and vice versa ---
        h = cfg.n_motor_per_pop
        self.cross_pop = np.zeros((cfg.n_motor, cfg.n_motor))
        self.cross_pop[:h, h:] = 1.0   # "up" neurons inhibit "down" neurons
        self.cross_pop[h:, :h] = 1.0   # and vice versa

        # --- persistent state (carried across decision windows, like a real culture) ---
        self.v = np.full(cfg.n_motor, cfg.v_rest)
        self.g_exc = np.zeros(cfg.n_motor)
        self.g_inh = np.zeros(cfg.n_motor)
        self.refrac = np.zeros(cfg.n_motor)

        self.total_synaptic_ops = 0
        self.n_windows = 0

    # ---------------------------------------------------------------- encoding -----
    def encode(self, error: float) -> np.ndarray:
        """
        Map the signed ball-paddle offset onto per-neuron Poisson rates (Hz).

        Both populations always fire at `rate_baseline_hz`. The population matching the
        side the ball is on gets an additional rate that saturates in |error|. This is
        the ONLY channel through which the environment reaches the network.
        """
        cfg = self.cfg
        drive = min(abs(error) / cfg.encode_saturation, 1.0) * cfg.rate_max_hz
        rates = np.full(cfg.n_sensory, cfg.rate_baseline_hz)
        if error > 0:                                   # ball above the paddle
            rates[:cfg.n_sensory_per_pop] += drive
        elif error < 0:                                 # ball below the paddle
            rates[cfg.n_sensory_per_pop:] += drive
        return rates

    # ---------------------------------------------------------------- one window ---
    def stimulate_and_record(self, error: float, feedback: Optional[str],
                             record: bool = False) -> WindowResult:
        cfg = self.cfg
        n_steps = self.n_steps
        dt = DT_MS

        rates_hz = self.encode(error)

        # ---- feedback stimulation: how the good/bad verdict physically reaches the
        # ---- neurons. "calm" is a predictable square wave and a constant rate bump;
        # ---- "chaotic" has the SAME MEAN but far higher variance in both amplitude and
        # ---- per-neuron rate, i.e. the same energy delivered unpredictably.
        if feedback == "calm":
            # predictable: a fixed square wave, and a constant rate bump
            rates_hz = rates_hz + cfg.fb_mean_rate_hz
            phase = (np.arange(n_steps) * dt) % cfg.fb_calm_period_ms
            fb_current = np.where(phase < cfg.fb_calm_period_ms * cfg.fb_calm_duty,
                                  cfg.fb_calm_amplitude_mv, 0.0)
            fb_current = np.repeat(fb_current[None, :], cfg.n_motor, axis=0)
        elif feedback == "chaotic":
            # unpredictable: SAME mean current and SAME mean extra rate, high variance.
            # Gamma (not a rectified Normal) keeps the rate non-negative without
            # clipping, so its mean really is fb_mean_rate_hz.
            k, theta = cfg._chaos_rate_gamma
            rates_hz = rates_hz + self.rng.gamma(k, theta, size=cfg.n_sensory)
            fb_current = self.rng.normal(cfg.fb_mean_current_mv, cfg.fb_chaos_sd_mv,
                                         size=(cfg.n_motor, n_steps))
        else:
            fb_current = np.zeros((cfg.n_motor, n_steps))

        p_spike = np.clip(rates_hz * dt / 1000.0, 0.0, 1.0)

        sensory_raster = self.rng.random((cfg.n_sensory, n_steps)) < p_spike[:, None]
        motor_raster = np.zeros((cfg.n_motor, n_steps), dtype=bool)
        v_trace = np.empty((cfg.n_motor, n_steps)) if record else None

        # event-driven synaptic-operation count (see energy_analysis.py for the
        # convention): every sensory spike is delivered to all n_motor targets, and every
        # motor spike is delivered to the n_motor_per_pop neurons of the other population.
        ops = int(sensory_raster.sum()) * cfg.n_motor

        decay_syn = math.exp(-dt / cfg.tau_syn)
        alpha = dt / cfg.tau_m
        noise_scale = cfg.v_noise_mv

        for t in range(n_steps):
            # --- synaptic input ---
            s = sensory_raster[:, t]
            self.g_exc = self.g_exc * decay_syn
            if s.any():
                self.g_exc += self.W[s].sum(axis=0)
            self.g_inh = self.g_inh * decay_syn

            i_total = self.g_exc - self.g_inh + fb_current[:, t]

            # --- membrane update (LIF, Euler) ---
            noise = self.rng.standard_normal(cfg.n_motor) * noise_scale
            self.v = self.v + alpha * (cfg.v_rest - self.v + i_total) + noise * math.sqrt(alpha)

            # --- refractory clamp ---
            clamped = self.refrac > 0
            self.v[clamped] = cfg.v_reset
            self.refrac[clamped] -= dt

            # --- threshold ---
            spiked = self.v >= cfg.v_threshold
            if spiked.any():
                self.v[spiked] = cfg.v_reset
                self.refrac[spiked] = cfg.refractory_ms
                motor_raster[spiked, t] = True
                # lateral inhibition delivered to the opposite population
                self.g_inh += cfg.w_lateral_inhibition * (self.cross_pop[spiked].sum(axis=0))
                ops += int(spiked.sum()) * cfg.n_motor_per_pop

            if record:
                v_trace[:, t] = self.v

        self.total_synaptic_ops += ops
        self.n_windows += 1

        return WindowResult(
            sensory_counts=sensory_raster.sum(axis=1),
            motor_counts=motor_raster.sum(axis=1),
            synaptic_ops=ops,
            sensory_raster=sensory_raster if record else None,
            motor_raster=motor_raster if record else None,
            v_trace=v_trace,
        )

    # ---------------------------------------------------------------- plasticity ---
    def learn(self, window: WindowResult, reward: float) -> None:
        """
        Reward-modulated Hebbian update.

            dW[j, i] = eta * reward * pre_j * post_i

        `pre_j` and `post_i` are the window's sensory and motor spike counts, each
        normalised to [0, 1] by the population maximum so the update magnitude does not
        depend on the absolute firing rate. Weights are clipped to [0, w_max] and then
        homeostatically renormalised so that each motor neuron's TOTAL incoming weight is
        constant: learning REDISTRIBUTES drive between the two sensory populations rather
        than inflating it, which is what stabilises the learning curve.
        """
        if not self.plasticity.enabled or reward == 0.0:
            return
        pre = window.sensory_counts.astype(float)
        post = window.motor_counts.astype(float)
        if pre.max() > 0:
            pre = pre / pre.max()
        if post.max() > 0:
            post = post / post.max()
        self.W += self.plasticity.learning_rate * reward * np.outer(pre, post)
        np.clip(self.W, 0.0, self.cfg.w_init * self.cfg.w_max_ratio, out=self.W)
        self._normalise_weights()

    def _normalise_weights(self) -> None:
        """Hold each motor neuron's total incoming plastic weight at w_total_per_motor."""
        col_sums = self.W.sum(axis=0)
        col_sums[col_sums <= 0] = 1.0
        self.W *= self.cfg.w_total_per_motor / col_sums

    # ---------------------------------------------------------------- decoding ----
    def motor_group_counts(self, window: WindowResult) -> tuple[int, int]:
        h = self.cfg.n_motor_per_pop
        return int(window.motor_counts[:h].sum()), int(window.motor_counts[h:].sum())

    # ---------------------------------------------------------------- diagnostics --
    def weight_selectivity(self) -> float:
        """
        A single scalar summarising how far the weight matrix has moved from symmetric
        toward the correct block structure.

            +1  perfectly selective   ("above"->up and "below"->down carry all the weight)
             0  symmetric / naive
            -1  perfectly anti-selective

        This is a DIAGNOSTIC ONLY -- it is never used by the loop, the decoder, or the
        reward. It exists so the verifier can confirm that what changed is the synapses.
        """
        hs, hm = self.cfg.n_sensory_per_pop, self.cfg.n_motor_per_pop
        congruent = self.W[:hs, :hm].sum() + self.W[hs:, hm:].sum()
        incongruent = self.W[:hs, hm:].sum() + self.W[hs:, :hm].sum()
        total = congruent + incongruent
        return float((congruent - incongruent) / total) if total > 0 else 0.0


class SurrogateSpikeSource(SimulatedSpikeSource):
    """
    ABLATION #2 -- "the neurons are removed".

    Identical to SimulatedSpikeSource in every respect (same encoder, same decoder, same
    plasticity machinery, same reward), except that the motor spike counts handed to the
    DECODER are replaced by a rate-matched Poisson surrogate: independent Poisson draws
    whose mean equals the mean firing rate the real network produced in the same window.

    This is the strict form of the control. Firing rate, window length, decoder, learning
    rule and reward are all preserved; the only thing destroyed is the stimulus-dependent
    STRUCTURE of the spikes. If the paddle still learns to track the ball, then the
    information is not travelling through the network's spikes and the encoder/decoder is
    doing the work. It must therefore fail to learn.
    """

    def stimulate_and_record(self, error: float, feedback: Optional[str],
                             record: bool = False) -> WindowResult:
        window = super().stimulate_and_record(error, feedback, record)
        mean_count = float(window.motor_counts.mean())
        window.motor_counts = self.rng.poisson(max(mean_count, 1e-9),
                                               size=self.cfg.n_motor).astype(int)
        return window


class RealNeuronSpikeSource(SpikeSource):
    """
    THE SEAM TO REAL BIOLOGY -- not implemented, deliberately, and never silently used.

    This class documents exactly what a FinalSpark Neuroplatform or Cortical Labs cl-sdk
    backend has to provide for the closed loop in run_session() to drive living neurons
    with no change to the loop itself. Instantiating it raises, so the package can never
    quietly pretend to have run on real cells.

    A concrete backend must implement:

      stimulate_and_record(error, feedback, record)
          * Convert `error` to a stimulation pattern on the sensory electrodes. On a
            multi-electrode array this is typically biphasic pulses whose FREQUENCY
            encodes |error| and whose ELECTRODE SITE encodes the sign, mirroring
            `SimulatedSpikeSource.encode`.
          * Deliver the previous move's verdict as the feedback stimulus during this
            window: `feedback == "calm"` -> a fixed, predictable pulse train at fixed
            sites; `feedback == "chaotic"` -> randomised sites, timings and amplitudes at
            matched mean rate.
          * Record DECISION_WINDOW_MS of activity from the motor electrodes, spike-sort
            or threshold it, and return the per-channel spike counts in a WindowResult.
            `synaptic_ops` should be reported as NaN or an explicit estimate -- the
            synapse count of a living culture is not directly observable, and must not be
            reported as if it were measured.

      learn(window, reward)
          * A NO-OP. This is the key structural difference from the simulation: biological
            synapses update themselves in response to the calm/chaotic stimulation. There
            is no host-side weight matrix to write.

      motor_group_counts(window)
          * Sum the spike counts of the electrode channels assigned to the "up" and
            "down" motor regions.

    Additional obligations of a real backend, none of which the simulation needs:
    electrode impedance and viability checks before each session; stimulation artefact
    blanking in the first ~2 ms after each pulse; drift correction across the session;
    and a hard safety limit on injected charge per phase per electrode.
    """

    def __init__(self, *args, **kwargs):  # pragma: no cover - intentionally unreachable
        raise NotImplementedError(
            "RealNeuronSpikeSource is a documented interface, not an implementation. "
            "No result in this package was produced on living neurons. Implement this "
            "class against the FinalSpark Neuroplatform API or Cortical Labs cl-sdk once "
            "neuron access is granted."
        )


# ======================================================================================
# The closed loop
# ======================================================================================

@dataclass
class SessionResult:
    """Everything one closed-loop session produced."""

    hits: np.ndarray            # (n_decisions,) 1 where the decision ended in a hit
    misses: np.ndarray          # (n_decisions,) 1 where the decision ended in a miss
    toward: np.ndarray          # (n_decisions,) 1 where the paddle moved toward the ball
    actions: np.ndarray         # (n_decisions,) +1 up, -1 down
    errors: np.ndarray          # (n_decisions,) signed ball-paddle offset before the move
    up_counts: np.ndarray       # (n_decisions,) "up" population spike count
    down_counts: np.ndarray     # (n_decisions,) "down" population spike count
    rally_lengths: np.ndarray   # length of each completed rally, in decisions
    synaptic_ops: np.ndarray    # (n_decisions,) synaptic events per decision
    selectivity: np.ndarray     # (n_decisions,) weight-selectivity diagnostic
    source: SpikeSource         # the substrate, left in its final trained state

    @property
    def n_decisions(self) -> int:
        return len(self.actions)


def run_session(
    n_decisions: int,
    seed: int,
    *,
    plasticity_enabled: bool = True,
    surrogate_spikes: bool = False,
    net_cfg: Optional[NetworkConfig] = None,
    plast_cfg: Optional[PlasticityConfig] = None,
    pong_cfg: Optional[PongConfig] = None,
) -> SessionResult:
    """
    Run one closed-loop session and return everything it produced.

    plasticity_enabled=False  -> ABLATION #1 (no weight updates ever)
    surrogate_spikes=True     -> ABLATION #2 (decoder reads rate-matched random spikes)

    Both ablations leave the encoder, decoder, reward and environment untouched.
    """
    net_cfg = net_cfg or NetworkConfig()
    plast_cfg = plast_cfg or PlasticityConfig()
    pong_cfg = pong_cfg or PongConfig()
    plast_cfg = replace(plast_cfg, enabled=plasticity_enabled)

    # Independent random streams so that, e.g., turning plasticity off does not change
    # the ball's trajectory or the decoder's tie-breaks. Same seed -> same game.
    ss = np.random.SeedSequence(seed)
    rng_env, rng_net, rng_dec = (np.random.default_rng(s) for s in ss.spawn(3))

    env = PongEnv(pong_cfg, rng_env)
    cls = SurrogateSpikeSource if surrogate_spikes else SimulatedSpikeSource
    source: SpikeSource = cls(net_cfg, plast_cfg, rng_net)

    hits = np.zeros(n_decisions, dtype=np.int8)
    misses = np.zeros(n_decisions, dtype=np.int8)
    toward = np.zeros(n_decisions, dtype=np.int8)
    actions = np.zeros(n_decisions, dtype=np.int8)
    errors = np.zeros(n_decisions)
    up_counts = np.zeros(n_decisions, dtype=np.int32)
    down_counts = np.zeros(n_decisions, dtype=np.int32)
    ops = np.zeros(n_decisions, dtype=np.int64)
    selectivity = np.zeros(n_decisions)
    rally_lengths: list[int] = []

    feedback: Optional[str] = None   # verdict of the PREVIOUS move, delivered as stimulation

    for k in range(n_decisions):
        error = env.error

        # ---- encode -> stimulate -> record -------------------------------------
        window = source.stimulate_and_record(error, feedback)

        # ---- decode: the ONLY thing that determines the action is the comparison of
        # ---- the two motor populations' spike counts. Exact ties are broken by a coin
        # ---- flip, never by the ball's position.
        up, down = source.motor_group_counts(window)
        if up > down:
            action = +1
        elif down > up:
            action = -1
        else:
            action = +1 if rng_dec.random() < 0.5 else -1

        # ---- act ----------------------------------------------------------------
        event = env.step(action)

        # ---- judge --------------------------------------------------------------
        reward = plast_cfg.reward_toward if event["moved_toward"] else -plast_cfg.reward_toward
        if event["hit"]:
            reward += plast_cfg.reward_hit
        elif event["miss"]:
            reward -= plast_cfg.reward_miss

        # ---- learn: the weight update is what constitutes learning ---------------
        source.learn(window, reward)

        # ---- feedback for the NEXT window: calm if good, chaotic if bad ----------
        feedback = "calm" if reward > 0 else "chaotic"

        hits[k] = event["hit"]
        misses[k] = event["miss"]
        toward[k] = event["moved_toward"]
        actions[k] = action
        errors[k] = error
        up_counts[k] = up
        down_counts[k] = down
        ops[k] = window.synaptic_ops
        selectivity[k] = source.weight_selectivity()
        if event["rally_length"] is not None:
            rally_lengths.append(event["rally_length"])

    return SessionResult(
        hits=hits, misses=misses, toward=toward, actions=actions, errors=errors,
        up_counts=up_counts, down_counts=down_counts,
        rally_lengths=np.array(rally_lengths, dtype=float),
        synaptic_ops=ops, selectivity=selectivity, source=source,
    )


# ======================================================================================
# Metrics
# ======================================================================================

def random_agent_hit_rate(n_decisions: int, seed: int,
                          pong_cfg: Optional[PongConfig] = None) -> dict:
    """
    The true chance baseline for HIT RATE: a coin-flipping agent on the same environment.

    This exists because "the controls stay at chance" is easy to state for tracking
    accuracy -- chance is obviously 0.5 -- but NOT obvious for hit rate, which depends on
    the paddle geometry and ball speed. Without this number, "at chance" is an assertion.
    With it, it is a comparison. No network is run: the action is a fair coin flip.
    """
    pong_cfg = pong_cfg or PongConfig()
    ss = np.random.SeedSequence(seed + 77_000)
    rng_env, rng_act = (np.random.default_rng(s) for s in ss.spawn(2))
    env = PongEnv(pong_cfg, rng_env)
    hits = misses = toward = 0
    rallies: list[int] = []
    for _ in range(n_decisions):
        action = +1 if rng_act.random() < 0.5 else -1
        ev = env.step(action)
        hits += ev["hit"]
        misses += ev["miss"]
        toward += ev["moved_toward"]
        if ev["rally_length"] is not None:
            rallies.append(ev["rally_length"])
    total = hits + misses
    return {
        "hit_rate": hits / total if total else float("nan"),
        "tracking": toward / n_decisions,
        "rally_length": float(np.mean(rallies)) if rallies else float("nan"),
        "n_rallies": total,
    }


def rolling_mean(x: Sequence[float] | np.ndarray, window: int) -> np.ndarray:
    """
    Trailing rolling mean over a growing window; same length as `x`.

    Element i is the mean of x[max(0, i-window+1) : i+1]. Over the first `window`
    elements the window is not yet full, so those values average fewer samples -- which
    is why every figure that plots this starts its display once the window has filled,
    and why no reported number is computed from it (all reported gaps use fixed slices
    of the raw data).
    """
    x = np.asarray(x, dtype=float)
    if window <= 1:
        return x.copy()
    csum = np.concatenate([[0.0], np.cumsum(x)])
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def hit_rate(result: SessionResult, first: Optional[int] = None,
             last: Optional[int] = None) -> float:
    """
    Fraction of completed rallies that ended in a hit, over a slice of the session.

    This is the headline performance measure. It is a per-RALLY rate, not a per-decision
    rate: decisions that did not end a rally are not counted in either numerator or
    denominator, so the measure cannot be inflated by rally length.
    """
    h, m = result.hits, result.misses
    if first is not None:
        h, m = h[:first], m[:first]
    if last is not None:
        h, m = h[-last:], m[-last:]
    total = int(h.sum() + m.sum())
    return float(h.sum() / total) if total > 0 else float("nan")


def local_field_potential(v_trace: np.ndarray) -> np.ndarray:
    """
    LFP = the network mean field V(t) = <v_i(t)>, averaged over neurons.

    This is the quantity a real extracellular electrode approximates: a spatially
    averaged membrane signal, not a single cell. Following the mean-field treatment in
    Budzinski et al. 2018 (Physica A 507:321), where the mean field of the network is used
    as the analogue of an experimentally recorded LFP.

    v_trace: (n_neurons, n_steps) membrane potentials.
    """
    return np.asarray(v_trace, dtype=float).mean(axis=0)


def golomb_rinzel_chi(traces: np.ndarray) -> float:
    """
    Population synchrony index chi (Golomb & Rinzel).

        chi^2 = Var_t[ V(t) ] / ( (1/N) sum_i Var_t[ v_i(t) ] )

    where V(t) = (1/N) sum_i v_i(t) is the population mean field. chi -> 1 for a fully
    synchronous population (the mean field fluctuates as much as its members) and
    chi -> 0 for asynchronous firing (individual fluctuations average away). For a finite
    population of N independent neurons chi is ~1/sqrt(N) rather than 0 -- with N = 60
    that floor is ~0.13, which is quoted alongside every reported value so a small chi is
    not mistaken for exact asynchrony.

    Accepts either membrane-potential traces or binned spike-count traces, which is what
    makes it directly applicable to the real FinalSpark recordings in
    finalspark_analysis.py.

    traces: (n_neurons, n_samples)
    """
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2 or traces.shape[0] < 2 or traces.shape[1] < 2:
        return float("nan")
    mean_field = traces.mean(axis=0)
    var_field = float(np.var(mean_field))
    mean_var = float(np.mean(np.var(traces, axis=1)))
    if mean_var <= 0:
        return float("nan")
    return float(math.sqrt(max(var_field / mean_var, 0.0)))


def chi_asynchronous_floor(n_neurons: int) -> float:
    """The value chi takes for N independent (asynchronous) neurons: 1/sqrt(N)."""
    return 1.0 / math.sqrt(n_neurons)


def kuramoto_order_parameter(raster: np.ndarray) -> np.ndarray:
    """
    Kuramoto order parameter R(t) from a spike raster, as used for spiking networks in
    Budzinski et al. 2018 (Physica A 507:321).

    Each neuron is assigned a phase that advances linearly from 0 to 2*pi between two
    consecutive spikes:

        phi_i(t) = 2*pi * (t - t_k) / (t_{k+1} - t_k),   t_k <= t < t_{k+1}

    and R(t) = | (1/N) sum_i exp(i phi_i(t)) |. R = 1 is full phase synchrony, R ~ 0 is
    incoherence. Samples outside a neuron's first-to-last spike interval are undefined and
    are excluded from that timestep's average.

    raster: (n_neurons, n_steps) boolean.
    """
    raster = np.asarray(raster, dtype=bool)
    n_neurons, n_steps = raster.shape
    phases = np.full((n_neurons, n_steps), np.nan)
    for i in range(n_neurons):
        times = np.flatnonzero(raster[i])
        for a, b in zip(times[:-1], times[1:]):
            if b > a:
                seg = np.arange(a, b)
                phases[i, seg] = 2.0 * np.pi * (seg - a) / (b - a)
    with np.errstate(invalid="ignore"):
        z = np.exp(1j * phases)
    valid = ~np.isnan(phases)
    counts = valid.sum(axis=0)
    z = np.where(valid, z, 0.0)
    out = np.zeros(n_steps)
    nz = counts > 0
    out[nz] = np.abs(z.sum(axis=0)[nz] / counts[nz])
    return out


def firing_rates_hz(raster: np.ndarray, dt_ms: float = DT_MS) -> np.ndarray:
    """Per-neuron firing rate in Hz from a boolean raster."""
    raster = np.asarray(raster, dtype=bool)
    duration_s = raster.shape[1] * dt_ms / 1000.0
    return raster.sum(axis=1) / duration_s


def bin_spike_times(spike_times_ms: Sequence[Sequence[float]], duration_ms: float,
                    bin_ms: float) -> np.ndarray:
    """
    Bin per-channel spike times into a (n_channels, n_bins) count matrix.

    Used by finalspark_analysis.py so that the SAME chi and Kuramoto functions can be run
    on real multi-electrode recordings as on the simulation.
    """
    n_bins = max(int(round(duration_ms / bin_ms)), 1)
    out = np.zeros((len(spike_times_ms), n_bins))
    edges = np.arange(n_bins + 1) * bin_ms
    for i, times in enumerate(spike_times_ms):
        if len(times):
            out[i], _ = np.histogram(np.asarray(times, dtype=float), bins=edges)
    return out
