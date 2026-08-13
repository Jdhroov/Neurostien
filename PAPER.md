# Closed-loop learning in a simulated spiking network, with a cited five-substrate energy analysis

**Dhroov Joshi, Eesha Joshi**

*Independent researchers*

---

## Abstract

Machine learning's energy cost is now a first-order constraint, and biological neural
tissue performs synaptic computation at an energy per event that silicon does not approach.
Cultured neurons have been shown to adapt within a closed sensorimotor loop (DishBrain;
Kagan et al. [7]), making biological substrate a candidate compute medium. Here we
reproduce that closed-loop learning pipeline entirely in simulation, on a single laptop
CPU, and subject it to the ablation controls that determine whether the network — rather
than the encoder and decoder — is what learns. A 120-neuron network of Poisson sensory
units projecting through plastic synapses onto leaky integrate-and-fire motor neurons
learns Pong via reward-modulated Hebbian plasticity with homeostatic normalisation, driven
by predictable-versus-unpredictable feedback stimulation of matched mean amplitude. Across 8
fixed seeds the hit rate rises from 0.107 ± 0.101 to 0.835 ± 0.049 and mean rally length
from 0.32 ± 0.25 to 4.83 ± 1.69, while two controls — plasticity disabled, and the motor
spikes replaced by a rate-matched Poisson surrogate — remain at a *measured* chance level
throughout (0.118 ± 0.036 and 0.095 ± 0.058 against a coin-flipping agent's 0.124 ± 0.033;
Cohen's *d* = 16.7 and 13.8). Population synchrony rises (χ 0.305 → 0.444) with firing rate
unchanged, indicating a structural rather than an amplitude change. We separately measure
the workload (8,986 ± 519 synaptic operations per decision) and price it on five substrates
using per-operation figures read from primary sources, spanning 7.8 orders of magnitude. We
state explicitly that four of the five substrate figures are projections and that the
simulation itself is the *least* efficient of the five; the biological figure remains an
estimate until real neuron access makes it a measurement. An analysis module for real
multi-electrode recordings is implemented and self-tested but has **not** been run on real
data, which we state as an unmet objective rather than a result.

**Keywords:** spiking neural networks; closed-loop learning; reward-modulated plasticity;
free-energy principle; biological computing; neuromorphic energy; local field potential;
population synchrony

---

## Highlights

- A simulated spiking network learns Pong in a closed sensorimotor loop; hit rate
  0.107 ± 0.101 → 0.835 ± 0.049 over 8 fixed seeds.
- Two ablation controls — plasticity off, and rate-matched surrogate spikes — remain
  statistically indistinguishable from a coin-flipping agent for the whole session,
  establishing that the network's spikes carry the behaviour.
- Learning-related synchrony increases (χ 0.305 → 0.444) with no change in firing rate,
  so the effect is structural, not a rate artefact.
- A five-substrate energy comparison built from primary sources spans 7.8 orders of
  magnitude; the ordering of CPU, GPU and neuromorphic is reported as **unresolved**
  because their ranges overlap.

---

## 1 · Introduction

The energy cost of large-scale machine learning has become a design constraint rather than
an accounting detail; Strubell et al. [1] made the training-time energy and carbon cost of
large natural-language models an object of explicit accounting rather than an externality.
The dominant term in digital neural computation is not arithmetic but data movement: Horowitz [2] gives a 32-bit floating-point multiply at 3.7 pJ and a 32 KB
cache access at 20 pJ in a 45 nm process, against 1.3–2.6 nJ for a DRAM access — a gap of
two orders of magnitude between computing on a number and fetching it. Specialised
neuromorphic silicon narrows this by co-locating memory and computation, reaching
12.7–26 pJ per synaptic operation across several fabricated chips [3,4,5].

Biological tissue operates further down the same axis. From the grey-matter energy budget
of Attwell and Laughlin [6], a single vesicle of glutamate released costs 1.64 × 10⁵ ATP
molecules, which converts to roughly 8–16 fJ per synaptic event — three orders of magnitude
below the best neuromorphic figure. This is the quantitative motivation for treating
cultured neurons as a compute substrate rather than only as an object of study.

That possibility became concrete with DishBrain [7], in which cortical cell cultures on a
multi-electrode array were embedded in a simulated Pong environment and showed adaptation
within minutes of gameplay, using predictable stimulation as feedback for good outcomes and
unpredictable stimulation for bad ones — an implementation of the free-energy principle [9],
under which a system acts to minimise the surprise of its sensory input. The strength of
the claim in [7] was contested [8], principally over the interpretation of "sentience" and
the adequacy of the controls; we cite both, and confine ourselves to the *method*.

**What this work contributes.** Prior work established the paradigm on living cells. This
paper does three things that are complementary rather than novel:

1. It **reproduces the closed-loop learning pipeline in simulation**, and — the substantive
   part — subjects it to the ablation controls that distinguish "the network learned" from
   "the encoder and decoder solved the task". We report the controls as the primary result.
2. It adds a **five-substrate energy analysis** in which the workload is measured by us and
   every per-operation energy is read from a primary source, with ranges rather than point
   values, and with the ordering claim weakened wherever the sources do not support it.
3. It **implements and self-tests an analysis module for real multi-electrode recordings**
   from the FinalSpark Neuroplatform [10], so that the measures reported here can be applied
   unchanged to real signals. We have **not** obtained that dataset, and the module has
   therefore **not** been run on real recordings; we report this as an unmet objective in
   §5, not as a result.

We make no claim of novelty in the paradigm, and no claim whatsoever about sentience.

---

## 2 · Methods

### 2.1 · Pong environment

A one-paddle Pong on a unit square. The ball travels right-to-left at 0.05 field units per
tick (≈ 20 ticks per traverse), with vertical velocity drawn uniformly from ±0.030 per tick
and specular reflection at the top and bottom walls. The paddle occupies the left wall, has
height 0.12, and moves ±0.035 per decision. A traverse ends in a **hit** if
|*y*<sub>ball</sub> − *y*<sub>paddle</sub>| ≤ 0.06 and a **miss** otherwise; on a hit the
ball is returned and the rally continues, on a miss the rally ends and is recorded.

The environment exposes exactly one observable to the agent — the signed vertical offset
*e* = *y*<sub>ball</sub> − *y*<sub>paddle</sub> — and accepts exactly one binary action.
This is a structural guarantee against information leakage, and it is audited empirically
(§2.7).

### 2.2 · The unit of computation: one decision

One **decision** is one pass of the closed loop: encode the current ball state, integrate
the network for exactly *T* = 100 ms of simulated time at Δ*t* = 1 ms, and decode exactly
one paddle action. The game advances one tick per decision. Operations per decision and
energy per decision both refer to this unit.

### 2.3 · Neuron model and network

The network comprises 120 neurons: two sensory populations of 30 (ball-above, ball-below)
and two motor populations of 30 (move-up, move-down).

**Sensory units** are inhomogeneous Poisson generators. Both populations fire at a baseline
5 Hz; the population matching the sign of *e* receives an additional rate saturating in |*e*|:

&nbsp;&nbsp;&nbsp;&nbsp;*r*<sub>drive</sub> = *r*<sub>max</sub> · min(|*e*| / *e*<sub>sat</sub>, 1),
&nbsp;&nbsp; *r*<sub>max</sub> = 45 Hz, *e*<sub>sat</sub> = 0.35

**Motor units** are leaky integrate-and-fire (LIF) neurons — the model originating with
Lapicque in 1907 (translated and discussed by Brunel and van Rossum [11]) and reviewed in the
form used here by Burkitt [12]. They are integrated by explicit Euler:

&nbsp;&nbsp;&nbsp;&nbsp;τ<sub>m</sub> d*v*<sub>i</sub>/d*t* = (*V*<sub>rest</sub> − *v*<sub>i</sub>) + *I*<sub>i</sub>(*t*) + ξ<sub>i</sub>(*t*)

&nbsp;&nbsp;&nbsp;&nbsp;*I*<sub>i</sub>(*t*) = *g*<sup>exc</sup><sub>i</sub>(*t*) − *g*<sup>inh</sup><sub>i</sub>(*t*) + *I*<sub>fb</sub>(*t*)

&nbsp;&nbsp;&nbsp;&nbsp;τ<sub>syn</sub> d*g*/d*t* = −*g*, with *g*<sup>exc</sup><sub>i</sub> += Σ<sub>j</sub> *W*<sub>ji</sub> *s*<sub>j</sub>(*t*) on presynaptic spikes

with *V*<sub>rest</sub> = *V*<sub>reset</sub> = −65 mV, threshold −50 mV, τ<sub>m</sub> = 20 ms,
τ<sub>syn</sub> = 5 ms, absolute refractory period 2 ms, and per-step membrane noise
ξ of s.d. 1.2 mV. On threshold crossing the neuron emits a spike and is reset.

The two motor populations inhibit each other through fixed, non-plastic cross-population
synapses (weight 1.1), producing winner-take-all competition. Because this inhibition is
symmetric it cannot encode a direction preference.

We use LIF rather than the Rulkov map used by Budzinski et al. [13] because our learning rule
is defined on conductance-based synaptic input, and because both the local field potential
and the Golomb–Rinzel synchrony index require an explicit membrane potential. We retain
from [13] the mean-field treatment of the LFP and the Kuramoto order parameter.

**Initialisation.** The 60 × 60 sensory→motor matrix *W* is uniform (*w*₀ = 200/60 ≈ 3.33)
with 2 % multiplicative jitter, then column-normalised. Nothing is pre-wired; measured naive
weight selectivity is 0.000 ± 0.000 (§2.8).

### 2.4 · Decoding

Spike counts are summed within each motor population over the decision window and compared:
the action is +1 (up) if the "up" count exceeds the "down" count, −1 otherwise, and exact
ties are broken by an unbiased coin flip drawn from a random stream independent of the
environment. **No other quantity influences the action.**

### 2.5 · Feedback stimulation

The verdict on the previous move is delivered as stimulation during the current window,
implementing the predictable/unpredictable contrast of [7] under the free-energy framing [9].
The two conditions deliver the **same mean drive** and differ only in predictability, and
this equality is enforced by construction rather than asserted:

- **calm** (good outcome): a fixed 20 ms-period square wave at 25 % duty whose amplitude is
  derived as mean ÷ duty (8.0 mV amplitude → 2.0 mV time-average) delivered to all motor
  neurons, plus a constant +3.0 Hz to all sensory rates. Deterministic, therefore predictable.
- **chaotic** (bad outcome): a current of mean 2.0 mV and s.d. 6.0 mV drawn independently per
  neuron per timestep, plus a per-neuron extra sensory rate drawn from a **Gamma**
  distribution with mean 3.0 Hz and s.d. 12.0 Hz. Gamma is used rather than a rectified
  Normal because it is non-negative by construction, so clipping cannot inflate its mean.

Verified numerically by `NetworkConfig.feedback_mean_check()`: calm 2.000 mV / 3.000 Hz
versus chaotic 2.001 mV / 3.022 Hz. Both are non-lateralised — identical in distribution
across the two motor populations — so neither can carry directional information.

### 2.6 · Reward-modulated plasticity

The reward for a decision is *r* = ±1 according to whether the paddle moved toward the ball,
plus 2 on a hit and −2 on a miss. The weight update is Hebbian in the sense of Hebb [14] —
coincident pre- and post-synaptic activity strengthens a synapse — but gated by a third,
global reward signal, making it an instance of the three-factor learning rules reviewed by
Frémaux and Gerstner [15]:

&nbsp;&nbsp;&nbsp;&nbsp;Δ*W*<sub>ji</sub> = η · *r* · *ŝ*<sub>j</sub> · *m̂*<sub>i</sub>,
&nbsp;&nbsp; η = 0.05

where *ŝ* and *m̂* are the window's sensory and motor spike counts each normalised by their
population maximum. Weights are clipped to [0, 3*w*₀] and then **homeostatically
normalised** so that every motor neuron's total incoming weight is held at 200 — a
multiplicative rescaling in the spirit of the synaptic scaling described by Turrigiano [16],
though applied here per decision as an algorithmic stabiliser rather than as a model of the
biological process. Learning therefore *redistributes* drive between the two sensory
populations rather than inflating it, which is what stabilises the learning curve.

**Which mechanism constitutes learning.** The process that changes the network over time is
this weight update. The calm/chaotic stimulation is *how* the reward sign is physically
delivered to the neurons as input; it perturbs the dynamics but carries no memory. This
distinction determines what the ablations switch off.

### 2.7 · Ablation controls

- **Control 1 — plasticity off.** The weight update never runs. Everything else is identical,
  including real network spikes, the encoder, the decoder, the reward computation and the
  feedback stimulation.
- **Control 2 — rate-matched surrogate spikes.** The motor spike counts handed to the
  *decoder* are replaced by independent Poisson draws whose mean equals the mean firing rate
  the real network produced in that same window. Firing rate, window length, encoder,
  decoder, reward and the **full plasticity machinery** are preserved; only the
  stimulus-dependent structure of the spikes is destroyed.

**Leakage audit.** On every run we trace each action back to the spike counts that produced
it and assert that no action on a non-tie disagrees with argmax(up, down). We additionally
report the correlation between sign(*e*) and the motor spike margin (up − down), which
should be near zero in the controls if no information reaches the decoder by another route.

### 2.8 · Metrics

- **Hit rate**: hits / completed rallies. A per-rally rate, so it cannot be inflated by rally
  length. **Tracking accuracy**: the per-decision fraction of moves toward the ball, a denser
  readout with chance at 0.5. Note that tracking accuracy is *precisely the quantity the
  per-decision reward optimises*, so it is a **manipulation check** confirming the teaching
  signal reached the network, not an independent outcome; hit rate and rally length are the
  independent outcomes.
- **Chance baseline.** Chance for tracking accuracy is 0.5 by construction, but chance for
  hit rate depends on the paddle geometry and ball speed, so it is *measured* with a
  coin-flipping agent on the same environment and seeds rather than assumed.
- **LFP**: the network mean field *V*(*t*) = ⟨*v*<sub>i</sub>(*t*)⟩ over the motor population.
  Both Budzinski et al. [13] and Golomb, Wang and Rinzel [17] treat the population-averaged
  voltage as the analogue of an experimentally recorded local field potential.
- **Population synchrony χ**, exactly as defined in [17,18]:

  &nbsp;&nbsp;&nbsp;&nbsp;χ² = Var<sub>t</sub>[*V*(*t*)] / ⟨Var<sub>t</sub>[*v*<sub>i</sub>(*t*)]⟩<sub>i</sub>

  χ = 1 for a fully synchronous population and → 0 for an incoherent one. For *N*
  independent neurons the definition gives χ = 1/√*N*; with *N* = 60 that floor is **0.129**,
  and all reported values are quoted against it rather than against zero.
- **Kuramoto order parameter** *R*(*t*) = |⟨exp(*i*φ<sub>i</sub>(*t*))⟩| — the coherence
  measure introduced by Kuramoto [19] — with per-neuron phase advancing linearly from 0 to
  2π between consecutive spikes, applied to spiking networks following [13].
- **Weight selectivity** (diagnostic only, never used by the loop): the normalised difference
  between congruent (above→up, below→down) and incongruent weight mass, +1 for perfect
  selectivity and 0 for symmetric.

All reported quantities are the mean ± s.d. across **8 fixed seeds (1–8)**, listed in code.
Significance is assessed by an **exact two-sided permutation test** enumerating all
C(16,8) = 12,870 label assignments; its attainable minimum *p* is 2/12,870 = 1.55 × 10⁻⁴.
Effect sizes are Cohen's *d* with the pooled standard deviation, as defined by Cohen [20].

### 2.9 · Energy method

Energy per task is the product of two factors from different sources:

&nbsp;&nbsp;&nbsp;&nbsp;**energy per decision = (operations per decision) × (energy per operation)**

**Operations per decision** is *measured* in the running simulation, event-driven: each
sensory spike is delivered to all 60 motor targets, and each motor spike to the 30 neurons
of the opposite population. Any substrate executing this workload performs this many
synaptic events, so the count carries across substrates unchanged. It is **not**, however, a
constant of the task: a trained paddle stays near the ball, so |*e*| and hence sensory drive
fall, and the count differs by ~1.7× between the learning condition (8,986 ± 519) and the
ablation controls (15,066 and 14,829). The comparison prices the learning condition and
reports the spread.

**Energy per operation** is taken from published sources for four of the five substrates and
is never measured by us (Table 2). For the Python simulation only, energy is measured
end-to-end on the host machine.

**Measurement isolation.** Following the requirement to measure our process rather than the
machine, we use process CPU-time rather than wall-clock, subtract a null-workload baseline,
warm up before timing, run N ≥ 5 trials and report minimum and median, and normalise per
synaptic operation. Where Intel RAPL counters are available the measurement is in real
joules; the development machine (Apple M4, macOS) exposes no such counter — RAPL is
Intel/Linux-only and `powermetrics` requires root — so the reported figure is process
CPU-time × a stated 2–8 W active-core assumption and is labelled an **estimate**. CPU
affinity pinning is likewise unavailable on macOS.

### 2.10 · Real-data module

`finalspark_analysis.py` is written to apply the same LFP, χ and Kuramoto implementations to
real multi-electrode recordings from the FinalSpark Neuroplatform [10], whose archive is
available free for research use. Spikes are detected by threshold crossing at 4.5 robust
standard deviations below baseline, after a sliding-window high-pass, where the robust
standard deviation is estimated as median(|*x*|)/0.6745 — the estimator introduced for
extracellular spike detection by Quiroga et al. [21], which avoids the inflation of the
plain standard deviation by the spikes themselves.

**We have not obtained that dataset, and this module has therefore never been run on real
recordings.** It has been exercised end-to-end only on clearly-labelled synthetic input,
which writes no figure and no result file. The module skips cleanly with exit status 0 when
the dataset is absent. Should the data be obtained, the constraint that governs its use is
that **those recordings are spontaneous or other-task neuronal activity; they are not
neurons playing Pong**, and no task-performance claim could be made from them.

### 2.11 · Reproducibility

Core simulation and figures depend only on `numpy` and `matplotlib`. All scientific outputs
are fully determined by the fixed seeds and reproduced bit-exactly across repeated runs on
the development machine, and were reproduced key-by-key from a clean copy by an independent
verifier. Cross-machine identity follows from fixed seeds and IEEE-754 arithmetic but has
been tested on one machine only. The measured energy is machine- and load-dependent, is reported
with trial statistics, and never feeds back into the deterministic figures. `python
run_all.py` regenerates every figure and number in this paper in ≈ 3.5 minutes.

---

## 3 · Results

### 3.1 · The network learns; both controls do not

**Figure 1** (`outputs/fig1_learning_curve.png`).

**Table 1 — learning, controls and the measured chance baseline. Mean ± s.d. over 8 seeds,
3,000 decisions per session.**

| Condition | Hit rate, first 150 | Hit rate, final 1,000 | Tracking, final 1,000 | Rally length |
| --- | --- | --- | --- | --- |
| Learning | 0.107 ± 0.101 | **0.835 ± 0.049** | **0.880 ± 0.011** | **4.83 ± 1.69** |
| Control 1 (plasticity off) | 0.089 ± 0.106 | 0.118 ± 0.036 | 0.502 ± 0.017 | 0.13 ± 0.05 |
| Control 2 (surrogate spikes) | 0.054 ± 0.074 | 0.095 ± 0.058 | 0.491 ± 0.021 | 0.11 ± 0.08 |
| *Chance (coin-flipping agent)* | — | *0.124 ± 0.033* | *0.501 ± 0.014* | *0.14* |

Learning versus Control 1: hit-rate gap +0.718, *d* = 16.7; tracking gap +0.378, *d* = 26.0.
Learning versus Control 2: hit-rate gap +0.740, *d* = 13.8; tracking gap +0.389, *d* = 23.2.
All four comparisons return *p* = 1.55 × 10⁻⁴, the exact test's attainable minimum at this
sample size; we report it as such rather than as an unbounded inequality.

**"At chance" is measured, not asserted.** Neither control differs from the coin-flipping
agent (Control 1, *p* = 0.74; Control 2, *p* = 0.25). Within the learning condition, mean
rally length rises from 0.32 ± 0.25 to 4.83 ± 1.69.

**Robustness.** The reported effect is computed on raw, unsmoothed per-decision data between
fixed slices; smoothing is used only for display. The naive→trained tracking gap is
0.225 ± 0.023 with no smoothing and 0.243, 0.259, 0.283 and 0.289 at rolling windows of 50,
100, 200 and 500. The trained hit rate is 0.885 ± 0.082, 0.875 ± 0.069, 0.835 ± 0.049 and
0.835 ± 0.055 over final slices of 250, 500, 1,000 and 1,500 decisions. The effect is not an
artefact of either choice. An independent verifier additionally replicated the result on 16
seeds not reported here (100–115): learning 0.805 ± 0.061, Control 1 0.124 ± 0.041, Control 2
0.109 ± 0.031.

**Leakage.** Across all three conditions, **0 of 24,000 actions per condition** (72,000
total) disagreed with the argmax of the motor spike counts. The correlation between
sign(*e*) and the motor spike margin was +0.622 in the learning condition and −0.003 and
+0.005 in Controls 1 and 2 respectively: information reaches the paddle through the
network's spikes, and only after learning. Four independently constructed exploits — a blind
encoder, a shuffled sensory mapping, a feedback-only agent, and win-stay/lose-shift — all
returned tracking accuracy of 0.502–0.505 (see `VERIFICATION.md`).

**An instructive detail.** In Control 2 the weights still become selective
(0.203 ± 0.026) while behaviour remains at chance, because the reward correlates with the
random action and the Hebbian rule finds that structure — but those weights never touch the
decision, which reads surrogate spikes. Behaviour is therefore carried by the spikes, not by
the weight matrix in isolation.

### 3.2 · Activity structure changes, activity level does not

**Figure 2** (`outputs/fig2_findings.png`). Naive and trained networks were probed with the
same stimulus parameters (|*e*| = 0.25, no feedback stimulation), so differences are
attributable to the learned weights rather than to different input drive.

| Measure | Naive | Trained |
| --- | --- | --- |
| Golomb–Rinzel χ | 0.305 ± 0.012 | 0.444 ± 0.016 |
| Kuramoto *R* | 0.555 ± 0.012 | 0.641 ± 0.013 |
| Mean motor firing rate | 28.68 ± 0.86 Hz | 28.35 ± 0.38 Hz |
| Weight selectivity | 0.000 ± 0.000 | 0.292 ± 0.021 |

Synchrony rises on both measures while the firing rate does not (if anything it falls very
slightly). The learned change is therefore in the temporal structure of population activity,
not its magnitude. The naive χ of 0.305 already exceeds the 0.129 independent-neuron floor,
as expected for a network with shared input and lateral inhibition.

### 3.3 · Energy per decision across five substrates

**Figure 3** (`outputs/fig3_energy_comparison.png`). Measured workload:
**8,986 ± 519 synaptic operations per decision** in the learning condition.

**Table 2 — per-operation energies and the resulting energy per decision.**

| Substrate | Energy / synaptic op | Energy / decision | Status |
| --- | --- | --- | --- |
| Python simulation, this laptop | 3.4 × 10⁻⁷ – 1.4 × 10⁻⁶ J (est.) | 3.03 – 16.2 mJ | workload measured, energy **estimated** |
| CPU, native / optimised | 25 pJ – 2.6 nJ | 225 nJ – 23.4 µJ | projected [2] |
| GPU | 1.4 pJ – 0.84 nJ | 12.7 nJ – 7.51 µJ | projected [2,22] |
| Neuromorphic | 12.7 – 26 pJ | 114 – 234 nJ | projected [3,4,5] |
| Biological (idealised, in vivo) | 8.3 – 15.5 fJ | 74.6 – 139 pJ | projected [6] |

Derivations. **CPU**: lower bound, a 32-bit FP multiply-accumulate (3.7 + 0.9 = 4.6 pJ) plus
a 32 KB cache access (20 pJ per 64-bit line, which holds two float32 weights → 10.0 pJ) plus
instruction overhead (70 pJ/instruction amortised over an 8-wide SIMD group → 8.8 pJ) =
23.4 pJ; upper bound, one DRAM access per synapse (1.3–2.6 nJ); all from [2] at 45 nm, 0.9 V.
**GPU**: lower bound 2 FLOP × 700 W ÷ 989 TFLOPS = 1.4 pJ (compute-bound, perfect reuse);
upper bound 4 B × 700 W ÷ 3.35 TB/s = 0.84 nJ (every synapse fetches its own weight from
HBM, all board power charged to that traffic); both from [22]. **Neuromorphic**: the range
across TrueNorth 26 pJ at 28 nm [4], Loihi 23.6 pJ at 14 nm ([3], Table 2 — a *minimum*, at
0.75 V, *pre-silicon*), DYNAP-SE 17 pJ at 180 nm and ODIN 12.7 pJ at 28 nm [5]; these span
180 nm to 14 nm and are not like-for-like. **Biological**: 1.64 × 10⁵ ATP per vesicle, which is the figure reported by
Attwell and Laughlin [6], converted to joules at 30.5 kJ/mol and at 57 kJ/mol per mole of
ATP hydrolysed. **Both free-energy values are stated assumptions of ours, not figures taken
from any source cited here**: 30.5 kJ/mol is the standard-state value found in biochemistry
textbooks, and 57 kJ/mol is a representative cytosolic value. We flag them as assumptions
rather than attach a citation we did not verify. The biological estimate is directly
proportional to this choice, and choosing the higher end of the cytosolic range would make
the biological figure *larger*, so the choice is not self-serving.

An independent order-of-magnitude cross-check — a ~20 W brain performing ~10¹⁵ synaptic
events per second implies ~20 fJ per event — agrees with the bottom-up figure within a factor
of ~2. **Both inputs to this cross-check are round approximations we did not source to a
specific paper**, so it is offered as a sanity check on the order of magnitude and nothing
more; the cited bottom-up derivation from [6] is the figure we rely on.

**A unit mismatch, disclosed because it favours our own conservatism.** Attwell and Laughlin
[6] report energy per *vesicle released*, and their budget assumes a release probability of
~0.25 (they take each action potential to release ~2,000 vesicles from ~8,000 boutons),
whereas our counter counts *spike arrivals at synapses*. Charging a full vesicle to every arrival therefore
**overstates** the biological cost by roughly 4×; under the matching convention the figure
would be ~2–4 fJ. We retain the conservative convention.

**What the analysis supports.** The Python simulation is ~2 orders of magnitude more costly
than any optimised digital substrate, and idealised biology is ~3 orders below the best
neuromorphic silicon. The full span is **7.8 orders of magnitude**.

**What it does not support.** The CPU/GPU/neuromorphic ordering. Those three ranges
**overlap** — a small cache-resident network on a CPU can approach neuromorphic
per-operation energy, and the gap only opens at scales where weights exceed cache. The
analysis code detects and prints these overlaps on every run rather than presenting a clean
ordering the sources do not justify.

**Measurement isolation (negative result).** The prescribed stress test **failed** its
strict tolerance. Sweeping background CPU load gave 168.6 ns per synaptic operation on a
quiet machine, rising to 184.4 ns (2 competing processes), 224.3 ns (5) and 224.2 ns (10) —
a worst-case drift of **33.0 %** against a 25 % tolerance declared before the numbers were
seen. We report the failure rather than adjusting the tolerance; the drift is folded into
the measured bar's upper bound (hence 16.2 mJ rather than 12.1 mJ). In context it is
immaterial: 33 % is 0.12 orders of magnitude against a 2.41-order gap to the nearest
substrate. Note that this is the one reported number that does not reproduce exactly: it is machine-
and load-dependent by construction, and a clean clone of the repository returned
3.07–16.33 mJ. The widened upper bound also requires the isolation result to be present —
it ships with the repository, but is not regenerated by `run_all.py` alone, which does not
run the isolation test. The script prints which state it is in on every run.

### 3.4 · Real-data module — implemented, not yet run on real data

The analysis module described in §2.10 is implemented and passes an end-to-end self-test on
synthetic input (all metrics finite and within their defined ranges), and skips cleanly with
exit status 0 when no dataset is present. **We have not obtained the FinalSpark dataset, so
no real neuronal recording has been analysed and no figure from real biological signals
exists.** This was an objective of the work and it is **not met**; it is reported here as an
unmet objective rather than omitted. Nothing in this paper rests on it.

---

## 4 · Discussion

The substantive result here is the pair of controls, not the learning curve. A closed-loop
system in which an encoder maps a state variable to stimulation and a decoder maps activity
to an action can easily solve a tracking task *without the network contributing anything* —
the encoder/decoder pair alone can constitute a controller. Distinguishing the two cases is
the whole methodological problem, and it is the reason both ablations are run, why the
action is traced back to spike counts on every decision, and why chance is measured rather
than assumed.

Both controls remain statistically indistinguishable from a coin-flipping agent for the
entire session, with effect sizes above *d* = 13 against the learning condition and a
zero-mismatch leakage audit over 72,000 decisions. The Control 2 observation — selective
weights coexisting with chance behaviour — is a particularly direct demonstration that the
causal path runs through the spikes.

The synchrony result is consistent with reorganisation rather than gain: χ and *R* both rise
while the firing rate does not, so the network did not simply become more active. We do not
claim this resembles any specific biological signature; it is reported because it is what
the same measures, applied to a real culture, would return.

The energy analysis is deliberately unflattering to itself. The measured substrate is the
worst of the five by two orders of magnitude, and the figure states this in its own caption.
The two robust claims — the cost of interpreted simulation, and the distance between silicon
and biological per-event energy — survive the full width of the uncertainty ranges. The
CPU/GPU/neuromorphic ordering does not, and we say so.

**On the reliability of this report.** An independent adversarial verification pass was run
against this work with instructions to disprove it (§`VERIFICATION.md`). The scientific
claims survived: the ablations could not be broken, four constructed leakage exploits all
returned chance, the statistics reproduced to machine precision, and the result replicated
on 16 unreported seeds. The *reporting* did not survive intact — that pass found a fabricated
reference, a claim to have analysed real recordings that had not happened, and a model
property (mean-matched feedback) that the code asserted but did not implement. All are
corrected here and documented there. We mention this in the paper because a reader has no
way to distinguish a package that was checked from one that merely says it was.

---

## 5 · Limitations

1. **Simulation is not biology.** Nothing in this work ran on a living neuron. LIF units with
   a hand-specified plasticity rule reproduce the *pipeline*, not the cell biology; real
   cultures exhibit heterogeneity, drift, bursting, and plasticity we did not model.
2. **No real neuronal data was analysed.** The §2.10 module is implemented and self-tested
   on synthetic input but has never been run on a real recording, because we do not have the
   dataset. This was an objective of the work and is **not met**.
3. **Four of five energy figures are projections.** They are our measured operation count
   multiplied by other people's per-operation measurements. Only the Python simulation's own
   energy was measured end-to-end, and on this machine even that is an *estimate* — process
   CPU-time × an assumed 2–8 W — because Apple silicon exposes no user-accessible energy
   counter.
4. **The isolation test failed its strict tolerance** (33.0 % drift vs a 25 % bar). It is
   immaterial to the conclusions but it means the measured energy is soft.
5. **The biological figure describes idealised in-vivo grey matter**, not a culture on an
   electrode array. A real biocomputer additionally requires incubation, perfusion,
   temperature and CO₂ control and recording electronics, whose system-level energy today
   dominates by many orders of magnitude and would erase the per-synapse advantage. Our
   analysis prices the *substrate*, not a *system*. It also uses a per-vesicle figure for a
   per-spike-arrival count, which overstates the biological cost ~4× (§3.3).
6. **The energy comparison does not resolve CPU vs GPU vs neuromorphic**; those ranges
   overlap, and the neuromorphic figures themselves span 180 nm to 14 nm.
7. **The task is simple**, the network is small (120 neurons), and the reward signal is dense
   and informative — considerably more so than the hit/miss feedback available to a real
   culture. Neither the task nor the learning rule is claimed to be biologically realistic or
   to scale.
8. **Tracking accuracy is the quantity the reward optimises**, so it is a manipulation check
   rather than an independent outcome; only hit rate and rally length are independent.
9. **Eight seeds** bound the smallest resolvable *p*-value at 1.55 × 10⁻⁴. The effect sizes
   are large enough that this is not limiting, but no finer claim is available.
10. **Cross-machine reproducibility is expected but untested** — all runs were on one machine.
11. **No primary biological data of our own.** This is the gap the work is intended to close.

---

## 6 · Conclusion and future work

A simulated spiking network learns Pong in a closed sensorimotor loop, and two independent
ablations establish that the learning is carried by the network's spikes rather than by the
encoder and decoder. The accompanying energy analysis, built from primary sources, places
biological per-synaptic-event energy roughly three orders of magnitude below the best
neuromorphic silicon — as a projection, explicitly not a measurement.

Two immediate next steps follow. The first is to obtain the FinalSpark recording archive and
actually run the analysis module on real signals — an unmet objective of this work that
requires no new capability, only the data. The second, and the reason for this paper, is to
replace the simulated spike source with a living one. The software seam for this exists and
is documented: the loop communicates with the substrate
through a three-method interface, and a real backend against the FinalSpark Neuroplatform
Python API or the Cortical Labs `cl-sdk` requires no change to the loop itself. On such a
platform we would replicate the same ablation structure on cells, report the same measures
with the same code, and — for the first time in this pipeline — *measure* rather than
project the energy of a biological decision, including life-support overhead, and publish
that number whether or not it supports the hypothesis.

That measurement cannot be made in simulation. It is the reason for the access request in
`PROPOSAL.md`.

---

## Data and code availability

All code, figures and machine-readable results are in this repository. `python run_all.py`
reproduces every figure and number in this paper, with one stated exception: the measured
energy bar is machine- and load-dependent and will differ between computers (§3.3). All
other results were confirmed identical key-by-key from a clean clone. Every external figure used is recorded in
`citations.py` with its source, a verbatim quote read from the primary document, and its
derivation. The adversarial self-check record, including the checks that failed, is in
`VERIFICATION.md`; a timestamped record of the build is in `DOCUMENTATION.md`.

## Author contributions

D.J. and E.J. jointly designed the study and wrote the manuscript.

## Declaration of interests

The authors declare no competing interests. No funding was received.

---

## References

References are numbered in order of first citation. Every entry below was verified against
the Crossref record for its DOI on 2026-08-13; the linked DOI resolves to the publisher's
version of record. Where a book carries a later reissue DOI, the original year of
publication is given first and the reissue is noted.

1. Strubell E, Ganesh A, McCallum A. Energy and policy considerations for deep learning in
   NLP. *Proceedings of the 57th Annual Meeting of the Association for Computational
   Linguistics*. 2019:3645–3650. doi:10.18653/v1/P19-1355.
   <https://doi.org/10.18653/v1/P19-1355>

2. Horowitz M. 1.1 Computing's energy problem (and what we can do about it). *2014 IEEE
   International Solid-State Circuits Conference (ISSCC) Digest of Technical Papers*.
   2014:10–14. doi:10.1109/ISSCC.2014.6757323.
   <https://doi.org/10.1109/ISSCC.2014.6757323>

3. Davies M, Srinivasa N, Lin T-H, et al. Loihi: a neuromorphic manycore processor with
   on-chip learning. *IEEE Micro*. 2018;38(1):82–99. doi:10.1109/MM.2018.112130359.
   <https://doi.org/10.1109/MM.2018.112130359>

4. Merolla PA, Arthur JV, Alvarez-Icaza R, et al. A million spiking-neuron integrated circuit
   with a scalable communication network and interface. *Science*. 2014;345(6197):668–673.
   doi:10.1126/science.1254642. <https://doi.org/10.1126/science.1254642>

5. Rajendran B, Sebastian A, Schmuker M, Srinivasa N, Eleftheriou E. Low-power neuromorphic
   hardware for signal processing applications: a review of architectural and system-level
   design approaches. *IEEE Signal Processing Magazine*. 2019;36(6):97–110.
   doi:10.1109/MSP.2019.2933719. <https://doi.org/10.1109/MSP.2019.2933719>

6. Attwell D, Laughlin SB. An energy budget for signaling in the grey matter of the brain.
   *Journal of Cerebral Blood Flow & Metabolism*. 2001;21(10):1133–1145.
   doi:10.1097/00004647-200110000-00001.
   <https://doi.org/10.1097/00004647-200110000-00001>

7. Kagan BJ, Kitchen AC, Tran NT, et al. In vitro neurons learn and exhibit sentience when
   embodied in a simulated game-world. *Neuron*. 2022;110(23):3952–3969.e8.
   doi:10.1016/j.neuron.2022.09.001. <https://doi.org/10.1016/j.neuron.2022.09.001>

8. Balci F, Ben Hamed S, Boraud T, et al. A response to claims of emergent intelligence and
   sentience in a dish. *Neuron*. 2023;111(5):604–605. doi:10.1016/j.neuron.2023.02.009.
   <https://doi.org/10.1016/j.neuron.2023.02.009>

9. Friston K. The free-energy principle: a unified brain theory? *Nature Reviews
   Neuroscience*. 2010;11(2):127–138. doi:10.1038/nrn2787.
   <https://doi.org/10.1038/nrn2787>

10. Jordan FD, Kutter M, Comby J-M, Brozzi F, Kurtys E. Open and remotely accessible
    Neuroplatform for research in wetware computing. *Frontiers in Artificial Intelligence*.
    2024;7:1376042. doi:10.3389/frai.2024.1376042.
    <https://doi.org/10.3389/frai.2024.1376042>

11. Brunel N, van Rossum MCW. Lapicque's 1907 paper: from frogs to integrate-and-fire.
    *Biological Cybernetics*. 2007;97(5–6):337–339. doi:10.1007/s00422-007-0190-0.
    <https://doi.org/10.1007/s00422-007-0190-0>

12. Burkitt AN. A review of the integrate-and-fire neuron model: I. Homogeneous synaptic
    input. *Biological Cybernetics*. 2006;95(1):1–19. doi:10.1007/s00422-006-0068-6.
    <https://doi.org/10.1007/s00422-006-0068-6>

13. Budzinski RC, Boaretto BRR, Rossi KL, Prado TL, Kurths J, Lopes SR. Nonstationary
    transition to phase synchronization of neural networks induced by the coupling
    architecture. *Physica A: Statistical Mechanics and its Applications*. 2018;507:321–334.
    doi:10.1016/j.physa.2018.05.076. <https://doi.org/10.1016/j.physa.2018.05.076>

14. Hebb DO. *The Organization of Behavior: A Neuropsychological Theory*. New York: Wiley;
    1949. Reissued by Psychology Press, 2005. doi:10.4324/9781410612403.
    <https://doi.org/10.4324/9781410612403>

15. Frémaux N, Gerstner W. Neuromodulated spike-timing-dependent plasticity, and theory of
    three-factor learning rules. *Frontiers in Neural Circuits*. 2016;9:85.
    doi:10.3389/fncir.2015.00085. <https://doi.org/10.3389/fncir.2015.00085>

16. Turrigiano GG. The self-tuning neuron: synaptic scaling of excitatory synapses. *Cell*.
    2008;135(3):422–435. doi:10.1016/j.cell.2008.10.008.
    <https://doi.org/10.1016/j.cell.2008.10.008>

17. Golomb D, Wang X-J, Rinzel J. Synchronization properties of spindle oscillations in a
    thalamic reticular nucleus model. *Journal of Neurophysiology*. 1994;72(3):1109–1126.
    doi:10.1152/jn.1994.72.3.1109. <https://doi.org/10.1152/jn.1994.72.3.1109>

18. Golomb D, Rinzel J. Dynamics of globally coupled inhibitory neurons with heterogeneity.
    *Physical Review E*. 1993;48(6):4810–4814. doi:10.1103/PhysRevE.48.4810.
    <https://doi.org/10.1103/PhysRevE.48.4810>

19. Kuramoto Y. *Chemical Oscillations, Waves, and Turbulence*. Springer Series in
    Synergetics, vol. 19. Berlin: Springer; 1984. doi:10.1007/978-3-642-69689-3.
    <https://doi.org/10.1007/978-3-642-69689-3>

20. Cohen J. *Statistical Power Analysis for the Behavioral Sciences*. 2nd ed. Hillsdale, NJ:
    Lawrence Erlbaum Associates; 1988. Reissued by Routledge.
    doi:10.4324/9780203771587. <https://doi.org/10.4324/9780203771587>

21. Quiroga RQ, Nadasdy Z, Ben-Shaul Y. Unsupervised spike detection and sorting with
    wavelets and superparamagnetic clustering. *Neural Computation*. 2004;16(8):1661–1687.
    doi:10.1162/089976604774201631. <https://doi.org/10.1162/089976604774201631>

22. NVIDIA Corporation. *NVIDIA H100 Tensor Core GPU Datasheet*. Santa Clara, CA: NVIDIA;
    2023. Accessed August 12, 2026. <https://www.nvidia.com/en-us/data-center/h100/>
    *(Vendor specification, not an independent measurement; used only to bracket the GPU row
    between a compute-bound floor and a memory-bandwidth-bound ceiling.)*

---

## Note on citation practice

Three classes of statement appear in this paper, and they are deliberately treated
differently.

**Cited.** Every number, equation, method and claim taken from prior work carries an inline
numbered citation to the source it came from. The specific per-operation energy figures in
Table 2 were read from the primary documents — Horowitz's Figure 1.1.9 [2], Merolla et al.'s
"26 pJ per synaptic event" [4], Davies et al.'s Table 2 [3], the comparison table in
Rajendran et al. [5], and Attwell and Laughlin's "1.64 × 10⁵ ATP molecules" per vesicle [6] —
rather than from secondary summaries. Verbatim quotes from each, with the location read, are
recorded in `citations.py` in the accompanying repository.

**Explicitly assumed, and not attributed to anyone.** Two quantities used in the energy
analysis are *ours*, not the literature's: the free energy of ATP hydrolysis (30.5 and
57 kJ/mol) and the two inputs to the order-of-magnitude cross-check (~20 W brain power,
~10¹⁵ synaptic events per second). These are labelled as assumptions at every point of use.
We could have attached plausible-looking citations to them; we did not, because we did not
verify a specific source for each, and an unverified citation is worse than an honest
assumption.

**Ours.** All results in §3, all parameter values in §2, and the software are original to
this work and carry no citation. The one figure in Table 2 that is ours — the Python
simulation's energy — is labelled a measurement of workload and an *estimate* of energy.

A note on a corrected error, kept visible rather than removed: reference [8] was cited in an
earlier draft with the wrong authors and page range. The title and DOI were correct, but the
attribution had been written from memory instead of checked. It was caught during
adversarial verification, corrected against the Crossref record, and the incident is
documented in `VERIFICATION.md` and in `citations.py`. Every reference above has since been
checked against Crossref.
