# Neuron-Pong — a closed-loop learning pipeline, and the energy case for biological compute

A network of **simulated spiking neurons learns to play Pong** through reward-modulated
plasticity and calm-vs-chaotic feedback, and **two ablation controls prove the learning
comes from the neurons**. Alongside it, a cited five-substrate energy comparison quantifies
why biological compute is interesting in the first place.

Everything runs on a laptop CPU with `numpy` and `matplotlib`, in about three minutes.

```bash
git clone <this repo> && cd <this repo>
pip install -r requirements.txt
python run_all.py
```

---

## Read this before anything else — what this package does and does not show

**This is a simulation.** It validates a *pipeline* and demonstrates *learning*. It does
**not** prove anything about energy efficiency. Running simulated neurons in a Python
interpreter on a CPU is in fact the **worst case for energy** of every option considered
here — and the energy figure says so, on its face, in its own caption.

The correct reading of this package is:

> **The closed-loop learning pipeline is validated in simulation. The energy advantage is
> a property of real biological and neuromorphic substrate, not of this code, and is the
> reason we are requesting neuron access.**

Concretely:

| Claim | Status |
| --- | --- |
| A spiking network learns Pong, and both ablations fail | **MEASURED** here, 8 seeds |
| Operations per decision | **MEASURED** here |
| This Python simulation's own energy on this laptop | **workload measured; energy ESTIMATED** — this machine has no hardware energy counter (§4a) |
| CPU-native / GPU / neuromorphic / biological energy | **PROJECTED** — our measured workload × published per-operation figures |
| Analysis tools run on **real** neuronal recordings | **NOT DONE.** The module is written and self-tested on synthetic input; we do not yet have the dataset. See "Real biological data" below |
| Real neurons playing Pong | **NOT DONE.** Nobody in this package ever touched a living neuron |
| A biological computer being more efficient end-to-end | **NOT SHOWN**, and probably not true today — see "The honest state of biological compute" |

**This package has been through an adversarial verification pass that found real defects,
including a fabricated citation and an overclaim about real data.** What was checked, what
broke, and what changed is in [`VERIFICATION.md`](VERIFICATION.md). Read it before trusting
anything here.

---

## Results

### 1 · The network learns; both controls stay at chance

![Learning curve](outputs/fig1_learning_curve.png)

Mean ± s.d. over **8 fixed seeds** (1–8), 3,000 decisions per session.

| Condition | Hit rate, first 150 | Hit rate, final 1,000 | Tracking accuracy, final 1,000 | Mean rally length |
| --- | --- | --- | --- | --- |
| **Learning** (plastic network) | 0.107 ± 0.101 | **0.835 ± 0.049** | **0.880 ± 0.011** | **4.83 ± 1.69** |
| Control 1 — plasticity OFF | 0.089 ± 0.106 | 0.118 ± 0.036 | 0.502 ± 0.017 | 0.13 ± 0.05 |
| Control 2 — rate-matched random spikes | 0.054 ± 0.074 | 0.095 ± 0.058 | 0.491 ± 0.021 | 0.11 ± 0.08 |
| *Chance* — coin-flipping agent, measured | — | *0.124 ± 0.033* | *0.501 ± 0.014* | *0.14* |

Learning vs. Control 1: gap **+0.718** hit rate, Cohen's *d* = 16.7.
Learning vs. Control 2: gap **+0.740** hit rate, Cohen's *d* = 13.8.
Both *p* = 1.55 × 10⁻⁴ by exact two-sided permutation test over all 12,870 label
assignments — which is the **smallest p-value 8 vs 8 seeds can produce**. We report it that
way rather than as "p < 0.001", because with 8 seeds nothing finer is resolvable.

**"At chance" is measured, not asserted.** Chance for *tracking accuracy* is obviously 0.5,
but chance for *hit rate* depends on paddle geometry and ball speed, so we measured it with
a coin-flipping agent on the same environment and seeds: **0.124 ± 0.033**. Neither control
differs from it (Control 1 *p* = 0.74, Control 2 *p* = 0.25). That is the dotted line in
panel A, and both control curves sit on it for the entire session.

**One measure is a manipulation check, not an outcome.** Tracking accuracy is precisely the
quantity the per-decision reward optimises, so a rise in it confirms the teaching signal
reached the network — it is not independent evidence of task competence. **Hit rate and
rally length are the independent outcomes**, and they are what the headline claim rests on.

### 2 · What the activity looks like, measured the way an electrode array would

![Findings](outputs/fig2_findings.png)

| Measure | Naive | Trained |
| --- | --- | --- |
| Golomb–Rinzel synchrony χ | 0.305 ± 0.012 | **0.444 ± 0.016** |
| Kuramoto order parameter R | 0.555 ± 0.012 | **0.641 ± 0.013** |
| Mean motor firing rate | 28.68 ± 0.86 Hz | 28.35 ± 0.38 Hz |
| Weight selectivity (diagnostic) | 0.000 ± 0.000 | 0.292 ± 0.021 |

The important line is the third one. **Synchrony rises while firing rate does not** (if
anything it falls very slightly). So the change is in the *structure* of the activity, not
its amount — the network did not simply get louder. χ is quoted against its
**1/√N = 0.129** floor for 60 independent neurons, never against zero.

### 3 · Energy per decision across five substrates

![Energy comparison](outputs/fig3_energy_comparison.png)

Measured workload: **8,986 ± 519 synaptic operations per decision** (learning condition,
mean over 8 seeds).

| Substrate | Energy per decision | Status |
| --- | --- | --- |
| Python simulation on this laptop | 3.03 mJ – 16.2 mJ | workload **measured**, energy **estimated** |
| CPU, native / optimised | 225 nJ – 23.4 µJ | projected |
| GPU | 12.7 nJ – 7.51 µJ | projected |
| Neuromorphic (Loihi / TrueNorth) | 114 nJ – 234 nJ | projected |
| Biological neurons (idealised, in vivo) | 74.6 pJ – 139 pJ | projected |

**What this analysis supports:** the Python simulation is ~2 orders of magnitude worse than
any optimised digital substrate, and idealised biology is ~3 orders of magnitude below the
best neuromorphic silicon. Total span, worst to best: **7.8 orders of magnitude.**

**What it does *not* support:** the CPU > GPU > neuromorphic ordering. Those three ranges
**overlap**, and the code prints that fact on every run. A small cache-resident network on a
CPU can approach neuromorphic per-operation energy; the gap only opens up at scales where
weights no longer fit in cache and every synapse costs a DRAM access. We could have hidden
this by quoting point values instead of ranges. We didn't.

**Two reproducibility caveats on the top bar.** (a) This is the one number that does **not**
reproduce exactly — it is machine- and load-dependent by nature. A clean clone of this repo
gave 3.07 – 16.33 mJ against the 3.03 – 16.2 mJ quoted here. The upper bound also depends on
whether the §4a isolation result is present: `outputs/results_isolation_test.json` ships with
the repo, so a clean clone folds in the measured contention drift; delete `outputs/` and run
`python run_all.py` alone and the bar narrows to about 3.0 – 12.1 mJ until you also run
`python energy_analysis.py --isolation-test`. The script prints which state it is in on every
run.
(b) The operation count is **not** a constant of the task: a trained paddle stays near the
ball, so |error| and therefore sensory drive fall. Per condition it is 8,986 (learning),
15,066 (plasticity off) and 14,829 (surrogate) — a 1.7× spread. The figure prices the
learning condition and prints the spread on every run.

---

## How it works

### The closed loop

```
   ball position                                    paddle action
        │                                                 ▲
        ▼                                                 │
   ENCODE ──► STIMULATE ──► RECORD ──► DECODE ────────────┘
   Poisson      plastic       spike      argmax of two
   rates on     synapses      counts     motor populations
   2 sensory    → 2 motor     over
   populations  populations   T = 100 ms
        ▲                                     │
        │                                     ▼
   FEEDBACK ◄────────────────────────────  JUDGE
   good → calm, predictable stimulation    moved toward the ball? hit? miss?
   bad  → chaotic, unpredictable                    │
        (same mean drive, higher entropy)           ▼
                                                  LEARN
                                       reward-modulated Hebbian update
                                       + homeostatic normalisation
```

**One "decision"** — the unit used everywhere, including "operations per decision" and
"energy per decision" — is one full pass of this loop: encode the current ball state, run
the network for exactly **T = 100 ms** of simulated time at 1 ms resolution, decode exactly
one paddle action. The game advances one tick per decision.

**Network.** 120 neurons: two sensory populations of 30 (ball-above / ball-below) as
inhomogeneous Poisson generators, projecting through 60 × 60 all-to-all **plastic** synapses
onto two motor populations of 30 (move-up / move-down) of leaky integrate-and-fire neurons,
with fixed lateral inhibition between the motor populations. Nothing is pre-wired: initial
weights are uniform and symmetric (2 % relative Gaussian jitter), so the untrained network
cannot prefer either action. Measured naive weight selectivity is **0.000 ± 0.000**.

**Which mechanism actually does the learning.** The thing that changes the network over
time is the **plasticity weight update**, gated by the reward sign. The calm-vs-chaotic
stimulation is *how* the good/bad verdict is physically delivered to the neurons as input
(the free-energy framing of Kagan et al. 2022 and Friston 2010) — it perturbs the dynamics,
but the accumulated weight change is what constitutes learning. This is why the ablation
switches off the *plasticity update*, and separately replaces the *spikes*.

**The feedback is genuinely mean-matched.** Calm and chaotic stimulation deliver the *same
mean drive* (2.000 mV current, +3.0 Hz sensory rate) and differ only in predictability —
the calm square wave's amplitude is derived as mean ÷ duty cycle, and the chaotic sensory
rate is Gamma-distributed so it is non-negative without the clipping that would otherwise
inflate its mean. `NetworkConfig.feedback_mean_check()` verifies this numerically rather
than asserting it in a comment. *(An earlier version was not mean-matched — calm delivered
0.5 mV against chaotic's 2.0 mV. The verifier caught it; see `VERIFICATION.md` defect 7.)*

**Homeostatic normalisation** holds each motor neuron's total incoming weight constant, so
learning **redistributes** drive between the two sensory populations rather than inflating
it. This is what stabilises the curve instead of letting weights run away.

### The two controls — and why they are the actual result

| | What is disabled | What is preserved |
| --- | --- | --- |
| **Control 1** | the synaptic weight update, entirely | everything else: real spikes, encoder, decoder, reward, feedback stimulation |
| **Control 2** | the *information* in the motor spikes — the decoder reads independent Poisson draws whose mean equals the real network's firing rate in that same window | firing rate, window length, encoder, decoder, reward, **and the full plasticity machinery** |

Control 2 is the strict form. Because firing rate is matched and the learning rule keeps
running, the *only* thing destroyed is the stimulus-dependent structure of the spikes.

A detail worth stating because it is initially surprising: **in Control 2 the weights still
become selective** (0.203 ± 0.026) while behaviour stays flat at chance. The reward is
correlated with the (random) action, so the Hebbian rule still finds structure — but those
weights never touch the decision, because the decision reads surrogate spikes. This is a
clean demonstration that **behaviour is carried by the spikes, not by the weight matrix per
se**, which is exactly the property that has to hold before a real-neuron backend is worth
paying for.

### No hidden shortcut

`run_experiment.py` runs an automated leakage audit every time and **asserts** on failure:

- **0 of 24,000 actions per condition** (72,000 total) disagreed with
  `argmax(up_count, down_count)`. Exact ties are broken by a coin flip drawn from an
  independent RNG stream, never by the ball's position.
- Correlation between `sign(ball − paddle)` and the motor spike margin `(up − down)`:
  **+0.622** in the learning condition, **−0.003** and **+0.005** in the two controls. The
  environment reaches the paddle *only* through the network, and only after learning.
- The environment exposes exactly one observable to the encoder (signed vertical offset),
  and the agent's only channel back is a single binary action.
- The feedback stimulation is non-lateralised — identical in distribution across both motor
  populations — so it cannot carry directional information. Control 1 receives the same
  feedback and stays at chance, which is the empirical proof of this.

The independent verifier additionally constructed four attacks — a blind encoder, a
shuffled sensory mapping, a feedback-only agent, and win-stay/lose-shift — and **all four
landed at chance** (tracking 0.502–0.505). Details in [`VERIFICATION.md`](VERIFICATION.md).

### The learning curve is not a smoothing artefact

The reported gap is computed on **raw, unsmoothed per-decision data** between fixed slices
(first 300 vs last 1,000 decisions). Smoothing is used only to draw panel B.

| Rolling window used | Naive → trained tracking gap |
| --- | --- |
| none (raw data) | 0.225 ± 0.023 |
| 50 | 0.243 |
| 100 | 0.259 |
| 200 | 0.283 |
| 500 | 0.289 |

| Final slice length | Trained hit rate |
| --- | --- |
| 250 decisions | 0.885 ± 0.082 |
| 500 | 0.875 ± 0.069 |
| 1,000 | 0.835 ± 0.049 |
| 1,500 | 0.835 ± 0.055 |

**And it is not seed-picking.** The independent verifier re-ran 16 seeds that appear nowhere
in this package (100–115): learning **0.805 ± 0.061**, plasticity-off **0.124 ± 0.041**,
surrogate **0.109 ± 0.031**. The reported 8 seeds are representative.

---

## The energy method

**energy per task = (operations the task needs) × (energy per operation on that substrate)**

The two factors come from different places, and the code never lets them blur:

- **Operations per decision — measured by us.** Counted in the running simulation using the
  event-driven convention: every sensory spike is delivered to all 60 motor targets, and
  every motor spike to the 30 neurons of the opposite population. Any substrate executing
  *this workload* performs this many synaptic events, so the count carries across
  substrates unchanged — but it is **not** a constant of the task (see the 1.7 × spread
  above).
- **Energy per operation — taken from published sources.** We measured none of these. Each
  figure lives in [`citations.py`](citations.py) beside its source, a verbatim quote read
  from the primary document, and the arithmetic that derives it.

### Where each per-operation figure comes from

| Substrate | Per synaptic op | Source and derivation |
| --- | --- | --- |
| CPU, native | 25 pJ – 2.6 nJ | Horowitz 2014 Fig. 1.1.9 (45 nm, 0.9 V). Low: FP MAC 3.7 + 0.9 = 4.6 pJ, + 10.0 pJ (32 KB cache access is 20 pJ per 64-bit line, which holds *two* float32 weights), + 8.8 pJ (70 pJ/instruction amortised over an 8-wide SIMD group) = **23.4 pJ**. High: one DRAM access per synapse, **1.3–2.6 nJ** |
| GPU | 1.4 pJ – 0.84 nJ | NVIDIA H100 SXM datasheet. Low (compute-bound, perfect reuse): 2 FLOP × 700 W ÷ 989 TFLOPS = 1.4 pJ. High (memory-bound): 4 B × 700 W ÷ 3.35 TB/s = 0.84 nJ |
| Neuromorphic | 12.7 – 26 pJ | TrueNorth 26 pJ @ 28 nm (Merolla 2014, at 20 Hz and 128 active synapses); Loihi 23.6 pJ @ 14 nm (Davies 2018 Table 2 — **minimum**, at 0.75 V, **pre-silicon**); DYNAP-SE 17 pJ @ 180 nm; ODIN 12.7 pJ @ 28 nm |
| Biological | 8.3 – 15.5 fJ | Attwell & Laughlin 2001: **1.64 × 10⁵ ATP molecules per vesicle of glutamate released**, converted at 30.5 kJ/mol (standard state) → 8.3 fJ and 57 kJ/mol (assumed cytosolic) → 15.5 fJ |

Those neuromorphic figures span **180 nm to 14 nm** and different measurement conditions,
so they are not like-for-like with each other, let alone with Horowitz's 45 nm CPU numbers.
That is a further reason the comparison is presented as ranges and the middle ordering is
declared unresolved.

**A unit mismatch that works against biology, disclosed because a neuroscientist will spot
it.** Attwell & Laughlin's figure is per **vesicle released**; our counter counts **spike
arrivals at synapses**. These differ by release probability, which they take as ~0.25.
Charging a full vesicle's energy to every spike arrival therefore **overstates** the
biological cost by roughly 4× — under the matching convention the figure would be ~2–4 fJ.
We keep the conservative convention, but the reader must know which unit is which.

**Independent cross-check on the biological figure:** a ~20 W human brain performing ~10¹⁵
synaptic events per second implies ~20 fJ per event — consistent with the bottom-up
derivation to within a factor of ~2. (This uses widely quoted approximations for brain power
and event rate; it is an order-of-magnitude sanity check, not a citation.)

### Corrections we made to figures we were handed

All recorded in [`VERIFICATION.md`](VERIFICATION.md):

1. **"DRAM read ≈ 2.6 nJ"** — Horowitz's actual table gives DRAM as **1.3–2.6 nJ**, so
   2.6 nJ is the *top* of a range, not a point value. We use the full range. Separately, the
   widely circulated **"640 pJ DRAM read"** figure is **not in Horowitz 2014** at all; it
   comes from secondary lecture slides. We do not use it.
2. **"Loihi ≈ 20 pJ"** — Davies et al. 2018 Table 2 gives 23.6 pJ as a *minimum*, at 0.75 V,
   and **pre-silicon**; the review that popularised it drops those qualifiers. Neuromorphic
   is therefore reported as a range across several fabricated chips.

### §4a — measuring only *our* process, and where that failed

Only one substrate is measured on this machine: the Python simulation. We implement every
isolation requirement the hardware permits, and report honestly on the one that failed.

- **CPU-time, not wall-clock** (`psutil` process times, falling back to
  `time.process_time`), so a busy machine cannot inflate the figure.
- **Baseline subtraction** of a null workload, removing interpreter start-up and imports.
- **Warm-up run** before timing; **7 trials**, reporting **minimum and median** (contention
  only ever *adds* cost, so the minimum is the cleanest estimate).
- **Normalised per synaptic operation** so the figure is comparable regardless of run length.

**What is not available on this machine, stated plainly.** This project was developed on an
Apple M4 (macOS). **Intel RAPL energy counters do not exist on Apple silicon**, and macOS
`powermetrics` requires root. `os.sched_setaffinity` is also unavailable on macOS, so CPU
pinning could not be performed. The code implements the RAPL path and the `powermetrics`
path and selects automatically; on this machine it fell back to
**process CPU-time × a stated 2–8 W active-core power assumption**, which is an
**estimate, not a measurement**. The figure's own tag says so. On Linux/Intel the same
script produces a real joule measurement with no changes.

**The isolation stress test FAILED its strict tolerance, and we are reporting that.**
`python energy_analysis.py --isolation-test` sweeps background CPU load:

| Background load | CPU per synaptic op | Drift |
| --- | --- | --- |
| 0 burners (quiet) | 168.58 ns | — |
| 2 burners | 184.40 ns | +9.4 % |
| 5 burners | 224.30 ns | +33.0 % |
| 10 burners (saturated) | 224.16 ns | +33.0 % |

Worst drift **33.0 %**, against a stated tolerance of 25 % declared *before* the numbers
were seen. **STRICT verdict: FAIL.** Process CPU-time is not perfectly contention-immune —
under saturation the same instruction stream takes more CPU-seconds because of shared cache
and memory-bandwidth pressure and SoC frequency management.

We did not tune the tolerance until it passed. Instead the worst-case drift is
**programmatically folded into the upper bound of the measured bar**, which is why it reads
3.03–16.2 mJ rather than 3.03–12.1 mJ. In context the failure is immaterial — 33 % is
**0.12 orders of magnitude** against a **2.41-order** gap to the nearest substrate — so no
conclusion changes. But a reviewer should know the measurement is soft, and now does.

**Perfect per-process energy isolation is impossible on a shared consumer OS.** This method
yields a defensible *marginal* estimate, not an absolute truth.

---

## The real-neuron seam

The whole point of this build is that the simulated neurons should be replaceable by living
ones **without changing the loop**. Everything the closed loop needs from "the neurons" sits
behind one small interface, `SpikeSource` in [`neuron_pong.py`](neuron_pong.py):

```python
class SpikeSource:
    def stimulate_and_record(self, error, feedback, record=False) -> WindowResult: ...
    def learn(self, window, reward) -> None: ...
    def motor_group_counts(self, window) -> tuple[int, int]: ...
```

Three implementations exist: `SimulatedSpikeSource` (the LIF network),
`SurrogateSpikeSource` (Control 2), and `RealNeuronSpikeSource` — which **deliberately
raises `NotImplementedError`** so the package can never quietly pretend to have run on real
cells. Its docstring specifies exactly what a FinalSpark Neuroplatform or Cortical Labs
`cl-sdk` backend must provide:

- **`stimulate_and_record`** — convert `error` into biphasic stimulation whose *frequency*
  encodes |error| and whose *electrode site* encodes the sign; deliver the previous move's
  verdict as the feedback stimulus (`"calm"` → fixed predictable pulse train at fixed sites;
  `"chaotic"` → randomised sites, timings and amplitudes at matched mean rate); record
  100 ms from the motor electrodes and return per-channel spike counts. `synaptic_ops` must
  be returned as NaN or an explicit estimate — the synapse count of a living culture is not
  directly observable and must never be reported as if it were measured.
- **`learn`** — a **no-op**. This is the key structural difference: biological synapses
  update themselves in response to the stimulation. There is no host-side weight matrix.
- **`motor_group_counts`** — sum the channels assigned to the "up" and "down" motor regions.

Plus obligations the simulation does not have: electrode impedance and viability checks,
stimulation-artefact blanking in the first ~2 ms after each pulse, drift correction across
the session, and a hard safety limit on injected charge per phase per electrode.

---

## Real biological data (§4b) — written, self-tested, **not yet run on real data**

> **Status, stated bluntly because an earlier draft of this README and of `PAPER.md` got it
> wrong:** we have **not** analysed any real neuronal recording. `data/finalspark/` is
> empty, no `fig4_real_data.png` exists, and the only thing that has ever run through this
> module is clearly-labelled **synthetic** self-test input. The brief's definition of done
> requires "at least one figure from real biological signals" — **that item is NOT met.**

[`finalspark_analysis.py`](finalspark_analysis.py) is written and tested and will run
**this project's own analysis functions** — LFP mean field, spike raster, Golomb–Rinzel χ,
Kuramoto R — on real multi-electrode recordings from the FinalSpark Neuroplatform, as soon
as the dataset is obtained. The verifier confirmed the full path works by dropping a
synthetic file into `data/finalspark/`: it produced the figure and result JSON with honest
captions and a `scope_statement`.

When that data does arrive, the honesty constraint is absolute and is enforced in the module
docstring, the skip message, the JSON, and the figure caption:

> **Those recordings are spontaneous or other-task neural activity. They are NOT neurons
> playing Pong.** Nothing derived from them is a task-performance result. It is
> **re-analysis of someone else's recordings**, not our own primary biological experiment.

What it would then establish: (a) the measurement tools run on real multi-electrode data and
return sane, finite values; (b) the operator can obtain, load and analyse real neural
recordings. Nothing more.

**Getting the data** (nothing is bundled; no credentials are hard-coded):

1. Go to <https://finalspark.com/neuroplatform/> and use the **"Request Data Set"** form.
   Access is free for research use. *(The site advertises "over 30 TB"; the peer-reviewed
   platform paper, Jordan et al. 2024 Front. Artif. Intell. 7:1376042, describes 18 TB and
   "over 20 billion individual action potentials". Both figures are quoted with their
   separate sources, accessed 2026-08-12.)*
2. Put the files in `data/finalspark/` (`.h5`, `.hdf5`, `.npy` or `.csv`).
3. For HDF5, `pip install h5py` (optional dependency).
4. `python finalspark_analysis.py`

If the data is absent the module **skips cleanly with an instructive message and exit
status 0**, and `run_all.py` still completes. `python finalspark_analysis.py --selftest`
runs the loader and every metric on synthetic input, writes no figure and no result file,
and prints "SYNTHETIC DATA, NOT REAL RECORDINGS, NOT A RESULT" at the top.

---

## Running it

| Command | What it does | Time |
| --- | --- | --- |
| `python run_all.py` | every scientific result and figure | ~3.5 min |
| `python run_experiment.py` | learning vs controls → fig1 | ~2.5 min |
| `python run_experiment.py --figure-only` | redraw fig1 from saved results | instant |
| `python measure_findings.py` | raster / LFP / synchrony → fig2 | ~45 s |
| `python energy_analysis.py` | five-substrate comparison → fig3 | ~10 s |
| `python energy_analysis.py --isolation-test` | §4a verification (loads the machine) | ~2 min |
| `python finalspark_analysis.py` | real recordings → fig4 (or skips) | instant |
| `python finalspark_analysis.py --selftest` | prove the real-data path works | ~2 s |
| `python serve.py` | **browser dashboard on `http://127.0.0.1:8000`** — live loop + all results | interactive |
| `python dashboard.py` | same live view as a matplotlib window (for recording a GIF) | interactive |
| `python citations.py` | print every source and derived energy range | instant |

**Cross-platform notes.** Core simulation and all figures: `numpy` + `matplotlib` only,
Python ≥ 3.9, any OS. **RAPL energy counters are Linux + Intel/AMD only**; on macOS and
Windows the code falls back to process-CPU-time × a stated power assumption and labels the
result an estimate. CPU affinity pinning works on Linux only.

**Determinism, scoped precisely.** The scientific outputs — learning curves,
operations-per-decision counts, synchrony, and every generated figure — are **fully
reproducible from the fixed seeds** in `neuron_pong.SEEDS`. Bit-exact rerun equality was
verified on this machine, and the independent verifier reproduced `results_learning.json`
and `results_findings.json` key-by-key from a clean copy. *(Cross-machine identity is
expected from fixed seeds and integer/IEEE-754 arithmetic but has only been tested on one
machine.)* The **measured energy** numbers are machine- and load-dependent and **will differ
between computers**; they are reported with trial statistics and stated assumptions. Energy
variability never feeds back into the deterministic figures — the two are separate in code.

---

## Deviations from the reference design

1. **Leaky integrate-and-fire instead of the Rulkov map.** The brief offers either. LIF was
   chosen because the reward-modulated learning rule is defined on conductance-based
   synaptic input, and because LFP (mean field ⟨v⟩) and the Golomb–Rinzel χ both need an
   explicit membrane potential. Budzinski et al. 2018 is still cited — for the mean-field /
   LFP treatment and the Kuramoto order parameter, which is what we actually use from it.
2. **Fixed lateral inhibition between the two motor populations** was added. It creates
   winner-take-all competition, which sharpens the decode and makes the synchrony measures
   meaningful. It is non-plastic and symmetric, so it cannot encode a direction preference.
3. **Control 2 replaces the motor spike counts with a rate-matched Poisson surrogate**
   rather than replacing the neurons wholesale. This is the stricter test.
4. **The energy comparison reports ranges, not point values**, and explicitly declares the
   CPU/GPU/neuromorphic ordering **unresolved** because those ranges overlap. The brief
   proposed a strict ordering; the sources do not support one at that resolution.
5. **The §4a isolation test sweeps background load** rather than testing a single stress
   level. It **failed** its strict tolerance and this is reported rather than tuned away.
6. **A measured chance baseline for hit rate was added** (a coin-flipping agent), because
   "at chance" was otherwise an assertion for that metric. Added after the verifier pointed
   out its absence.
7. **The §4b real-data deliverable is NOT met** — the module is written and self-tested but
   has not been run on real recordings, because the dataset has not been obtained.
8. **Repository layout.** The brief names the root `neuron-pong/`; the repo was initialised
   in place in the operator's existing folder so that `git clone && python run_all.py` needs
   no extra `cd`. All filenames inside match the brief.
9. **Model used.** The brief requests the `fable` model at maximum effort; that model was
   not the active model in this session, so the most capable available (Claude Opus 5) was
   used, as the brief permits.

---

## The honest state of biological compute

The biological bar in the energy figure is the per-synaptic-event cost of **idealised
mature grey matter in a living brain** (Attwell & Laughlin 2001, rodent). A biological
computer as it actually exists today — neurons cultured on a multi-electrode array — is a
**very different thing**: it needs an incubator, perfusion, temperature and CO₂ control, and
the recording and stimulation electronics. Those system-level overheads dominate the energy
of any real biocomputer today **by many orders of magnitude**, and would swamp the
per-synapse advantage completely.

So the honest claim is not "biological computers are efficient today". It is:
**the computational substrate itself operates at an energy per synaptic event that silicon
is nowhere near, and finding out whether that can be exploited requires running the loop on
real cells.** That is what we are asking for. See [`PROPOSAL.md`](PROPOSAL.md).

---

## Repository

| File | What it is |
| --- | --- |
| `neuron_pong.py` | Pong env, spiking network, plasticity, closed loop, LFP/χ/Kuramoto, the spike-source seam |
| `run_experiment.py` | learning vs both controls, chance baseline, stats, leakage audit, robustness → fig1 |
| `measure_findings.py` | raster / LFP / synchrony, naive vs trained → fig2 |
| `energy_analysis.py` | measured workload + measured sim energy + 4 projections → fig3; §4a isolation test |
| `finalspark_analysis.py` | the project's analysis tools for real neuronal recordings (awaiting data) |
| `citations.py` | every external number with its primary source, verbatim quote and derivation |
| `figstyle.py` | shared figure style; the measured-vs-projected honesty labelling |
| `serve.py` | localhost web dashboard: live loop + saved results; binds to 127.0.0.1 only |
| `dashboard.py` | matplotlib live view; visualisation only, produces no quoted result |
| `run_all.py` | one-command reproduction |
| `PAPER.md` | draft research paper built from these results |
| `PROPOSAL.md` | the one-page ask for real-neuron access |
| `VERIFICATION.md` | the adversarial verification record — what was attacked, what broke, what changed |
| `DOCUMENTATION.md` | timestamped lab notebook of the entire build |
| `logs/`, `outputs/` | raw stdout of every run; generated figures and result JSON |

---

## References

Numbered as in [`PAPER.md`](PAPER.md) (order of first citation there). Every entry was
verified against the Crossref record for its DOI on 2026-08-13. Full entries with the
verbatim quotes read from each primary source are in [`citations.py`](citations.py) — run
`python citations.py` to print them.

1. Strubell E, Ganesh A, McCallum A. Energy and policy considerations for deep learning in NLP. *Proc. 57th ACL*. 2019:3645–3650. <https://doi.org/10.18653/v1/P19-1355>
2. Horowitz M. Computing's energy problem (and what we can do about it). *ISSCC Dig. Tech. Papers*. 2014:10–14. <https://doi.org/10.1109/ISSCC.2014.6757323>
3. Davies M, Srinivasa N, Lin T-H, et al. Loihi: a neuromorphic manycore processor with on-chip learning. *IEEE Micro*. 2018;38(1):82–99. <https://doi.org/10.1109/MM.2018.112130359>
4. Merolla PA, Arthur JV, Alvarez-Icaza R, et al. A million spiking-neuron integrated circuit with a scalable communication network and interface. *Science*. 2014;345(6197):668–673. <https://doi.org/10.1126/science.1254642>
5. Rajendran B, Sebastian A, Schmuker M, Srinivasa N, Eleftheriou E. Low-power neuromorphic hardware for signal processing applications. *IEEE Signal Process. Mag.* 2019;36(6):97–110. <https://doi.org/10.1109/MSP.2019.2933719>
6. Attwell D, Laughlin SB. An energy budget for signaling in the grey matter of the brain. *J. Cereb. Blood Flow Metab.* 2001;21(10):1133–1145. <https://doi.org/10.1097/00004647-200110000-00001>
7. Kagan BJ, Kitchen AC, Tran NT, et al. In vitro neurons learn and exhibit sentience when embodied in a simulated game-world. *Neuron*. 2022;110(23):3952–3969.e8. <https://doi.org/10.1016/j.neuron.2022.09.001>
8. Balci F, Ben Hamed S, Boraud T, et al. A response to claims of emergent intelligence and sentience in a dish. *Neuron*. 2023;111(5):604–605. <https://doi.org/10.1016/j.neuron.2023.02.009>
9. Friston K. The free-energy principle: a unified brain theory? *Nat. Rev. Neurosci.* 2010;11(2):127–138. <https://doi.org/10.1038/nrn2787>
10. Jordan FD, Kutter M, Comby J-M, Brozzi F, Kurtys E. Open and remotely accessible Neuroplatform for research in wetware computing. *Front. Artif. Intell.* 2024;7:1376042. <https://doi.org/10.3389/frai.2024.1376042>
11. Brunel N, van Rossum MCW. Lapicque's 1907 paper: from frogs to integrate-and-fire. *Biol. Cybern.* 2007;97(5–6):337–339. <https://doi.org/10.1007/s00422-007-0190-0>
12. Burkitt AN. A review of the integrate-and-fire neuron model: I. Homogeneous synaptic input. *Biol. Cybern.* 2006;95(1):1–19. <https://doi.org/10.1007/s00422-006-0068-6>
13. Budzinski RC, Boaretto BRR, Rossi KL, Prado TL, Kurths J, Lopes SR. Nonstationary transition to phase synchronization of neural networks induced by the coupling architecture. *Physica A*. 2018;507:321–334. <https://doi.org/10.1016/j.physa.2018.05.076>
14. Hebb DO. *The Organization of Behavior*. Wiley; 1949. Reissued Psychology Press, 2005. <https://doi.org/10.4324/9781410612403>
15. Frémaux N, Gerstner W. Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning rules. *Front. Neural Circuits*. 2016;9:85. <https://doi.org/10.3389/fncir.2015.00085>
16. Turrigiano GG. The self-tuning neuron: synaptic scaling of excitatory synapses. *Cell*. 2008;135(3):422–435. <https://doi.org/10.1016/j.cell.2008.10.008>
17. Golomb D, Wang X-J, Rinzel J. Synchronization properties of spindle oscillations in a thalamic reticular nucleus model. *J. Neurophysiol.* 1994;72(3):1109–1126. <https://doi.org/10.1152/jn.1994.72.3.1109>
18. Golomb D, Rinzel J. Dynamics of globally coupled inhibitory neurons with heterogeneity. *Phys. Rev. E*. 1993;48(6):4810–4814. <https://doi.org/10.1103/PhysRevE.48.4810>
19. Kuramoto Y. *Chemical Oscillations, Waves, and Turbulence*. Springer; 1984. <https://doi.org/10.1007/978-3-642-69689-3>
20. Cohen J. *Statistical Power Analysis for the Behavioral Sciences*. 2nd ed. Lawrence Erlbaum; 1988. <https://doi.org/10.4324/9780203771587>
21. Quiroga RQ, Nadasdy Z, Ben-Shaul Y. Unsupervised spike detection and sorting with wavelets and superparamagnetic clustering. *Neural Comput.* 2004;16(8):1661–1687. <https://doi.org/10.1162/089976604774201631>
22. NVIDIA Corporation. *NVIDIA H100 Tensor Core GPU Datasheet*. Accessed August 12, 2026. <https://www.nvidia.com/en-us/data-center/h100/>

**Two quantities in the energy analysis are deliberately NOT cited**, because we did not
verify a specific source for them: the free energy of ATP hydrolysis (30.5 and 57 kJ/mol)
and the two inputs to the order-of-magnitude cross-check (~20 W brain power, ~10¹⁵ synaptic
events/s). They are labelled as our own stated assumptions at every point of use. An
unverified citation would be worse than an honest assumption.

---

**Authors:** Dhroov Joshi, Eesha Joshi — independent researchers.
Built on a single laptop, no lab, no funding.
