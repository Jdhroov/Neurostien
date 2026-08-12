# MISSION BRIEF — for Claude Code

### Build a reproducible proof\-of\-concept: spiking neurons learn Pong, plus the energy case for biological compute

**How to run this mission:** Save this file as `MISSION.md` in an empty folder, open Claude Code there, and instruct it: *"Read MISSION.md and execute the entire mission, following the self\-verification protocol in §6 before declaring anything done."* Run Claude Code with the **`fable` model at maximum reasoning effort / extended thinking** (if a model named `fable` is not available in this Claude Code, use the most capable model available, still at maximum effort). Run **both** the building pass and the independent verifier pass (§6) at this same maximum effort. Favour thoroughness over speed. This package will be sent to a university to request access to real biological neurons, so correctness and honesty matter more than polish — when anything is ambiguous, choose the more conservative, more honest interpretation and document the choice.

* * *

## 1 · The mission (why this exists)

The operator is a student with **no lab, no funding, and a single laptop**, working from a hostel. They want to eventually run experiments on *real* living human neurons (via remote platforms like FinalSpark's Neuroplatform or Cortical Labs' cloud) — the "biological computing" paradigm where cultured neurons act as the compute substrate, as in the DishBrain and CL1 Doom demos.

They cannot afford neuron access yet. So the goal of THIS build is a **software proof\-of\-concept and evidence package** that is credible enough to make a university lab say *"yes, we'll give this student neuron time."*

The package must do two things:

1. **Demonstrate the closed\-loop learning pipeline** — a network of simulated spiking neurons that *learns* to play Pong through reward\-modulated plasticity and calm\-vs\-chaos feedback (the DishBrain paradigm), with a control that proves the learning comes from the neurons.
2. **Make the energy case** — quantify, with cited literature, how much energy the same computation costs on silicon vs neuromorphic vs biological substrates, so the *motivation* (energy efficiency) is grounded in numbers rather than hype.

**Honesty mandate (non\-negotiable).** A software simulation validates the *pipeline* and *demonstrates learning*. It does **NOT** prove energy efficiency — running simulated neurons on a CPU is in fact the *worst* case for energy. The energy section is an **architectural comparison from published figures**, never a claim that this simulation saves energy. Do not overclaim anywhere. The correct framing is always: *"validated in simulation; the energy advantage is a property of real biological/neuromorphic substrate and is the reason we request neuron access."* A reviewer who catches an overclaim will discard the whole package — so an explicit overclaim audit is part of the definition of done.

* * *

## 2 · What to build (deliverables)

A clean, self\-contained Python repository that runs on a **laptop CPU**. No GPU is required or used to *run* anything — "GPU" appears in this project **only as a literature energy estimate** (a per\-operation figure from a paper × the measured workload), never as code executed locally.

**Dependencies — keep this separation strict, it resolves an apparent conflict below.** The core simulation and every figure must run with **only `numpy` and `matplotlib`**; the entire scientific result depends on nothing else. The energy\-*measurement* step (§4a) may *optionally* use `psutil` (process CPU\-time) and, where the hardware supports it, `pyRAPL` (Intel RAPL energy). The FinalSpark data module (§4b) may use a data\-format reader (e.g. `h5py`). All of these are strictly optional: if absent or unsupported, the code must fall back gracefully or skip cleanly and still complete without error. In `requirements.txt`, list core deps and optional deps as separate, commented groups. Target Python ≥ 3.9.

```
neuron-pong/
├── neuron_pong.py         # Pong env + spiking net + plasticity + closed loop + LFP
├── run_experiment.py      # learning vs control; learning-curve figure + stats
├── measure_findings.py    # spike raster + LFP + synchrony (naive vs trained)
├── energy_analysis.py     # ops/decision measured; energy across 5 substrates
├── finalspark_analysis.py # loads real FinalSpark neuron recordings; same tools on real data
├── run_all.py             # one command reproduces every figure into outputs/
├── dashboard.py           # (stretch) live view: Pong + raster + learning curve
├── requirements.txt       # pinned deps (core + optional groups)
├── README.md              # what it is, honest framing, run steps, methods, citations
├── VERIFICATION.md        # the self-check record (see §6)
├── DOCUMENTATION.md       # timestamped lab-notebook of the entire run (see §6a)
├── PAPER.md               # draft research paper built from the real results (see §6b)
├── logs/                  # raw stdout/stderr of every command run
└── outputs/               # generated figures + results.txt (created on run)
```

The energy comparison covers **five substrates** (§4). `finalspark_analysis.py` is the real\-biological\-data module (§4b) and must degrade gracefully when the dataset is not present, so `run_all.py` still completes without it. **Maintain `DOCUMENTATION.md` (§6a) incrementally from the very first action**, and **draft `PAPER.md` (§6b) from the real results** once they exist. The scientific results must reproduce from a clean clone with one command: `python run_all.py`. Aim for a few minutes or less on a normal laptop; runtime is not a hard constraint, but keep it practical. The energy\-isolation stress test (§4a) may be a separate command so it does not slow the main run.

* * *

## 3 · Scientific specification (what must be correct)

This is a *reference* design. You may improve on it, but any deviation must be justified in `README.md`, and the honesty mandate and self\-verification protocol still apply.

**Neuron model.** Leaky integrate\-and\-fire (LIF) motor neurons is the reference. The Rulkov map (a 2\-equation bursting model) is an acceptable alternative and is well\-suited to fast, large networks — see Budzinski et al. 2018 for the equations and the mean\-field/LFP treatment. State the choice and why.

**Network.** Two sensory populations (ball\-above / ball\-below) projecting through **plastic synapses** to two motor populations (move\-up / move\-down); on the order of \~100–150 neurons total so the LFP and raster are meaningful. Nothing pre\-wired: start from small symmetric weights so the untrained network sits at chance.

**Definition of a "decision" (the unit used everywhere).** One *decision* \= a single pass of the closed loop: encode the current ball state → run the network for one fixed `T`\-millisecond window → decode exactly one paddle action. The game advances one tick per decision. "Operations per decision" and "energy per decision" both refer to this unit — define `T` explicitly in code and README.

**Encode → stimulate → record → decode → feedback (the closed loop):**

- **Encode:** the ball's position relative to the paddle becomes sensory firing rates (Poisson), e.g. error above → stimulate the "above" population, error below → the "below" population.
- **Decode:** compare spike counts of the two motor populations → move paddle up or down.
- **Feedback (the teaching signal):** judge the move — moving toward the ball / a hit is *good*; moving away / a miss is *bad*. On good outcomes deliver **calm, predictable** stimulation; on bad outcomes deliver **noisy, chaotic** stimulation. This is the free\-energy\-principle mechanism from DishBrain (Kagan et al. 2022): neurons act to minimise surprise.
- **Learn:** reward\-modulated Hebbian / STDP — strengthen synapses from sensory neurons active just before a good outcome to the chosen motor population; weaken on bad. Add a homeostatic normalisation (e.g. hold each motor neuron's total input drive constant) so learning *redistributes* weight instead of inflating it — this stabilises the curve.

**Which mechanism actually drives learning — do not conflate these two things.** The concrete process that changes the network over time is the **plasticity weight update**, gated by the reward sign (good/bad) of each judged move. The **calm\-vs\-chaotic stimulation** is *how* that good/bad signal is physically delivered to the neurons as input (the free\-energy framing) and it perturbs the dynamics — but it is the accumulated weight change that constitutes learning. Therefore the thing the ablation switches off is the **plasticity update** (and, separately, the real spikes): when plasticity is off, or the spikes are replaced by random ones, measurable learning must vanish. If it does not, the encoder/decoder is solving the task by itself and must be fixed (see below).

**The control / ablation (this is the actual proof).** Run the identical experiment with plasticity disabled, and separately with the neurons replaced by *random spikes*. Both controls must **fail to learn**. This mirrors the ablation the CL1 Doom developer used to prove the cells contribute: if learning survives when the neurons are removed, then the encoder/decoder is doing the work, not the network — and you must flag and fix that.

**Metrics (compute from mean\-field signals, like a real electrode would).**

- Hit rate over time (rolling average) and average rally length — the learning curve.
- **LFP** \= network mean field V(t) \= ⟨v⟩ — the averaged signal a real MEA reads (per Budzinski et al. 2018).
- **Population synchrony** χ (Golomb–Rinzel index) from the spike raster, reported naive vs trained.
- Report mean ± std across **≥ 6 random seeds** (fixed, listed in code) so the result is reproducible and its spread is honest.

* * *

## 4 · Energy specification (must be cited and honest)

**The core method — an energy number is always two factors multiplied:**

**energy per task \= (operations the task needs) × (energy per operation on that substrate)**

The two factors come from *different places*, and you must keep them straight:

- **Operations per decision — MEASURED locally by your code.** Count synaptic operations per Pong decision from the running simulation (event\-driven convention: sensory spikes × their fan\-out to motor neurons). This is a *count*, a property of the task and network, and it is **substrate\-independent** — the same number applies to CPU, GPU, neuromorphic, or biological. This is the honest half you own.
- **Energy per operation — TAKEN FROM PUBLISHED PAPERS** for each substrate (table below). You do not measure these; you cite others' measurements on real hardware and real brains.
- **Energy per decision on each substrate — COMPUTED \= your measured ops × the paper's per\-op figure.** For CPU\-native, GPU, neuromorphic, and biological, this product is a **projection / estimate, NOT a measurement.**

**What is actually measured vs. estimated — label this explicitly in code, figure captions, and README:**

- **Directly measured (yours):** operations per decision; the learning result (hit rate vs control); and the **Python simulation's own energy on the laptop** (measured per §4a) — this is the *only* substrate whose end\-to\-end energy you measure.
- **Projected (workload × literature per\-op):** CPU\-native, GPU, neuromorphic, and biological energy per decision. These are estimates.
- The **biological** figure was never measured by anything playing Pong. It is *your* workload priced at the literature's per\-synaptic\-event rate. It stays an estimate **until real neuron access turns it into a measurement — which is the entire reason for the request.** Say this in the README verbatim.

**Per\-operation figures — independently verify every one against a primary source before using it; do not trust this brief blindly. CPU and GPU are separate substrates.**

| Substrate | Energy / synaptic op (reference — verify) | Source to verify |
| --- | --- | --- |
| Python simulation on this CPU (worst case) | **measured** (see §4a) | your own measurement |
| CPU, native / optimised implementation | \~1–5 nJ (general\-purpose; memory\-movement bound; DRAM read \~2.6 nJ) | Horowitz 2014, ISSCC "Computing's Energy Problem" |
| GPU | \~0.1–1 nJ (higher parallel throughput\-per\-watt; still memory\-bound) | Horowitz 2014 \+ GPU vendor figures — verify and state |
| Neuromorphic (Intel Loihi) | \~20 pJ | Davies et al. 2018, IEEE Micro (TrueNorth \~26 pJ: Merolla et al. 2014, Science) |
| Biological neurons | \~1–10 fJ per synaptic event; cross\-check by deriving \~20 fJ from a \~20 W brain doing \~10¹⁵ synaptic ops/s, and bottom\-up from ATP\-per\-event (Attwell & Laughlin 2001) | neuroscience literature; state the derivation |

**The robust claims are the ORDERING and the orders of magnitude, not the exact values.** Present it as: Python\-sim\-on\-CPU ≫ CPU\-native \> GPU \> neuromorphic \> biological. The exact CPU vs GPU gap is workload\- and implementation\-dependent, so verify each figure, present ranges, and state that the ordering (not the precise ratio) is what the evidence supports.

**Worked example (so the logic is unambiguous):** if the simulation measures \~2,200 synaptic ops per decision, then biological energy per decision ≈ 2,200 × \~10 fJ ≈ \~22 pJ — this 22 pJ is a *projection*, not a measured biocomputer result. Do the same multiplication for each row.

Present the result as a **log\-scale** comparison of energy per decision (five bars), and state plainly that the Python simulation is the *worst* case (this is the honest answer to "isn't a simulation pointless for energy?"). The story is the **orders of magnitude**, not the exact numbers. State every assumption inline, and present ranges rather than false precision (per\-op figures and the biological estimate all carry wide uncertainty; a cultured dish is far less efficient than the idealised mature\-brain figure).

* * *

## 4a · Measuring only OUR workload, not the whole machine

Only **one** substrate is directly measured on the operator's computer: the Python simulation on the CPU. The CPU\-native / GPU / neuromorphic / biological figures are literature per\-operation estimates × the measured workload — they run nothing locally, so there is **nothing to isolate** for them. (If a real GPU implementation is later added to be *measured* rather than estimated, the same rules below apply, using NVIDIA NVML.)

For that one measured number, the reading must reflect **our process only** — never the OS, browser, or other apps also running. Implement all of:

- **Count CPU\-time, not wall\-clock.** Use `time.process_time()` (or `psutil.Process().cpu_times()`), which counts only cycles spent executing our code. If other processes steal the CPU, wall\-clock time inflates but process\-time does not.
- **Baseline\-subtract the background.** Measure package power/energy for a few seconds with the workload idle, then during the run, and report the *marginal* (delta) energy the workload adds — not the machine's total draw.
- **Prefer real energy counters over a TDP guess.** On Linux, read Intel RAPL via `powercap` / `pyRAPL` for actual CPU\-package joules; for a measured GPU use NVML via `pynvml`. Only if no counter is available, fall back to (process\-CPU\-time × a *stated* CPU\-power assumption) and label it clearly as an estimate.
- **Run N ≥ 5 trials; report the minimum and the median.** Contention only ever *adds* time and energy, so the fastest, lowest\-energy trial is the cleanest estimate of the true isolated cost.
- **Reduce contention.** Pin CPU affinity to fixed cores (`os.sched_setaffinity`), warm up before timing, and record machine conditions (which heavy apps were closed).
- **Normalize and report per operation.** Divide by the measured synaptic\-operation count so the figure is comparable regardless of trial length, and print every assumption beside the number.

**Verification (also enforce in §6):** deliberately run a heavy background load (a stress process) during a second measurement and confirm the isolated per\-operation energy stays stable within a stated tolerance. If background load moves the number significantly, the isolation has **failed** and must be fixed before shipping. State plainly in the README that perfect per\-process energy isolation is impossible on a shared consumer OS — this method yields a defensible *marginal* estimate, not an absolute truth.

* * *

## 4b · Real biological data module (FinalSpark, free recordings)

FinalSpark gives researchers **free** access to a large dataset (30\+ TB) of real neuronal recordings. This module brings genuine biological signals into the package for zero cost — the single biggest credibility boost available without paid neuron access. Build `finalspark_analysis.py` to:

- **Obtain a sample of real recordings.** Document in the README exactly how to request/download the dataset from FinalSpark; do **not** hard\-code credentials or bundle their data into the repo. If the data is not present, the script must skip cleanly with an instructive message so `run_all.py` still completes.
- **Analyse it with the project's OWN tools.** Load the recordings (handle their format, likely HDF5 via `h5py`) and run the *same* analysis used on the simulation — LFP / mean field, spike raster, and the Golomb–Rinzel synchrony index — on the real data.
- **Produce a real\-vs\-simulated comparison.** Output at least one figure from the real neurons, plus a side\-by\-side of one summary statistic (e.g. synchrony or firing\-rate distribution) for simulated vs real, so the operator can show the analysis pipeline works on real signals.

**Honesty (enforce, non\-negotiable).** These recordings are spontaneous or other\-task neural activity — **NOT neurons playing Pong.** Never imply otherwise. This module (a) validates the measurement tools on real biological data and (b) demonstrates the operator can handle real neural recordings. It is **re\-analysis of others' recordings** (real biological *data*), not the operator's own primary biological experiment. State this plainly in the README, next to the figure.

Why it matters for the pitch: it shows a lab that the operator can already work with real neural data, and that the metrics in the proposal are the very same ones used on real signals — strengthening the case that live neuron time would be productive rather than a gamble.

* * *

## 5 · Engineering standards

Core simulation in pure `numpy`/`matplotlib`, runnable on a laptop CPU; optional energy\-measurement deps per §2/§4a with graceful fallback. Python ≥ 3.9. Clean, commented code a professor can read. Initialise a git repo and commit at each milestone (core loop → learning result → findings → energy → verification → docs). Cross\-platform run instructions in the README — note explicitly that RAPL energy counters are **Linux\-only**, and state the macOS/Windows fallback (process\-CPU\-time × a stated CPU\-power assumption, clearly labelled an estimate).

**Determinism — scope it precisely.** The *scientific* outputs — learning curves, workload (operations\-per\-decision) counts, synchrony, and every generated figure — must be **fully reproducible from fixed random seeds**\: identical numbers on every run and every machine. The *measured energy* numbers are inherently machine\- and load\-dependent and **will differ between computers** — do not claim they are deterministic; report them with the trial statistics of §4a (min and median over N trials, plus the stated assumptions), and never let energy variability feed back into or alter the deterministic scientific figures. Keep the two cleanly separated in code.

**The real\-neuron seam.** Abstract the **spike source** behind a small, documented interface so a real\-neuron backend (FinalSpark Python API / Cortical Labs `cl-sdk`) can later replace the simulated neurons *without changing the loop*. This seam is the bridge to the real experiment — make it explicit and note in the README exactly what a future backend would implement.

* * *

## 6 · Self\-verification protocol — do the work, then check it WITHOUT bias

This is the most important section. The operator's explicit requirement: build in a sandbox, then check whether the result is actually right, with no confirmation bias. Follow this literally.

**Two\-hat / sandbox method.** Do all building and experimentation on a scratch branch or in a `sandbox/` directory. When you believe the work is done, **stop being the builder.** Spawn a *fresh, independent verifier* — a separate subagent with its own clean context (use the Task/subagent tool) whose explicit job is to **disprove the results**, not confirm them. Give the verifier this brief and the repo, and instruct it to assume the results are wrong until proven otherwise. Only results that survive this adversarial pass get promoted out of the sandbox into the final repo.

**The verifier must check, at minimum:**

1. **Ablation integrity.** Confirm the control genuinely disables learning. Confirm learning collapses both with plasticity off *and* with random spikes. If either control still improves, the network isn't what's learning — flag it loudly and fix the encoder/decoder until the neurons are provably necessary.
2. **No hidden shortcut / leakage.** Verify the paddle is not implicitly tracking the ball through any path other than the network's spikes. Trace the action back to spike counts. Remove any accidental oracle.
3. **Statistical honesty.** ≥ 6 seeds; report mean ± std; no cherry\-picking. Confirm the learning curve is a real effect and not an artefact of the rolling\-window size (test another window). Confirm the untrained network truly starts near chance.
4. **Energy figures.** Independently re\-derive each energy number (all five substrates, CPU and GPU separately) from a primary source via web search; sanity\-check the orders of magnitude and the ordering; confirm every assumption is stated; confirm nothing implies the *simulation itself* saves energy.
5. **Reproducibility.** From a clean clone, run `python run_all.py` and confirm the figures and printed numbers match. Non\-reproducible → not done.
6. **Overclaim audit.** Read every sentence of README.md, PAPER.md, and any figure caption. Flag any claim the data does not support and rewrite it to what the evidence actually shows.
7. **Real\-data module (§4b).** If FinalSpark recordings are present, confirm the analysis tools (LFP, raster, synchrony) run on the real data and give sane, finite results, and that the sim\-vs\-real comparison is labelled honestly — the recordings are spontaneous / other neural activity, **NOT neurons playing Pong**, and must never be presented as task performance. If the data is absent, confirm the module skips cleanly and `run_all.py` still completes.
8. **Citation integrity (PAPER.md, §6b).** Every reference is real and was actually read; every borrowed claim, number, method, equation, or figure carries an inline citation to the correct source; nothing is attributed to a paper that does not support it; there are no fabricated references, DOIs, or quotes; and the reference list is complete and consistently formatted. Spot\-check several citations back to their sources.

**Record the outcome in `VERIFICATION.md`\:** what was checked, what failed on first pass, what was changed, and the final verdict for each item above. A university reviewer will trust this file precisely because it documents the attempt to break the result, not just the result.

* * *

## 6a · DOCUMENTATION.md — the complete run record (lab notebook)

Maintain a single `DOCUMENTATION.md` as a **timestamped lab notebook**, written **incrementally from the very first action** — append as you go, do not reconstruct it at the end, so nothing is lost. Its job: let a reader who was not there reconstruct exactly what happened, from the moment the mission prompt was received to the moment results appeared. It feeds three same\-day downstream uses — the operator will (1) hand it to an assistant for full context, (2) record a \~90\-second walkthrough video, and (3) draft a public write\-up / preprint of the results — so make it both **complete and skimmable**.

Capture, in chronological order, with timestamps and durations:

- **Provenance & environment.** The mission as received and how it was interpreted; every assumption and every deviation from the reference design, with its justification; machine specs (CPU model, cores, RAM, OS), Python version, exact dependency versions, the model and effort used, and the git commit hash at each milestone.
- **Every command and its output.** The exact command line for each script run; save its stdout/stderr as a raw file under `logs/` and quote the key excerpts inline (naming the log file). Record start time, end time, and duration.
- **What each run produced.** The concrete numbers — hit rate and the learning\-vs\-control gap (with seeds), operations per decision, each of the five substrates' energy, synchrony (naive / trained / real), the isolation\-test result — and which figure file each corresponds to.
- **Errors and fixes.** Every error hit and how it was resolved. This is gold for both the video and the paper's credibility — do not sanitise it away.
- **The verification pass.** A narrative timeline of what the independent verifier (§6) checked, what failed on first pass, and what changed. The structured verdicts live in `VERIFICATION.md`; here it is the story.

Then, built from the log above, end the file with two distilled sections:

- **Results summary (paper\-ready).** The headline numbers, the figures with captions, the methods in brief, and an explicit **limitations** paragraph (simulation ≠ biology; the non\-Python energy figures are projections; the FinalSpark recordings are not Pong). Write it so it can drop straight into a manuscript.
- **90\-second walkthrough script.** A tight spoken\-word storyboard (≈150–170 words, one honest sentence per beat) the operator can read aloud over a screen recording: what the project is → the learning result → the five\-substrate energy comparison → the real\-data validation → the ask. No hype; every claim matches the evidence.

Keep the raw logs in `logs/`; keep `DOCUMENTATION.md` the readable narrative that points to them.

* * *

## 6b · PAPER.md — the research paper (draft, professional structure)

Draft `PAPER.md` as a complete, self\-contained research paper built **from the real results and figures produced in this run** (never invented numbers). It is for personal / preprint\-level self\-publication (GitHub, a personal site, or a DOI service such as Zenodo or OSF) — an honest record of the work and its methods, not a claim of novelty. Frame it precisely: prior work (DishBrain, Cortical Labs) established the biological\-neurons\-play\-a\-game paradigm; **this** paper reproduces the closed\-loop learning pipeline in simulation, adds a cited five\-substrate energy analysis, and validates the analysis tools on real neuronal recordings.

**Authors:** Dhroov Joshi and Eesha Joshi. State affiliation honestly — "Independent researchers" if there is none; **do not invent an institution**.

**Structure — mirror a professional journal article (model it on the Budzinski et al. 2018 *Physica A* paper the operator provided):**

1. Title, author line (Dhroov Joshi, Eesha Joshi), one\-line affiliation.
2. **Abstract** (\~150–200 words): the AI\-energy problem, what was built, the key results (learning\-vs\-control gap, the energy ordering, the real\-data validation), and the honest scope.
3. **Highlights** (3–4 bullets) and **Keywords** — as in the reference paper.
4. **Introduction:** energy motivation; biological\-computing context and prior work (cited); exactly what this work contributes.
5. **Methods:** Pong environment; neuron model with equations; encode/decode; reward\-modulated plasticity \+ free\-energy feedback; the ablation controls; metrics (LFP, Kuramoto order parameter, Golomb–Rinzel synchrony); the energy method (two\-factor formula \+ measurement isolation); the FinalSpark data module. Enough detail to reproduce.
6. **Results:** learning curve \+ numbers (mean ± std, seeds); findings (raster / LFP / synchrony); the five\-substrate energy comparison; the real\-data validation — each with its figure (reference the files in `outputs/`).
7. **Discussion:** what the results show and, explicitly, what they do not.
8. **Limitations:** simulation ≠ biology; the non\-Python energy figures are projections; the recordings are not Pong; simple task; no primary biological data.
9. **Conclusion & future work:** the request for real\-neuron access.
10. **References:** numbered, complete, in one consistent journal style.

**Citation integrity — mandatory, and checked by the verifier (§6):**

- **Read every source before citing it.** Before citing any paper for a claim, number, method, or equation, actually read the relevant part of that source (the uploaded PDF, or the web) and confirm it genuinely supports the statement. Never cite from memory; never attribute a claim to a paper that does not contain it.
- **Every borrowed element carries an inline citation** to the exact source it came from — no uncited claim, number, method, equation, or figure that derives from prior work.
- **Nothing invented:** no fabricated references, DOIs, quotes, or page numbers. If a source cannot be verified, remove the claim or mark it explicitly as unverified.

**Citation map — what we borrow → who to cite. Do not miss any of these; add any other source actually relied on:**

| Element used in the work | Cite |
| --- | --- |
| Neurons\-learn\-a\-game paradigm; predictable/unpredictable (free\-energy) feedback as the teaching signal | Kagan et al. 2022 (DishBrain), *Neuron* |
| Rulkov bursting neuron model; LFP / mean\-field; Kuramoto order parameter; determinism / RQA; small\-world vs random topology | Budzinski et al. 2018, *Physica A* 507:321 |
| Free\-energy principle (theory behind the feedback) | Friston 2010, *Nat. Rev. Neurosci.* |
| Population synchrony index χ | Golomb & Rinzel 1993/1994 (verify exact reference) |
| Digital energy: MAC and DRAM/SRAM access energies (CPU and GPU rows) | Horowitz 2014, *ISSCC* |
| Neuromorphic energy per synaptic operation (Loihi) | Davies et al. 2018, *IEEE Micro* |
| Neuromorphic energy (TrueNorth) | Merolla et al. 2014, *Science* |
| Biological energy per synaptic event; ATP budget; \~20 W brain | Attwell & Laughlin 2001, *J. Cereb. Blood Flow Metab.* |
| Real neuronal recordings analysed | FinalSpark Neuroplatform dataset |

Write `PAPER.md` as a finalisable draft; the operator refines it with an assistant before publishing. Keep every claim traceable to `DOCUMENTATION.md`/results or a cited source.

* * *

## 7 · Definition of done

- Learning network clearly and repeatably beats both controls across ≥ 6 seeds; the gap is reported with mean ± std.
- Every figure reproduces from `python run_all.py` on a clean clone.
- Energy comparison covers **five substrates** — Python\-sim\-on\-CPU (measured), and CPU\-native, GPU, neuromorphic, biological (estimated) — built from independently verified, cited figures, with the simulation labelled the worst case and CPU and GPU shown as distinct bars.
- The **FinalSpark real\-data module** runs the project's own analysis tools on real neuronal recordings and produces at least one figure from real biological signals; it degrades gracefully (skips with a clear message) when the dataset is absent, and never claims the recordings are task performance.
- **`DOCUMENTATION.md` is complete:** a timestamped, incrementally\-written record of the entire run (environment \+ versions \+ git hashes, every command with its `logs/` output, every number produced with its seeds, every error and fix, and the verification narrative), ending with a paper\-ready results summary and a \~90\-second walkthrough script.
- **`PAPER.md` is complete:** a full draft research paper (§6b) built from the real results and figures, honestly framed, ready for the operator to finalise and self\-publish.
- `README.md` and `VERIFICATION.md` are complete, honest, and free of overclaims.
- A one\-page university ask (its own section in the README or a separate `PROPOSAL.md`) presents the validated pipeline \+ the energy case \+ the real\-data analysis, and requests real\-neuron access, naming FinalSpark / Cortical Labs as the intended platforms.
- The spike\-source seam for a future real\-neuron backend is implemented and documented.

* * *

## 8 · Sources to consult and cite

**Read the relevant part of each before citing it. Verify every figure and claim against the source — do not cite from memory.**

- **Kagan et al. 2022, *Neuron*** — DishBrain: in vitro neurons learn to play Pong (the learning paradigm \+ free\-energy feedback).
- **Budzinski et al. 2018, *Physica A* 507:321–334** — Rulkov network, LFP/mean\-field, Kuramoto order parameter, determinism/RQA, small\-world vs random topology (neuron model \+ measurement tools; also the structural template for PAPER.md).
- **Friston 2010, *Nature Reviews Neuroscience*** — the free\-energy principle (the theory behind the calm\-vs\-chaos teaching signal).
- **Golomb & Rinzel 1993/1994** — the population synchrony index χ used in the findings (verify the exact reference before citing).
- **Davies et al. 2018, *IEEE Micro*** — Intel Loihi (neuromorphic energy per synaptic operation).
- **Merolla et al. 2014, *Science*** — IBM TrueNorth (neuromorphic energy).
- **Horowitz 2014, *ISSCC*** — "Computing's Energy Problem" (digital operation / memory energy — basis for the CPU and GPU rows).
- **Attwell & Laughlin 2001, *J. Cereb. Blood Flow Metab.*** — energy budget of signalling in grey matter (bottom\-up biological per\-event energy).
- **FinalSpark Neuroplatform** — remote human\-neuron access **and a free 30\+ TB dataset of real neuronal recordings for researchers** (the basis of the §4b real\-data module).
- **Cortical Labs CL1 / Cortical Cloud** — the other real\-neuron access path this pipeline is built to plug into.

* * *
