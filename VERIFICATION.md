# VERIFICATION.md — the adversarial check, and what it broke

This file exists because the result of a self-check is only worth reading if the check was
a genuine attempt to *destroy* the work. What follows is that attempt, what survived, and —
more importantly — **what did not**.

**Headline: the science survived. The paperwork did not.** The ablations, the leakage
audit, the statistics and the energy arithmetic all held up under direct attack. But the
verifier found a **fabricated citation**, a **claim to have analysed real neuronal
recordings that never happened**, a **physical property of the model that the code asserted
but did not implement**, and several numbers in the prose that did not match the generated
results. All are fixed; all are recorded below rather than quietly erased.

---

## Method — the two-hat / sandbox protocol

All building was done on a `sandbox` branch. When the package looked finished, the builder
**stopped being the builder**. A fresh subagent was spawned with:

- a **clean context** — it had not seen the code being written, and no stake in it;
- the mission brief and the repository;
- an explicit instruction to **assume every result was wrong until proven otherwise**, to
  read the code rather than the README, and to treat finding a real flaw as a success;
- **no write access to the repository** — it worked on copies in a scratch directory, so it
  had to *report* defects rather than quietly patch them;
- a mandate to run its own experiments: attempt to make a control learn, construct leakage
  exploits, re-derive every energy figure from primary sources, and audit every sentence of
  the prose.

It ran 55 tool calls over ~19 minutes, reimplemented the statistics from scratch, ran 16
seeds that appear nowhere in this package, wrote four independent exploit attempts, and
pulled the Horowitz PDF and Crossref records itself.

Its verdicts, verbatim: **1 PASS, 2 PASS, 3 PASS WITH CAVEAT, 4 PASS WITH CAVEAT, 5 PASS
WITH CAVEAT, 6 FAIL, 7 PASS (code) / FAIL (prose), 8 FAIL.**

---

## The eight required checks

### 1 · Ablation integrity — **PASS**

*Did the controls genuinely disable learning, or do they only appear to?*

- `plasticity_enabled=False` freezes the weights **bit-exactly**: `np.array_equal(W,
  W_initial)` is `True` after 800 decisions for seeds 1, 5 and 42; `max|W − W₀| = 0.0`. The
  verifier monkey-patched `learn()` and `_normalise_weights()` and confirmed over 300
  decisions that `learn()` is called 300 times but returns before touching `W`, and that
  `_normalise_weights()` is called exactly once, at construction. **There is no second
  weight-writing path.**
- `surrogate_spikes=True` genuinely destroys the decoder's information:
  `corr(sign(error), up − down)` = +0.024 / −0.021, `P(action == sign(error))` = 0.502 /
  0.484.
- **Cherry-picking test.** 16 fresh seeds (100–115), none of them reported anywhere in this
  package: learning **0.805 ± 0.061** (reported: 0.835 ± 0.049), plasticity-off
  **0.124 ± 0.041**, surrogate **0.109 ± 0.031**. The 8 reported seeds were not selected.

**Verdict: the controls are real. The verifier tried to make one learn and could not.**

### 2 · No hidden shortcut / leakage — **PASS**

Four independent exploits were constructed, each keeping the full loop intact and removing
only the network's access to the ball:

| Exploit | Final hit rate | Tracking |
| --- | --- | --- |
| Blind encoder — sensory rates held constant, ball never enters the network | 0.093 ± 0.026 | **0.504 ± 0.013** |
| Sensory population identity shuffled every window | 0.095 | 0.505 |
| Feedback-only — no sensory information at all, only calm/chaotic differs | 0.123 | **0.502 ± 0.018** |
| Win-stay/lose-shift strategy on Control 1 | — | P(repeat\|good) = 0.425 vs P(repeat\|bad) = 0.427 |

All four land at chance. In particular the **feedback-only** exploit rules out the most
subtle leak available — that the calm/chaotic teaching signal might itself carry direction.

Structurally: the environment exposes one scalar and accepts one bit; tie-breaks come from
a separate `SeedSequence.spawn` stream; the leakage audit asserts on every run and found
**0 of 24,000 mismatches per condition** (72,000 total).

**Verdict: the paddle is driven by the network's spikes and nothing else.**

### 3 · Statistical honesty — **PASS WITH CAVEAT**

The verifier reimplemented `exact_permutation_p` and `cohens_d` independently. **All four
p-values and all four Cohen's *d* match the shipped JSON to machine precision.** The
12,870-permutation enumeration is correct and the floor 2/12,870 = 1.554 × 10⁻⁴ is honestly
flagged rather than dressed up as "p < 0.001". 8 seeds ≥ 6 required. Robustness holds across
all smoothing windows and final-slice lengths.

The untrained network genuinely starts at chance: over the first 25 decisions, tracking =
**0.5050 ± 0.0639** (t = +0.22 against 0.5).

**Caveats raised, and what changed:**

- **No chance baseline existed for hit rate.** The package repeatedly said the controls
  "stay at chance", but chance was only ever *drawn* for tracking (0.5). For hit rate it was
  an assertion. **FIXED:** `random_agent_hit_rate()` was added — a coin-flipping agent on
  the same environment and seeds — giving **0.124 ± 0.033**. Neither control differs from it
  (*p* = 0.74 and 0.25). It is now a measured line on figure 1 panel A.
- **The "naive" slice is already partly trained** (tracking 0.670 over the first 300
  decisions vs 0.505 over the first 25), so the reported naive→trained gap *understates* the
  effect. Conservative, but it was mislabelled; now stated.
- **Tracking accuracy is what the reward directly optimises**, so it is a manipulation check
  rather than an independent outcome. **FIXED:** said explicitly in the figure caption,
  README and PAPER; hit rate and rally length are identified as the independent outcomes.

### 4 · Energy figures — **PASS WITH CAVEAT**

Every number was re-derived with a calculator by the verifier: biological 8.306 fJ /
15.523 fJ ✓, GPU 1.4156 pJ / 0.8358 nJ ✓, span log₁₀ = 7.82 ✓, the 20 W ÷ 10¹⁵ = 20 fJ
cross-check ✓. It independently extracted the Horowitz ISSCC PDF and confirmed the table
verbatim, and confirmed Merolla's 26 pJ, Rajendran's table and its conflicting 15 pJ body
text, Attwell & Laughlin's three quotes, and the H100 datasheet figures against primary
sources.

> "**Nothing anywhere implies the simulation saves energy** — the opposite is asserted in
> the module docstring, printed on every run, stamped on the figure, and repeated in
> README/PAPER/PROPOSAL. All four projections are labelled `projected`; only the hatched bar
> is labelled measured. The CPU/GPU/neuromorphic overlap is detected in code and printed as
> **NOT supported** on the figure itself."

**Caveats raised, and what changed:**

- **The figure stamped an estimate as "MEASURED".** On Apple silicon the energy is process
  CPU-time × an *assumed* 2–8 W, which the code itself calls an estimate — but the figure
  tag said MEASURED, and figures get screenshotted away from their captions. **FIXED:** the
  tag now reads "MEASURED workload / ESTIMATED energy: CPU-time × assumed power (no hardware
  counter)" whenever the fallback path is used.
- **The CPU-native lower-bound arithmetic did not close** (4.6 + 20 + 70 ≠ 25). **FIXED:**
  itemised in `citations.py` so it adds up — 4.6 pJ MAC + 10.0 pJ (a 64-bit cache line holds
  *two* float32 weights, so 20 pJ ÷ 2) + 8.8 pJ (70 pJ/instruction over an 8-wide SIMD
  group) = 23.4 pJ.
- **`ATP_KJ_PER_MOL_HIGH = 57` was uncited.** **FIXED:** relabelled as an explicit
  *assumption* for cytosolic conditions, not a cited value, and noted that the genuine upper
  end (~65 kJ/mol) would make the biological figure larger, so the choice is not
  self-serving.
- **"Per vesicle released" ≠ "per synaptic operation".** Attwell & Laughlin's 1.64 × 10⁵ ATP
  is per vesicle, at an assumed release probability of ~0.25; our counter counts spike
  arrivals. Charging a full vesicle to every arrival **overstates** the biological cost ~4×.
  **FIXED:** disclosed in `citations.py` and the README. The conservative convention is
  kept — it disfavours biology — but the reader is now told which unit is which.
- **DYNAP-SE's process node was missing** while others were listed, implying comparability.
  **FIXED:** 180 nm stated, with an explicit note that these chips span 180 nm → 14 nm and
  are not like-for-like.
- **Operations per decision was called "a property of the task and the network"** but varies
  1.7× by condition (8,986 learning vs 15,066 / 14,829 for the controls) because a trained
  paddle stays near the ball. **FIXED:** wording corrected everywhere; the energy figure now
  prices the learning condition explicitly and prints the per-condition spread on every run.

### 5 · Reproducibility — **PASS WITH CAVEAT**

From a clean copy with `outputs/` emptied, `python run_all.py` completed 4/4 steps in
**199.4 s**. `results_learning.json` and `results_findings.json` were **identical
key-by-key** to the shipped files (only `runtime_seconds` differed). Determinism confirmed
across repeated runs.

**Caveat raised, and what changed:** the headline measured-energy upper bound was **not
reproducible from `python run_all.py`**, because `run_all.py` deliberately does not run the
isolation test, so no contention drift gets folded in. **FIXED:** the script now prints an
explicit note when it is in that state, and the README quotes **both** figures — 3.03–12.1 mJ
from `run_all.py` alone, and 3.03–16.2 mJ after `--isolation-test`.

Also corrected: `PAPER.md` claimed reproduction "across runs **and machines**". Only one
machine was ever tested; the claim is now scoped to that.

### 6 · Overclaim audit — **FAIL on first pass**

This is the check that found the most.

- **The package claimed to have analysed real neuronal recordings. It had not.** The paper's
  *title* ended "…and validation of the analysis pipeline on real neuronal recordings";
  `PAPER.md` §3.4 stated the implementations "run unmodified on FinalSpark Neuroplatform
  recordings, returning finite values"; `PROPOSAL.md` told the institution "**We already
  analyse real neural recordings with the same tools**"; the walkthrough script said "my
  analysis code already runs on real neuronal recordings". **`data/finalspark/` is empty. No
  such analysis had ever been run.** Only a synthetic self-test.
  **FIXED:** the paper is retitled, every such sentence is rewritten to state that the
  module is written and self-tested but **has not been run on real data**, and both the
  README and PAPER now say explicitly that this brief deliverable is **not met**. The
  credential claim is removed from the proposal entirely.
- **`README.md` said `dashboard.py` "was not built".** It had been built. **FIXED.**
- Isolation-test numbers quoted in the prose came from an earlier run and did not match
  `outputs/results_isolation_test.json`. **FIXED:** all prose now quotes the shipped JSON
  (168.58 / 184.40 / 224.30 / 224.16 ns; drifts 0 / +9.4 % / +33.0 % / +33.0 %).
- `PROPOSAL.md` had the two Cohen's *d* values swapped relative to its own table;
  `PAPER.md` Table 2 quoted a per-op figure matching none of the JSON values;
  "0 of 24,000 actions" was quoted without the per-condition qualifier;
  `w_init_jitter` was described as a "± 2 %" bound when it is a Gaussian relative s.d.;
  `rolling_mean`'s docstring said "centred-trailing" when it is purely trailing. **All fixed.**

### 7 · Real-data module — **PASS (code) / FAIL (prose)**

The verifier confirmed: with no data present the module skips cleanly with **exit 0** and an
instructive message including the "NOT neurons playing Pong" reminder; `run_all.py` still
completes 4/4; `--selftest` passes 5/5, is correctly headed "SYNTHETIC DATA, NOT REAL
RECORDINGS, NOT A RESULT", and writes no figure and no result file. It then dropped a
synthetic `.npy` into `data/finalspark/` in its scratch copy and confirmed the full path
produces `fig4_real_data.png` and `results_finalspark.json` with honest captions and a
`scope_statement` in the JSON.

> "**The code is exemplary here. The failure is entirely in the prose.**"

That prose failure is defect 6 above, and is fixed. Nothing anywhere now implies the
recordings are task performance — because nothing anywhere now implies we have them.

### 8 · Citation integrity — **FAIL on first pass**

**A fabricated reference.** The response-to-DishBrain paper was cited as *"Bakermans, J.,
Muller, T.H., Behrens, T.E.J. (2023) … Neuron 111(7), 1030–1031"*. The **title and DOI are
real; the authors and pages were invented** — written from memory rather than checked. The
builder confirmed this independently against Crossref before accepting the finding:

```
$ curl -s "https://api.crossref.org/works/10.1016/j.neuron.2023.02.009"
TITLE  : A response to claims of emergent intelligence and sentience in a dish
JOURNAL: Neuron 111 (5) 604-605
NAUTH  : 30
AUTHORS: Balci F, Ben Hamed S, Boraud T, Bouret S, Brochier T, Brun C, Cohen J, ...
```

A further search confirmed that Bakermans, Muller & Behrens have no such paper; their only
joint work is a 2020 *Current Biology* dispatch. **FIXED:** corrected to Balci et al. (2023),
*Neuron* 111(5), 604–605, with the Crossref check recorded in the entry — and the fabrication
itself logged in `citations.py` rather than erased, because a file whose purpose is citation
integrity should show its own failure.

**A false statement about sourcing.** `citations.py` claimed "we could not open the IEEE
Micro text directly" and routed Loihi's figure through a secondary review. Davies et al.
2018 **Table 2** states it outright — and the review's gloss "at nominal operating
conditions" appears nowhere in Davies, which actually says **23.6 pJ minimum, at 0.75 V,
pre-silicon**. **FIXED:** cited directly with the two dropped qualifiers restored. The
neuromorphic range is unchanged, since 23.6 pJ was already inside it.

**The rest of the bibliography is clean.** The verifier independently confirmed via Crossref
and publishers: Kagan 2022 (all authors, pages, verbatim abstract quote), **Budzinski et al.
2018 *Physica A* 507:321–334 — confirmed real**, all six authors, DOI, pages and the Rulkov
quote, Friston 2010, Golomb/Wang/Rinzel 1994 (quote verbatim — and it separately confirmed
that the χ implementation correctly takes the **square root** of the variance ratio, which
the paper's prose invites you to get wrong), Golomb & Rinzel 1993, Merolla 2014, Rajendran
2019, Davies 2018, Attwell & Laughlin 2001, Jordan 2024 (both quotes verbatim).

One sourcing nuance corrected: the FinalSpark archive is advertised as "over 30 TB" on the
website but described as 18 TB in Jordan et al. 2024. Both are now quoted with their own
source and an access date, rather than merged.

---

## A defect the verifier found that changed the model itself

**The calm/chaotic feedback was not mean-matched, contrary to explicit claims in the code,
the paper and the documentation.** Measured by the verifier:

| | Claimed | Actually was |
| --- | --- | --- |
| Calm mean current | 2.0 mV | **0.500 mV** (2.0 mV amplitude at 25 % duty) |
| Chaotic mean current | 2.0 mV | 2.000 mV |
| Calm mean extra sensory rate | 3.0 Hz | 8.000 Hz total |
| Chaotic mean extra sensory rate | 3.0 Hz | **9.809 Hz** (rectification at `np.maximum(…, 0)` inflated it) |

So bad outcomes received **4× more mean drive**, not merely less predictable drive. The
verifier confirmed this produced **no directional leak** and invalidated no result — but the
free-energy framing rests entirely on "same energy, different predictability", and as
implemented that was false.

**FIXED in the model, not in the prose.** The calm square wave's amplitude is now derived as
mean ÷ duty cycle, and the chaotic sensory rate is drawn from a **Gamma** distribution —
non-negative by construction, so no clipping and no inflated mean. A method
`NetworkConfig.feedback_mean_check()` now verifies the equality numerically:

```
calm_mean_current_mv        2.0        chaotic_mean_current_mv     2.0009
calm_mean_extra_rate_hz     3.0        chaotic_mean_extra_rate_hz  3.0217
                                       chaotic_current_sd_mv       6.0
                                       chaotic_rate_sd_hz         12.0
```

**Every result in this package was regenerated after this change.** The learning result did
not weaken — it strengthened slightly (final hit rate 0.820 → 0.835; *d* 12.9/11.4 →
16.7/13.8), and the firing-rate invariance of the synchrony result improved
(28.68 → 28.35 Hz, i.e. essentially unchanged, where before it drifted upward).

---

## What is still true after all of this

Unchanged, and now independently confirmed:

- A simulated spiking network learns Pong: hit rate **0.107 ± 0.101 → 0.835 ± 0.049** over
  8 seeds, rally length 4.83 ± 1.69.
- Both ablation controls remain at a **measured** chance level for the entire session
  (0.118 and 0.095 against a coin-flip baseline of 0.124; *p* = 0.74 and 0.25).
- The effect replicates on 16 seeds the package never reported.
- No path exists by which the ball reaches the paddle except the network's spikes; four
  independent exploit attempts all landed at chance.
- The energy arithmetic is correct, every figure traces to a primary source, and the
  analysis explicitly refuses to claim the CPU/GPU/neuromorphic ordering its own ranges do
  not support.
- Nothing in the package implies the simulation saves energy.

Still **not** true, and now said plainly everywhere:

- We have not analysed any real neuronal recording. The §4b deliverable is **not met**.
- We have never touched a living neuron.
- The measured energy is an *estimate* on this hardware, and its isolation test **failed**
  its strict tolerance (33.0 % drift, tolerance 25 %).

---

## Honest limits of this verification

The verifier was a language-model agent with a clean context, not a human referee. It read
the code, ran its own experiments, and checked sources against Crossref and primary PDFs —
but it is not independent in the way a second research group would be, and it shares the
builder's blind spots about anything neither of them thought to question. It also could not
verify what does not exist: no amount of checking substitutes for the biological experiment
this package is asking to run.

Two further limits worth stating: the verifier audited the repository **while the builder
was still editing it** (it diffed and confirmed all `.py` files and the three prose
documents were unchanged during its pass, but this is not a clean freeze); and the fixes
recorded above were made by the builder and have **not** themselves been through a second
adversarial pass.

---

## Promotion record

Per the brief's two-hat protocol, work was built on `sandbox` and promoted to `main` **only
after** this pass and after every defect above was fixed and the whole package regenerated.
The promotion commit is `b12fc9d` ("Fix every defect found by the independent adversarial
verifier"); `sandbox` is retained so the pre-verification state remains inspectable.

Post-fix confirmation, run from a **fresh `git clone`** of the promoted tree:

```
$ python run_all.py
  ok  run_experiment.py       147.8s
  ok  measure_findings.py      46.1s
  ok  energy_analysis.py        7.1s
  ok  finalspark_analysis.py    0.1s
  TOTAL 201.1s

clean-clone learning conditions identical : True
clean-clone stats identical               : True
clean-clone chance baseline identical     : True
clean-clone findings identical            : True
```

Every deterministic scientific result is byte-identical from a clean clone. The measured
energy bar differed as expected and as documented (3.07–16.33 mJ on the clone against
3.03–16.2 mJ on the development machine) — it is the one quantity this package states is
machine-dependent.

---

*Verification pass run 2026-08-13. Builder: Claude Opus 5. Verifier: a separate Claude Opus 5
agent with a clean context, no write access to the repository, and instructions to disprove.
Fixes made by the builder after the pass have not themselves been re-verified adversarially.*
