# Request for access to living neurons

**Dhroov Joshi and Eesha Joshi — independent researchers**
Target platforms: **FinalSpark Neuroplatform** · **Cortical Labs CL1 / Cortical Cloud**

---

## What we are asking for

Time on a living neural culture — enough sessions to close a sensorimotor loop on real
cells and measure whether the culture learns. We are not asking for funding, equipment, or
supervision beyond platform access and the safety guidance any user would receive.

*(A smaller, separate ask: access to the FinalSpark recording archive. We have built and
self-tested the analysis module for it but have not yet requested the data.)*

## Why us, specifically

We have already built and validated everything on our side of the seam. The work below was
done on **one laptop, with no lab and no funding**, and reproduces from a clean clone with
one command in about three minutes.

**1 · The closed-loop pipeline works, and we proved the neurons are doing it.**
A 120-neuron spiking network learns Pong through reward-modulated plasticity with
calm-vs-chaotic feedback, in the DishBrain paradigm. Over 8 fixed seeds the hit rate rises
from 0.107 ± 0.101 to **0.835 ± 0.049**, and mean rally length from 0.32 to **4.83 ± 1.69**.

The result rests on its controls, not on the headline:

| Condition | Final hit rate | Final tracking accuracy |
| --- | --- | --- |
| Learning network | **0.835 ± 0.049** | **0.880 ± 0.011** |
| Plasticity disabled | 0.118 ± 0.036 | 0.502 ± 0.017 |
| Rate-matched random spikes | 0.095 ± 0.058 | 0.491 ± 0.021 |
| *Chance — a coin-flipping agent, measured* | *0.124 ± 0.033* | *0.501 ± 0.014* |

Neither control differs from a coin-flipping agent on the same environment (*p* = 0.74 and
0.25); against the learning network, *d* = 16.7 and 13.8, both at *p* = 1.55 × 10⁻⁴, the
floor of an exact permutation test on 8 vs 8 seeds. An automated leakage audit confirms
**0 of 24,000 actions per condition** were determined by anything other than the network's
motor spike counts, and that the correlation between ball position and the spike margin is
**+0.622** with learning and **≈ 0** in both controls. We know the neurons are the thing
that learns because we removed them and it stopped.

**2 · We have a documented seam where the real neurons plug in.**
The loop talks to the substrate through one interface with three methods. Swapping our
simulated neurons for a Neuroplatform or `cl-sdk` backend changes **no loop code**. The
interface class exists in the repository and deliberately raises `NotImplementedError`, so
the package can never pretend to have run on cells it did not have. Its docstring specifies
exactly what a real backend must implement — stimulation encoding, artefact blanking,
impedance and viability checks, drift correction, and a hard charge-per-phase safety limit.

**3 · The analysis a live session would need is already written and tested.**
LFP mean field, spike raster, Golomb–Rinzel χ and Kuramoto R are implemented against the
same interface a multi-electrode recording presents, and pass an end-to-end self-test. The
metrics we would report from a live session are the metrics already running here.

> **To be exact about what point 3 is not:** we have **not** analysed any real neuronal
> recording. We do not have the FinalSpark archive; the module has only ever been run on
> clearly-labelled synthetic input. Validating it on real signals was an objective of this
> work and **we did not meet it**. We would rather say so than let a reviewer discover it.

**4 · We checked our own work adversarially, and it found real problems.**
A separate reviewer with a clean context and no write access was tasked with disproving our
results. The science held — the ablations could not be broken, four constructed leakage
exploits all returned chance, the statistics reproduced to machine precision, and the effect
replicated on 16 seeds we had never reported. The *reporting* did not hold: it caught a
fabricated citation, an overclaim about the real-data module (corrected above), and a
property of our model that the code asserted but did not implement. All are fixed and
written up in `VERIFICATION.md`, including the ones that embarrass us.

## Why it is worth doing

Per synaptic event, published figures span roughly **eight orders of magnitude** between a
spiking network simulated in Python and the same computation priced at biology's rate. Our
measured workload is 8,986 ± 519 synaptic operations per decision; at Attwell & Laughlin's
1.64 × 10⁵ ATP per vesicle that is **~75–139 pJ per decision** biologically, against
114–234 nJ on neuromorphic silicon and 3.0–16.2 mJ estimated for our own simulation.

**We are explicit that this is a projection, not a result.** No biological neuron was
measured for this work. The number is *our* workload priced at *the literature's* per-event
rate for idealised in-vivo grey matter — and a cultured dish, with its incubator, perfusion
and electronics, is far less efficient than that figure by system-level overheads that today
dominate completely.

**That gap between the substrate's intrinsic cost and a real biocomputer's system cost is
precisely the open question, and it cannot be answered in simulation.** It stays an estimate
until real neuron access turns it into a measurement. That is the entire reason for this
request.

## What we would do with the access

1. Port `RealNeuronSpikeSource` against the platform API — the only new code required.
2. Replicate our control structure on cells: run the identical protocol with the plasticity
   feedback disabled, and with stimulation decoupled from game state, so that any learning
   observed is attributable to the culture and not to our encoder/decoder.
3. Report hit rate, rally length, LFP, χ and R — the same measures, computed by the same
   code, against a measured chance baseline rather than an assumed one.
4. Measure, for the first time in our pipeline, the **actual** energy of the biological
   decision, including life-support overhead, and publish it whether or not it flatters the
   hypothesis.

## What we are not claiming

- We have not run anything on living neurons.
- We have not analysed any real neuronal recording.
- Our simulation does not demonstrate energy efficiency; it is the **least** efficient of
  the five substrates compared, and we say so in the figure itself.
- We make no claim about sentience or intelligence. We cite both Kagan et al. 2022 and the
  published multi-author response contesting its framing (Balci et al. 2023).
- Our energy comparison does not resolve the CPU vs GPU vs neuromorphic ordering — those
  ranges overlap and we report the overlap rather than a clean story.
- Our own energy measurement is an *estimate*, not a measurement, on this hardware, and it
  failed its strict isolation tolerance (33 % drift under CPU contention, against a 25 % bar
  declared in advance). We report the failure, fold it into the reported uncertainty, and
  note that it is immaterial to the conclusions.
- Tracking accuracy is the quantity our reward directly optimises, so we treat it as a
  manipulation check; only hit rate and rally length are independent outcomes.

We would rather be trusted than impressive. Every number above is reproducible with
`python run_all.py`, every borrowed figure is traced to a primary source in `citations.py`,
and every attempt we made to break our own result is written up in `VERIFICATION.md` —
including the ones that succeeded.

---

**Contact:** see repository. **Code and data:** this repository; `python run_all.py`
reproduces every figure and number quoted here (the contention-widened energy bound
additionally needs `python energy_analysis.py --isolation-test`).
