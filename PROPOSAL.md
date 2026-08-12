# Request for access to living neurons

**Dhroov Joshi and Eesha Joshi — independent researchers**
Target platforms: **FinalSpark Neuroplatform** · **Cortical Labs CL1 / Cortical Cloud**

---

## What we are asking for

Time on a living neural culture — enough sessions to close a sensorimotor loop on real
cells and measure whether the culture learns. We are not asking for funding, equipment, or
supervision beyond platform access and the safety guidance any user would receive.

## Why us, specifically

We have already built and validated everything on our side of the seam. The work below was
done on **one laptop, with no lab and no funding**, and reproduces from a clean clone with
one command in about three minutes.

**1 · The closed-loop pipeline works, and we proved the neurons are doing it.**
A 120-neuron spiking network learns Pong through reward-modulated plasticity with
calm-vs-chaotic feedback, in the DishBrain paradigm. Over 8 fixed seeds the hit rate rises
from 0.125 ± 0.119 to **0.820 ± 0.073**, and mean rally length from 0.47 to **4.02 ± 1.09**.

The result rests on its controls, not on the headline:

| Condition | Final hit rate | Final tracking accuracy |
| --- | --- | --- |
| Learning network | **0.820 ± 0.073** | **0.874 ± 0.011** |
| Plasticity disabled | 0.073 ± 0.038 | 0.501 ± 0.018 |
| Rate-matched random spikes | 0.135 ± 0.045 | 0.494 ± 0.022 |

Both controls sit at chance for the entire session (*d* = 11.4 and 12.9; *p* = 1.55 × 10⁻⁴,
the floor of an exact permutation test on 8 vs 8 seeds). An automated leakage audit confirms
**0 of 24,000 actions** were determined by anything other than the network's motor spike
counts, and that the correlation between ball position and the spike margin is **+0.592**
with learning and **≈ 0** in both controls. We know the neurons are the thing that learns
because we removed them and it stopped.

**2 · We already analyse real neural recordings with the same tools.**
Our LFP mean field, spike raster, Golomb–Rinzel χ and Kuramoto R implementations run
directly on multi-electrode data from the FinalSpark Neuroplatform archive. The metrics we
would report from a live session are the metrics we already run on real signals — so live
neuron time would be productive from the first session rather than spent building analysis.
*(Those archive recordings are spontaneous / other-task activity, not neurons playing Pong;
we make no task claim from them.)*

**3 · We have a documented seam where the real neurons plug in.**
The loop talks to the substrate through one interface with three methods. Swapping our
simulated neurons for a Neuroplatform or `cl-sdk` backend changes **no loop code**. The
interface class exists in the repository and deliberately raises `NotImplementedError`, so
the package can never pretend to have run on cells it did not have. Its docstring specifies
exactly what a real backend must implement — stimulation encoding, artefact blanking,
impedance and viability checks, drift correction, and a hard charge-per-phase safety limit.

## Why it is worth doing

Per synaptic event, the published figures span roughly **eight orders of magnitude** between
a spiking network simulated in Python and the same computation priced at biology's rate. Our
measured workload is 10,621 ± 6,098 synaptic operations per decision; at Attwell & Laughlin's
1.64 × 10⁵ ATP per vesicle that is **~88–165 pJ per decision** biologically, against
135–276 nJ on neuromorphic silicon and 3.5–18.4 mJ measured for our own simulation.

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
   code, already validated on both simulated and real signals.
4. Measure, for the first time in our pipeline, the **actual** energy of the biological
   decision, including life-support overhead, and publish it whether or not it flatters the
   hypothesis.

## What we are not claiming

- We have not run anything on living neurons.
- Our simulation does not demonstrate energy efficiency; it is the **least** efficient of
  the five substrates compared, and we say so in the figure itself.
- We make no claim about sentience or intelligence. We cite both Kagan et al. 2022 and the
  published response contesting its framing (Bakermans et al. 2023).
- Our energy comparison does not resolve the CPU vs GPU vs neuromorphic ordering — those
  ranges overlap and we report the overlap rather than a clean story.
- Our own energy measurement failed its strict isolation tolerance (33 % drift under CPU
  contention, against a 25 % bar declared in advance). We report the failure, fold it into
  the reported uncertainty, and note that it is immaterial to the conclusions.

We would rather be trusted than impressive. Every number above is reproducible with
`python run_all.py`, every borrowed figure is traced to a primary source in `citations.py`,
and every attempt we made to break our own result is written up in `VERIFICATION.md` —
including the ones that succeeded.

---

**Contact:** see repository. **Code and data:** this repository; `python run_all.py`
reproduces every figure and number quoted here.
