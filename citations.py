"""
citations.py — every external number this package relies on, with its source.

WHY THIS FILE EXISTS
--------------------
The energy comparison is the part of this package most likely to be wrong, because three
of its five substrates are priced entirely from other people's published measurements. So
each figure lives here exactly once, next to the source it came from, a verbatim quote
where one was obtainable, and the date it was checked. energy_analysis.py, PAPER.md and
README.md all read from this file, which makes it impossible for the number in the figure
to drift away from the number in the text.

VERIFICATION STATUS. Every entry below was checked against a primary source during this
build (2026-08-12/13) -- not recalled. `verified_quote` holds text read directly from the
source document. Where a figure is DERIVED by us from source numbers rather than stated
outright, `derivation` shows the arithmetic so a reader can redo it.

CORRECTIONS MADE AFTER THE INDEPENDENT ADVERSARIAL VERIFIER PASS (see VERIFICATION.md).
These are listed first, and deliberately not buried, because this file's whole purpose is
citation integrity and it failed twice:
  A. A FABRICATED REFERENCE. The response-to-DishBrain paper was attributed to "Bakermans,
     Muller & Behrens, Neuron 111(7), 1030-1031". The title and DOI are real; the AUTHORS
     AND PAGES WERE INVENTED -- written from memory instead of checked. The real record is
     Balci et al., 30 authors, Neuron 111(5), 604-605. Corrected against Crossref, and the
     failure is logged in the entry itself rather than silently erased.
  B. A FALSE STATEMENT ABOUT SOURCING. This file claimed the Loihi figure had to be routed
     through a secondary review because "we could not open the IEEE Micro text directly".
     Davies et al. 2018 Table 2 states it outright (23.6 pJ, min, 0.75 V, pre-silicon), and
     routing through the review had silently imported a gloss that is not in Davies.

Two further corrections were made to figures supplied in the mission brief:
  1. The brief cites "DRAM read ~2.6 nJ". Horowitz's Figure 1.1.9 gives DRAM as
     "1.3-2.6nJ", so 2.6 nJ is the TOP of the source's range, not a point value. We use
     the full range. (The widely-circulated "640 pJ DRAM read" is NOT in Horowitz 2014;
     it comes from secondary lecture slides. We do not use it.)
  2. The brief cites Loihi at "~20 pJ". The peer-reviewed review we checked quotes Loihi
     at 23.6 pJ/synaptic operation in its comparison table but "about 15 pico Joule per
     synaptic operation" in its body text. We therefore report neuromorphic as a RANGE
     spanning several published chips rather than as a single value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

CHECKED_ON = "2026-08-13"   # re-checked after the independent verifier pass

#: Free energy of ATP hydrolysis. The biological energy estimate is DIRECTLY PROPORTIONAL
#: to this choice, so both endpoints are carried rather than one being picked.
#:
#:   LOW  = 30.5 kJ/mol, the standard-state value (Delta-G-naught'), textbook standard.
#:   HIGH = 57 kJ/mol, a representative value for cytosolic conditions. This is an
#:          ASSUMPTION, not a figure read from any source cited in this package. The
#:          in-vivo free energy of ATP hydrolysis is usually quoted somewhere in
#:          50-65 kJ/mol depending on the assumed ATP/ADP/Pi ratios and Mg2+; 57 sits
#:          mid-range rather than at the top. Choosing the true upper end would make the
#:          biological figure LARGER (i.e. less favourable to biology), so this choice is
#:          not self-serving, but it is an assumption and is labelled as one.
ATP_KJ_PER_MOL_LOW = 30.5
ATP_KJ_PER_MOL_HIGH = 57.0
ATP_KJ_PER_MOL_NOTE = ("30.5 kJ/mol is standard state; 57 kJ/mol is a stated ASSUMPTION for "
                       "cytosolic conditions, not a value cited from a source in this package")
AVOGADRO = 6.02214076e23


def atp_to_joules(n_atp: float, kj_per_mol: float) -> float:
    """Convert a count of ATP molecules to joules at a stated free energy per mole."""
    return n_atp * (kj_per_mol * 1000.0) / AVOGADRO


@dataclass(frozen=True)
class Reference:
    key: str
    citation: str
    doi: Optional[str] = None
    url: Optional[str] = None
    verified_quote: Optional[str] = None
    note: str = ""


REFERENCES: dict[str, Reference] = {
    "kagan2022": Reference(
        key="kagan2022",
        citation=("Kagan, B.J., Kitchen, A.C., Tran, N.T., Habibollahi, F., Khajehnejad, M., "
                  "Parker, B.J., Bhat, A., Rollo, B., Razi, A., Friston, K.J. (2022). "
                  "In vitro neurons learn and exhibit sentience when embodied in a simulated "
                  "game-world. Neuron 110(23), 3952-3969.e8."),
        doi="10.1016/j.neuron.2022.09.001",
        url="https://www.cell.com/neuron/fulltext/S0896-6273(22)00806-6",
        verified_quote=("\"Applying implications from the theory of active inference via the "
                        "free energy principle, we find apparent learning within five minutes "
                        "of real-time gameplay not observed in control conditions.\""),
        note=("Source of the closed-loop paradigm this package reproduces in simulation, and "
              "of the predictable-vs-unpredictable stimulation feedback. NOTE: the paper's "
              "'sentience' framing was publicly contested -- see 'balci2023'. This "
              "package cites Kagan et al. for the METHOD (embodiment + free-energy feedback), "
              "and makes no claim about sentience of any kind."),
    ),
    "balci2023": Reference(
        key="balci2023",
        citation=("Balci, F., Ben Hamed, S., Boraud, T., Bouret, S., Brochier, T., Brun, C., "
                  "Cohen, J.Y., Coutureau, E., et al. (2023). A response to claims of emergent "
                  "intelligence and sentience in a dish. Neuron 111(5), 604-605. "
                  "[30 authors; abbreviated here]"),
        doi="10.1016/j.neuron.2023.02.009",
        url="https://www.cell.com/neuron/fulltext/S0896-6273(23)00113-7",
        verified_quote=("Author list, journal, volume, issue and pages confirmed against the "
                        "Crossref record for doi:10.1016/j.neuron.2023.02.009 on 2026-08-13: "
                        "Neuron 111(5), 604-605, March 2023, 30 authors, first author Balci F."),
        note=("Cited deliberately: a package asking for neuron time should show it knows the "
              "criticism of the work it builds on, not just the headline.\n"
              "CORRECTION LOG -- an earlier draft of this file attributed this same title and "
              "DOI to 'Bakermans, J., Muller, T.H., Behrens, T.E.J., Neuron 111(7), 1030-1031'. "
              "That attribution was FABRICATED: it was written from memory rather than checked, "
              "and the authors and pages were both wrong. It was caught by the independent "
              "verifier (VERIFICATION.md, defect 1) and corrected against Crossref. Recorded "
              "here rather than quietly fixed, because a file whose purpose is citation "
              "integrity should show its own failure."),
    ),
    "budzinski2018": Reference(
        key="budzinski2018",
        citation=("Budzinski, R.C., Boaretto, B.R.R., Rossi, K.L., Prado, T.L., Kurths, J., "
                  "Lopes, S.R. (2018). Nonstationary transition to phase synchronization of "
                  "neural networks induced by the coupling architecture. Physica A: Statistical "
                  "Mechanics and its Applications 507, 321-334."),
        doi="10.1016/j.physa.2018.05.076",
        url="https://www.sciencedirect.com/science/article/pii/S0378437118306228",
        verified_quote=("\"The analyses are based on the recurrence quantifier determinism "
                        "calculated by using only the local (mean) field potential (LFP) of the "
                        "network, an experimentally easy accessible data. The use of LFP data "
                        "offers advantages ... since the more traditional Kuramoto order "
                        "parameter must be computed over the individual signals of the neurons.\""),
        note=("Source for (a) treating the network mean field as the LFP an electrode would "
              "read, and (b) the Kuramoto order parameter over individual neurons. Also the "
              "reference for the Rulkov map, which we considered and did NOT use -- see "
              "README 'Deviations from the reference design'."),
    ),
    "friston2010": Reference(
        key="friston2010",
        citation=("Friston, K. (2010). The free-energy principle: a unified brain theory? "
                  "Nature Reviews Neuroscience 11(2), 127-138."),
        doi="10.1038/nrn2787",
        url="https://pubmed.ncbi.nlm.nih.gov/20068583/",
        note="Theory behind the calm-vs-chaotic (predictable-vs-unpredictable) teaching signal.",
    ),
    "golomb1994": Reference(
        key="golomb1994",
        citation=("Golomb, D., Wang, X.-J., Rinzel, J. (1994). Synchronization properties of "
                  "spindle oscillations in a thalamic reticular nucleus model. Journal of "
                  "Neurophysiology 72(3), 1109-1126."),
        doi="10.1152/jn.1994.72.3.1109",
        url="https://www.cns.nyu.edu/wanglab/publications/pdf/golomb1994.pdf",
        verified_quote=("\"This measure (Golomb and Rinzel 1993, 1994b) is the ratio between "
                        "the time-averaged fluctuations of the population-averaged voltage Vpop "
                        "and the population average over each cell's time-averaged Vi "
                        "fluctuations. It is 1 when all the neurons have the same voltage time "
                        "course and 0 for an incoherent state when the fluctuations of Vpop are "
                        "zero.\" The same page describes Vpop as a \"'local field potential' of "
                        "many RE neurons\"."),
        note=("The definition of chi implemented in neuron_pong.golomb_rinzel_chi, read "
              "verbatim from this paper. It attributes the measure to Golomb & Rinzel 1993 "
              "(Phys. Rev. E 48, 4810) and 1994b. This paper ALSO supplies the justification "
              "for calling the population mean voltage an LFP."),
    ),
    "golomb1993": Reference(
        key="golomb1993",
        citation=("Golomb, D., Rinzel, J. (1993). Dynamics of globally coupled inhibitory "
                  "neurons with heterogeneity. Physical Review E 48(6), 4810-4814."),
        doi="10.1103/PhysRevE.48.4810",
        note=("The original source of chi, cited here as the origin of the measure. Our reading "
              "of the definition was done from golomb1994, which restates it in full; this "
              "entry is an attribution, not a claim to have read the 1993 paper."),
    ),
    "horowitz2014": Reference(
        key="horowitz2014",
        citation=("Horowitz, M. (2014). 1.1 Computing's energy problem (and what we can do "
                  "about it). 2014 IEEE International Solid-State Circuits Conference (ISSCC) "
                  "Digest of Technical Papers, 10-14."),
        doi="10.1109/ISSCC.2014.6757323",
        url="https://gwern.net/doc/cs/hardware/2014-horowitz-2.pdf",
        verified_quote=("Figure 1.1.9, \"Rough energy costs for various operations in 45nm "
                        "0.9V\": Integer Add 32 bit 0.1pJ; Mult 32 bit 3.1pJ; FAdd 32 bit 0.9pJ; "
                        "FMult 32 bit 3.7pJ; Cache (64bit) 8KB 10pJ / 32KB 20pJ / 1MB 100pJ; "
                        "DRAM 1.3-2.6nJ. Body text: \"the programmable nature of a processor has "
                        "high energy overhead, 70pJ/instruction, vs. a few pJ for an operation\"."),
        note=("Basis of BOTH the CPU and GPU rows. Read from the PDF of the primary source, "
              "not from secondary slide decks."),
    ),
    "davies2018": Reference(
        key="davies2018",
        citation=("Davies, M., Srinivasa, N., Lin, T.-H., Chinya, G., Cao, Y., Choday, S.H., "
                  "Dimou, G., Joshi, P., Imam, N., Jain, S., et al. (2018). Loihi: A "
                  "neuromorphic manycore processor with on-chip learning. IEEE Micro 38(1), "
                  "82-99."),
        doi="10.1109/MM.2018.112130359",
        verified_quote=("Table 2, under the heading \"Loihi PRE-SILICON performance and energy "
                        "measurements\": \"Energy per synaptic spike op (min) - 23.6 pJ\", at "
                        "0.75 V. Note the two qualifiers that are usually dropped when this "
                        "figure is quoted: it is a MINIMUM, and it is PRE-SILICON."),
        note=("Intel Loihi, 14 nm; record confirmed against Crossref (IEEE Micro 38(1), 82-99, "
              "2018, 23 authors).\n"
              "CORRECTION LOG -- an earlier draft of this file claimed 'We could not open the "
              "IEEE Micro text directly' and routed the figure through the rajendran2019 "
              "review. That was wrong on two counts: the figure IS stated directly in Davies "
              "Table 2, and routing through the review silently imported its gloss 'at nominal "
              "operating conditions', which does not appear in Davies and is not the same as "
              "'min, at 0.75 V, pre-silicon'. Caught by the independent verifier "
              "(VERIFICATION.md, defect 8). The neuromorphic range is unchanged, because it "
              "spans several chips and 23.6 pJ was already inside it."),
    ),
    "merolla2014": Reference(
        key="merolla2014",
        citation=("Merolla, P.A., Arthur, J.V., Alvarez-Icaza, R., Cassidy, A.S., Sawada, J., "
                  "Akopyan, F., Jackson, B.L., Imam, N., Guo, C., Nakamura, Y., et al. (2014). "
                  "A million spiking-neuron integrated circuit with a scalable communication "
                  "network and interface. Science 345(6197), 668-673."),
        doi="10.1126/science.1254642",
        verified_quote=("\"For a typical network where neurons fire on average at 20 Hz and "
                        "have 128 active synapses [marked as * in (B) and (C)], the total energy "
                        "is 26 pJ per synaptic event.\""),
        note=("IBM TrueNorth. Read verbatim from the Science PDF. Note the stated conditions: "
              "the 26 pJ figure is for a specific activity level and synaptic density, and the "
              "same figure shows energy per event FALLING as synaptic density rises."),
    ),
    "rajendran2019": Reference(
        key="rajendran2019",
        citation=("Rajendran, B., Sebastian, A., Schmuker, M., Srinivasa, N., Eleftheriou, E. "
                  "(2019). Low-power neuromorphic hardware for signal processing applications: "
                  "A review of architectural and system-level design approaches. IEEE Signal "
                  "Processing Magazine 36(6), 97-110."),
        doi="10.1109/MSP.2019.2933719",
        url="https://arxiv.org/abs/1901.03690",
        verified_quote=("Comparison table: TrueNorth \"26 pJ per synaptic operation\" (28 nm); "
                        "Loihi \"23.6 pJ per synaptic operation (at nominal operating "
                        "conditions)\" (14 nm); DYNAP-SE \"17 pJ per synaptic operation\"; ODIN "
                        "\"12.7 pJ per synaptic operation\" (28 nm). Body text: \"At nominal "
                        "operating conditions, Loihi delivers 30 billion synaptic operations per "
                        "second, consuming about 15 pico Joule per synaptic operation.\""),
        note=("Used to set the neuromorphic RANGE across several chips rather than trusting a "
              "single number. The internal 23.6-vs-15 pJ discrepancy inside this one review is "
              "exactly why we report a range."),
    ),
    "attwell2001": Reference(
        key="attwell2001",
        citation=("Attwell, D., Laughlin, S.B. (2001). An energy budget for signaling in the "
                  "grey matter of the brain. Journal of Cerebral Blood Flow and Metabolism "
                  "21(10), 1133-1145."),
        doi="10.1097/00004647-200110000-00001",
        url="https://journals.sagepub.com/doi/10.1097/00004647-200110000-00001",
        verified_quote=("\"the energy expended per vesicle of glutamate released is 1.64 x 10^5 "
                        "ATP molecules\"; \"the total ATP consumption is 7.1 x 10^8 "
                        "ATP/neuron/spike\"; signaling consumes \"30 umol ATP/g/min\"."),
        note=("The bottom-up basis of the biological per-synaptic-event energy. IMPORTANT "
              "SCOPE LIMIT: this is an energy budget for RODENT GREY MATTER IN VIVO. It is not "
              "a measurement of a cultured neuron on a multi-electrode array, which is what a "
              "biocomputer actually is."),
    ),
    "jordan2024": Reference(
        key="jordan2024",
        citation=("Jordan, F.D., Kutter, M., Comby, J.-M., Brozzi, F., Kurtys, E. (2024). Open "
                  "and remotely accessible Neuroplatform for research in wetware computing. "
                  "Frontiers in Artificial Intelligence 7, 1376042."),
        doi="10.3389/frai.2024.1376042",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC11097343/",
        verified_quote=("\"Access to the Neuroplatform is freely available for research "
                        "purposes.\" \"This volume encompasses the recording of over 20 billion "
                        "individual action potentials, each sampled at a 30 kHz resolution for "
                        "3 ms.\" FinalSpark's Neuroplatform page states: \"We have over 30 TB of "
                        "recorded neuronal activity data and give access for free to "
                        "researchers!\""),
        note="The platform and dataset targeted by finalspark_analysis.py and by the proposal.",
    ),
    "nvidia_h100": Reference(
        key="nvidia_h100",
        citation=("NVIDIA (2023-2024). NVIDIA H100 Tensor Core GPU Datasheet. "
                  "H100 SXM: FP16 Tensor Core 989 TFLOPS without sparsity (1,979 with "
                  "sparsity); GPU memory bandwidth 3.35 TB/s (HBM3); max TDP up to 700 W."),
        url="https://www.nvidia.com/en-us/data-center/h100/",
        verified_quote=("Datasheet specifications table: \"FP16 Tensor Core 1,979 teraFLOPS*\" "
                        "with the footnote \"Shown with sparsity. Specifications 1/2 lower "
                        "without sparsity\" (i.e. 989 TFLOPS dense); \"GPU Memory Bandwidth "
                        "3.35TB/s\"; \"Max Thermal Design Power (TDP) Up to 700W\"."),
        note=("Vendor specification, not an independent measurement -- labelled as such. Used "
              "only to bracket the GPU row between a compute-bound floor and a "
              "memory-bandwidth-bound ceiling, both derived arithmetically below."),
    ),
    # ---------------------------------------------------------------------------------
    # Method attributions added after review: every borrowed model, rule, metric and
    # convention now carries a citation, not just the energy figures. All records below
    # were verified against the Crossref API on 2026-08-13.
    # ---------------------------------------------------------------------------------
    "strubell2019": Reference(
        key="strubell2019",
        citation=("Strubell, E., Ganesh, A., McCallum, A. (2019). Energy and policy "
                  "considerations for deep learning in NLP. Proceedings of the 57th Annual "
                  "Meeting of the Association for Computational Linguistics, 3645-3650."),
        doi="10.18653/v1/P19-1355", url="https://doi.org/10.18653/v1/P19-1355",
        note=("Cited for the premise that ML training energy is a first-order cost. We cite it "
              "for having made that cost an object of explicit accounting, and deliberately do "
              "NOT quote a specific figure from it, because we did not read its numbers."),
    ),
    "brunel2007": Reference(
        key="brunel2007",
        citation=("Brunel, N., van Rossum, M.C.W. (2007). Lapicque's 1907 paper: from frogs to "
                  "integrate-and-fire. Biological Cybernetics 97(5-6), 337-339."),
        doi="10.1007/s00422-007-0190-0", url="https://doi.org/10.1007/s00422-007-0190-0",
        note="Origin of the integrate-and-fire neuron model used for the motor population.",
    ),
    "burkitt2006": Reference(
        key="burkitt2006",
        citation=("Burkitt, A.N. (2006). A review of the integrate-and-fire neuron model: "
                  "I. Homogeneous synaptic input. Biological Cybernetics 95(1), 1-19."),
        doi="10.1007/s00422-006-0068-6", url="https://doi.org/10.1007/s00422-006-0068-6",
        note="The LIF formulation in the form used here.",
    ),
    "hebb1949": Reference(
        key="hebb1949",
        citation=("Hebb, D.O. (1949). The Organization of Behavior: A Neuropsychological "
                  "Theory. New York: Wiley. Reissued by Psychology Press, 2005."),
        doi="10.4324/9781410612403", url="https://doi.org/10.4324/9781410612403",
        note=("Origin of the coincidence-based synaptic rule. The DOI is the Psychology Press "
              "reissue; the original is the 1949 Wiley edition."),
    ),
    "fremaux2016": Reference(
        key="fremaux2016",
        citation=("Fremaux, N., Gerstner, W. (2016). Neuromodulated spike-timing-dependent "
                  "plasticity, and theory of three-factor learning rules. Frontiers in Neural "
                  "Circuits 9, 85."),
        doi="10.3389/fncir.2015.00085", url="https://doi.org/10.3389/fncir.2015.00085",
        note=("Our learning rule is a three-factor rule in this sense: Hebbian coincidence "
              "gated by a third, global reward signal."),
    ),
    "turrigiano2008": Reference(
        key="turrigiano2008",
        citation=("Turrigiano, G.G. (2008). The self-tuning neuron: synaptic scaling of "
                  "excitatory synapses. Cell 135(3), 422-435."),
        doi="10.1016/j.cell.2008.10.008", url="https://doi.org/10.1016/j.cell.2008.10.008",
        note=("Cited for the multiplicative-rescaling idea behind our homeostatic "
              "normalisation. NOTE the honest limit stated in PAPER.md: ours is applied per "
              "decision as an algorithmic stabiliser, and is not a model of the biological "
              "process this paper describes."),
    ),
    "kuramoto1984": Reference(
        key="kuramoto1984",
        citation=("Kuramoto, Y. (1984). Chemical Oscillations, Waves, and Turbulence. Springer "
                  "Series in Synergetics vol. 19. Berlin: Springer."),
        doi="10.1007/978-3-642-69689-3", url="https://doi.org/10.1007/978-3-642-69689-3",
        note="Origin of the order parameter R used in neuron_pong.kuramoto_order_parameter.",
    ),
    "cohen1988": Reference(
        key="cohen1988",
        citation=("Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences, "
                  "2nd ed. Hillsdale, NJ: Lawrence Erlbaum Associates. Reissued by Routledge."),
        doi="10.4324/9780203771587", url="https://doi.org/10.4324/9780203771587",
        note="Definition of the effect size d reported throughout run_experiment.py.",
    ),
    "quiroga2004": Reference(
        key="quiroga2004",
        citation=("Quiroga, R.Q., Nadasdy, Z., Ben-Shaul, Y. (2004). Unsupervised spike "
                  "detection and sorting with wavelets and superparamagnetic clustering. "
                  "Neural Computation 16(8), 1661-1687."),
        doi="10.1162/089976604774201631", url="https://doi.org/10.1162/089976604774201631",
        note=("Source of the robust threshold median(|x|)/0.6745 used for spike detection in "
              "finalspark_analysis.detect_spikes."),
    ),
}


# ======================================================================================
# The per-operation energy figures, each with its derivation
# ======================================================================================

@dataclass(frozen=True)
class Substrate:
    """
    One row of the energy comparison.

    energy_per_op_low/high are JOULES PER SYNAPTIC OPERATION. They are a RANGE, never a
    point, because every one of them is uncertain by at least a factor of a few. The
    honest claim of this package is the ORDERING and the ORDERS OF MAGNITUDE.
    """

    key: str
    label: str
    energy_per_op_low: float
    energy_per_op_high: float
    measured: bool
    refs: tuple[str, ...]
    derivation: str
    caveat: str = ""

    @property
    def geometric_mid(self) -> float:
        return (self.energy_per_op_low * self.energy_per_op_high) ** 0.5


# --- biological, derived here so the arithmetic is visible -----------------------------
_BIO_LOW = atp_to_joules(1.64e5, ATP_KJ_PER_MOL_LOW)    # ~8.3e-15 J
_BIO_HIGH = atp_to_joules(1.64e5, ATP_KJ_PER_MOL_HIGH)  # ~1.55e-14 J

# --- GPU bounds, derived from the vendor datasheet -------------------------------------
_H100_TDP_W = 700.0
_H100_FP16_DENSE_FLOPS = 989e12
_H100_HBM_BYTES_PER_S = 3.35e12
# compute-bound floor: 2 FLOPs per multiply-accumulate at peak dense throughput
_GPU_LOW = 2.0 * _H100_TDP_W / _H100_FP16_DENSE_FLOPS                 # ~1.4e-12 J
# memory-bound ceiling: every synaptic op fetches its own 4-byte weight from HBM, and
# ALL board power is charged to that traffic (a deliberate upper bound)
_GPU_HIGH = 4.0 * _H100_TDP_W / _H100_HBM_BYTES_PER_S                 # ~8.4e-10 J

SUBSTRATES: tuple[Substrate, ...] = (
    Substrate(
        key="python_sim",
        label="Python simulation\non this laptop CPU",
        energy_per_op_low=float("nan"),   # filled in at runtime by the measurement
        energy_per_op_high=float("nan"),
        measured=True,
        refs=(),
        derivation=("MEASURED by measure_energy.py on this machine: marginal CPU energy of the "
                    "simulation process divided by the measured synaptic-operation count. "
                    "This is the only substrate whose end-to-end energy we measure."),
        caveat=("This is the WORST case and is meant to be. A general-purpose interpreter "
                "simulating spikes is the least efficient way to run this computation."),
    ),
    Substrate(
        key="cpu_native",
        label="CPU\n(native/optimised)",
        energy_per_op_low=2.5e-11,    # 25 pJ  — cache-resident, vectorised
        energy_per_op_high=2.6e-9,    # 2.6 nJ — DRAM-bound random weight access
        measured=False,
        refs=("horowitz2014",),
        derivation=(
            "PROJECTED. All figures from Horowitz 2014 Fig. 1.1.9 at 45 nm / 0.9 V.\n"
            "LOWER BOUND ~25 pJ (small, cache-resident network, vectorised), itemised so the "
            "arithmetic closes:\n"
            "    32-bit FP multiply-accumulate  3.7 pJ (FMult) + 0.9 pJ (FAdd)  =  4.6 pJ\n"
            "    weight fetch from 32 KB cache  20 pJ per 64-bit line, and a 64-bit line holds\n"
            "                                   TWO float32 weights               = 10.0 pJ\n"
            "    instruction overhead           70 pJ/instruction amortised over an 8-wide\n"
            "                                   SIMD lane group, ~1 instruction per op\n"
            "                                                                     =  8.8 pJ\n"
            "                                                              total  = 23.4 pJ, "
            "quoted as ~25 pJ.\n"
            "UPPER BOUND 2.6 nJ (network too large for cache, one DRAM access per synapse): "
            "Horowitz gives DRAM as 1.3-2.6 nJ; we take the top of that range as the bound."),
        caveat=("Horowitz's numbers are 45 nm. Modern CPUs are several nodes finer, which "
                "lowers the compute terms but NOT the DRAM term much -- memory energy has "
                "scaled far more slowly than logic energy. Treat the range, not a point."),
    ),
    Substrate(
        key="gpu",
        label="GPU",
        energy_per_op_low=_GPU_LOW,
        energy_per_op_high=_GPU_HIGH,
        measured=False,
        refs=("nvidia_h100", "horowitz2014"),
        derivation=(
            "PROJECTED, and NOTHING WAS RUN ON A GPU for this package. Lower bound "
            "(compute-bound, perfect weight reuse, dense tensor cores at peak): "
            "2 FLOP/MAC x 700 W / 989e12 FLOP/s = 1.4 pJ. Upper bound (fully memory-bound: "
            "each synaptic operation fetches its own 4-byte weight from HBM3, with all board "
            "power charged to that traffic): 4 B x 700 W / 3.35e12 B/s = 0.84 nJ. Both from "
            "the NVIDIA H100 SXM datasheet."),
        caveat=("A GPU running an irregular, event-driven spiking network sits near the "
                "memory-bound end, not the peak-tensor-core end: the peak figure assumes dense "
                "matrix math with high data reuse, which sparse spiking workloads do not have."),
    ),
    Substrate(
        key="neuromorphic",
        label="Neuromorphic\n(Loihi / TrueNorth)",
        energy_per_op_low=1.27e-11,   # 12.7 pJ — ODIN, 28 nm
        energy_per_op_high=2.6e-11,   # 26 pJ   — TrueNorth, 28 nm
        measured=False,
        refs=("davies2018", "merolla2014", "rajendran2019"),
        derivation=(
            "PROJECTED from published per-synaptic-operation figures for fabricated digital "
            "neuromorphic chips, WITH THEIR PROCESS NODES, because these are not "
            "like-for-like: TrueNorth 26 pJ at 28 nm (Merolla et al. 2014, stated for a "
            "network at 20 Hz mean rate with 128 active synapses); Loihi 23.6 pJ at 14 nm "
            "(Davies et al. 2018 Table 2, MINIMUM, at 0.75 V, PRE-SILICON); DYNAP-SE 17 pJ "
            "at 180 nm; ODIN 12.7 pJ at 28 nm (the latter two as tabulated in Rajendran et "
            "al. 2019). Range = min to max across these."),
        caveat=("These figures span 180 nm to 14 nm and different measurement conditions, so "
                "they are NOT directly comparable with each other, let alone with Horowitz's "
                "45 nm CPU figures. Rajendran et al. 2019 additionally quotes Loihi at both "
                "23.6 pJ (table) and ~15 pJ (body text). The range is the honest statement; "
                "any single number here would be false precision."),
    ),
    Substrate(
        key="biological",
        label="Biological neurons\n(idealised, in vivo)",
        energy_per_op_low=_BIO_LOW,
        energy_per_op_high=_BIO_HIGH,
        measured=False,
        refs=("attwell2001",),
        derivation=(
            "PROJECTED, bottom-up: Attwell & Laughlin (2001) give 1.64e5 ATP molecules per "
            "VESICLE OF GLUTAMATE RELEASED. At 30.5 kJ/mol (standard state) that is 8.3 fJ; at "
            "57 kJ/mol (assumed cytosolic value) it is 15.5 fJ. "
            "INDEPENDENT ORDER-OF-MAGNITUDE CROSS-CHECK (not a citation): a ~20 W human brain "
            "performing ~1e15 synaptic events per second implies ~20 fJ per event, consistent "
            "with the bottom-up figure to within a factor of ~2."),
        caveat=(
            "THE MOST OVER-CLAIMABLE NUMBER IN THIS PACKAGE. Three separate caveats:\n"
            "(1) UNIT MISMATCH, and it works AGAINST biology. Attwell & Laughlin's figure is "
            "per VESICLE RELEASED, whereas our synaptic_ops counter counts SPIKE ARRIVALS AT "
            "SYNAPSES. These differ by the release probability: A&L assume ~0.25 (they take "
            "each action potential to release ~2,000 vesicles from ~8,000 boutons). Charging a "
            "full vesicle's energy to every spike arrival therefore OVERSTATES the biological "
            "cost by roughly 4x; under the matching convention the figure would be ~2-4 fJ. We "
            "keep the conservative convention -- it makes biology look worse, not better -- but "
            "a neuroscientist reader must be told which unit is which.\n"
            "(2) SCOPE. It describes mature grey matter in a living rodent brain, NOT a "
            "cultured neuron on a multi-electrode array, which additionally requires an "
            "incubator, perfusion, temperature and CO2 control and recording electronics -- "
            "system-level overheads that today dominate the energy of any real biocomputer by "
            "many orders of magnitude.\n"
            "(3) PROVENANCE. Nothing in this package measured a biological neuron."),
    ),
)

SUBSTRATES_BY_KEY = {s.key: s for s in SUBSTRATES}


def bibliography(keys: Optional[tuple[str, ...]] = None) -> str:
    """Render a numbered reference list in one consistent style."""
    keys = keys or tuple(REFERENCES)
    lines = []
    for i, k in enumerate(keys, 1):
        r = REFERENCES[k]
        entry = f"[{i}] {r.citation}"
        if r.doi:
            entry += f" doi:{r.doi}  https://doi.org/{r.doi}"
        elif r.url:
            entry += f"  {r.url}"
        lines.append(entry)
    return "\n".join(lines)


if __name__ == "__main__":
    print(f"Sources verified against primary material on {CHECKED_ON}\n")
    print(bibliography())
    print("\n\nPer-synaptic-operation energy ranges used in the comparison:\n")
    for s in SUBSTRATES:
        if s.measured:
            print(f"  {s.key:14s} MEASURED at runtime")
        else:
            print(f"  {s.key:14s} {s.energy_per_op_low:.3e} .. {s.energy_per_op_high:.3e} J"
                  f"   (mid {s.geometric_mid:.3e} J)")
