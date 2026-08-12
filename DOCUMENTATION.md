# DOCUMENTATION.md — Lab notebook for the Neuron-Pong build

A timestamped, incrementally-written record of this build, written as it happened.
Times are UTC. Raw stdout/stderr for every command is in `logs/`.

---

## 0 · Provenance

**Mission as received.** The operator supplied `MISSION — Neuron-Pong + Energy Case (Build Brief
for Claude Code).md` in an otherwise empty folder and instructed: *"Read the md file that is given
to you in the folder and start working. Follow the md file completely, and I really want to see
some good results and some honest results."*

**How it was interpreted.** The brief asks for two things that must not be confused: (1) a working
closed-loop demonstration that a network of simulated spiking neurons *learns* Pong, proven by
ablation controls; and (2) an energy comparison across five substrates that is explicitly a
*literature-based projection* for four of them and a *measurement* for only one (this Python
simulation). Everything else in the package (README, PAPER, VERIFICATION, this file) exists to make
those two claims checkable by a stranger. Where the brief was ambiguous, the more conservative and
more honest reading was taken, and the choice recorded here.

**Builder.** Claude Code, model `claude-opus-5[1m]` (Opus 5, 1M context). The brief requests the
`fable` model at maximum reasoning effort; `fable` was not the active model in this session, so the
most capable model available (Opus 5) was used, as the brief permits. *Deviation logged.*

### Environment (captured 2026-08-12T22:44:37Z, before any code was written)

| Item | Value |
| --- | --- |
| Machine | Apple M4, 10 cores (10 physical), 16 GB RAM |
| Architecture | `arm64` |
| OS | macOS 26.5.2 (build 25F84) |
| Python | 3.13.5 (`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`) |
| numpy | 2.4.3 (pre-installed) |
| scipy | 1.17.1 (pre-installed; **not used** — core code is numpy-only) |
| psutil | 7.2.2 (pre-installed; optional dep, used for CPU-time measurement) |
| matplotlib | 3.11.1 (**installed by this run**, see log below) |
| pyRAPL | not installed, and **not installable usefully** — RAPL is Intel/Linux only |
| h5py | not installed at start (optional dep for the FinalSpark module) |
| git | 2.50.1 (Apple Git-155) |

**Immediate consequence of the machine, recorded up front so it cannot look like an excuse later:**
this is an Apple-silicon Mac. Intel RAPL energy counters (`pyRAPL`, `powercap`) **do not exist on
this hardware**, and `os.sched_setaffinity` is **not implemented on macOS**. Both are required by
§4a of the brief on Linux/Intel. The code therefore implements the RAPL path *and* the documented
fallback (process CPU-time × a stated CPU-power assumption), selects automatically, and labels
every measured energy number with which path produced it. This is a hardware limitation of the
operator's laptop, not a shortcut — see §4a of the README for the full statement.

### Repository layout decision (deviation, logged)

The brief's tree names the repository root `neuron-pong/`. The operator opened Claude Code directly
in `/Users/dhroovjoshi/Desktop/Neuronstien`, which already contained only the mission file. The
repository was therefore initialised **in place** at that folder rather than in a nested
`neuron-pong/` subdirectory, so that `git clone <repo> && python run_all.py` works with no extra
`cd`. All filenames inside the tree match the brief exactly.

---

## 1 · Chronological log

### 2026-08-12T22:44:37Z — Environment capture

```
$ date -u; python3 --version; sysctl -n machdep.cpu.brand_string; sw_vers; uname -m
```
Output as tabulated above. Duration < 1 s.

### 2026-08-12T22:45Z — Dependency check and matplotlib install

```
$ python3 -m pip install matplotlib
Successfully installed contourpy-1.3.3 cycler-0.12.1 kiwisolver-1.5.0 matplotlib-3.11.1
  pyparsing-3.3.2
```
`numpy`, `scipy`, `psutil` were already present. `pyRAPL` was deliberately **not** installed: it
reads Intel RAPL MSRs through Linux `powercap` and is inert on Apple silicon. `h5py` install was
deferred to the FinalSpark module (§4b), which must work whether or not it is present.

### 2026-08-12T22:46Z — Repository initialised

```
$ git init -q && mkdir -p outputs logs data
```
Branch strategy per brief §6 (two-hat / sandbox method): all building happens on a `sandbox`
branch. Nothing is promoted to `main` until an **independent verifier subagent with a clean
context**, instructed to disprove the results, has run. The verification narrative is in §3 of this
file; the structured verdicts are in `VERIFICATION.md`.
