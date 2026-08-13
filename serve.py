"""
serve.py — watch the network learn in your browser, and read the finished results there too.

    python serve.py                 then open http://127.0.0.1:8000
    python serve.py --port 8080 --seed 3

Two things on one page:

  LIVE      the closed loop from neuron_pong.py running in a background thread — the Pong
            game, a live five-substrate energy panel beside it, the spike raster for the
            current decision window, the learning curve as it accumulates, and the
            sensory->motor weight matrix reorganising itself.

            The energy panel prices the LIVE workload in real time:
                power (W) = (joules per synaptic op) x (synaptic ops per second, measured)
            The per-op figures come from citations.SUBSTRATES, the same single source of
            truth the paper and fig3 use, so this panel cannot drift from the published
            numbers. Four of the five are literature PROJECTIONS -- nothing on this page
            measures a CPU, a GPU, a neuromorphic chip or a neuron.
  RESULTS   the finished, reproducible numbers and figures from outputs/, with the same
            measured-vs-projected labelling used everywhere else in this package.

WHAT THIS IS NOT. The live panel is a VISUALISATION of a single fresh run started when the
server booted. It is not a result: it uses one seed, it has had no time to average, and no
number in the paper comes from it. Every reported figure comes from `python run_all.py`
over 8 fixed seeds. The page says so on its face, so a screenshot of it cannot be mistaken
for evidence.

SECURITY. The server binds to 127.0.0.1 (loopback) only, so it is reachable from this
machine and nowhere else. It serves exactly three JSON endpoints and the PNGs already in
outputs/; it has no upload path, no shell-out, and no write access to anything. Use
--host only if you understand the consequence of exposing it to your network.

Dependencies: Python standard library + numpy. No Flask, no CDN, no internet access — the
page is entirely self-contained so it works offline.
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import socketserver
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np

import citations
from dashboard import LiveLoop
from neuron_pong import DECISION_WINDOW_MS, PongConfig, rolling_mean

OUT = Path("outputs")
STEPS = int(round(DECISION_WINDOW_MS / 1.0))

# ======================================================================================
# The simulation thread
# ======================================================================================

class LiveSim:
    """Runs the closed loop continuously in a background thread, guarded by a lock."""

    def __init__(self, seed: int, max_decisions: int, delay: float):
        self.loop = LiveLoop(seed)
        self.seed = seed
        self.max_decisions = max_decisions
        self.delay = delay
        self.lock = threading.Lock()
        self.paused = False
        # rolling (wall-clock, cumulative-synaptic-op) samples, used to derive the LIVE
        # synaptic-operation rate that every power figure on the page is computed from
        self._samples: list[tuple[float, int]] = []
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.paused or self.loop.n >= self.max_decisions:
                time.sleep(0.05)
                continue
            with self.lock:
                self.loop.step()
                self._samples.append((time.monotonic(), self.loop.source.total_synaptic_ops))
                if len(self._samples) > 400:
                    del self._samples[:200]
            if self.delay:
                time.sleep(self.delay)

    def reset(self, seed: int | None = None) -> None:
        with self.lock:
            self.loop = LiveLoop(self.seed if seed is None else seed)
            self._samples.clear()
            if seed is not None:
                self.seed = seed

    def snapshot(self) -> dict:
        with self.lock:
            lp, env, src = self.loop, self.loop.env, self.loop.source
            cfg = src.cfg
            w = lp.window
            sens = motor = []
            if w is not None and w.sensory_raster is not None:
                yi, ti = np.nonzero(w.sensory_raster)
                sens = [int(a) for a in yi], [int(b) for b in ti]
                ym, tm = np.nonzero(w.motor_raster)
                motor = [int(a) for a in ym], [int(b) for b in tm]

            # live synaptic-operation rate from the rolling samples (>= 0.4 s apart)
            ops_rate = 0.0
            dec_rate = 0.0
            if len(self._samples) >= 2:
                t0, o0 = self._samples[0]
                t1, o1 = self._samples[-1]
                span = t1 - t0
                if span > 0.2:
                    ops_rate = (o1 - o0) / span
                    dec_rate = (len(self._samples) - 1) / span
            total_ops = src.total_synaptic_ops

            hr = lp.rolling_hit_rate()
            tw = rolling_mean(np.asarray(lp.toward, float), 400) if lp.n else np.array([])
            # downsample the curves so the payload stays small regardless of session length
            k = max(1, lp.n // 240)
            idx = list(range(0, lp.n, k))
            curve_x = idx
            curve_hit = [None if not np.isfinite(hr[i]) else round(float(hr[i]), 4) for i in idx]
            curve_trk = [round(float(tw[i]), 4) for i in idx]

            return {
                "n": lp.n,
                "max_decisions": self.max_decisions,
                "seed": self.seed,
                "paused": self.paused,
                "ball": [round(float(env.ball_x), 4), round(float(env.ball_y), 4)],
                "paddle": round(float(env.paddle_y), 4),
                "paddle_h": PongConfig().paddle_height,
                "action": int(lp.last_action),
                "hits": int(sum(lp.hits)),
                "misses": int(sum(lp.misses)),
                "rally": int(env.rally_returns),
                "hit_rate": (None if not len(hr) or not np.isfinite(hr[-1])
                             else round(float(hr[-1]), 4)),
                "tracking": (round(float(tw[-1]), 4) if len(tw) else None),
                "selectivity": round(float(src.weight_selectivity()), 4),
                "sens": sens, "motor": motor, "steps": STEPS,
                "n_sensory": cfg.n_sensory, "n_motor": cfg.n_motor,
                "n_sens_per_pop": cfg.n_sensory_per_pop,
                "n_motor_per_pop": cfg.n_motor_per_pop,
                "W": [round(float(x), 3) for x in src.W.T.ravel()],
                "w_max": round(float(cfg.w_init * 2.2), 3),
                "curve": {"x": curve_x, "hit": curve_hit, "track": curve_trk},
                "ops_last": int(w.synaptic_ops) if w is not None else 0,
                "dec_rate": round(dec_rate, 2),
                "energy": energy_block(ops_rate, total_ops),
            }


#: Fixed overhead assumed for a cultured biological computer -- incubator, perfusion,
#: CO2 and temperature control, and the recording/stimulation electronics. This is OUR
#: assumption for illustration, not a figure from any cited source, and the page says so.
LIFE_SUPPORT_W = 10.0


def _sim_measured_j_per_op() -> tuple[float, float] | None:
    """The measured/estimated joules per synaptic op for this machine, from outputs/."""
    try:
        e = json.loads((OUT / "results_energy.json").read_text())["measured"]["simulation_energy"]
        return float(e["joules_per_op_low"]), float(e["joules_per_op_high"])
    except (OSError, ValueError, KeyError):
        return None


def energy_block(ops_rate: float, ops_total: int) -> dict:
    """
    Price the LIVE workload on every substrate, in real time.

        power (W)  = (joules per synaptic operation) x (synaptic operations per second)
        energy (J) = (joules per synaptic operation) x (operations so far this session)

    The per-operation figures come from citations.SUBSTRATES -- the same single source of
    truth the paper and fig3 use -- so this panel cannot drift away from the published
    numbers. FOUR of the five are literature projections: nothing here measures a CPU, a
    GPU, a neuromorphic chip or a neuron. The fifth (this Python simulation) has a measured
    workload and, on a machine without an energy counter, an ESTIMATED energy.
    """
    rows = []
    sim = _sim_measured_j_per_op()
    for sub in citations.SUBSTRATES:
        if sub.measured:
            if sim is None:
                continue
            lo, hi = sim
            status = "measured workload · estimated energy"
        else:
            lo, hi = sub.energy_per_op_low, sub.energy_per_op_high
            status = "projected from published per-op figures"
        rows.append({
            "key": sub.key,
            "label": sub.label.replace("\n", " "),
            "measured": sub.measured,
            "status": status,
            "j_per_op": [lo, hi],
            "power_w": [lo * ops_rate, hi * ops_rate],
            "energy_j": [lo * ops_total, hi * ops_total],
        })

    bio = citations.SUBSTRATES_BY_KEY["biological"]
    bio_mid_p = (bio.energy_per_op_low * bio.energy_per_op_high) ** 0.5 * ops_rate
    return {
        "rows": rows,
        "ops_rate": ops_rate,
        "ops_total": ops_total,
        "life_support_w": LIFE_SUPPORT_W,
        # the honest kicker: how far the fixed life-support cost dwarfs the substrate
        "life_support_ratio": (LIFE_SUPPORT_W / bio_mid_p) if bio_mid_p > 0 else None,
    }


# ======================================================================================
# Saved results
# ======================================================================================

def _finite(obj):
    """Replace NaN/Infinity with None. Python's json emits them happily; the browser's
    JSON.parse rejects them outright, which would blank the whole results panel."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def load_results() -> dict:
    """Read the reproducible results from outputs/, tolerating any of them being absent."""
    def rd(name):
        p = OUT / name
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    L, E, F = rd("results_learning.json"), rd("results_energy.json"), rd("results_findings.json")
    I = rd("results_isolation_test.json")
    out: dict = {"have_learning": L is not None, "have_energy": E is not None,
                 "have_findings": F is not None}

    def ms(xs):
        a = np.asarray(xs, float)
        return [round(float(np.nanmean(a)), 4), round(float(np.nanstd(a, ddof=1)), 4)]

    if L:
        c = L["conditions"]
        out["conditions"] = {
            k: {"early": ms(v["early_hit_rate_first150"]), "final": ms(v["final_hit_rate"]),
                "track": ms(v["final_tracking"]), "rally": ms(v["rally_final"]),
                "sel": ms(v["final_selectivity"])}
            for k, v in c.items()}
        b = L.get("chance_baseline_random_agent")
        if b:
            out["chance"] = {"final": [round(b["hit_rate_mean"], 4), round(b["hit_rate_std"], 4)],
                             "track": [round(b["tracking_mean"], 4), round(b["tracking_std"], 4)],
                             "rally": [round(b["rally_length_mean"], 3), 0]}
        # select by SHAPE, not by key prefix: the stats dict also holds
        # "<condition>__improvement__<metric>" entries, which have no "gap" field.
        out["stats"] = {k: {"gap": round(v["gap"], 4), "d": round(v["cohens_d"], 2),
                            "p": v["p_value"]}
                        for k, v in L["stats"].items() if "gap" in v}
        out["leakage"] = L.get("leakage_audit", {})
        out["seeds"] = L["config"]["seeds"]
        out["n_decisions"] = L["config"]["n_decisions"]
    if F:
        out["findings"] = {
            k: {m: ms(F[k][m]) for m in ("chi", "kuramoto", "motor_rate_hz", "weight_selectivity")}
            for k in ("naive", "trained")}
        out["chi_floor"] = round(F["chi_asynchronous_floor"], 4)
    if E:
        out["ops"] = [round(E["measured"]["ops_per_decision_mean"]),
                      round(E["measured"]["ops_per_decision_std"])]
        out["ops_by_condition"] = {k: round(v) for k, v in
                                   E["measured"].get("ops_per_decision_by_condition", {}).items()}
        out["energy_counter"] = E["measured"]["energy_counter"]["method"]
        out["substrates"] = [
            {"key": s["key"], "label": s["label"], "measured": s["measured"],
             "lo": s["energy_per_decision_low"], "hi": s["energy_per_decision_high"]}
            for s in E["substrates"]]
        out["overlaps"] = E.get("overlapping_pairs", [])
    if I:
        out["isolation"] = {"worst_drift": round(I["worst_drift_fraction"] * 100, 1),
                            "strict_pass": I["strict_pass"],
                            "material": I["material_to_conclusions"],
                            "levels": [[l["n_burners"], round(l["cpu_seconds_per_op"] * 1e9, 2)]
                                       for l in I["levels"]]}
    out["figures"] = [f.name for f in sorted(OUT.glob("*.png"))]
    return _finite(out)


# ======================================================================================
# HTTP
# ======================================================================================

def make_handler(sim: LiveSim, page: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # quiet; the console shows the sim, not requests
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            # allow_nan=False makes a stray non-finite value fail loudly here rather than
            # silently producing JSON the browser cannot parse
            self._send(json.dumps(_finite(obj), allow_nan=False).encode(),
                       "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(page.encode(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(sim.snapshot())
            if path == "/api/results":
                return self._json(load_results())
            if path.startswith("/outputs/"):
                name = Path(path).name
                f = OUT / name
                # serve only PNGs that actually live in outputs/ -- no traversal
                if f.suffix == ".png" and f.parent.resolve() == OUT.resolve() and f.exists():
                    return self._send(f.read_bytes(), "image/png")
                return self._send(b"not found", "text/plain", 404)
            return self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/api/pause":
                sim.paused = not sim.paused
                return self._json({"paused": sim.paused})
            if path == "/api/reset":
                length = int(self.headers.get("Content-Length") or 0)
                seed = None
                if length:
                    try:
                        seed = int(json.loads(self.rfile.read(length)).get("seed"))
                    except (ValueError, TypeError):
                        seed = None
                sim.reset(seed)
                return self._json({"ok": True, "seed": sim.seed})
            return self._send(b"not found", "text/plain", 404)

    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neuron-Pong — live</title>
<style>
 :root{
  --surface:#fcfcfb; --panel:#ffffff; --ink:#0b0b0b; --soft:#52514e; --muted:#8a8983;
  --grid:#e3e2de; --learn:#2a78d6; --ctl1:#eb6834; --ctl2:#1baf7a; --real:#4a3aa7;
 }
 @media (prefers-color-scheme:dark){:root{
  --surface:#1a1a19; --panel:#232322; --ink:#ffffff; --soft:#c3c2b7; --muted:#8a8983;
  --grid:#383835; --learn:#3987e5; --ctl1:#d95926; --ctl2:#199e70; --real:#9085e9;}}
 *{box-sizing:border-box}
 body{margin:0;background:var(--surface);color:var(--ink);
      font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
 .wrap{max-width:1240px;margin:0 auto;padding:24px 20px 60px}
 h1{font-size:22px;margin:0 0 4px} h2{font-size:15px;margin:28px 0 10px;letter-spacing:.01em}
 .sub{color:var(--soft);font-size:13px;margin:0 0 18px}
 .banner{border:1px solid #d9a441;background:#fdf6e7;color:#7a5209;border-radius:8px;
         padding:10px 13px;font-size:12.5px;margin:0 0 20px}
 @media (prefers-color-scheme:dark){.banner{background:#2e2818;border-color:#8a6a1f;color:#e8c471}}
 .grid{display:grid;gap:14px;grid-template-columns:repeat(2,1fr)}
 @media (max-width:900px){.grid{grid-template-columns:1fr}}
 .card{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:13px 14px}
 .card h3{margin:0 0 9px;font-size:12.5px;font-weight:700;letter-spacing:.02em;color:var(--soft);
          text-transform:uppercase}
 canvas{width:100%;display:block;border-radius:5px}
 .stats{display:flex;flex-wrap:wrap;gap:14px;margin:10px 0 0}
 .stat{min-width:74px} .stat b{display:block;font-size:19px;font-variant-numeric:tabular-nums}
 .stat span{font-size:11px;color:var(--muted)}
 button{font:inherit;font-size:13px;padding:6px 13px;border:1px solid var(--grid);
        border-radius:7px;background:var(--panel);color:var(--ink);cursor:pointer}
 button:hover{border-color:var(--soft)}
 table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
 th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--grid)}
 th{color:var(--soft);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.02em}
 td.n{text-align:right} tr.hi td{font-weight:700}
 .tag{display:inline-block;font-size:10.5px;font-weight:700;padding:2px 7px;border-radius:20px}
 .tag.m{background:#e7f5ee;color:#0f5c3f} .tag.p{background:#fdf1e3;color:#8a4a05}
 @media (prefers-color-scheme:dark){.tag.m{background:#15352a;color:#63c79c}
   .tag.p{background:#3a2a15;color:#e0a24d}}
 figure{margin:16px 0} figure img{width:100%;border:1px solid var(--grid);border-radius:8px}
 figcaption{font-size:11.5px;color:var(--soft);margin-top:6px}
 .foot{color:var(--muted);font-size:12px;margin-top:34px;border-top:1px solid var(--grid);
       padding-top:14px}
 code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
 table.mini th,table.mini td{padding:3px 7px;font-size:12px}
 table.mini td.n{font-variant-numeric:tabular-nums}
 .swatch{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;
         vertical-align:middle}
 .note{font-size:11.5px;color:var(--soft);margin:9px 0 0;line-height:1.45}
</style></head><body><div class="wrap">

<h1>Neuron-Pong</h1>
<p class="sub">A spiking network learning Pong in a closed loop — live, plus the reproducible results.</p>

<div class="banner"><b>The live panel is a visualisation, not a result.</b> It is one fresh run on
one seed, started when this server booted, with no averaging. Nothing in the paper comes from it.
Every reported number below comes from <code>python run_all.py</code> over 8 fixed seeds.</div>

<h2>Live simulation <span id="lnum" style="color:var(--muted);font-weight:400"></span></h2>
<div class="grid">
  <div class="card"><h3>Pong</h3><canvas id="game" width="620" height="300"></canvas>
    <div class="stats">
      <div class="stat"><b id="s_hr">—</b><span>rolling hit rate</span></div>
      <div class="stat"><b id="s_tr">—</b><span>tracking</span></div>
      <div class="stat"><b id="s_h">0</b><span>hits</span></div>
      <div class="stat"><b id="s_m">0</b><span>misses</span></div>
      <div class="stat"><b id="s_sel">—</b><span>selectivity</span></div>
    </div>
    <div style="margin-top:11px;display:flex;gap:8px">
      <button id="pause">Pause</button><button id="reset">Restart</button>
      <button id="newseed">New seed</button>
    </div>
  </div>
  <div class="card"><h3>Live energy — this workload, priced on five substrates</h3>
    <div style="font-size:12px;color:var(--soft);margin:-2px 0 8px">
      <b id="e_dec">—</b> decisions/s &nbsp;·&nbsp; <b id="e_ops">—</b> synaptic ops/s
      &nbsp;·&nbsp; <b id="e_tot">—</b> ops this session
    </div>
    <canvas id="epow" width="620" height="212"></canvas>
    <table class="mini" id="etab"></table>
    <p class="note" id="enote"></p>
  </div>
  <div class="card"><h3>Spikes in the current decision window</h3>
    <canvas id="raster" width="620" height="300"></canvas></div>
  <div class="card"><h3>Learning so far</h3><canvas id="curve" width="620" height="260"></canvas></div>
  <div class="card"><h3>Sensory → motor weights (this is what learns)</h3>
    <canvas id="wmat" width="620" height="260"></canvas></div>
</div>

<h2>Reproducible results</h2>
<div id="results"></div>

<div class="foot">
  Served from <code>127.0.0.1</code> only. The live loop runs the same engine as
  <code>run_all.py</code>; the figures below are the files in <code>outputs/</code>.
  The energy comparison prices <b>one measured workload</b> against <b>four literature
  projections</b> — it does not show that this simulation saves energy, it shows the
  simulation is the worst of the five.
</div>
</div>
<script>
const $=id=>document.getElementById(id);
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function fit(c){const r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;
  if(c.width!==Math.round(r.width*d)){c.width=Math.round(r.width*d);c.height=Math.round(c.clientHeight*d);}
  const x=c.getContext('2d');x.setTransform(d,0,0,d,0,0);return [x,r.width,c.clientHeight];}

function drawGame(s){const [x,W,H]=fit($('game'));x.clearRect(0,0,W,H);
  x.fillStyle=css('--panel');x.fillRect(0,0,W,H);
  x.strokeStyle=css('--grid');x.strokeRect(.5,.5,W-1,H-1);
  const ph=s.paddle_h*H, py=s.paddle*H;
  x.fillStyle=css('--learn');x.fillRect(6,py-ph/2,7,ph);
  x.beginPath();x.arc(s.ball[0]*(W-24)+14,s.ball[1]*H,6,0,7);x.fillStyle=css('--ink');x.fill();
  x.fillStyle=css('--muted');x.font='11px ui-monospace,monospace';
  x.fillText('rally '+s.rally+'   action '+(s.action>0?'UP':'DOWN'),10,H-10);}

function drawRaster(s){const [x,W,H]=fit($('raster'));x.clearRect(0,0,W,H);
  x.fillStyle=css('--panel');x.fillRect(0,0,W,H);
  const N=s.n_sensory+s.n_motor, sx=W/s.steps, sy=H/N;
  if(s.sens.length){x.fillStyle=css('--muted');
    for(let i=0;i<s.sens[0].length;i++)x.fillRect(s.sens[1][i]*sx,s.sens[0][i]*sy,Math.max(sx,1),Math.max(sy-.5,1));}
  if(s.motor.length){x.fillStyle=css('--learn');
    for(let i=0;i<s.motor[0].length;i++)x.fillRect(s.motor[1][i]*sx,(s.motor[0][i]+s.n_sensory)*sy,Math.max(sx,1),Math.max(sy-.5,1));}
  x.strokeStyle=css('--grid');x.beginPath();
  x.moveTo(0,s.n_sensory*sy);x.lineTo(W,s.n_sensory*sy);
  x.moveTo(0,(s.n_sensory+s.n_motor_per_pop)*sy);x.lineTo(W,(s.n_sensory+s.n_motor_per_pop)*sy);x.stroke();
  x.fillStyle=css('--muted');x.font='10px ui-monospace,monospace';
  x.fillText('sensory',5,s.n_sensory*sy*0.5);
  x.fillText('motor UP',5,(s.n_sensory+s.n_motor_per_pop*0.5)*sy);
  x.fillText('motor DOWN',5,(s.n_sensory+s.n_motor_per_pop*1.5)*sy);}

function drawCurve(s){const [x,W,H]=fit($('curve'));x.clearRect(0,0,W,H);
  x.fillStyle=css('--panel');x.fillRect(0,0,W,H);
  const P=34, w=W-P-10, h=H-26;
  x.strokeStyle=css('--grid');x.beginPath();
  for(let v=0;v<=1.001;v+=.25){const y=12+h*(1-v);x.moveTo(P,y);x.lineTo(W-10,y);}
  x.stroke();
  x.fillStyle=css('--muted');x.font='10px ui-monospace,monospace';
  for(let v=0;v<=1.001;v+=.25)x.fillText(v.toFixed(2),4,12+h*(1-v)+3);
  x.setLineDash([3,3]);x.strokeStyle=css('--muted');x.beginPath();
  x.moveTo(P,12+h*.5);x.lineTo(W-10,12+h*.5);x.stroke();x.setLineDash([]);
  const n=s.curve.x.length; if(!n)return;
  const mx=Math.max(s.max_decisions,1);
  const line=(arr,col)=>{x.strokeStyle=col;x.lineWidth=1.8;x.beginPath();let started=false;
    for(let i=0;i<n;i++){const v=arr[i]; if(v===null){started=false;continue;}
      const px=P+w*(s.curve.x[i]/mx), py=12+h*(1-v);
      if(!started){x.moveTo(px,py);started=true;}else x.lineTo(px,py);} x.stroke();};
  line(s.curve.track,css('--ctl1')); line(s.curve.hit,css('--learn'));
  x.font='11px sans-serif';x.fillStyle=css('--learn');x.fillText('hit rate',P+6,22);
  x.fillStyle=css('--ctl1');x.fillText('tracking',P+62,22);}

function drawW(s){const [x,W,H]=fit($('wmat'));x.clearRect(0,0,W,H);
  const n=s.n_motor, m=s.n_sensory, cw=W/m, ch=H/n;
  for(let r=0;r<n;r++)for(let c=0;c<m;c++){
    const v=Math.min(s.W[r*m+c]/s.w_max,1);
    const t=Math.round(255-v*190);
    x.fillStyle='rgb('+t+','+Math.round(255-v*120)+',255)';
    x.fillRect(c*cw,H-(r+1)*ch,Math.ceil(cw),Math.ceil(ch));}
  x.strokeStyle=css('--panel');x.lineWidth=2;x.beginPath();
  x.moveTo(m/2*cw,0);x.lineTo(m/2*cw,H);x.moveTo(0,H-n/2*ch);x.lineTo(W,H-n/2*ch);x.stroke();
  x.fillStyle=css('--soft');x.font='10px ui-monospace,monospace';
  x.fillText("sensory 'above' →",4,H-6); x.fillText("← 'below'",W-64,H-6);}

const ERAMP=['#86b6ef','#5598e7','#2a78d6','#1c5cab','#104281'];
const SIfmt=(v,u)=>{if(!(v>0))return '—';
  const p=[['T',1e12],['G',1e9],['M',1e6],['k',1e3],['',1],['m',1e-3],['µ',1e-6],['n',1e-9],
           ['p',1e-12],['f',1e-15],['a',1e-18]];
  for(const [sym,sc] of p) if(v>=sc) return (v/sc).toPrecision(3)+' '+sym+u;
  return v.toExponential(2)+' '+u;};

let etabBuilt=false;
function drawEnergy(s){
  const e=s.energy; if(!e||!e.rows||!e.rows.length) return;
  $('e_dec').textContent=s.dec_rate.toFixed(1);
  $('e_ops').textContent=SIfmt(e.ops_rate,'').trim();
  $('e_tot').textContent=e.ops_total.toLocaleString();

  // one extra, visually distinct bar: the fixed life-support cost a real cultured
  // biocomputer would also pay. It is OUR assumption, and is labelled as one.
  const rows=e.rows.concat([{key:'life',label:'…plus life support for a real dish',
    power_w:[e.life_support_w,e.life_support_w],assumed:true}]);

  const [x,W,H]=fit($('epow')); x.clearRect(0,0,W,H);
  const L=Math.min(190,W*0.34), R=14, T=8, B=20, lo=-11, hi=2;
  const px=v=>L+(W-L-R)*((Math.log10(Math.max(v,1e-30))-lo)/(hi-lo));
  x.strokeStyle=css('--grid'); x.lineWidth=1; x.fillStyle=css('--muted');
  x.font='9.5px ui-monospace,monospace'; x.textAlign='center';
  for(let d=lo;d<=hi;d+=2){const gx=px(Math.pow(10,d));
    x.beginPath();x.moveTo(gx,T);x.lineTo(gx,H-B);x.stroke();
    x.fillText('1e'+d,gx,H-7);}
  x.textAlign='left';
  const bh=(H-T-B)/rows.length;
  rows.forEach((r,i)=>{
    const y=T+i*bh, h=Math.max(bh-7,5);
    const a=px(r.power_w[0]), b=px(r.power_w[1]);
    x.fillStyle=r.assumed?css('--ctl1'):ERAMP[Math.min(i,ERAMP.length-1)];
    if(r.assumed){x.globalAlpha=.45;x.fillRect(a-3,y,6,h);x.globalAlpha=1;}
    else x.fillRect(a,y,Math.max(b-a,2.5),h);
    x.fillStyle=css('--soft'); x.font='10.5px sans-serif'; x.textAlign='right';
    const lab=r.label.length>30?r.label.slice(0,29)+'…':r.label;
    x.fillText(lab,L-8,y+h*0.5+3.5); x.textAlign='left';});
  x.textAlign='center'; x.fillStyle=css('--muted'); x.font='10px sans-serif';
  x.fillText('power now (watts, log scale)',(L+W)/2,H-7); x.textAlign='left';

  if(!etabBuilt){
    let h='<tr><th>Substrate</th><th class="n">Power now</th><th class="n">Energy this session</th><th></th></tr>';
    e.rows.forEach((r,i)=>{h+='<tr><td><span class="swatch" style="background:'+ERAMP[Math.min(i,4)]+
      '"></span>'+r.label+'</td><td class="n" id="ep_'+r.key+'">—</td><td class="n" id="ee_'+r.key+
      '">—</td><td>'+(r.measured?'<span class="tag m">measured workload · est. energy</span>':
      '<span class="tag p">projected</span>')+'</td></tr>';});
    $('etab').innerHTML=h; etabBuilt=true;
    $('enote').innerHTML='Power = (joules per synaptic operation) × (synaptic operations per '+
      'second, measured live). <b>Four of the five per-operation figures are published '+
      'projections</b> — nothing here measures a CPU, GPU, neuromorphic chip or a neuron; they '+
      'are read from citations.py, the same source the paper uses. The fifth is this simulation, '+
      'whose workload is measured and whose energy is estimated.<br><br>'+
      '<b>The orange marker is the honest catch.</b> A cultured biocomputer also needs an '+
      'incubator, perfusion and electronics — assumed here at '+e.life_support_w+' W, which is '+
      '<b>'+(e.life_support_ratio?e.life_support_ratio.toExponential(1):'—')+'×</b> the '+
      'biological substrate draw at this rate. That fixed overhead, not the per-synapse energy, '+
      'is why biology does not win as a <i>system</i> today.';
  }
  e.rows.forEach(r=>{
    const p=$('ep_'+r.key), en=$('ee_'+r.key); if(!p) return;
    p.textContent=SIfmt(r.power_w[0],'W')+' – '+SIfmt(r.power_w[1],'W');
    en.textContent=SIfmt(r.energy_j[0],'J')+' – '+SIfmt(r.energy_j[1],'J');});
}

async function tick(){
  try{const s=await (await fetch('/api/state')).json();
    $('lnum').textContent='· decision '+s.n+' / '+s.max_decisions+' · seed '+s.seed+(s.paused?' · paused':'');
    $('s_hr').textContent=s.hit_rate===null?'—':s.hit_rate.toFixed(2);
    $('s_tr').textContent=s.tracking===null?'—':s.tracking.toFixed(2);
    $('s_h').textContent=s.hits; $('s_m').textContent=s.misses;
    $('s_sel').textContent=(s.selectivity>=0?'+':'')+s.selectivity.toFixed(3);
    $('pause').textContent=s.paused?'Resume':'Pause';
    drawGame(s);drawRaster(s);drawCurve(s);drawW(s);drawEnergy(s);
  }catch(e){}
  setTimeout(tick,130);}

$('pause').onclick=()=>fetch('/api/pause',{method:'POST'});
$('reset').onclick=()=>{etabBuilt=false;fetch('/api/reset',{method:'POST',body:'{}'});};
$('newseed').onclick=()=>{etabBuilt=false;fetch('/api/reset',{method:'POST',
  body:JSON.stringify({seed:Math.floor(Math.random()*9000)+100})});};

const pm=(a,d=3)=>a[0].toFixed(d)+' ± '+a[1].toFixed(d);
const J=v=>{const u=[['J',1],['mJ',1e-3],['µJ',1e-6],['nJ',1e-9],['pJ',1e-12],['fJ',1e-15]];
  for(const [n,s] of u) if(v>=s) return (v/s).toPrecision(3)+' '+n; return v.toExponential(2)+' J';};

async function results(){
  const r=await (await fetch('/api/results')).json(); const el=$('results'); let h='';
  const NAME={learning:'Learning (plastic network)',no_plasticity:'Control 1 — plasticity OFF',
              surrogate_spikes:'Control 2 — random (rate-matched) spikes'};
  if(r.conditions){
    h+='<div class="card"><h3>Learning vs both ablation controls — mean ± s.d. over '+
       r.seeds.length+' fixed seeds, '+r.n_decisions+' decisions</h3><table><tr><th>Condition</th>'+
       '<th class="n">Hit rate, first 150</th><th class="n">Hit rate, final 1000</th>'+
       '<th class="n">Tracking</th><th class="n">Rally length</th></tr>';
    for(const k of ['learning','no_plasticity','surrogate_spikes']){const c=r.conditions[k];
      h+='<tr'+(k==='learning'?' class="hi"':'')+'><td>'+NAME[k]+'</td><td class="n">'+pm(c.early)+
         '</td><td class="n">'+pm(c.final)+'</td><td class="n">'+pm(c.track)+
         '</td><td class="n">'+pm(c.rally,2)+'</td></tr>';}
    if(r.chance) h+='<tr style="color:var(--soft)"><td><i>Chance — coin-flipping agent, measured</i></td>'+
      '<td class="n">—</td><td class="n"><i>'+pm(r.chance.final)+'</i></td><td class="n"><i>'+
      pm(r.chance.track)+'</i></td><td class="n"><i>'+r.chance.rally[0].toFixed(2)+'</i></td></tr>';
    h+='</table>';
    if(r.stats){h+='<p style="font-size:12.5px;color:var(--soft);margin:10px 0 0">';
      for(const k in r.stats){const s=r.stats[k];
        h+='<code>'+k.replace(/__/g,' · ')+'</code> gap '+(s.gap>=0?'+':'')+s.gap.toFixed(3)+
           ', d = '+s.d+', p = '+s.p.toExponential(2)+'<br>';}
      h+='</p>';}
    if(r.leakage){h+='<p style="font-size:12.5px;color:var(--soft);margin:8px 0 0"><b>Leakage audit:</b> ';
      for(const k in r.leakage){const L=r.leakage[k];
        h+=k+' '+L.actions_disagreeing_with_spike_counts+'/'+L.decisions+' mismatches, corr '+
           L.corr_sign_error_vs_spike_margin.toFixed(3)+'; ';}
      h+='</p>';}
    h+='</div>';}
  if(r.findings){const f=r.findings;
    h+='<div class="card" style="margin-top:14px"><h3>Naive vs trained activity</h3><table>'+
      '<tr><th>Measure</th><th class="n">Naive</th><th class="n">Trained</th></tr>'+
      '<tr><td>Golomb–Rinzel χ</td><td class="n">'+pm(f.naive.chi)+'</td><td class="n">'+pm(f.trained.chi)+'</td></tr>'+
      '<tr><td>Kuramoto R</td><td class="n">'+pm(f.naive.kuramoto)+'</td><td class="n">'+pm(f.trained.kuramoto)+'</td></tr>'+
      '<tr><td>Mean motor firing rate (Hz)</td><td class="n">'+pm(f.naive.motor_rate_hz,2)+'</td><td class="n">'+pm(f.trained.motor_rate_hz,2)+'</td></tr>'+
      '<tr><td>Weight selectivity</td><td class="n">'+pm(f.naive.weight_selectivity)+'</td><td class="n">'+pm(f.trained.weight_selectivity)+'</td></tr>'+
      '</table><p style="font-size:12px;color:var(--soft);margin:8px 0 0">Synchrony rises while '+
      'firing rate does not — the change is structural, not an amplitude effect. χ floor for '+
      'independent neurons = '+r.chi_floor+'.</p></div>';}
  if(r.substrates){
    h+='<div class="card" style="margin-top:14px"><h3>Energy per decision — 1 measured workload, 4 literature projections</h3>'+
       '<p style="font-size:12.5px;color:var(--soft);margin:0 0 8px">Measured workload: <b>'+
       r.ops[0].toLocaleString()+' ± '+r.ops[1]+'</b> synaptic operations per decision.'+
       (r.energy_counter==='cpu_time'?' Energy path: <b>no hardware counter on this machine</b> — CPU-time × assumed power, an estimate.':'')+'</p>'+
       '<table><tr><th>Substrate</th><th class="n">Energy per decision</th><th>Status</th></tr>';
    for(const s of r.substrates)
      h+='<tr><td>'+s.label+'</td><td class="n">'+J(s.lo)+' – '+J(s.hi)+'</td><td>'+
         (s.measured?'<span class="tag m">workload measured · energy estimated</span>':'<span class="tag p">projected</span>')+'</td></tr>';
    h+='</table>';
    if(r.overlaps&&r.overlaps.length)
      h+='<p style="font-size:12.5px;color:var(--soft);margin:9px 0 0"><b>Not resolved by this analysis:</b> '+
         r.overlaps.map(p=>p.join(' / ')).join(', ')+' — those ranges overlap, so their ordering is not claimed.</p>';
    h+='</div>';}
  if(r.isolation){const i=r.isolation;
    h+='<div class="card" style="margin-top:14px"><h3>§4a measurement-isolation test</h3>'+
       '<p style="font-size:12.5px;margin:0">Worst drift under CPU contention <b>'+i.worst_drift+'%</b> '+
       'against a 25% tolerance declared in advance → <b>'+(i.strict_pass?'PASS':'STRICT FAIL')+'</b>. '+
       (i.material?'This DOES affect the conclusions.':'Immaterial to the conclusions — the drift is far smaller than the gap to the nearest substrate — but the measured energy is soft, and the drift is folded into the reported uncertainty.')+
       '</p><p style="font-size:12px;color:var(--soft);margin:8px 0 0">'+
       i.levels.map(l=>l[0]+' burners: '+l[1]+' ns/op').join(' · ')+'</p></div>';}
  for(const f of (r.figures||[]))
    h+='<figure><img src="/outputs/'+f+'" alt="'+f+'"><figcaption>outputs/'+f+'</figcaption></figure>';
  el.innerHTML=h;}

tick(); results();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="default 127.0.0.1 (this machine only). Change only deliberately.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--decisions", type=int, default=6000)
    ap.add_argument("--delay", type=float, default=0.012,
                    help="seconds between decisions; raise to slow the live view down")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    sim = LiveSim(args.seed, args.decisions, args.delay)
    sim.start()

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port),
                                         make_handler(sim, PAGE)) as httpd:
        url = f"http://{args.host}:{args.port}"
        print("=" * 70)
        print("  Neuron-Pong live dashboard")
        print("=" * 70)
        print(f"  open   {url}")
        print(f"  bound  {args.host} — reachable from this machine only"
              if args.host == "127.0.0.1" else
              f"  bound  {args.host} — WARNING: reachable from your network")
        print(f"  live   seed {args.seed}, up to {args.decisions} decisions")
        print(f"  results read from {OUT}/ "
              f"({'present' if (OUT / 'results_learning.json').exists() else 'MISSING — run python run_all.py'})")
        print("\n  The live panel is a visualisation, not a result. Ctrl-C to stop.\n")
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
