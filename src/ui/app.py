"""Self-contained Starlette API and interactive Canvas dashboard for bond pricing & elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from src.domain.enums import (
    AmortizationType,
    BondType,
    DayCountConvention,
    ElasticityModelType,
    Frequency,
)
from src.domain.exceptions import BondPricingError
from src.domain.models import ElasticityDemandSpec, TermSheet
from src.engine.elasticity import analyze_price_elasticity
from src.engine.greeks import compute_risk_metrics
from src.engine.pricer import price_from_yield
from src.cli import build_sample_market, run_evaluation_pipeline


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Yubi Fixed-Income Pricing & Elasticity Workstation</title>
<style>
  :root { --bg:#0b1020; --card:#131a31; --border:#243055; --text:#eef2ff; --muted:#94a3b8; --accent:#38bdf8; --ok:#34d399; }
  * { box-sizing:border-box; font-family:Inter,system-ui,-apple-system,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:20px; }
  header { display:flex; justify-content:space-between; align-items:center; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:12px; }
  h1 { font-size:20px; margin:0; }
  .badge { background:#1e293b; color:var(--accent); padding:4px 10px; border-radius:999px; font-size:12px; border:1px solid var(--border); }
  .grid { display:grid; grid-template-columns:360px 1fr; gap:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  label { display:block; font-size:12px; color:var(--muted); margin-top:10px; margin-bottom:4px; }
  input, select, button { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:#0f1629; color:var(--text); font-size:13px; }
  button { margin-top:14px; background:linear-gradient(135deg,#0284c7,#2563eb); border:none; font-weight:600; cursor:pointer; }
  button:hover { opacity:0.92; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:16px; }
  .kpi { background:#0f1629; border:1px solid var(--border); border-radius:10px; padding:12px; }
  .kpi .lbl { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .kpi .val { font-size:19px; font-weight:700; margin-top:4px; color:var(--ok); }
  .charts { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:16px; }
  canvas { width:100%; height:220px; background:#0f1629; border-radius:10px; border:1px solid var(--border); }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--border); }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; }
  .scroll { max-height:220px; overflow:auto; }
</style>
</head>
<body>
<header>
  <h1>Yubi High-Precision Bond Pricing &amp; Price Elasticity Workstation</h1>
  <span class="badge">Deterministic Decimal + SIMD Engine</span>
</header>
<div class="grid">
  <div class="card">
    <h3 style="margin-top:0">Term Sheet &amp; Demand Controls</h3>
    <label>Coupon Rate (%)</label>
    <input id="coupon" type="number" step="0.05" value="7.50" />
    <label>Yield-to-Maturity (%)</label>
    <input id="ytm" type="number" step="0.05" value="7.25" />
    <label>Maturity Date</label>
    <input id="maturity" type="date" value="2034-06-15" />
    <label>Day-Count Convention</label>
    <select id="daycount">
      <option value="ACT/ACT_ICMA">ACT/ACT_ICMA</option>
      <option value="ACT/365F">ACT/365F</option>
      <option value="ACT/360">ACT/360</option>
      <option value="ACT/ACT_ISDA">ACT/ACT_ISDA</option>
      <option value="30/360_US">30/360_US</option>
      <option value="30E/360">30E/360</option>
      <option value="30E/360_ISDA">30E/360_ISDA</option>
    </select>
    <label>Coupon Frequency</label>
    <select id="freq">
      <option value="2">Semi-Annual (2)</option>
      <option value="1">Annual (1)</option>
      <option value="4">Quarterly (4)</option>
      <option value="12">Monthly (12)</option>
    </select>
    <label>Structure</label>
    <select id="amort">
      <option value="NONE">Bullet</option>
      <option value="LINEAR">Linear Amortizing</option>
      <option value="ANNUITY">Level Annuity</option>
    </select>
    <label>Price Elasticity of Demand (&epsilon; &le; 0)</label>
    <input id="elasticity" type="number" step="0.2" value="-4.8" />
    <label>Target Issuance Supply (M)</label>
    <input id="supply" type="number" step="10" value="500" />
    <button onclick="evaluateBond()">Price &amp; Solve Market Clearing</button>
  </div>

  <div>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Clean Price (%)</div><div class="val" id="k-clean">-</div></div>
      <div class="kpi"><div class="lbl">Dirty Price (%)</div><div class="val" id="k-dirty">-</div></div>
      <div class="kpi"><div class="lbl">Mod Duration / DV01</div><div class="val" id="k-dur">-</div></div>
      <div class="kpi"><div class="lbl">Clearing Price / YTM</div><div class="val" id="k-clear">-</div></div>
    </div>
    <div class="charts">
      <div class="card"><h4 style="margin:0 0 8px 0">Price-Demand Elasticity Frontier</h4><canvas id="c-demand" width="420" height="220"></canvas></div>
      <div class="card"><h4 style="margin:0 0 8px 0">Scheduled Cash Flows</h4><canvas id="c-cfs" width="420" height="220"></canvas></div>
    </div>
    <div class="card">
      <h4 style="margin:0 0 8px 0">Cash-Flow Schedule</h4>
      <div class="scroll">
        <table>
          <thead><tr><th>#</th><th>Payment Date</th><th>DCF</th><th>Rate</th><th>Coupon</th><th>Principal</th><th>Total</th></tr></thead>
          <tbody id="cf-body"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
function drawLineChart(canvasId, xs, ys, xLabel, yLabel, color, markerX) {
  const c = document.getElementById(canvasId), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const pad = 34, w = c.width - 2*pad, h = c.height - 2*pad;
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys)*0.95, maxY = Math.max(...ys)*1.05;
  ctx.strokeStyle = '#334155'; ctx.beginPath(); ctx.moveTo(pad, pad); ctx.lineTo(pad, c.height-pad); ctx.lineTo(c.width-pad, c.height-pad); ctx.stroke();
  ctx.strokeStyle = color; ctx.lineWidth = 2.2; ctx.beginPath();
  xs.forEach((x, i) => {
    const px = pad + ((x - minX) / Math.max(maxX - minX, 1e-9)) * w;
    const py = (c.height - pad) - ((ys[i] - minY) / Math.max(maxY - minY, 1e-9)) * h;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();
  if (markerX !== undefined) {
    const mx = pad + ((markerX - minX) / Math.max(maxX - minX, 1e-9)) * w;
    ctx.strokeStyle = '#34d399'; ctx.setLineDash([4,4]); ctx.beginPath(); ctx.moveTo(mx, pad); ctx.lineTo(mx, c.height-pad); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
  ctx.fillText(xLabel, c.width/2 - 20, c.height - 8);
  ctx.fillText(yLabel, 6, 16);
}

function drawBars(canvasId, cfs) {
  const c = document.getElementById(canvasId), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const pad = 28, w = c.width - 2*pad, h = c.height - 2*pad;
  const totals = cfs.map(x => Number(x.total_amount));
  const maxT = Math.max(...totals, 1);
  const bw = Math.max(4, (w / Math.max(cfs.length, 1)) - 2);
  cfs.forEach((cf, i) => {
    const bh = (Number(cf.total_amount) / maxT) * h;
    const x = pad + i * (w / cfs.length);
    const y = (c.height - pad) - bh;
    ctx.fillStyle = Number(cf.principal_amount) > 0 ? '#38bdf8' : '#818cf8';
    ctx.fillRect(x, y, bw, bh);
  });
}

async function evaluateBond() {
  const payload = {
    coupon_rate: Number(document.getElementById('coupon').value) / 100,
    ytm: Number(document.getElementById('ytm').value) / 100,
    maturity_date: document.getElementById('maturity').value,
    day_count: document.getElementById('daycount').value,
    frequency: Number(document.getElementById('freq').value),
    amortization_type: document.getElementById('amort').value,
    price_elasticity: Number(document.getElementById('elasticity').value),
    supply_millions: Number(document.getElementById('supply').value)
  };
  const r1 = await fetch('/api/price', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const p = await r1.json();
  const r2 = await fetch('/api/elasticity', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const e = await r2.json();

  document.getElementById('k-clean').textContent = p.clean_price_pct.toFixed(4) + '%';
  document.getElementById('k-dirty').textContent = p.dirty_price_pct.toFixed(4) + '%';
  document.getElementById('k-dur').textContent = p.risk.modified_duration.toFixed(2) + 'y / ' + p.risk.dv01_per_100.toFixed(4);
  document.getElementById('k-clear').textContent = e.clearing_price_pct.toFixed(2) + '% @ ' + (e.clearing_ytm*100).toFixed(2) + '%';

  drawLineChart('c-demand', e.frontier.map(pt => pt.price_pct), e.frontier.map(pt => pt.demand_notional/1e6), 'Price (%)', 'Demand (M)', '#38bdf8', e.clearing_price_pct);
  drawBars('c-cfs', p.cash_flows);

  const tbody = document.getElementById('cf-body');
  tbody.innerHTML = p.cash_flows.map(cf => `<tr><td>${cf.period_index}</td><td>${cf.payment_date}</td><td>${Number(cf.day_count_fraction).toFixed(4)}</td><td>${(Number(cf.coupon_rate)*100).toFixed(2)}%</td><td>${Number(cf.coupon_amount).toFixed(2)}</td><td>${Number(cf.principal_amount).toFixed(2)}</td><td>${Number(cf.total_amount).toFixed(2)}</td></tr>`).join('');
}
evaluateBond();
</script>
</body>
</html>
"""


def _sheet_from_payload(data: dict[str, Any]) -> TermSheet:
    amort = AmortizationType(data.get("amortization_type", "NONE"))
    bond_type = BondType.AMORTIZING if amort != AmortizationType.NONE else BondType.FIXED_BULLET
    return TermSheet(
        bond_id=data.get("bond_id", "UI-BOND-01"),
        currency="INR",
        bond_type=bond_type,
        amortization_type=amort,
        face_value=Decimal(str(data.get("face_value", "1000.00"))),
        issue_date=date.fromisoformat(data.get("issue_date", "2024-06-15")),
        maturity_date=date.fromisoformat(data.get("maturity_date", "2034-06-15")),
        coupon_rate=Decimal(str(data.get("coupon_rate", 0.075))),
        frequency=Frequency(int(data.get("frequency", 2))),
        day_count=DayCountConvention(data.get("day_count", "ACT/ACT_ICMA")),
    )


async def index(_request: Request) -> HTMLResponse:
    return HTMLResponse(_DASHBOARD_HTML)


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "engine": "yubi-bond-pricer"})


async def api_sample_report(_request: Request) -> JSONResponse:
    return JSONResponse(run_evaluation_pipeline())


async def api_price(request: Request) -> JSONResponse:
    try:
        data = await request.json()
        sheet = _sheet_from_payload(data)
        settle = date.fromisoformat(data.get("settlement_date", "2026-06-15"))
        ytm = float(data.get("ytm", 0.0725))
        res = price_from_yield(sheet, settle, ytm=ytm, high_precision_decimal=True)
        curve, _ = build_sample_market(settle)
        risk = compute_risk_metrics(sheet, settle, ytm=ytm, curve=curve, cash_flows=res.cash_flows)
        res_with_risk = res.model_copy(update={"risk": risk})
        return JSONResponse(res_with_risk.model_dump(mode="json"))
    except (BondPricingError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_elasticity(request: Request) -> JSONResponse:
    try:
        data = await request.json()
        sheet = _sheet_from_payload(data)
        settle = date.fromisoformat(data.get("settlement_date", "2026-06-15"))
        supply = float(data.get("supply_millions", 500.0)) * 1_000_000.0
        spec = ElasticityDemandSpec(
            model_type=ElasticityModelType(data.get("model_type", "LOG_LINEAR")),
            target_supply_notional=supply,
            reference_price_pct=100.0,
            reference_demand_notional=supply * 1.24,
            price_elasticity=float(data.get("price_elasticity", -4.8)),
            min_price_pct=90.0,
            max_price_pct=110.0,
        )
        res = analyze_price_elasticity(sheet, settle, spec, grid_points=25)
        return JSONResponse(res.model_dump(mode="json"))
    except (BondPricingError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/sample-report", api_sample_report, methods=["GET"]),
        Route("/api/price", api_price, methods=["POST"]),
        Route("/api/elasticity", api_elasticity, methods=["POST"]),
    ]
)
