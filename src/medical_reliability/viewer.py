"""Offline, self-contained HTML reliability research viewer (`rel view`).

Renders aggregate tables, provenance, explicit limitations, and interactive case/failure
inspection across completed ``rel run`` directories (synthetic, image, selective, monitor,
release, ood) without external network assets. Research software only; never clinical.
"""
import csv
import html
import json
from pathlib import Path

MAX_CASES_PER_RUN = 250


def _read_csv_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if limit is not None and i >= limit:
                break
            rows.append(dict(row))
    return rows


def _is_failure_case(row: dict) -> bool:
    if "verdict" in row:
        return str(row.get("verdict", "")).lower() != "pass"
    if "alert" in row:
        return str(row.get("alert", "")).lower() == "true"
    if "label" in row and "probability" in row and row["label"] != "" and row["probability"] != "":
        try:
            pred = 1 if float(row["probability"]) >= 0.5 else 0
            return pred != int(row["label"])
        except ValueError:
            return False
    return False


def load_run_bundle(run_dir: Path, *, max_cases: int = MAX_CASES_PER_RUN) -> dict:
    run_dir = Path(run_dir)
    manifest_path = run_dir / "run.json"
    metrics_path = run_dir / "metrics.csv"
    cases_path = run_dir / "cases.csv"
    if not manifest_path.exists() or not metrics_path.exists():
        raise ValueError(f"run directory missing run.json or metrics.csv: {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("clinical_validation") is True:
        raise ValueError("viewer does not accept clinical_validation=True artifacts")
    metrics = _read_csv_rows(metrics_path)
    cases = _read_csv_rows(cases_path, limit=max_cases) if cases_path.exists() else []
    for c in cases:
        c["_is_failure"] = _is_failure_case(c)
    return {
        "name": run_dir.name,
        "experiment": manifest.get("config", {}).get("experiment", run_dir.name),
        "status": manifest.get("status", "unknown"),
        "git_commit": manifest.get("git_commit"),
        "config_sha256": manifest.get("config_sha256"),
        "python": manifest.get("python"),
        "duration_seconds": manifest.get("duration_seconds"),
        "limitations": manifest.get("limitations", []),
        "metric_rows": manifest.get("metric_rows", len(metrics)),
        "case_rows_total": manifest.get("case_rows", len(cases)),
        "case_rows_loaded": len(cases),
        "metrics": metrics,
        "cases": cases,
    }


def _safe_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=True).replace("</", "<\\/")


def build_viewer_html(bundles: list[dict], *, title: str = "Medical AI Reliability — Research Viewer") -> str:
    if not bundles:
        raise ValueError("at least one run bundle is required")
    payload = _safe_json(bundles)
    escaped_title = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>
  :root {{
    --bg: #f7f8fa; --card: #ffffff; --ink: #1a202c; --muted: #556070;
    --border: #d9e0e8; --warn-bg: #fff8e6; --warn-border: #d97706; --bad-bg: #fef2f2;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 1.25rem 1.5rem; }}
  header h1 {{ margin: 0 0 0.3rem; font-size: 1.25rem; }}
  header p {{ margin: 0; font-size: 0.9rem; color: #cbd5e1; }}
  main {{ max-width: 1200px; margin: 1.25rem auto; padding: 0 1rem 2rem; }}
  .banner {{ background: var(--warn-bg); border-left: 4px solid var(--warn-border); padding: 0.85rem 1rem; border-radius: 4px; margin-bottom: 1rem; font-size: 0.9rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1rem; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; margin-bottom: 0.75rem; }}
  label {{ font-size: 0.85rem; color: var(--muted); display: flex; align-items: center; gap: 0.35rem; }}
  select, input[type="checkbox"] {{ font-size: 0.85rem; padding: 0.25rem 0.45rem; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.5rem; font-size: 0.82rem; color: var(--muted); margin-bottom: 0.75rem; }}
  .meta-grid strong {{ color: var(--ink); }}
  ul.limits {{ margin: 0.35rem 0 0; padding-left: 1.2rem; font-size: 0.85rem; color: var(--muted); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ text-align: left; padding: 0.4rem 0.55rem; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ background: #f1f5f9; font-weight: 600; position: sticky; top: 0; }}
  tr.fail-row {{ background: var(--bad-bg); }}
  .badge {{ display: inline-block; padding: 0.1rem 0.45rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
</style>
</head>
<body>
<header>
  <h1>{escaped_title}</h1>
  <p>Offline research comparison of calibration, selective prediction, OOD detection, drift monitoring, and release gates.</p>
</header>
<main>
  <div class="banner">
    <strong>Research software only — not clinical safety certification or deployment approval.</strong>
    Metrics shown here come from synthetic or local research benchmarks and do not imply clinical validity.
  </div>

  <div class="card">
    <div class="controls">
      <label>Run: <select id="runSelect"></select></label>
      <label>Condition / Scenario: <select id="condSelect"></select></label>
      <label>Method / Detector / Monitor: <select id="methSelect"></select></label>
      <label><input type="checkbox" id="failOnly"> Show failure / alert / misclassified rows only</label>
    </div>
    <div id="provenance" class="meta-grid"></div>
    <details open>
      <summary style="font-size:0.88rem;font-weight:600;cursor:pointer;">Recorded limitations &amp; uncertainty caveats</summary>
      <ul id="limits" class="limits"></ul>
    </details>
  </div>

  <div class="card">
    <h2 style="margin:0 0 0.5rem;font-size:1rem;">Aggregate metrics (reported separately)</h2>
    <div class="table-wrap"><table id="metricsTable"></table></div>
  </div>

  <div class="card">
    <h2 style="margin:0 0 0.5rem;font-size:1rem;">Case / window / check inspector <span id="caseCount" style="font-weight:400;color:var(--muted);font-size:0.85rem;"></span></h2>
    <div class="table-wrap"><table id="casesTable"></table></div>
  </div>
</main>
<script>
const BUNDLES = {payload};
const COND_KEYS = ["shift", "corruption", "scenario", "ood_condition", "candidate", "slice"];
const METH_KEYS = ["method", "model", "monitor", "detector", "uncertainty_score"];
const runSel = document.getElementById("runSelect");
const condSel = document.getElementById("condSelect");
const methSel = document.getElementById("methSelect");
const failOnly = document.getElementById("failOnly");

function pickKey(rows, keys) {{
  if (!rows.length) return null;
  return keys.find(k => rows[0][k] !== undefined) || null;
}}

function fillSelect(el, values) {{
  el.innerHTML = "";
  const all = document.createElement("option");
  all.value = "__all__"; all.textContent = "All";
  el.appendChild(all);
  values.forEach(v => {{ const o = document.createElement("option"); o.value = v; o.textContent = v; el.appendChild(o); }});
}}

function fmt(v) {{
  if (v === null || v === undefined || v === "") return "—";
  const n = Number(v);
  if (!Number.isNaN(n) && String(v).trim() !== "" && typeof v !== "boolean") {{
    return Number.isInteger(n) ? String(n) : n.toFixed(4);
  }}
  return String(v);
}}

function renderBadge(col, val) {{
  const s = String(val).toLowerCase();
  if (col === "verdict" || col === "actual_verdict") {{
    const cls = s === "pass" ? "badge-pass" : (s === "fail" ? "badge-fail" : "badge-warn");
    return `<span class="badge ${{cls}}">${{val}}</span>`;
  }}
  if (col === "alert") {{
    return `<span class="badge ${{s === "true" ? "badge-fail" : "badge-pass"}}">${{s === "true" ? "ALERT" : "ok"}}</span>`;
  }}
  return null;
}}

function renderTable(tableEl, rows, isCases) {{
  tableEl.innerHTML = "";
  if (!rows.length) {{ tableEl.innerHTML = "<tr><td>No matching rows.</td></tr>"; return; }}
  const cols = Object.keys(rows[0]).filter(k => !k.startsWith("_"));
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  cols.forEach(c => {{ const th = document.createElement("th"); th.textContent = c; hr.appendChild(th); }});
  thead.appendChild(hr);
  tableEl.appendChild(thead);
  const tbody = document.createElement("tbody");
  rows.forEach(r => {{
    const tr = document.createElement("tr");
    if (isCases && r._is_failure) tr.className = "fail-row";
    cols.forEach(c => {{
      const td = document.createElement("td");
      const badge = renderBadge(c, r[c]);
      if (badge) td.innerHTML = badge; else td.textContent = fmt(r[c]);
      tr.appendChild(td);
    }});
    tbody.appendChild(tr);
  }});
  tableEl.appendChild(tbody);
}}

let activeCondKey = null, activeMethKey = null;
function render() {{
  const b = BUNDLES[Number(runSel.value)];
  document.getElementById("provenance").innerHTML = [
    `<div><strong>Experiment:</strong> ${{b.experiment}}</div>`,
    `<div><strong>Status:</strong> ${{b.status}}</div>`,
    `<div><strong>Git commit:</strong> ${{(b.git_commit || "unknown").slice(0, 10)}}</div>`,
    `<div><strong>Config SHA256:</strong> ${{(b.config_sha256 || "unknown").slice(0, 12)}}</div>`,
    `<div><strong>Cases loaded:</strong> ${{b.case_rows_loaded}} / ${{b.case_rows_total}}</div>`,
  ].join("");
  const ul = document.getElementById("limits");
  ul.innerHTML = "";
  (b.limitations || []).forEach(l => {{ const li = document.createElement("li"); li.textContent = l; ul.appendChild(li); }});

  const match = r =>
    (condSel.value === "__all__" || !activeCondKey || r[activeCondKey] === condSel.value) &&
    (methSel.value === "__all__" || !activeMethKey || r[activeMethKey] === methSel.value);

  renderTable(document.getElementById("metricsTable"), b.metrics.filter(match), false);
  const filteredCases = b.cases.filter(r => match(r) && (!failOnly.checked || r._is_failure));
  document.getElementById("caseCount").textContent = `(${{filteredCases.length}} shown)`;
  renderTable(document.getElementById("casesTable"), filteredCases, true);
}}

function selectRun() {{
  const b = BUNDLES[Number(runSel.value)];
  activeCondKey = pickKey(b.metrics, COND_KEYS);
  activeMethKey = pickKey(b.metrics, METH_KEYS);
  fillSelect(condSel, activeCondKey ? [...new Set(b.metrics.map(r => r[activeCondKey]).filter(Boolean))] : []);
  fillSelect(methSel, activeMethKey ? [...new Set(b.metrics.map(r => r[activeMethKey]).filter(Boolean))] : []);
  render();
}}

BUNDLES.forEach((b, i) => {{
  const o = document.createElement("option");
  o.value = String(i); o.textContent = `${{b.name}} (${{b.experiment}})`;
  runSel.appendChild(o);
}});
runSel.addEventListener("change", selectRun);
[condSel, methSel, failOnly].forEach(el => el.addEventListener("change", render));
selectRun();
</script>
</body>
</html>
"""


def render_viewer(run_dirs: list[Path], output_html: Path, *, title: str = "Medical AI Reliability — Research Viewer") -> Path:
    output_html = Path(output_html)
    if output_html.exists():
        raise FileExistsError(f"refusing to overwrite existing viewer file: {output_html}")
    bundles = [load_run_bundle(Path(d)) for d in run_dirs]
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(build_viewer_html(bundles, title=title), encoding="utf-8")
    return output_html
