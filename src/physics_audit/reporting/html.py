"""HTML report writer."""

from __future__ import annotations

import html
from pathlib import Path

from physics_audit.results import AuditReport


def write_html(report: AuditReport, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checks = "\n".join(_check_card(check) for check in report.checks)
    figures = "\n".join(
        f"<figure><img src='figures/{html.escape(path.name)}' alt='{html.escape(path.stem)}'>"
        f"<figcaption>{html.escape(path.stem)}</figcaption></figure>"
        for path in sorted((output_dir / "figures").glob("*.png"))
    )
    path = output_dir / "report.html"
    path.write_text(
        f"""<!doctype html>
<meta charset="utf-8">
<title>PhysicsAudit - {html.escape(report.run_name)}</title>
<style>
body {{
  color: #202124;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.45;
  margin: 0;
  background: #f6f7f9;
}}
main {{ max-width: 1040px; margin: 0 auto; padding: 32px 24px 48px; }}
h1 {{ font-size: 28px; margin: 0 0 8px; }}
h2 {{ font-size: 18px; margin: 28px 0 12px; }}
.summary {{ color: #5f6368; margin-bottom: 24px; }}
.status {{ font-weight: 700; }}
.check {{
  background: #fff;
  border: 1px solid #dadce0;
  border-left-width: 6px;
  border-radius: 8px;
  margin: 10px 0;
  padding: 12px 14px;
}}
.pass {{ border-left-color: #188038; }}
.warn {{ border-left-color: #f9ab00; }}
.fail, .error {{ border-left-color: #d93025; }}
.skip {{ border-left-color: #9aa0a6; }}
.check h3 {{ font-size: 15px; margin: 0 0 6px; }}
.check p {{ margin: 0 0 8px; }}
code {{ background: #f1f3f4; border-radius: 4px; padding: 1px 4px; }}
.metrics {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.metric {{ background: #f1f3f4; border-radius: 4px; padding: 3px 6px; font-size: 13px; }}
.figures {{
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
}}
figure {{
  background: #fff;
  border: 1px solid #dadce0;
  border-radius: 8px;
  margin: 0;
  padding: 12px;
}}
img {{ max-width: 100%; height: auto; }}
figcaption {{ color: #5f6368; font-size: 13px; margin-top: 6px; }}
</style>
<main>
  <h1>PhysicsAudit - {html.escape(report.run_name)}</h1>
  <div class="summary">Preset: {html.escape(report.preset)} · Overall result:
    <span class="status">{html.escape(report.status.upper())}</span>
  </div>
  <h2>Checks</h2>
  {checks}
  <h2>Figures</h2>
  <div class="figures">{figures or "<p>No figures generated.</p>"}</div>
</main>
"""
    )
    return path


def _check_card(check) -> str:
    metrics = "".join(
        f"<span class='metric'><code>{html.escape(str(key))}</code>: "
        f"{html.escape(str(value))}</span>"
        for key, value in check.metrics.items()
    )
    metrics_html = f"<div class='metrics'>{metrics}</div>" if metrics else ""
    remediation = (
        f"<p><strong>Remediation:</strong> {html.escape(check.remediation)}</p>"
        if check.remediation
        else ""
    )
    return (
        f"<section class='check {html.escape(check.status)}'>"
        f"<h3>{html.escape(check.status.upper())} - {html.escape(check.title)}</h3>"
        f"<p>{html.escape(check.summary)}</p>"
        f"{metrics_html}{remediation}</section>"
    )
