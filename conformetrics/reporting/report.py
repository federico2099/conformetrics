"""Self-contained HTML report (plots embedded as base64 PNGs).

No Jinja or other templating dependency: the report is small enough to be
built with plain string formatting.
"""
from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Union

import numpy as np

from conformetrics.comparator import ComparisonResult
from conformetrics.visualization.plots import (
    plot_energy_ladder,
    plot_population_bars,
    plot_rmsd_heatmap,
    plot_cumulative_population,
)


def _fig_to_data_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_json_report(result: ComparisonResult, path: Union[str, Path]) -> Path:
    """Dump every numerical result as a single JSON file."""
    path = Path(path)
    result.save_json(path)
    return path


def build_html_report(result: ComparisonResult, path: Union[str, Path]) -> Path:
    """Render a self-contained HTML report with embedded PNG plots."""
    import matplotlib.pyplot as plt

    path = Path(path)

    fig1, _ = plot_energy_ladder(result)
    img_ladder = _fig_to_data_uri(fig1)
    plt.close(fig1)

    fig2, _ = plot_population_bars(result)
    img_pops = _fig_to_data_uri(fig2)
    plt.close(fig2)

    fig3, _ = plot_rmsd_heatmap(result)
    img_heatmap = _fig_to_data_uri(fig3)
    plt.close(fig3)

    fig4, _ = plot_cumulative_population(result)
    img_cum = _fig_to_data_uri(fig4)
    plt.close(fig4)

    # Build matched-pairs table
    rows_html = []
    crest_e = result.crest.relative_energies("kcal/mol")
    rdkit_e = result.rdkit.relative_energies("kcal/mol")
    for (i, j, r) in result.primary_match.pairs:
        rows_html.append(
            f"<tr><td>{i}</td><td>{j}</td><td>{r:.3f}</td>"
            f"<td>{crest_e[i]:.3f}</td><td>{rdkit_e[j]:.3f}</td>"
            f"<td>{rdkit_e[j] - crest_e[i]:+.3f}</td></tr>"
        )
    matched_table = "\n".join(rows_html) or "<tr><td colspan='6'>none</td></tr>"

    # Unmatched table
    um_a = result.primary_match.unmatched_a
    um_b = result.primary_match.unmatched_b

    matchings_summary = []
    for name, m in result.matches.items():
        rmsds = m.matched_rmsds()
        matchings_summary.append(
            f"<tr><td>{name}</td>"
            f"<td>{m.n_matched}</td>"
            f"<td>{len(m.unmatched_a)}</td>"
            f"<td>{len(m.unmatched_b)}</td>"
            f"<td>{(np.mean(rmsds) if rmsds.size else float('nan')):.3f}</td>"
            f"<td>{(np.max(rmsds)  if rmsds.size else float('nan')):.3f}</td></tr>"
        )
    matchings_table = "\n".join(matchings_summary)

    html = _HTML_TEMPLATE.format(
        title="conformetrics report",
        timestamp=datetime.now().isoformat(timespec="seconds"),
        formula=result.crest.formula,
        n_crest=len(result.crest),
        n_rdkit=len(result.rdkit),
        temperature=result.temperature,
        threshold=result.rmsd_threshold,
        recovery=100 * result.recovery_rate(),
        n_matched=result.primary_match.n_matched,
        n_unmatched_crest=len(um_a),
        n_unmatched_rdkit=len(um_b),
        primary_method=result.primary_match.method,
        mae=result.energy_stats.mae,
        rmse=result.energy_stats.rmse,
        max_err=result.energy_stats.max_error,
        pearson=result.energy_stats.pearson_r,
        spearman=result.energy_stats.spearman_r,
        img_ladder=img_ladder,
        img_pops=img_pops,
        img_heatmap=img_heatmap,
        img_cum=img_cum,
        matched_table=matched_table,
        matchings_table=matchings_table,
        json_blob=json.dumps(
            {k: v for k, v in result.to_dict().items() if k != "rmsd_matrix"},
            indent=2,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        ),
    )
    path.write_text(html)
    return path


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
          max-width: 1100px; margin: 2em auto; padding: 0 1em; color: #222; }}
  h1 {{ border-bottom: 2px solid #444; padding-bottom: 0.2em; }}
  h2 {{ margin-top: 2em; color: #225; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
  .panel {{ background: #f7f7f9; padding: 12px 16px; border-radius: 6px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.92em; }}
  th, td {{ border: 1px solid #ddd; padding: 5px 8px; text-align: right; }}
  th {{ background: #eef; }}
  td:first-child, th:first-child {{ text-align: left; }}
  img {{ max-width: 100%; border: 1px solid #ccc; border-radius: 4px; }}
  details {{ margin-top: 1em; }}
  summary {{ cursor: pointer; font-weight: bold; }}
  pre {{ background: #fafafa; padding: 8px; overflow-x: auto;
         border: 1px solid #ddd; max-height: 400px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px;
            background: #225; color: white; font-size: 0.8em; }}
</style>
</head>
<body>
<h1>conformetrics report</h1>
<p><span class="badge">{formula}</span> generated {timestamp}</p>

<h2>Run summary</h2>
<div class="grid">
  <div class="panel">
    <p><b>CREST conformers:</b> {n_crest}</p>
    <p><b>RDKit conformers:</b> {n_rdkit}</p>
    <p><b>Temperature:</b> {temperature} K</p>
    <p><b>RMSD threshold:</b> {threshold} A</p>
  </div>
  <div class="panel">
    <p><b>Primary matching:</b> {primary_method}</p>
    <p><b>Matched pairs:</b> {n_matched}</p>
    <p><b>Unmatched CREST:</b> {n_unmatched_crest}</p>
    <p><b>Unmatched RDKit:</b> {n_unmatched_rdkit}</p>
    <p><b>Recovery rate:</b> {recovery:.1f}%</p>
  </div>
</div>

<h2>Energy comparison (kcal/mol, matched pairs)</h2>
<div class="panel">
  <p>MAE = {mae:.3f}, RMSE = {rmse:.3f}, max error = {max_err:.3f}</p>
  <p>Pearson r = {pearson:+.3f}, Spearman r = {spearman:+.3f}</p>
</div>

<h2>Plots</h2>
<div class="grid">
  <div><img src="{img_ladder}"  alt="energy ladder"></div>
  <div><img src="{img_pops}"    alt="populations"></div>
  <div><img src="{img_heatmap}" alt="rmsd heatmap"></div>
  <div><img src="{img_cum}"     alt="cumulative population"></div>
</div>

<h2>Matching strategies (overview)</h2>
<table>
  <tr><th>method</th><th>matched</th><th>unmatched CREST</th><th>unmatched RDKit</th>
      <th>mean RMSD / A</th><th>max RMSD / A</th></tr>
  {matchings_table}
</table>

<h2>Matched conformer pairs ({primary_method} strategy)</h2>
<table>
  <tr><th>CREST i</th><th>RDKit j</th><th>RMSD / A</th>
      <th>dE_CREST</th><th>dE_RDKit</th><th>dE diff</th></tr>
  {matched_table}
</table>

<details>
<summary>Raw JSON</summary>
<pre>{json_blob}</pre>
</details>
</body>
</html>
"""
