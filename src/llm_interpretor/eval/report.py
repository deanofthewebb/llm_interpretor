from __future__ import annotations
from pathlib import Path
from typing import List, Dict
from jinja2 import Template
from ..utils.io import save_json

_HTML = """
<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Interpretability Report</title>
<style>
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 40px; }
h1, h2 { margin-bottom: 0.3rem; } .card { border: 1px solid #ddd; padding: 12px; margin: 12px 0; border-radius: 8px; }
pre { background: #fafafa; padding: 8px; }
small { color: #666; }
</style></head>
<body>
<h1>LLM Interpretability Report</h1>
<p><small>Artifacts dir: {{workdir}}</small></p>

<h2>Labeling Summaries</h2>
{% for r in labels %}
<div class="card">
  <b>Layer {{r.layer}}, Unit {{r.unit}} — {{r.name}}</b>
  <p>{{r.description}}</p>
  <pre>Positives: {{r.positives}}
Negatives: {{r.negatives}}</pre>
</div>
{% endfor %}

<h2>Patching Results</h2>
{% for p in patches %}
<div class="card">
  <b>Layer {{p.layer}}, Position {{p.position}}</b>
  <p>KL Divergence: {{p.kl_div}}</p>
  <pre>Top target: {{p.top_tokens_target}}
Top patched: {{p.top_tokens_patched}}</pre>
</div>
{% endfor %}
</body></html>
"""

def render_report(workdir: str, labels: List[Dict], patches: List[Dict], out_html: str):
    t = Template(_HTML)
    html = t.render(workdir=workdir, labels=labels, patches=patches)
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(html, encoding="utf-8")
    save_json({"labels": labels, "patches": patches}, Path(out_html).with_suffix(".json"))
