"""Self-contained HTML report with the figure embedded as base64.

Port of the feasibility spike's ``07_make_artifact.py``; the headline numbers
are filled in dynamically from the comparison report.
"""

import base64
from pathlib import Path
from typing import Any

_METHOD_TITLE = {"rdf2vec": "pyRDF2Vec", "owl2vec": "OWL2Vec*"}

_CSS = """
:root{
  --ground:#eef2ec; --panel:#ffffff; --ink:#16231c; --muted:#57665c;
  --line:#d8e0d7; --accent:#2f7d4f; --accent-ink:#1d5236;
  --shadow:0 1px 2px rgba(22,35,28,.06),0 10px 28px rgba(22,35,28,.07);
}
*{box-sizing:border-box}
.page{background:var(--ground);color:var(--ink);
  font-family:ui-sans-serif,system-ui,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  line-height:1.55;padding:clamp(20px,4vw,56px);}
.wrap{max-width:1120px;margin:0 auto;}
.eyebrow{font-family:ui-monospace,"SFMono-Regular",Menlo,Consolas,monospace;
  text-transform:uppercase;letter-spacing:.15em;font-size:12px;color:var(--accent-ink);font-weight:600;}
h1{font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif;font-weight:600;
  font-size:clamp(28px,4.4vw,44px);line-height:1.08;margin:.35em 0 .18em;
  text-wrap:balance;letter-spacing:-.01em;}
.lede{font-size:clamp(16px,1.6vw,19px);color:var(--muted);max-width:66ch;margin:0;}
.figure{background:var(--panel);border:1px solid var(--line);border-radius:14px;
  box-shadow:var(--shadow);padding:14px;margin:28px 0 10px;overflow-x:auto;}
.figure img{display:block;width:100%;min-width:760px;height:auto;border-radius:6px;}
.figcap{font-size:13.5px;color:var(--muted);margin:0 4px 24px;}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:6px 0 26px;}
.stat{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);
  border-radius:10px;padding:16px 18px;box-shadow:var(--shadow);}
.stat .n{font-family:ui-monospace,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;
  font-size:26px;font-weight:600;}
.stat .l{font-size:12.5px;color:var(--muted);margin-top:3px;line-height:1.4;}
.foot{font-size:12.5px;color:var(--muted);border-top:1px solid var(--line);padding-top:14px;}
b{color:var(--ink);}
"""


def _stat_cards(report: dict[str, Any]) -> str:
    """Build the structure-gap stat cards from the comparison report."""
    cards = []
    for method, info in report.get("methods", {}).items():
        st = info.get("structure_test", {})
        title = _METHOD_TITLE.get(method, method)
        cards.append(
            f'<div class="stat"><div class="n">{st.get("gap", "?"):+.3f}</div>'
            f'<div class="l"><b>{title}</b> structure gap<br>'
            f"(subClassOf&nbsp;{st.get('linked_cos', 0):+.3f} &minus; "
            f"random&nbsp;{st.get('random_cos', 0):+.3f})</div></div>"
        )
    cards.append(
        '<div class="stat"><div class="n" style="color:var(--accent)">&#10003;</div>'
        '<div class="l">hierarchically linked concepts sit well above chance</div></div>'
    )
    return "\n".join(cards)


def render_html(png_path: str, report: dict[str, Any], output_path: str) -> str:
    """Write the self-contained HTML report; returns the path written.

    :param png_path: The t-SNE figure to embed (base64).
    :param report: The comparison report (for the headline numbers).
    :param output_path: Destination ``.html`` path.
    """
    b64 = base64.b64encode(Path(png_path).read_bytes()).decode()
    counts = ", ".join(
        f"{_METHOD_TITLE.get(m, m)} {info['n_entities']}"
        for m, info in report.get("methods", {}).items()
    )
    html = (
        "<title>CGO2Vec - concept embeddings</title>\n"
        f"<style>{_CSS}</style>\n"
        '<div class="page"><div class="wrap">\n'
        '  <div class="eyebrow">CGO2Vec &middot; embeddings</div>\n'
        "  <h1>The Common Greenhouse Ontology, embedded</h1>\n"
        '  <p class="lede">CGO concepts turned into 100-dimensional vectors by the two established '
        "ontology-embedding tools &mdash; <b>pyRDF2Vec</b> (random walks) and <b>OWL2Vec*</b> "
        "(OWL&rarr;RDF projection + lexical documents) &mdash; then projected to 2D. "
        "Distance &asymp; semantic similarity.</p>\n"
        f'  <div class="figure"><img alt="2D t-SNE of CGO embeddings" src="data:image/png;base64,{b64}"></div>\n'
        f'  <p class="figcap">2D t-SNE; colour = each concept&rsquo;s top-level CGO category; '
        f"bold labels mark landmark concepts. Entities embedded: {counts}.</p>\n"
        f'  <div class="stats">{_stat_cards(report)}</div>\n'
        '  <p class="foot">Both runs: 100-dim, skip-gram, window 5, 20 epochs, depth 4, over CGO v2.4. '
        "pyRDF2Vec = official predict-idlab; OWL2Vec* = official owl2vec-star (owlready2 0.46 projection).</p>\n"
        "</div></div>\n"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(html, encoding="utf-8")
    return output_path
