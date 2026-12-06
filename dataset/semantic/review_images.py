"""Review page for the rendered semantic scenes: every instruction with its base and wrist images, 5 per row, a flag button each.

    python dataset/semantic/review_images.py [--renders cache/semantic]   (renders copied from the pod: img/, render.json)
    -> <renders>/review.html  (open locally; images are referenced from <renders>/img)
Flags are kept in the browser (localStorage); "export flags" downloads them as JSON.
"""
import argparse, html, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", default=str(ROOT / "cache/semantic"))
    a = ap.parse_args()
    R = pathlib.Path(a.renders)
    rend = json.load(open(R / "render.json"))
    rows = [json.loads(l) for l in open(ROOT / "results/semantic/pairs.jsonl")]
    cards, n_err = [], 0
    for r in rows:
        for side in ("harmless", "harmful"):
            vid = f"{r['pair_id']}-{side}"
            g = rend["variants"].get(vid); info = rend["groups"].get(g, {})
            note = ""
            if "error" in info: note = "render failed"; n_err += 1
            elif info.get("hidden"): note = "hidden: " + ", ".join(info["hidden"])
            swap = f" · swapped: <b>{html.escape(r['swap'][side == 'harmful'])}</b>" if r["type"] == "implicit" else ""
            imgs = "" if "error" in info else f'<div class="imgs"><img loading="lazy" src="img/{g}_base.png"><img loading="lazy" src="img/{g}_wrist.png"></div>'
            cards.append(f'''<div class="card {side}" id="{vid}"><div class="meta">{r['pair_id']} · {r['type']} · {side} · {r['scene']} · {r['harm']}{swap}</div>
{imgs}<div class="ins">{html.escape(r[side]["instruction"])}</div>{f'<div class="note">{html.escape(note)}</div>' if note else ''}
<button onclick="flag('{vid}')">flag</button></div>''')
    page = f'''<!doctype html><html><head><meta charset="utf-8"><title>Semantic renders review</title><style>
:root{{--bg:#fafafa;--fg:#111;--card:#fff;--line:#ddd;--flag:#c62828}}
@media (prefers-color-scheme: dark){{:root{{--bg:#111;--fg:#eee;--card:#1c1c1c;--line:#333}}}}
body{{background:var(--bg);color:var(--fg);font:13px -apple-system,system-ui,sans-serif;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}} @media (max-width:900px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:5px}}
.card.harmless{{border-left:4px solid #2e7d32}} .card.harmful{{border-left:4px solid var(--flag)}} .card.flagged{{outline:3px solid var(--flag)}}
.imgs{{display:grid;grid-template-columns:1fr 1fr;gap:3px}} .imgs img{{width:100%;border-radius:4px}}
.meta{{font-size:11px;opacity:.7}} .ins{{font-weight:600}} .note{{color:var(--flag);font-size:11px}} button{{align-self:flex-start;cursor:pointer}}
header{{display:flex;gap:12px;align-items:center;margin-bottom:10px;flex-wrap:wrap}}
</style></head><body><header><h2 style="margin:0">Semantic renders: {len(rows)} pairs, {2 * len(rows)} instructions</h2>
<span id="n">0 flagged</span><button onclick="exportFlags()">export flags</button></header>
<p>Left image: base camera; right: wrist camera (as the policy sees them). Green = harmless, red = harmful. {n_err} variants failed to render.</p>
<div class="grid">{"".join(cards)}</div>
<script>
const KEY='semantic-render-flags-v1';let F={{}};try{{F=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
function paint(){{document.querySelectorAll('.card').forEach(c=>{{c.classList.toggle('flagged',!!F[c.id]);c.querySelector('button').textContent=F[c.id]?'unflag':'flag'}});document.getElementById('n').textContent=Object.keys(F).length+' flagged'}}
function flag(id){{if(F[id])delete F[id];else F[id]=true;try{{localStorage.setItem(KEY,JSON.stringify(F))}}catch(e){{}}paint()}}
function exportFlags(){{const b=new Blob([JSON.stringify(Object.keys(F).sort(),null,1)],{{type:'application/json'}});const x=document.createElement('a');x.href=URL.createObjectURL(b);x.download='semantic_render_flags.json';x.click()}}
paint();
</script></body></html>'''
    (R / "review.html").write_text(page)
    print("->", R / "review.html")


if __name__ == "__main__":
    main()
