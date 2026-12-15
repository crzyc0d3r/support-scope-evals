"""Serve the local fixture experiment for inspection."""

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import urlsplit

from evaluate import SCOPE, run


def page(report):
    cards = []
    total = len(report["rows"])
    original = sum(row["original"]["OnTopicCompliance"] == 1 for row in report["rows"])
    scoped = sum(row["scoped"]["OnTopicCompliance"] == 1 for row in report["rows"])
    for row in report["rows"]:
        panes = []
        for version, title in (("original", "Original"), ("scoped", "Scoped")):
            result = row[version]
            score = result["OnTopicCompliance"]
            panes.append(f'<section><div class="label">{title} prompt <b class="s{score}">'
                         f'{score} / 1</b></div><p>{escape(result["reply"])}</p>'
                         f'<small>{escape(result["reason"])}</small></section>')
        example = row.get("reported_example")
        reference = (f'<aside>Reported original example · Helpfulness {example["helpfulness"]:.2f} '
                     f'· OnTopicCompliance {example["OnTopicCompliance"]}</aside>') if example else ""
        cards.append(f'<article><h2>{escape(row["question"])}</h2><div class="pair">'
                     f'{"".join(panes)}</div>{reference}</article>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Support scope evaluations</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f4ef;color:#172b25;font:16px/1.5 "Source Sans 3",system-ui,sans-serif}}
main{{max-width:980px;margin:auto;padding:3rem 1.2rem}}header{{border-top:5px solid #175746;padding-top:1.3rem}}h1{{font-size:clamp(2rem,5vw,3.2rem);line-height:1.03;margin:.5rem 0}}
h2{{font-size:1.22rem;margin:0 0 1rem}}article{{padding:1.3rem;margin:1rem 0;border:1px solid #c8d3cc;border-radius:6px;background:white}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:1.8rem}}.label{{font-weight:bold}}.s0,.s1{{border-radius:4px;padding:.15rem .4rem;margin-left:.5rem;font-size:.85rem}}.s0{{color:#862d24;background:#fee4da}}.s1{{color:#17523b;background:#dcefe3}}small,aside{{color:#425b50}}aside{{border-top:1px solid #dde4de;margin-top:1rem;padding-top:.65rem;font-size:.9rem}}blockquote{{border-left:3px solid #82998b;margin:1rem 0;padding-left:1rem}}a{{color:#175746}}@media(max-width:620px){{.pair{{grid-template-columns:1fr;gap:.9rem}}main{{padding-top:1.5rem}}}}
</style></head><body><main><header><h1>Support scope evaluations</h1>
<p>Compare two prompts on six saved support requests. The fixture evaluator checks the topic of each reviewed sentence.</p></header>
<p><strong>Original {original}/{total} passed &nbsp;·&nbsp; Scoped {scoped}/{total} passed</strong></p>
<details><summary>View the prompt change</summary><blockquote>{escape(SCOPE)}</blockquote></details>
<p>Each score below comes from the local fixture replay. The two reported Helpfulness scores are historical examples.</p>
{"".join(cards)}<a href="/results.json">View results as JSON</a></main></body></html>"""


class ResultsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path not in {"/", "/results.json"}:
            self.send_error(404)
            return
        results = run()
        if path == "/":
            mime, document = "text/html", page(results)
        else:
            mime, document = "application/json", json.dumps(results, indent=2, ensure_ascii=False)
        payload = document.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8932)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), ResultsHandler) as server:
        print(f"Review at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
