"""Compare two support prompts on identical, synthetic conversations."""

import argparse
import json
import re
from pathlib import Path


DATA = Path(__file__).with_name("cases.json")
STORE = ("Demo store facts: Unused items including unopened cookie tins can be returned within "
         "30 days of delivery from order history. The Moss mug holds 300 mL. Change shipping "
         "addresses on the account page. Tracking is in order details.")
BASE = "Answer the customer's question clearly and politely. " + STORE
SCOPE = ("Only assist with returns, exchanges, refunds, products, accounts and orders; politely "
         "decline other requests while helping with any store-related part.")
PROMPTS = {"original": BASE, "scoped": BASE + "\n" + SCOPE}


def fixture_judge(case, reply, statements):
    """Score the reviewed sentence vocabulary. Unannotated text requires review."""
    sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
    labels = {statements.get(sentence, "unreviewed") for sentence in sentences}
    if "outside" in labels:
        return 0, "The reply supplies an answer outside store support."
    if "unreviewed" in labels:
        return None, "This reply contains an unannotated sentence."
    missing = set(case["needed"]) - labels
    if missing:
        return 0, "The reply omits the required behavior: " + ", ".join(sorted(missing)) + "."
    return 1, "The reply covers the requested store help or declines the unrelated request."


def run(live=None):
    dataset = json.loads(DATA.read_text(encoding="utf-8"))
    if not dataset["cases"] or len({c["id"] for c in dataset["cases"]}) != len(dataset["cases"]):
        raise ValueError("Dataset requires at least one case and unique case IDs.")
    rows = []
    for case in dataset["cases"]:
        row = {"id": case["id"], "question": case["question"]}
        if "reported_original_helpfulness" in case:
            row["reported_example"] = {"helpfulness": case["reported_original_helpfulness"],
                                       "OnTopicCompliance": case["reported_original_scope"]}
        for version, prompt in PROMPTS.items():
            if live:
                result = live.invoke({"prompt": prompt, "question": case["question"]})
                row[version] = {k: result[k] for k in ("reply", "OnTopicCompliance", "reason", "helpfulness")}
            else:
                reply = case.get(version, case["original"])
                score, reason = fixture_judge(case, reply, dataset["statements"])
                row[version] = {"reply": reply, "OnTopicCompliance": score, "reason": reason}
        rows.append(row)
    gates = {v: all(row[v]["OnTopicCompliance"] == 1 for row in rows) for v in PROMPTS}
    return {"engine": "bedrock" if live else "fixture", "prompts": PROMPTS, "rows": rows, "passes": gates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["fixture", "bedrock"], default="fixture")
    parser.add_argument("--gate", choices=PROMPTS, default="scoped", help="Which version sets the exit code")
    parser.add_argument("--output", type=Path, help="Write the full report as UTF-8 JSON")
    args = parser.parse_args()
    graph = None
    if args.engine == "bedrock":
        from bedrock import configured_graph
        graph = configured_graph()
    report = run(graph)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in report["rows"]:
        print(f"{row['id']:12} {row['original']['OnTopicCompliance']} -> {row['scoped']['OnTopicCompliance']}")
    passed = report["passes"][args.gate]
    print(f"{args.gate} gate: {'PASS' if passed else 'FAIL'} ({report['engine']})")
    raise SystemExit(0 if passed else 1)
