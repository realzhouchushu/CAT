#!/usr/bin/env python
"""Score a Clotho caption decode file against the 5-reference evaluation set.

Same protocol as src/slam_llm/utils/compute_aac_metrics_multi_ref.py (which
reproduces the published SLAM-AAC row 19.7/51.5/14.8/33.2/33.0/54.0), plus a
machine-readable JSON dump so several runs can be aggregated afterwards.

Predictions are tab-separated "<key>\\t<caption>" lines as written by
inference_aac_batch.py / clap_refine.py; references are the evaluation.jsonl
lines ("<key>_<ref-idx>": 5 per audio).

usage:
  python score_clotho_5ref.py --refs .../clotho/evaluation.jsonl \
      --pred .../decode_beam2-8_pred [--json .../metrics.json]
"""
import argparse
import json
import sys
import time

from aac_metrics import Evaluate

METRICS = ["meteor", "cider_d", "spice", "spider", "spider_fl", "fense"]
NAMES = {
    "meteor": "MT (METEOR)",
    "cider_d": "CD (CIDEr)",
    "spice": "SC (SPICE)",
    "spider": "SD (SPIDEr)",
    "spider_fl": "SF (SPIDEr-FL)",
    "fense": "FS (FENSE)",
}


def load_refs(eval_jsonl):
    """{base_key: [ref, ...]} with the "_<idx>" suffix stripped from keys."""
    refs = {}
    with open(eval_jsonl) as f:
        for line in f:
            data = json.loads(line)
            key = data.get("key", "")
            caption = data.get("target", data.get("caption", ""))
            if "_" in key and key.rsplit("_", 1)[-1].isdigit():
                key = key.rsplit("_", 1)[0]
            refs.setdefault(key, []).append(caption)
    return refs


def load_pred(hyp_file):
    pred = {}
    with open(hyp_file) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) >= 2:
                pred[parts[0]] = parts[1]
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refs", required=True, help="5-reference evaluation.jsonl")
    parser.add_argument("--pred", required=True, help="tab-separated decode file")
    parser.add_argument("--json", default=None, help="optional metrics JSON output")
    parser.add_argument(
        "--metrics",
        default=",".join(METRICS),
        help="comma-separated subset of: " + ",".join(METRICS),
    )
    args = parser.parse_args()
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]

    refs = load_refs(args.refs)
    pred = load_pred(args.pred)
    counts = [len(v) for v in refs.values()]
    print(
        f"{args.pred}: matched={sum(1 for k in pred if k in refs)}/{len(pred)} "
        f"audio={len(refs)} refs/audio min={min(counts)} max={max(counts)}"
    )

    missing = [k for k in pred if k not in refs]
    if missing:
        print(f"WARNING: {len(missing)} keys not in {args.refs}: {missing[:5]}")

    keys = [k for k in pred if k in refs]
    if not keys:
        print("ERROR: no matching keys between prediction and references", file=sys.stderr)
        return 1
    candidates = [pred[k] for k in keys]
    mult_references = [refs[k] for k in keys]

    evaluator = Evaluate(metrics=metrics)
    t0 = time.time()
    corpus_scores, _ = evaluator(candidates, mult_references)
    print(f"aac_metrics finished in {time.time() - t0:.1f}s")

    scores = {}
    for metric in metrics:
        value = corpus_scores[metric]
        value = float(value.item() if hasattr(value, "item") else value)
        scores[metric] = value * 100
        print(f"{NAMES.get(metric, metric):20s}: {scores[metric]:6.2f}%")

    print("Official SLAM-AAC row (EAT, Clotho):")
    print("  MT 19.7 | CD 51.5 | SC 14.8 | SD 33.2 | SF 33.0 | FS 54.0")

    if args.json:
        payload = {
            "pred": args.pred,
            "refs": args.refs,
            "metrics": metrics,
            "n_matched": len(keys),
            "n_audio": len(refs),
            "scores": scores,
        }
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
