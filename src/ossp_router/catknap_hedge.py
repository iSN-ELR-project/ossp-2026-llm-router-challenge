# SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
# SPDX-License-Identifier: Apache-2.0
# Category + batch-knapsack router (stdlib only at inference).
# build: train outcomes -> artifact.json / route: inputs + artifact -> tier submissions
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ossp_router.protocol import (  # noqa: E402
    TIERS,
    Decision,
    Submission,
    dumps_json,
    load_bundled_policy,
    load_input,
    parse_submission,
    submission_to_dict,
)

MODELS = ("ax31-light", "ax31", "axk1-think")

_MCQ = re.compile(r"\nA\.\s")
_DM_MATH = re.compile(
    r"^(Round|Solve|Simplify|Calculate|What is|Let |Suppose|Work out|Put|Sort|"
    r"Factor|Expand|Divide|Multiply|Differentiate|Is \d|List|Sum|Total|Convert|"
    r"How many|What comes|Add|Subtract|Rearrange|Collect|Express|Evaluate|Find)"
)
_RULETAKER = re.compile(
    r"\b(?:is|are|needs|eats|visits|chases|likes|sees|wants)\b [^.]{0,40}\."
)
_HANGUL = re.compile(r"[가-힣]")
_NUM = re.compile(r"\d")


def classify(text: str) -> str:
    if "def f(" in text and "assert f(" in text:
        return "cruxeval"
    if len(text) > 8000:
        return "babilong"
    if _HANGUL.search(text):
        if "Question:" in text and _MCQ.search(text):
            return "belebele"
        return "ko-hard"  # HRMCR/age-calc style: all models score ~0 on train
    if text.startswith("Question:") and _MCQ.search(text):
        return "mcq-en"
    if len(_RULETAKER.findall(text[:1500])) >= 6 and " If " in f" {text}":
        return "ruletaker"
    if _DM_MATH.search(text) and len(text) < 600:
        return "dm-math"
    nonspace = sum(not c.isspace() for c in text)
    if "?" in text and len(_NUM.findall(text)) / max(1, nonspace) >= 0.02:
        return "en-num"  # GSM8K-style word problems
    return "en-other"


def episode_text(ep) -> str:
    if ep.prompt is not None:
        return ep.prompt
    return "\n".join(m.content for m in ep.messages)


def bucket_of(chars: int, edges) -> int:
    for i, edge in enumerate(edges):
        if chars <= edge:
            return i
    return len(edges)


def build(train_input: Path, train_outcomes: Path, artifact_path: Path) -> None:
    inputs = load_input(train_input)
    outcomes = {
        e["episode_id"]: e["models"]
        for e in json.loads(train_outcomes.read_text())["episodes"]
    }
    groups: dict[str, list] = {}
    for ep in inputs.episodes:
        text = episode_text(ep)
        groups.setdefault(classify(text), []).append((len(text), outcomes[ep.episode_id]))

    art = {"categories": {}}
    for cat, rows in groups.items():
        rows.sort(key=lambda r: r[0])
        n = len(rows)
        n_buckets = 4 if n >= 80 else 1
        edges = [rows[(i + 1) * n // n_buckets - 1][0] for i in range(n_buckets - 1)]
        buckets = []
        for b in range(n_buckets):
            part = [r for r in rows if bucket_of(r[0], edges) == b]
            stat = {}
            for m in MODELS:
                outs = sorted(o[m]["output_tokens"] for _, o in part)
                stat[m] = {
                    "score": sum(float(o[m]["score"]) for _, o in part) / len(part),
                    "out_mean": sum(outs) / len(outs),
                    # p80 covers within-split spread AND observed train->dev mean drift
                    "out_p80": outs[min(len(outs) - 1, int(len(outs) * 0.8))],
                    # p95: heavy-tail surcharge for think upgrades
                    "out_p95": outs[min(len(outs) - 1, int(len(outs) * 0.95))],
                    # p90: fast-tier-only surcharge floor for mid (ax31) upgrades
                    "out_p90": outs[min(len(outs) - 1, int(len(outs) * 0.90))],
                    # tokens-per-char to estimate input tokens from prompt length
                    "in_per_char": sum(o[m]["input_tokens"] for _, o in part)
                    / max(1, sum(c for c, _ in part)),
                }
            buckets.append(stat)
        art["categories"][cat] = {"edges": edges, "buckets": buckets, "n": n}
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(art, indent=1))
    print(f"artifact: {artifact_path} categories={ {c: v['n'] for c, v in art['categories'].items()} }")


def route(
    input_path: Path,
    artifact_path: Path,
    out_dir: Path,
    safety: dict,
    scores_path: Path | None = None,
    p95_think: dict | None = None,
    p90_mid: dict | None = None,
    fast_mid_surcharge: bool = False,
) -> None:
    art = json.loads(artifact_path.read_text())["categories"]
    policy = load_bundled_policy()
    rate = {
        m: (float(policy.models[m].input_token_rate), float(policy.models[m].output_token_rate))
        for m in MODELS
    }
    tu = float(policy.token_unit)
    inputs = load_input(input_path)
    overrides = json.loads(scores_path.read_text()) if scores_path else {}

    fallback = art.get("en-other") or next(iter(art.values()))
    items = []  # (episode_id, content_key, est_cost per model, score per model)
    for ep in inputs.episodes:
        text = episode_text(ep)
        cat = art.get(classify(text)) or fallback
        stat = cat["buckets"][bucket_of(len(text), cat["edges"])]
        # asymmetric estimates: upgrade targets priced at p80 (pessimistic),
        # the light budget baseline at the mean (never inflate the cap)
        ov = overrides.get(ep.episode_id)
        cost = {}
        cost_hi = {}
        cost_hi_fast = {}  # fast tier only: mid priced at the bucket p90 floor
        score = {}
        for m in MODELS:
            s = stat[m]
            in_cost = len(text) * s["in_per_char"] * rate[m][0]
            out_lo = ov["out_lo"][m] if ov else s["out_mean"]
            out_hi = ov["out_hi"][m] if ov else max(s["out_mean"], s["out_p80"])
            if m == "axk1-think":  # tail surcharge: price think at the bucket p95 floor
                p95 = p95_think[ep.episode_id] if p95_think else s["out_p95"]
                out_hi = max(out_hi, p95)
            cost[m] = (in_cost + out_lo * rate[m][1]) / tu
            cost_hi[m] = (in_cost + out_hi * rate[m][1]) / tu
            out_hi_f = out_hi
            if fast_mid_surcharge and m == "ax31":
                p90 = p90_mid[ep.episode_id] if p90_mid else s["out_p90"]
                out_hi_f = max(out_hi, p90)
            cost_hi_fast[m] = (in_cost + out_hi_f * rate[m][1]) / tu
            score[m] = ov["score"][m] if ov else s["score"]
        key = hashlib.sha256(text.encode()).hexdigest()  # content-only deterministic tie-break
        items.append((ep.episode_id, key, cost_hi, score, cost["ax31-light"], cost_hi_fast))

    light_total = sum(it[4] for it in items)
    out_dir.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        cap = light_total * float(policy.tiers[tier].budget_multiplier) * safety[tier]
        sel = {it[0]: "ax31-light" for it in items}
        total = light_total
        while True:
            cands = []
            for eid, key, cost_hi_n, score, light_lo, cost_hi_f in items:
                cost_hi = cost_hi_f if tier == "fast" else cost_hi_n
                cur = sel[eid]
                cur_cost = light_lo if cur == "ax31-light" else cost_hi[cur]
                for to in MODELS[1:]:
                    if MODELS.index(to) <= MODELS.index(cur):
                        continue
                    ds = score[to] - score[cur]
                    dc = cost_hi[to] - cur_cost
                    if ds > 1e-12 and dc > 0 and total + dc <= cap:
                        cands.append((ds / dc, key, eid, to, ds, dc))
            if not cands:
                break
            cands.sort(key=lambda c: (-c[0], c[1]))
            applied = 0
            for _, _, eid, to, ds, dc in cands:
                if MODELS.index(to) <= MODELS.index(sel[eid]):
                    continue
                if total + dc <= cap:
                    sel[eid] = to
                    total += dc
                    applied += 1
            if not applied:
                break
        submission = Submission(
            schema_version=inputs.schema_version,
            challenge_id=inputs.challenge_id,
            policy_id=policy.policy_id,
            split=inputs.split,
            tier=tier,
            decisions=tuple(Decision(it[0], sel[it[0]]) for it in items),
        )
        submission = parse_submission(submission_to_dict(submission))
        (out_dir / f"{tier}.json").write_text(dumps_json(submission_to_dict(submission)))
        picks = {m: sum(1 for v in sel.values() if v == m) for m in MODELS}
        print(f"{tier}: est_ratio={total / light_total:.3f} picks={picks}")


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--input", type=Path, required=True)
    b.add_argument("--outcomes", type=Path, required=True)
    b.add_argument("--artifact", type=Path, required=True)
    r = sub.add_parser("route")
    r.add_argument("--input", type=Path, required=True)
    r.add_argument("--artifact", type=Path, required=True)
    r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--safety", type=str, default="0.93,0.90,0.88")
    r.add_argument("--scores", type=Path, default=None)
    a = p.parse_args()
    if a.cmd == "build":
        build(a.input, a.outcomes, a.artifact)
    else:
        f, ba, pr = (float(x) for x in a.safety.split(","))
        route(a.input, a.artifact, a.output_dir, {"fast": f, "balanced": ba, "premium": pr}, a.scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
