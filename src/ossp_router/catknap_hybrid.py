# SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
# SPDX-License-Identifier: Apache-2.0
# Sparse+ hard-item utility hybrid (best of both).
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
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
from catknap_hedge import MODELS, bucket_of, classify, episode_text  # noqa: E402


def route(
    input_path: Path,
    artifact_path: Path,
    out_dir: Path,
    safety: dict,
    scores_path: Path | None,
    min_ds: float = 0.06,
    soft_fill: float = 0.90,
    gamma: float = 1.5,
    prefer_cats: str = "dm-math,mcq-en,cruxeval,en-other",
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
    boost = {c.strip() for c in prefer_cats.split(",") if c.strip()}
    fallback = art.get("en-other") or next(iter(art.values()))

    items = []
    for ep in inputs.episodes:
        text = episode_text(ep)
        cat_name = classify(text)
        cat = art.get(cat_name) or fallback
        stat = cat["buckets"][bucket_of(len(text), cat["edges"])]
        ov = overrides.get(ep.episode_id)
        cost_lo, cost_hi, score = {}, {}, {}
        for m in MODELS:
            s = stat[m]
            in_cost = len(text) * s["in_per_char"] * rate[m][0]
            out_lo = ov["out_lo"][m] if ov else s["out_mean"]
            out_hi = ov["out_hi"][m] if ov else max(s["out_mean"], s["out_p80"])
            if m == "axk1-think":
                out_hi = max(out_hi, s["out_p95"])
            cost_lo[m] = (in_cost + out_lo * rate[m][1]) / tu
            cost_hi[m] = (in_cost + out_hi * rate[m][1]) / tu
            score[m] = ov["score"][m] if ov else s["score"]
        key = hashlib.sha256(text.encode()).hexdigest()
        items.append(
            (ep.episode_id, key, cat_name, cost_hi, cost_lo, score, cost_lo["ax31-light"])
        )

    light_total = sum(it[6] for it in items)
    out_dir.mkdir(parents=True, exist_ok=True)

    def thr(cat: str) -> float:
        return min_ds * (0.5 if cat in boost else 1.0)

    def greedy(sel, total, cap, use_hi: bool, thr_scale: float):
        while True:
            cands = []
            for eid, key, cat_name, cost_hi, cost_lo, score, light_lo in items:
                costs = cost_hi if use_hi else cost_lo
                cur = sel[eid]
                cur_cost = light_lo if cur == "ax31-light" else costs[cur]
                for to in MODELS[1:]:
                    if MODELS.index(to) <= MODELS.index(cur):
                        continue
                    ds = score[to] - score[cur]
                    dc = costs[to] - cur_cost
                    if ds < thr(cat_name) * thr_scale or dc <= 0 or total + dc > cap:
                        continue
                    hard = max(0.0, 1.0 - score["ax31-light"]) ** gamma
                    util = (ds * (0.4 + 0.6 * hard)) / dc
                    if (
                        to == "axk1-think"
                        and cat_name in boost
                        and score["ax31-light"] < 0.5
                    ):
                        util *= 1.2
                    cands.append((util, key, eid, to, dc))
            if not cands:
                break
            cands.sort(key=lambda c: (-c[0], c[1]))
            applied = 0
            for _, _, eid, to, dc in cands:
                if MODELS.index(to) <= MODELS.index(sel[eid]):
                    continue
                if total + dc <= cap:
                    sel[eid] = to
                    total += dc
                    applied += 1
            if not applied:
                break
        return sel, total

    for tier in TIERS:
        hard_cap = light_total * float(policy.tiers[tier].budget_multiplier) * safety[tier]
        sel = {it[0]: "ax31-light" for it in items}
        total = light_total
        sel, total = greedy(sel, total, hard_cap, True, 1.0)
        mean_total = 0.0
        for eid, _, _, _, cost_lo, _, light_lo in items:
            cur = sel[eid]
            mean_total += light_lo if cur == "ax31-light" else cost_lo[cur]
        fill_cap = light_total * float(policy.tiers[tier].budget_multiplier) * soft_fill
        if fill_cap > mean_total:
            sel, total = greedy(sel, mean_total, fill_cap, False, 0.85)
        submission = parse_submission(
            submission_to_dict(
                Submission(
                    schema_version=inputs.schema_version,
                    challenge_id=inputs.challenge_id,
                    policy_id=policy.policy_id,
                    split=inputs.split,
                    tier=tier,
                    decisions=tuple(Decision(it[0], sel[it[0]]) for it in items),
                )
            )
        )
        (out_dir / f"{tier}.json").write_text(dumps_json(submission_to_dict(submission)))
        picks = {m: sum(1 for v in sel.values() if v == m) for m in MODELS}
        print(f"{tier}: est_ratio={total / light_total:.3f} picks={picks}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--scores", type=Path, default=None)
    p.add_argument("--safety", type=str, default="1.00,1.06,1.20")
    p.add_argument("--min-ds", type=float, default=0.06)
    p.add_argument("--soft-fill", type=float, default=0.90)
    p.add_argument("--gamma", type=float, default=1.5)
    p.add_argument("--prefer-cats", type=str, default="dm-math,mcq-en,cruxeval,en-other")
    a = p.parse_args()
    f, ba, pr = (float(x) for x in a.safety.split(","))
    route(
        a.input,
        a.artifact,
        a.output_dir,
        {"fast": f, "balanced": ba, "premium": pr},
        a.scores,
        min_ds=a.min_ds,
        soft_fill=a.soft_fill,
        gamma=a.gamma,
        prefer_cats=a.prefer_cats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
