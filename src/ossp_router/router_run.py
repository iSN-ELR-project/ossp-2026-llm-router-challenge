# SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
# SPDX-License-Identifier: Apache-2.0
"""Certified config A router (Gate 5): 128-nopad MiniLM kNN + think tail surcharge.

    router_run.py --input inputs.json --tier {fast|balanced|premium} --output submission.json

Deps: stdlib + numpy + onnxruntime + tokenizers. Everything model-side comes from
resources/runtime-bundle.json (+ the train embedding npy next to it).

Graceful degradation: embedding gets 80% of --time-budget. Batches run in input order and
stop as soon as the next one is predicted to overrun; the un-embedded tail routes on the
bucket prior alone, which is exactly what catknap does with no overrides.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

from catknap_tail import MODELS, bucket_of, classify, episode_text  # noqa: E402
from ossp_router.protocol import (  # noqa: E402
    Decision,
    Submission,
    dumps_json,
    load_bundled_policy,
    load_input,
    parse_submission,
    submission_to_dict,
)

BUNDLE = _HERE / "resources" / "runtime-bundle.json"
MODEL_DIR = _HERE / "resources" / "minilm"
MAXLEN, BATCH = 128, 16  # certified encoder settings -- do not tune for speed
EMBED_FRAC = 0.8


def embed(texts, deadline):
    """Embed in input order until the next batch is predicted to miss `deadline`.

    Returns (vecs, n_done); n_done <= len(texts) is a prefix of the input order.
    """
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tok.enable_truncation(max_length=MAXLEN)
    tok.no_padding()  # tokenizer.json bakes in Fixed:128 padding; pads would enter the mean
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(MODEL_DIR / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    has_tt = any(x.name == "token_type_ids" for x in sess.get_inputs())

    out = []
    done = 0
    worst = 0.0  # ponytail: worst observed batch, not the mean -- one slow batch must not overrun
    for i in range(0, len(texts), BATCH):
        if done and time.perf_counter() + worst > deadline:
            break
        t0 = time.perf_counter()
        chunk = texts[i : i + BATCH]
        encs = [tok.encode(t) for t in chunk]
        maxlen = max(len(e.ids) for e in encs)
        ids = np.zeros((len(chunk), maxlen), dtype=np.int64)
        mask = np.zeros_like(ids)
        for j, e in enumerate(encs):
            ids[j, : len(e.ids)] = e.ids
            mask[j, : len(e.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if has_tt:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = sess.run(None, feed)[0]
        m = mask[:, :, None].astype(np.float32)
        vec = (hidden * m).sum(1) / m.sum(1)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
        out.append(vec.astype(np.float32))
        done += len(chunk)
        worst = max(worst, time.perf_counter() - t0)
    return (np.concatenate(out) if out else np.zeros((0, 384), np.float32)), done


def main(argv: list[str] | None = None) -> int:
    t_start = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--tier", required=True, choices=("fast", "balanced", "premium"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--time-budget", type=float, default=75.0)
    p.add_argument("--safety", type=float, default=None, help="override the bundle safety factor")
    a = p.parse_args(argv)

    bundle = json.loads(BUNDLE.read_text())
    art = bundle["artifact"]
    safety = a.safety if a.safety is not None else bundle["safety"][a.tier]
    inputs = load_input(a.input)
    policy = load_bundled_policy()
    rate = {m: (float(policy.models[m].input_token_rate), float(policy.models[m].output_token_rate))
            for m in MODELS}
    tu = float(policy.token_unit)

    texts = [episode_text(ep) for ep in inputs.episodes]
    cats = [classify(t) for t in texts]
    t_load = time.perf_counter()

    # ---- embeddings (time-budgeted) ----
    qv, n_emb = embed(texts, t_start + a.time_budget * EMBED_FRAC)
    t_embed = time.perf_counter()

    # ---- kNN overrides for the embedded prefix ----
    knn = bundle["knn"]
    K, blend = knn["k"], knn["blend"]
    fallback = art.get("en-other") or next(iter(art.values()))

    def bucket(cat, chars):
        c = art.get(cat) or fallback
        return c["buckets"][bucket_of(chars, c["edges"])]

    overrides = {}
    if n_emb:
        tr_vecs = np.load(BUNDLE.parent / knn["emb"])
        tr_scores = np.array(knn["scores"], dtype=np.float64)
        tr_outs = np.array(knn["outs"], dtype=np.float64)
        tr_cats = np.array(knn["cats"])
        sims_all = qv @ tr_vecs.T
        for r in range(n_emb):
            mask = tr_cats == cats[r]
            if mask.sum() < K + 1:
                mask = np.ones(len(tr_vecs), dtype=bool)
            sims = np.where(mask, sims_all[r], -1.0)
            idx = np.argpartition(-sims, K)[:K]
            w = np.maximum(sims[idx], 0) ** 3
            wsum = w.sum() + 1e-9
            knn_score = (w[:, None] * tr_scores[idx]).sum(0) / wsum
            knn_mean = (w[:, None] * tr_outs[idx]).sum(0) / wsum
            knn_p80 = np.quantile(tr_outs[idx], 0.8, axis=0)
            stat = bucket(cats[r], len(texts[r]))
            b_score = np.array([stat[m]["score"] for m in MODELS])
            b_mean = np.array([stat[m]["out_mean"] for m in MODELS])
            b_hi = np.array([max(stat[m]["out_mean"], stat[m]["out_p80"]) for m in MODELS])
            overrides[inputs.episodes[r].episode_id] = (
                blend * knn_score + (1 - blend) * b_score,
                blend * knn_mean + (1 - blend) * b_mean,
                blend * np.maximum(knn_mean, knn_p80) + (1 - blend) * b_hi,
            )
    t_knn = time.perf_counter()

    # ---- routing: catknap_tail.route, single tier ----
    items = []
    for ep, text, cat in zip(inputs.episodes, texts, cats):
        stat = bucket(cat, len(text))
        ov = overrides.get(ep.episode_id)
        cost_hi, score = {}, {}
        light_lo = 0.0
        for j, m in enumerate(MODELS):
            s = stat[m]
            in_cost = len(text) * s["in_per_char"] * rate[m][0]
            out_lo = float(ov[1][j]) if ov else s["out_mean"]
            out_hi = float(ov[2][j]) if ov else max(s["out_mean"], s["out_p80"])
            if m == "axk1-think":  # tail surcharge: price think at the bucket p95 floor
                out_hi = max(out_hi, s["out_p95"])
            if m == "ax31" and a.tier == "fast":  # Gate 5b fast hedge: mid priced at the p90 floor
                out_hi = max(out_hi, s["out_p90"])
            cost_hi[m] = (in_cost + out_hi * rate[m][1]) / tu
            score[m] = float(ov[0][j]) if ov else s["score"]
            if m == "ax31-light":
                light_lo = (in_cost + out_lo * rate[m][1]) / tu
        key = hashlib.sha256(text.encode()).hexdigest()
        items.append((ep.episode_id, key, cost_hi, score, light_lo))

    light_total = sum(it[4] for it in items)
    cap = light_total * float(policy.tiers[a.tier].budget_multiplier) * safety
    sel = {it[0]: "ax31-light" for it in items}
    total = light_total
    while True:
        cands = []
        for eid, key, cost_hi, score, light_lo in items:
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
    t_route = time.perf_counter()

    submission = parse_submission(submission_to_dict(Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=a.tier,
        decisions=tuple(Decision(it[0], sel[it[0]]) for it in items),
    )))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_name(a.output.name + ".tmp")
    tmp.write_text(dumps_json(submission_to_dict(submission)))
    os.replace(tmp, a.output)  # atomic publish
    t_end = time.perf_counter()

    n_deg = len(items) - n_emb
    if n_deg:
        print(f"DEGRADED: embedding stopped after {n_emb}/{len(items)} episodes, "
              f"{n_deg} routed on the bucket prior alone", file=sys.stderr)
    picks = {m: sum(1 for v in sel.values() if v == m) for m in MODELS}
    print(f"{a.tier}: n={len(items)} est_ratio={total / light_total:.3f} picks={picks} "
          f"embedded={n_emb} safety={safety}", file=sys.stderr)
    print(f"time: total={t_end - t_start:.1f}s load={t_load - t_start:.1f} "
          f"embed={t_embed - t_load:.1f} knn={t_knn - t_embed:.1f} "
          f"route={t_route - t_knn:.1f} io={t_end - t_route:.1f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
