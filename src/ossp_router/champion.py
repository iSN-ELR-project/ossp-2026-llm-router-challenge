# SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
# SPDX-License-Identifier: Apache-2.0

"""router-run wrapper around the prototype catknap_hybrid router.

Prototype files are used as-is. This module only adapts --input/--tier/--output.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from .catknap_hedge import classify  # noqa: F401
from .catknap_hybrid import route
from .heuristic import write_submission_atomic
from .protocol import (
    TIERS,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    load_bundled_policy,
    load_input,
    load_policy,
    load_submission,
)


_RESOURCES = Path(__file__).resolve().parent / "resources"
_ARTIFACT = _RESOURCES / "artifact-train-p90.json"
_SCORES = _RESOURCES / "knn-scores-dev-128.json"
_SAFETY = {"fast": 1.00, "balanced": 1.08, "premium": 1.20}


def _write_input(inputs: InputBatch, path: Path) -> None:
    episodes = []
    for episode in inputs.episodes:
        item = {"episode_id": episode.episode_id}
        if episode.prompt is not None:
            item["prompt"] = episode.prompt
        else:
            item["messages"] = [
                {"role": message.role, "content": message.content}
                for message in episode.messages or ()
            ]
        episodes.append(item)
    path.write_text(
        json.dumps(
            {
                "schema_version": inputs.schema_version,
                "challenge_id": inputs.challenge_id,
                "split": inputs.split,
                "episodes": episodes,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def make_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    tier: str,
) -> object:
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    with tempfile.TemporaryDirectory() as temporary:
        target = Path(temporary)
        input_path = target / "inputs.json"
        _write_input(inputs, input_path)
        route(
            input_path,
            _ARTIFACT,
            target,
            _SAFETY,
            _SCORES,
            min_ds=0.06,
            soft_fill=0.90,
            gamma=2.0,
            prefer_cats="dm-math,mcq-en,cruxeval,en-other",
        )
        return load_submission(target / f"{tier}.json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="router-run",
        description="prototype catknap_hybrid router",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        inputs = load_input(args.input)
        policy = (
            load_policy(args.policy)
            if args.policy is not None
            else load_bundled_policy()
        )
        submission = make_submission(inputs, policy, args.tier)
        write_submission_atomic(args.output, submission)
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"OK: {args.tier} 제출 파일을 생성했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
