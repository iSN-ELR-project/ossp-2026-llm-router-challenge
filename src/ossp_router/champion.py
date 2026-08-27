# SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
# SPDX-License-Identifier: Apache-2.0

"""router-run wrapper around the prototype MiniLM runtime (router_run.py)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from .catknap_tail import classify  # noqa: F401
from .protocol import (
    TIERS,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    load_submission,
)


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
    from . import router_run

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    with tempfile.TemporaryDirectory() as temporary:
        target = Path(temporary)
        input_path = target / "inputs.json"
        output_path = target / "submission.json"
        _write_input(inputs, input_path)
        code = router_run.main(
            [
                "--input",
                str(input_path),
                "--tier",
                tier,
                "--output",
                str(output_path),
            ]
        )
        if code != 0:
            raise ProtocolError("prototype router_run failed")
        return load_submission(output_path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="router-run",
        description="prototype MiniLM catknap runtime",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    from . import router_run

    args = _parser().parse_args(argv)
    extra = ["--input", str(args.input), "--tier", args.tier, "--output", str(args.output)]
    return router_run.main(extra)


if __name__ == "__main__":
    raise SystemExit(main())
