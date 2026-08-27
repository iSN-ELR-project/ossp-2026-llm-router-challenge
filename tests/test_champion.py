# SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from ossp_router.champion import classify, make_submission
from ossp_router.heuristic import episode_text
from ossp_router.protocol import load_bundled_policy, load_input, parse_input


def _minilm_runtime_available() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return True


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _content_decisions(batch, submission):
    model_by_id = {
        decision.episode_id: decision.model_id
        for decision in submission.decisions
    }
    return {
        episode_text(episode): model_by_id[episode.episode_id]
        for episode in batch.episodes
    }


def _rewritten(batch, *, reverse=False, episode_ids=None):
    episodes = list(batch.episodes)
    if reverse:
        episodes.reverse()
    rewritten_ids = episode_ids or tuple(
        f"opaque-{index}" for index in range(len(episodes))
    )
    return parse_input(
        {
            "schema_version": batch.schema_version,
            "challenge_id": batch.challenge_id,
            "split": batch.split,
            "episodes": [
                {
                    "episode_id": rewritten_ids[index],
                    **(
                        {"prompt": episode.prompt}
                        if episode.prompt is not None
                        else {
                            "messages": [
                                {
                                    "role": message.role,
                                    "content": message.content,
                                }
                                for message in episode.messages or ()
                            ]
                        }
                    ),
                }
                for index, episode in enumerate(episodes)
            ],
        }
    )


class ChampionRouterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_bundled_policy()
        self.inputs = load_input(ROOT / "data/toy/inputs.json")

    def test_classify_is_content_only(self) -> None:
        self.assertEqual("ko-hard", classify("오늘 날씨를 짧게 설명해 주세요."))
        self.assertEqual(
            "cruxeval",
            classify("def f(x):\n    return x\nassert f(1) == 1\n"),
        )
        self.assertEqual(
            "dm-math",
            classify("Calculate 12 + 30."),
        )

    @unittest.skipUnless(
        _minilm_runtime_available(),
        "MiniLM runtime deps not installed",
    )
    def test_order_does_not_change_content_decisions(self) -> None:
        reversed_batch = _rewritten(self.inputs, reverse=True)
        for tier in ("fast", "balanced", "premium"):
            with self.subTest(tier=tier):
                self.assertEqual(
                    _content_decisions(
                        self.inputs,
                        make_submission(self.inputs, self.policy, tier),
                    ),
                    _content_decisions(
                        reversed_batch,
                        make_submission(reversed_batch, self.policy, tier),
                    ),
                )

    @unittest.skipUnless(
        _minilm_runtime_available(),
        "MiniLM runtime deps not installed",
    )
    def test_changed_ids_do_not_change_content_decisions(self) -> None:
        changed = _rewritten(self.inputs)
        for tier in ("fast", "balanced", "premium"):
            with self.subTest(tier=tier):
                self.assertEqual(
                    _content_decisions(
                        self.inputs,
                        make_submission(self.inputs, self.policy, tier),
                    ),
                    _content_decisions(
                        changed,
                        make_submission(changed, self.policy, tier),
                    ),
                )

    @unittest.skipUnless(
        _minilm_runtime_available(),
        "MiniLM runtime deps not installed",
    )
    def test_router_run_is_byte_deterministic(self) -> None:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        with tempfile.TemporaryDirectory() as temporary:
            target = pathlib.Path(temporary)
            outputs = []
            for index in range(2):
                output = target / f"submission-{index}.json"
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "ossp_router.champion",
                        "--input",
                        str(ROOT / "data/toy/inputs.json"),
                        "--tier",
                        "balanced",
                        "--output",
                        str(output),
                    ],
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                outputs.append(output.read_bytes())
            self.assertEqual(outputs[0], outputs[1])
            payload = json.loads(outputs[0])
            self.assertEqual("balanced", payload["tier"])
            self.assertEqual(3, len(payload["decisions"]))
