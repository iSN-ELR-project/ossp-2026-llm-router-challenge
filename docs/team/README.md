<!--
SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
SPDX-License-Identifier: Apache-2.0
-->

# 팀 노트

공식 챌린지 문서(`docs/CHALLENGE_RULES.md`, `docs/SUBMISSION.md` 등)는
그대로 두고, 프로토타입에서 쓰던 팀 노트를 이 폴더에만 옮겼다.
아래 파일은 실험 당시 스냅샷이며, 제출 코드의 최종 경로·점수와는
어긋나는 문장이 있다. **제출물 기준은 이 목록이 아니라 소스다.**

## 제출물 (실제 경로)

| 역할 | 경로 |
|---|---|
| `router-run` 진입점 | `src/ossp_router/champion.py` |
| 라우터 (프로토타입 그대로) | `src/ossp_router/catknap_hybrid.py` |
| 분류·버킷 | `src/ossp_router/catknap_hedge.py` |
| Train 카테고리 아티팩트 | `src/ossp_router/resources/artifact-train-p90.json` |
| MiniLM kNN 점수 | `src/ossp_router/resources/knn-scores-dev-128.json` |
| 동결 하이퍼파라미터 기록 | `src/ossp_router/resources/champion-config.json` |

동결 설정: safety `fast=1.00`, `balanced=1.08`, `premium=1.20`,
`min_ds=0.06`, `soft_fill=0.90`, `gamma=2.0`,
prefer cats `dm-math,mcq-en,cruxeval,en-other`.
공개 Dev880 자체채점 final **0.696647727273** (세 tier 예산 통과).

kNN JSON은 `episode_id` 키다. 비공개 평가 문항 ID에는 조회가 안 되고
버킷 통계만 쓰인다. 프로토타입을 그대로 옮긴 선택이다.

옮기지 않은 것: 프로토타입 루트 `README.md`(Qwen·vLLM 실험 스택),
서빙/`SETUP.md`, 인코더·kNN 학습 스크립트, ONNX 가중치.

## 노트 목록

- [DECISION_PROTOCOL.md](DECISION_PROTOCOL.md): 판정 게이트·dev 열람 규칙
- [CHALLENGE-MASTER.md](CHALLENGE-MASTER.md): 규칙·비용·실험 결론 마스터
- [01-challenge-overview.md](01-challenge-overview.md): 대회 개요 정리
- [02-requirements-spec.md](02-requirements-spec.md): 요구 명세
- [03-experiments-findings.md](03-experiments-findings.md): Phase 1/2 실험
