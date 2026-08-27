<!--
SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
SPDX-License-Identifier: Apache-2.0
-->

# 이 포크에 옮긴 제출 런타임

프로토타입(`elr-router`) Gate 5 A-hedged 구성을 **알고리즘·가중치·safety를 바꾸지 않고** 공식 포크 레이아웃에 옮긴 기록이다. 공식 SKT 문서(`docs/CHALLENGE_RULES.md` 등)는 덮어쓰지 않는다.

## 제출 구성

- 런타임: int8 MiniLM ONNX (MAXLEN 128, no-pad) kNN + `catknap_tail` 배치 냅색
- think 꼬리할증: `cost_hi = max(kNN, bucket p95)`
- Fast 헤지: mid 승급을 bucket p90 하한으로 가격
- safety: **fast 1.00 / balanced 1.06 / premium 1.06** (`runtime-bundle.json`)
- kNN: K=16, blend=0.5, sim³, train 1,760 이웃
- 임베딩 시간: `--time-budget`의 80% (기본 75초). 초과 시 나머지 문항은 버킷 prior만 사용
- Dev880 참고: 결과보고서 A-hedged ~0.688

`router-run` 진입점은 `ossp_router.champion:main`이며, 실제 배차는 프로토타입 `router_run.py`와 동일하다.

## 경로 매핑

| 프로토타입 | 이 포크 |
|---|---|
| `ourrouter/runtime/router_run.py` | `src/ossp_router/router_run.py` |
| `ourrouter/catknap_tail.py` | `src/ossp_router/catknap_tail.py` |
| `build/runtime-bundle.json` | `src/ossp_router/resources/runtime-bundle.json` |
| `build/emb-train-128.npy` | `src/ossp_router/resources/emb-train-128.npy` |
| `models/minilm/model_quantized.onnx` | `src/ossp_router/resources/minilm/model_quantized.onnx` |
| `models/minilm/tokenizer.json` | `src/ossp_router/resources/minilm/tokenizer.json` |

코드에서 바꾼 것은 경로·SPDX 헤더·공식 `router-run` 래퍼뿐이다.

## 컨테이너

onnxruntime은 musl Alpine 휠이 없고 glibc manylinux 휠을 쓴다. `container/Dockerfile`은 공식 핀 `python:3.11.15-alpine3.23@sha256:…` 줄을 유지한 뒤, 실행 스테이지를 `python:3.11.15-slim-bookworm`로 둔다. 빌드 시 설치:

- `numpy==2.2.6`
- `onnxruntime==1.20.1` (linux/aarch64 manylinux wheel)
- `tokenizers==0.21.4`
- `libgomp1`

실행 중 네트워크는 없다. 가중치와 이웃 풀은 이미지에 포함된다.

## 모델 라이선스

인코더는 `sentence-transformers/all-MiniLM-L6-v2`의 공개 Apache-2.0 가중치를
int8 ONNX로 넣어 프롬프트 임베딩에만 쓴다. 업스트림:
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

포함 파일 SHA-256:

| 파일 | SHA-256 | 용도 |
| --- | --- | --- |
| `src/ossp_router/resources/minilm/model_quantized.onnx` | `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` | int8 MiniLM (22,972,370 bytes) |
| `src/ossp_router/resources/minilm/tokenizer.json` | `754fbace50a65eb13073189fde35f561d96d630920b6a65bbf8dbadf9a4896c3` | WordPiece tokenizer, MAXLEN 128 |
| `src/ossp_router/resources/emb-train-128.npy` | `595967994aa023806682c21052b2fe9daf5a80fd06cbac7316d83f2535f48309` | Train 1,760 이웃 임베딩 |
| `src/ossp_router/resources/runtime-bundle.json` | `33a1d4f943258f86d4e447df35cf37cb99d8fe4845f64c834fbc34c0bacdf8a2` | 버킷 통계·kNN 메타·safety |

빌드 시 설치 (실행 중 다운로드 없음): NumPy 2.2.6 (BSD-3-Clause),
ONNX Runtime 1.20.1 (MIT), tokenizers 0.21.4 (Apache-2.0), Debian `libgomp1`.

결과보고서 붙임2에는 실행 이미지에 MiniLM이 탑재되어 있다고 적는다.
