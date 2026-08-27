<!--
SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
SPDX-License-Identifier: Apache-2.0
-->

# 요구 명세서 (SRS) — Efficient LLM Routing 라우터

> 구조: IEEE 830 준용 · 요구사항 ID + MoSCoW 우선순위
> 대회 규격(budget tier·규칙·후보모델·미확정 사항 Q1~Q6·레짐 이원화)은 [01-challenge-overview.md](./01-challenge-overview.md) 참조.

---

## 1. 서론

### 1.1 목적
프롬프트와 budget tier만 보고 후보 LLM 중 **하나를 선택**하는 오픈소스 라우터를 개발·제출한다.
평가 함수: `0.4·Score(Fast) + 0.3·Score(Balanced) + 0.3·Score(Premium)`, tier별 예산 초과 시 해당 tier 0점. (상세: [01 §3](./01-challenge-overview.md#3-budget-tier평가-방식))

### 1.2 범위 — 하는 것 / 안 하는 것
| 한다 | 안 한다 (규칙상 금지) |
|---|---|
| 프롬프트+tier → model ID 1개 출력 | 모델 호출, 복수 답변 비교, cascade/순차 승급 |
| 공개 Train/Dev + 비용 정책으로 오프라인 학습 | 외부 API·네트워크 접근 (추론 시) |
| 로컬 CPU/GPU에서 자립 실행 | 과제명·출처·문항 ID 등 메타데이터 피처 사용 |

### 1.3 용어
- **outcome**: 공개 데이터의 모델별 사전 실행 결과 (`score`, `num_generations`, `input_tokens`, `output_tokens`)
- **budget tier**: Fast(1.25) / Balanced(2.0) / Premium(4.0) — 기준 단위 미확정 ([01 §8 Q1](./01-challenge-overview.md#8-미확정-사항-q1q6))
- **pre-call routing**: 모델 실행 전에 배차를 확정하는 방식 (레짐 A의 유일 허용 방식)

---

## 2. 전반적 설명

### 2.1 제품 관점
```
입력: {prompt | messages[], budget_tier}
        │
   [피처 추출: 임베딩 + 통계 피처]
        │
   [예측기: 모델별 기대 품질 ŝ_m, 기대 비용 ĉ_m]
        │
   [tier별 정책: 예산 제약 하 기대점수 최대화]
        │
출력: model_id (정확히 1개)
```

### 2.2 사용자
- 1차: 챌린지 운영자 (자동 채점 파이프라인이 라우터를 배치 실행)
- 2차: 오픈소스 사용자 (5년 공개 유지 의무 → 재현 가능해야 함)

### 2.3 제약조건
- OSI 승인 라이선스, GitHub/HF 공개, 사용 모델은 open-weight 이상
- 실행시간은 동점 처리 기준 → 가벼울수록 유리하나 점수 자체엔 미반영
- 개발 인프라: 동국대 server2 (A6000×7), vLLM. 후보 모델(A.X-3.1-Light/3.1)은 HF Apache-2.0 공개라 직접 서빙 가능 — 자체 검증용 오라클(제출물 아님)

> **설계 분기 주의**: 대회 규칙이 레짐 A(모델 호출 금지)/레짐 B(순차 호출 허용)로 이원화되어 있다([01 §7](./01-challenge-overview.md#7-️-규칙-이원화-레짐-ab)). 본 명세는 **정책 레이어만 교체 가능하게** 설계한다 — 예측기·시뮬레이터(FR-04/05/08)는 레짐 무관 공통 자산, 정책(FR-06)만 레짐별로 교체.

---

## 3. 세부 요구사항

### 3.1 기능 요구사항 (FR)
> ⚠️ FR-01·FR-06은 레짐 A(단일 선택) 전제. 레짐 B 확정 시 순차 정책 요구사항으로 대체 (FR-04/05/08/09는 레짐 무관 유지).

| ID | 요구사항 | 우선순위 | 검증 방법 |
|---|---|---|---|
| FR-01 | 프롬프트 문자열 또는 대화 메시지 배열 + tier를 입력받아 후보 model ID **정확히 1개**를 출력 | Must | 공개 규격 I/O 테스트 |
| FR-02 | 동일 입력에 동일 출력 (결정론) | Must | 반복 실행 diff |
| FR-03 | 추론 시 네트워크 접근 0회 — 임베딩·가중치 전부 로컬 번들 | Must | 네트워크 차단 환경 실행 |
| FR-04 | 프롬프트별 **모델별 기대 품질** ŝ_m(x) 예측 | Must | dev set 예측 성능 (Q3 확정 후 지표 결정) |
| FR-05 | 프롬프트별 **기대 비용** ĉ_m(x) 예측 — 핵심은 output_tokens 예측 | Must | dev set MAE / 분위 보정 |
| FR-06 | tier별 정책: 예산 제약 하 Σŝ 최대화. 정책 파라미터는 tier당 스칼라(임계값/λ) 수준으로 단순 유지 | Must | dev 시뮬레이터 점수 |
| FR-07 | **예산 안전마진**: dev 기준 사용률 상한(예: 95%) 설정 + 분포 이동 스트레스 테스트(부트스트랩 리샘플) 통과 | Must | 부트스트랩 1천회 초과확률 < 1% |
| FR-08 | **로컬 채점 시뮬레이터**: 공개 outcome + 비용 정책으로 운영자 채점 재현 (모든 실험의 전제 도구) | Must | 공개 규격 문서와 대조 |
| FR-09 | 학습 재현 스크립트: 공개 Train/Dev에서 예측기 재학습 → 동일 아티팩트 생성 | Must | 클린 클론 재실행 |
| FR-10 | 멀티턴 대화 입력 처리 (마지막 턴 + 문맥 요약 피처) | Should | 멀티턴 dev 샘플 |
| FR-11 | 한국어/영어 혼합 입력 대응 (다국어 임베딩) | Should | 언어별 dev 분할 성능 |
| FR-12 | tier를 별도 모델 3개가 아닌 **단일 예측기 + tier별 λ**로 처리 | Should | 코드 구조 리뷰 |

### 3.2 비기능 요구사항 (NFR)
| ID | 요구사항 | 우선순위 |
|---|---|---|
| NFR-01 | 추론 지연: 문항당 수십 ms 오더 (동점 승부처, CPU-only 가정 설계) | Should |
| NFR-02 | 라우터 총 크기: 임베딩 포함 수백 MB 이내 (경량 open-weight 임베딩 + GBM/선형 헤드) | Should |
| NFR-03 | 라이선스: 전체 코드 OSI (Apache-2.0 권장), 의존성·모델 출처 명시 | Must |
| NFR-04 | 5년 공개 유지 가능한 저장소 구조 (GitHub, 릴리스 태그로 제출 버전 고정) | Must |
| NFR-05 | 의존성 최소화: python stdlib + numpy/sklearn급, 무거운 프레임워크 지양 | Could |

---

## 4. 필요 지식·노벨티 — 논문에서 얻을 것

### 4.1 필독 (기존 기법의 뼈대)
| 논문 | 얻을 것 |
|---|---|
| **RouteLLM** (Ong et al. 2024) | 2모델 win-rate 예측 라우터의 표준 레시피. baseline |
| **HybridLLM** (Ding et al. 2024) | 품질 격차(quality gap)를 확률 라벨로 만드는 법 — score 이진(Q3)일 때 라벨 설계 |
| **FrugalGPT** (Chen et al. 2023) | 비용-품질 프론티어 프레이밍. 레짐 B(순차) 시 정책 핵심 참고 |
| **RouterBench** (Hu et al. 2024) | 라우팅 평가 방법론(비용-품질 곡선, AIQ). FR-08 시뮬레이터 설계 |
| **Meta-Generation 서베이** (Welleck et al. 2024, 주최 참고자료) | 출제자 세계관. num_generations가 암시하는 sampling 채점 |
| **Inference Scaling Laws** (Wu et al. 2024, 주최 참고자료) | compute-optimal inference — num_generations가 outcome에 있는 이유, Q3 직결 |

### 4.2 차별화 후보 (노벨티 소스)
| 아이디어 | 근거 논문 | 왜 공백인가 |
|---|---|---|
| **비용을 상수가 아닌 확률변수로**: 프롬프트별 output length 분포 예측 → 기대비용 + 상위분위 리스크로 예산 관리 | length-prediction 계열(S3/DynamoLLM류 서빙) | 기존 라우팅 대부분 모델당 비용을 상수 취급. 추론모델(K1급) 후보면 output 폭발 → 승부처 |
| **tier = 라그랑주 승수**: 단일 (품질,비용) 예측기 + tier별 λ만 교체. 예산 총합이면(Q1) dev에서 λ 이분탐색 | 제약 MDP / Lagrangian relaxation + CARROT (2025) | 3-tier를 분류기 3개로 푸는 것보다 단순·강건·설명 가능 |
| **IRT(문항반응이론) 난이도 모델링**: 문항 난이도 θ·모델 능력 β 공동 추정 | IRT-Router (2025), EmbedLLM (2024) | "난이도 파악"의 원리적 정식화. 해석 가능성 = 발표 점수 |
| **한국어 특화 피처**: 한국어 임베딩 + 코드/수식 감지 휴리스틱 | KMMLU/KoBEST 문헌 | 글로벌 라우팅 연구는 영어 중심. 평가셋 한국어 비중(Q5) 적중 시 큰 격차 |

### 4.3 읽는 순서
1. 주최 참고자료 2편(Welleck 서베이 → Wu scaling laws): 출제 의도 역산, num_generations·score 구조 가설
2. RouteLLM + RouterBench: baseline·시뮬레이터(FR-08) 즉시 제작
3. CARROT / IRT-Router / EmbedLLM (2025~): 최신 기법 서베이 후 노벨티 축 1개 확정
4. 공개 저장소 규격 공개 시 Q1~Q6 확정 → 본 문서 갱신

---

## 5. 성공 기준
1. **예산 초과 0건** (어떤 tier에서도 0점 방지) — 최우선
2. Fast tier에서 baseline(전량 최저가 모델) 대비 유의미한 품질 상승
3. 클린 환경 재현 성공 + OSI 라이선스 요건 충족
4. 노벨티 1개 이상을 시뮬레이터 수치로 입증 (측정한 수치만 주장)
