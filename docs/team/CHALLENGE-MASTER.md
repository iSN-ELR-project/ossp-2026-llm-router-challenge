<!--
SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
SPDX-License-Identifier: Apache-2.0
-->

# SKT Efficient LLM Routing Challenge — 마스터 정리

> 공식 과제 페이지 + 공개 레포(`github.com/sktelecom/ossp-2026-llm-router-challenge`) 대조 확정판.
> 작성 2026-08-11. 우리 실험 결론까지 통합. 미결 항목은 §9.
>
> **이 포크 제출본 (2026-08-27)**: 프로토타입 Gate 5 A-hedged MiniLM 런타임을 경로만 바꿔 옮겼다.
> 파일 매핑·컨테이너·라이선스는 [04-submitted-runtime.md](./04-submitted-runtime.md).

---

## 0. 한 줄 요약
프롬프트만 보고(모델 호출·이력 없이) **3개 후보 모델 중 하나를 선택**해, **총합 예산** 안에서 답변 품질 평균을 최대화하는 **오프라인 라우터**를 만든다. 저예산 tier(Fast·Balanced) 가중치가 높다. 제출은 **arm64 Docker**(2코어·2GiB·90초·네트워크/GPU 없음). 마감 **2026-08-27 18:00 KST**.

---

## 1. 목표 (Mission)
- "쉬운 문제는 싸게, 어려운 문제만 비싸게" — 한정 예산에서 최소 비용·최고 품질.
- **저예산 모드에서 배차를 얼마나 잘하는지가 최중요 평가 포인트.**
- 결과물: **재현 가능·OSI 오픈소스** 라우터.

---

## 2. 규칙·제약 (공식 페이지 + 레포 확정 — 이전 "레짐 이원화" 해소됨)
| 규칙 | 내용 |
|---|---|
| 선택 방식 | 프롬프트별 **후보 모델 하나만** 단일 선택 (pre-call) |
| 금지 | 모델 호출, 복수 답변 비교, **순차 승급**, 외부 API·네트워크 |
| 입력 | **프롬프트(또는 messages) + budget tier뿐.** 호출 이력·모델 출력·남은 예산 **미제공** → **배치·상태없음 확정** |
| 메타데이터 금지 | 과제명·데이터 출처·문항 ID 등 프롬프트 외 정보로 라우팅 불가 |
| 실행 | 네트워크 없이 로컬 코드. 실행시간은 점수 아니고 **동점 처리 기준** |
| 공개자료 사용 | Train/Dev·비용정책으로 **학습·최적화 가능**(평가 입력엔 프롬프트+tier만) |
| 라이선스 | 전체 소스 OSI 공개, GitHub/HF 게시, AI모델 쓰면 open-weight, 수상시 5년 공개 |

→ **함의**: 정적 배치 최적화(knapsack) 문제. 스트리밍 적응(WISERouter 등) 해당 없음.

---

## 3. 데이터 실체 (레포 확인)
| split | 문항수 | 비고 |
|---|---|---|
| **train** | 1760 (inline 1736 + 외부fetch 24) | 학습용, outcome 공개 |
| **dev** | 880 (868 + 12) | 검증용, outcome 공개 |
| **eval(채점)** | 비공개 | **구성·분포 비공개**, 새 문항 |

- **도메인 = 수학** (DeepMind Mathematics + AIME). ex: "Round -63865955 to nearest hundred thousand", 다항식 미분.
- 각 문항 공개 outcome(**3모델 각각**): `score`(0/0.5/1) · `num_generations`(2) · `input_tokens` · `output_tokens`.
- 비공개: 실제 출력·정답·finish reason·failed gen·운영오류.
- **외부 fetch(24+12)는 AIME/deepmind materialize 필요**(네트워크+pyarrow). inline(1736/868)만으로도 학습·검증 가능.
- ⚠️ **train↔dev 프롬프트 정확중복 0%** (템플릿 4.7%). → 정답 조회표(memorization)는 dev/eval에 **전이 안 됨**.

---

## 4. 비용·예산·채점 (정확값, `configs/routing-policy.v1.json`)
**모델 3종·비용계수** (token_unit = 1,000,000):
| 모델 | 고정 | 입력계수 | 출력계수 |
|---|---|---|---|
| `ax31-light` | 0 | 1 | 4 |
| `ax31` | 0 | 2.127 | 8.509 |
| `axk1-think` | 0 | 6.565 | **26.260** |

```
episode_cost = fixed + input_tokens*in_rate/1e6 + output_tokens*out_rate/1e6
```
- **예산 = 총합(aggregate)**: tier별 = (같은 split 전 문항 `ax31-light` 비용 합) × multiplier.
- **초과 시 해당 tier 0점** (반올림 전 값 비교, 정확히 같으면 통과, 95%↑ 시 `near_budget` 경고).

| tier | 예산비율 | 가중치 |
|---|---|---|
| Fast | 1.25 | **0.4** |
| Balanced | 2.0 | 0.3 |
| Premium | 4.0 | 0.3 |

```
tier_score = (예산통과 시 선택모델 score 합, 초과 시 0) / 문항수
final = (0.4*fast + 0.3*bal + 0.3*prem) / 문항수    # 160자리 Decimal
```
- **동점**: 라우터 컨테이너 레이턴시(prompt→선택JSON) 짧은 순.
- **공식 채점기 로컬 사용 가능**: `PYTHONPATH=src python -m ossp_router.cli self-check --input ... --outcomes ... --submissions ...` (추정 불필요).

---

## 5. 제출 계약 (`docs/RUNTIME.md`, `SUBMISSION.md`)
**컨테이너 인터페이스**:
```
router-run --input /challenge/input/inputs.json --tier {fast|balanced|premium} \
           --output /challenge/output/submission.json
```
- 1회 실행 = 1 tier + 입력 전체 배치. tier당 3회. 출력 = `submission.json`(decisions[]={episode_id, model_id}), 원자적 쓰기.

**HARD 자원 한도**:
| 자원 | 한도 |
|---|---|
| 플랫폼 | **linux/arm64** (Apple Silicon Colima) |
| CPU / 메모리 | **2코어 / 2GiB (스왑 없음)** |
| 실행시간 | **tier당 90초** |
| 프로세스·스레드 | 32 |
| **네트워크·GPU** | **없음** (실행 중 다운로드·외부호출 금지) |
| 이미지 | 병합 FS ≤ 2GiB, OCI 계층 ≤ 1GiB |
| /tmp·출력 | 256MiB / 4MiB(inode 64) |
| 루트FS | 읽기전용, UID 65532 |

**제출물**: fork → `linux/arm64` 이미지 빌드·레지스트리 push(`@sha256:` 다이제스트) → 루트에 `submission-ossp-skt.json`(schema_version, challenge_id, repository_url, commit_sha, image_digest, primary_license) 커밋 → 결과보고서에 커밋 스냅샷 URL.

→ **함의**: GPU 서빙 전부 불필요. **경량 CPU(numpy 오프라인 학습 / stdlib 런타임)**. torch·MiniLM은 이미지·시간 한도 위험 → **선형모델+해석가능 특징**.

**2026-08-13 정정 (공식 문서 원문 확인)**: "런타임 stdlib만"은 공식 규칙이 아니라 우리 자체 제약이었다. `docs/RUNTIME.md`가 **공개 의존성의 빌드타임 설치를 명시 허용**하고 기준 Dockerfile은 "가장 단순한 예시"일 뿐. numpy+onnxruntime+int8 인코더 ship 합법(라이선스 기록 조건). 단 **진짜 한도는 시간**: `tools/check_runtime.py` 워크로드는 train+dev 합본 **2,640문항/90초/tier**. 실측(2코어, int8 MiniLM, no-pad 동적패딩): MAXLEN 256=176s 탈락, **128=66s 통과 → 런타임 스펙으로 채택**(절단 비용 train-OOF −0.0015~−0.0029, 4조건 부호 일관·CI는 0 포함). 부수 발견: embed_all.py가 no_padding 미호출 → 기존 v3 임베딩 전부에 [PAD]가 mean pooling에 섞임(cos 평균 0.741로 임베딩은 크게 다르나 라우팅 점수는 중립 실증). kNN 하이퍼파라미터 group-OOF 재조정(사전등록 25 arm, K×BLEND×가중+en-other전역): **채택 기준 충족 없음 → K=16/BLEND=0.5/sim³ 유지**. 유일한 일관 축은 BLEND(0.3<0.5<0.7 순으로 좋음, 최상위 +0.0027 CI하한 −0.0001) = 누수 없는 OOF에서 kNN 신호는 가정보다 약함. K·가중방식은 무신호, en-other 전역이웃 무효과.

**2026-08-13 Gate 5 — 제출 구성 갱신**: dev 비용진단(승인 열람)으로 balanced 마진 붕괴의 주범이 **think heavy-tail 단발**(belebele 1건 32,787토큰이 cap 5.8pp 잠식)로 확정 → 구조수정 "think cost_hi = max(kNN, 버킷 p95)" 도입. **새 확정 구성: 128-nopad MiniLM kNN + think 꼬리할증 + safety 1.00/1.06/1.06 = dev880 0.6907 / dev868 0.6997, 6채점 전 tier 예산 통과.** Gate 4에서 죽었던 safety 1.00을 꼬리할증이 868-생존 형태로 회수(종전 0.6895는 ship 불가였음). 상세는 DECISION_PROTOCOL Gate 5.

**2026-08-13 Gate 5b — fast 헤지 반영 최종 구성(A-hedged)**: 자체 비판에서 fast@1.00의 train-OOF 파산확률 15.2%(최대가중 tier)가 지목됨 → fast tier 한정 mid 승급가격 p90 할증 추가(사전등록 6 arm 중 규칙 선택, bust 0.0%/마진 9.6%로 개선). **최종: + fast-mid p90 할증 = dev880 0.6877 / dev868 0.6967** (측정 −0.0030을 지불하고 fast 파산 리스크 제거 — fast 전멸 시 손실 ~0.26이라 eval 파산확률 1.2% 이상이면 이득). 숫자 계보: dev 열람 5회차의 선택 결과로 낙관 편향 내재, 결과보고서에 계보 명시할 것. 코드 `ourrouter/catknap_hedge.py`, 산출물 `build/artifact-train-p90.json`, `build/gate5b/`. 또한 v3의 dev 0.6895는 kNN scores 주입 필요(동일 safety에서 순수 catknap 대비 배차 137~233건/tier 차이) → stdlib 런타임으로는 확정구성 재현 불가였음. `build/catknap/artifact-full.json`(knn-scores-dev의 bucket prior 원본)은 유실 — bit-exact 복원 대신 재현가능 파이프라인으로 전환, 다음 dev 발사 때 end-to-end 확정.

---

## 6. 우리 실험 결론 (이 문제의 본질 — 전수탐색으로 확정)
**실측 지형도 (dev868, 공식 채점기)**:
```
all-light 0.628  <  우리 v1 ~0.68  <  hash-regex@dev880 0.695  <  oracle 0.807
```
1. **예산 = 총합 확정** (per-item이면 routing 무의미). 우리 가정 정답.
2. **진짜 병목 = 비용(output길이) 예측**. `axk1-think`는 정확도 +소폭에 비용 **최대 ~680배**(thinking 폭발, heavy-tail). 추론시 output_tokens 모름 → 예측 필수. **log→expm1은 heavy-tail 과소예측→예산폭발**(재현됨). **raw L2 평균**이 맞음.
3. **conformal 비용상한이 핵심** — greedy가 "예측상 싸 보이는 axk1"(실제 비쌈)을 골라 예산 터뜨림(optimizer's curse). 상한 씌우면 역선택 차단 → fast 통과.
4. **🔑 상향이득(Δscore) out-of-sample 예측 불가** (train corr 0.93 → dev 0 = 순수 암기). 전수탐색: score헤드 abs/delta/clf/**marg(무예측) 전부 0.678~0.682 동률**. → **문항별 라우팅 지능 기여 ≈ 0. all-light→0.68의 +0.05는 전부 "예산배분(얼마나 광범위 상향)"에서 나옴.**
5. **선택정책**: greedy 상향-from-light(안전) > uniform > **lagrange knapsack은 premium 폭발 FAIL**.
6. **안전마진이 승부처**: safety를 dev880 벼랑끝에 맞춘 hash-regex는 **dev868(shift 모사)에서 세 tier 전부 0점**. 우리 보수적 train-freeze는 0.68 유지. **eval은 비공개 shift → 안전한 쪽이 이김.**
7. **견고한 천장 = ~0.68**. 초과하려면 (a) delta 예측하는 무거운 특징(컨테이너 금지) 또는 (b) 암기/벼랑끝(eval死) — 둘 다 막힘. **0.80 목표는 정직하게 도달 불가**(oracle은 delta를 알아야 가능).

**확정 제출후보 아키텍처**:
```
해석가능 특징(길이·math기호·숫자자릿수·모듈키워드·정규식, 해시 X ← 암기방지)
 → ridge 헤드: score(또는 P correct) + input/output_tokens  (선형 = stdlib 이식)
 → cost = L2평균 + train debias + conformal 상한(역선택 차단)
 → all-light서 greedy 상향 (Δscore/Δcost 순, 예산 상한 내)
 → safety를 train에 보정·freeze (eval shift 대비 보수적, 벼랑끝 금지)
결과: dev868 ~0.68, 세 tier 안전마진. hash-regex는 같은 조건서 0.
```

---

## 7. 해야 할 것 (Roadmap — 마감 D-16, 2026-08-27 18:00 KST)
**Phase A — 라우터 확정 (핵심)**
- [ ] router_v1 최종 설정 동결(§6 아키텍처), 프로토타입 레포로 이동
- [ ] full 880 materialize(AIME) → 최종 dev 점수 공식 확인
- [ ] out-of-fold로 예측기·conformal 정직하게(현재 train in-sample 잔차)
- [ ] safety 타깃 최종 결정 (보수 0.86~0.90, eval shift 마진)

**Phase B — 런타임 이식·컨테이너**
- [ ] 학습(numpy) → `artifact.json`(계수·safety·conformal) 산출, ship 안 함
- [ ] 런타임 `router-run`을 **stdlib만**으로 구현 (artifact 로드→특징→dot→greedy)
- [ ] `container/Dockerfile`(linux/arm64) 빌드, `tools/check_runtime.py`로 90초·2코어·2GiB 통과 확인
- [ ] (선택, 상위권 확정 후만) Go 단일바이너리 포팅 = 동점 레이턴시 보험

**Phase C — 제출**
- [ ] fork → arm64 이미지 빌드·push(`@sha256:`)
- [ ] `submission-ossp-skt.json`(6필드) 루트 커밋
- [ ] 결과보고서(5p 이내, 한글/Word+PDF): 미션·아키텍처·**§6 negative result(라우팅이득=예산배분, 안전성)**·라이선스·SBOM·데모URL
- [ ] osscontest.kr 업로드, 커밋 스냅샷 URL 기재

**결과보고서 핵심 서사** (차별화):
> "라우팅 이득은 문항선택이 아니라 예산배분에서 나온다"(전수탐색 입증) + "conformal 비용상한 + 보수적 안전마진이 비공개 eval에서 벼랑끝 baseline을 이긴다"(hash-regex 붕괴 실증).

---

## 8. 하지 말 것 (검증된 함정)
- ❌ **정답 조회표(train outcome memorization)** — train-dev 중복 0%, eval 전이 0. train 자기채점만 0.80(누수).
- ❌ **벼랑끝 예산(safety 0.95~0.99)** — dev880 튜닝점만 반짝, shift시 tier 0점(hash-regex 실증).
- ❌ **해시 n-gram 고차원 특징** — train 암기, dev 전이 0.
- ❌ **torch/MiniLM/무거운 임베딩** — 이미지·90초 한도 위험 + delta 여전히 예측난망. *(2026-08-13 부분 철회: int8 MiniLM MAXLEN 128은 2,640문항 66s로 한도 내 실측 — §5 정정 참조. "torch·대형 인코더 금지"만 유지)*
- ❌ **log-space cost 예측** — heavy-tail 과소→예산폭발.
- ❌ **밑바닥 Lagrangian knapsack** — premium 예산폭발.
- ❌ **GPU 서빙 트랙** — 제출과 무관(prompt-only 선택기).

---

## 9. 미결·리스크
- **eval 분포**: 비공개. train→dev cost shift ~5-7% 관측 → eval는 더 클 수도. 안전마진 크게.
- **materialize**: full 880/1760은 AIME fetch(네트워크)·pyarrow 필요. 최종 점수용.
- **동점 레이턴시**: 상위권 진입 시에만 Go 포팅 고려.
- **0.68 천장 돌파**: 현재 정직한 방법 없음. 새 공개룰/추가데이터 나오면 재검토.
- 관련 로컬 산출물: `elr-router-srs.md`(SRS), 실험코드 `challenge/router_v1.py`·`sweep.py`(세션 tmp — 레포 이동 대상).
