<!--
SPDX-FileCopyrightText: Copyright 2026 iSN-ELR-project contributors
SPDX-License-Identifier: Apache-2.0
-->

# 실험 발견 요약 (Phase 1 / Phase 2)

> 라우팅 아키텍처 대결 + 비용예측 병목 규명. 재현코드: `experiments/phase1`(CPU 대결), `experiments/phase2`(A.X outcome 생성).
> 데이터: RouterBench(공개 405k) + 자체생성 A.X 3-tier(2420, KMMLU·GSM8K·MMLU·ARC × Light/3.1/EXAONE).

## 실험 셋업
- **후보 3-tier**: A.X-3.1-Light(저) / A.X-3.1(중) / **EXAONE-4.0.1-32B(고, K1 프록시)** — 실서빙 outcome(score·input/output_tokens) 수집.
- **채점 시뮬레이터**(FR-08): tier별 예산(Fast 1.25/Bal 2.0/Prem 4.0, 가중 0.4/0.3/0.3), 초과시 0점. 예산 = ratio × 전량최저가 총비용(가정).
- **정책**: aggregate knapsack(총합예산=B 유력) + 진짜 MCKP oracle(상한).
- **예측기**: baseline / VDAR(retrieval) / MIRT(IRT) / LGBM / UCCI-calibrated(isotonic).

## 핵심 발견

### 1. 아키텍처는 사실상 동점 (피어리뷰가 뒷받침)
RouterBench·자체 A.X 양쪽에서 VDAR/MIRT/LGBM/UCCI 차이가 노이즈 수준. RouterEval(ACL Findings EMNLP 2025)의 "어떤 라우터도 벤치 전반 일관 우위 없음"과 일치. → **예측기 정교함 과투자 불필요.**

### 2. 예산은 총합(aggregate)이 유력 — 두 데이터셋 독립 확증
문항별(per-item) 예산에선 oracle이 all-cheap을 거의 못 이김(라우팅 무의미). 총합 예산에서만 oracle이 크게 앞섬(routing 가치 큼). 대회가 라우팅을 보상하려면 총합 예산이어야 함.

### 3. 진짜 병목 = 비용(output길이) 예측 불확실성, 특히 추론모델
- 추론모델(EXAONE/K1)은 정확도 +소폭인데 **비용 ~120배**(thinking output 폭발, 평균 2000+ 토큰, 고분산).
- 추론 시 라우터는 output_tokens를 **모름 → 예측** 필요. per-item conformal q95 상한(현일 안)은 **안전(위반 0)하지만 과보수** → 저예산 tier가 all-cheap 수준으로 붕괴.
- 낙관(진짜비용 사용) 0.73 vs 현실(예측비용) 0.66 gap의 대부분이 **score가 아니라 cost 예측**.

### 4. ⚠️ aggregate chance-constraint는 매력적이나 취약 (negative result)
- 발상: per-item q95(과보수) 대신 **합의 분산 √(Σσ²)로 제약** → 오차상쇄로 tight. INFORMS/SIAM chance-constrained knapsack + ICLR2024 Conformal Risk Control 기반.
- 570 데이터에선 과보수 손실의 ~89% 회복(vdar 0.667→0.719, 위반0)처럼 보였으나,
- **2420으로 키우자 전 예측기가 위반**. 원인: **√n 상쇄는 노이즈엔 통하나 cost 평균의 체계적 bias는 n으로 누적** → 스케일에서 마진(√n)이 못 따라잡음. "데이터↑→안정" 가설 반증됨.
- **결론: per-item conformal(predC)이 견고한 안전 기준선**(위반 0, 최고 lgbm|predC≈0.68). aggregate chance는 bias·scale에 취약.

## 검증된 SOTA / 리더보드
- 벤치: **RouterBench**(OpenReview), **RouterEval**(ACL Findings EMNLP 2025). 리더보드: **RouterArena**(라이브, 27라우터, oracle gap 큼).
- 관련 원전(피어리뷰): CQR(NeurIPS'19), Conformal Risk Control(ICLR'24), Response Length Perception(NeurIPS'23), Learning-to-Rank Scheduling(NeurIPS'24), Stochastic Knapsack(INFORMS Op.Res), Robust CCKP(SIAM J.Opt).
- 참고(preprint, 낮은 신뢰): UCCI·CP-Router·RACER·ProD·TIE — 방향 참고용.

## 5. 후속 실험: 편향보정 aggregate(chanceU) → 엄격검증에서 반증 (rigorous.py)

**동기**: 4번의 chanceC 취약성이 cost 평균 μ의 편향(lognormal-moment 추정) 때문일 것 → raw output_tokens L2회귀 + calibration 편향보정한 μ(chanceU)로 재시도.

**1차(순진한) 결과**: 2420 데이터에서 lgbm|chanceU 0.7236(위반 0), predC 0.6771 능가처럼 보임.

**엄격 재검증**(4개 결함 수정): ① 위반율을 300 부트스트랩 draw로 측정 ② out-of-fold cal(예측기를 fit에만 학습) ③ κ를 배포크기로 보정 ④ 경험적 aggregate 보정. 결과:

| 정책 | weighted | Fast 위반율 | Bal | Prem |
|---|---|---|---|---|
| predC | **0.6651** | **0%** | 0% | 0% |
| chanceU | 0.6417 | **21.3%** 🔴 | 1.7% | 2.3% |
| oracle* | 0.8047 | — | — | — |

- **chanceU 기각**: Fast tier(가중치 0.4, 최고)가 **21% 위반**(목표 ε=5%의 4배). "위반 0"은 단일 draw의 운. 위반 반영하면 성능도 predC보다 낮음.
- **원인**: Fast 예산(1.25×)이 극빡빡 → aggregate의 √n 상쇄가 얇은 마진에서 무력 + κ 보정이 leak/shift로 test에서 안 지켜짐.
- **교훈(방법론)**: chance-constraint의 "안전"은 **단일 test로 측정 불가** — 다중 draw 위반율 필수. 순진한 측정+leak+크기불일치가 전부 낙관 편향.

## 정설 (실험 arc 최종 결론)
> **비용 안전정책 = per-item conformal(predC).** 진짜 finite-sample coverage 보장 + 전 tier 위반 0 + aggregate 우회로(chanceC/chanceU)보다 실질 우수. aggregate chance-constraint는 매력적이나 **Fast(최고가중) tier에서 구조적으로 무너짐** — 엄밀검증으로 반증됨.
> **정정된 레버**: 제약 조이기가 아니라 **더 나은(무편향+저분산) output길이 예측**(ProD/heavy-tail)이나 데이터 규모. 단 Fast tier 한계는 남음.
> **방법론 교훈**: chance-constraint 안전주장은 다중 draw 위반율로만 검증. leak 제거(out-of-fold), 배포크기 κ 필수.
