# ExoVision AI

> NASA의 Kepler, K2, TESS 관측 데이터를 통합해 외계행성 후보를 판별하는 머신러닝 프로젝트

**NASA Space Apps Seoul 2025 해커톤** 참가 프로젝트입니다.

![ExoVision 프로젝트 표지](docs/images/presentation/01-exovision-cover.png)

서로 다른 세 우주망원경의 데이터를 하나의 학습 가능한 형태로 통합하고, 관측 대상의 물리적 특성을 바탕으로 `CONFIRMED`, `FALSE POSITIVE`, `CANDIDATE`를 판별하는 계층형 분류 시스템을 구현했습니다.

## 프로젝트 배경

외계행성 탐사 데이터에서 `CANDIDATE`는 일반적인 정답 클래스와 성격이 다릅니다. 아직 최종 상태가 확정되지 않은 중간 라벨이기 때문에, 같은 관측 대상이 후속 검증을 거쳐 `CONFIRMED` 또는 `FALSE POSITIVE`로 변경될 수 있습니다.

즉, `CANDIDATE`는 확인된 행성과 오탐의 특성이 섞인 불확실한 집합이며 현재 데이터만으로 참값을 완전히 알기 어렵습니다. 이 특성 때문에 단일 3-class 모델만으로 세 클래스를 안정적으로 구분하는 데 한계가 있었습니다.

ExoVision AI는 이 문제를 다음 두 단계로 나누었습니다.

1. 판정이 명확한 `CONFIRMED`와 `FALSE POSITIVE`를 먼저 분류
2. 1단계 모델의 확신도가 낮은 경우 별도 모델로 `CANDIDATE` 여부 판별

![외계행성 탐색의 문제와 프로젝트 필요성](docs/images/presentation/02-problem-and-need.png)

## 프로젝트 목표

- Kepler, K2, TESS 데이터의 구조와 단위를 하나의 기준으로 통합
- 물리 법칙과 데이터 기반 추정을 결합해 대규모 결측치 보완
- 외계행성 판별에 의미 있는 물리 기반 파생 특징 생성
- 과적합을 억제하면서 안정적인 분류 모델 구축
- 불확실한 `CANDIDATE` 라벨의 특성을 고려한 계층형 추론 구조 설계
- 학습된 모델을 웹 서비스에서 사용할 수 있도록 API로 제공

![ExoVision의 핵심 미션과 서비스 방향](docs/images/presentation/03-core-missions.png)

## 주요 도전 과제

### 1. 서로 다른 관측 데이터

세 미션은 컬럼명뿐 아니라 단위와 측정 방식도 서로 달랐습니다.

| 데이터 | 특징 |
| --- | --- |
| Kepler | 장기간 검증된 데이터와 풍부한 항성·행성 특성 보유 |
| K2 | Kepler 후속 미션이지만 일부 컬럼 구조와 단위가 다름 |
| TESS | 현재도 관측이 계속되며 후보 데이터가 많고 일부 핵심 특성이 부족 |

데이터 규모와 완성도, 검증 기간을 고려해 Kepler 형식을 통합 기준으로 선택하고 K2와 TESS를 동일한 스키마로 변환했습니다.

### 2. 대규모 결측치

통합 직후 데이터에는 총 `90,142개`, 약 `15.13%`의 결측값이 존재했습니다. 단순 평균 대체는 천체의 물리적 관계를 훼손할 수 있으므로 다음 순서로 처리했습니다.

```text
물리 법칙 기반 계산
        ↓
머신러닝 회귀 추정
        ↓
조건부 통계 추정
```

### 3. 불확실한 CANDIDATE 라벨

`CANDIDATE`는 오분류된 확정 라벨이 아니라 후속 관측을 기다리는 상태입니다. 따라서 `CONFIRMED`, `FALSE POSITIVE`와 동일한 성격의 정답으로 간주하면 클래스 간 경계가 흐려지고 전체 성능이 낮아집니다.

## 데이터 통합

NASA Exoplanet Archive의 세 관측 데이터셋을 사용했습니다.

| 데이터 출처 | 샘플 수 | 비율 |
| --- | ---: | ---: |
| Kepler | 9,564 | 45.0% |
| K2 | 4,004 | 18.8% |
| TESS | 7,703 | 36.2% |
| **전체** | **21,271** | **100%** |

최종 라벨 분포는 다음과 같습니다.

| 클래스 | 샘플 수 | 비율 |
| --- | ---: | ---: |
| CANDIDATE | 8,592 | 40.4% |
| FALSE POSITIVE | 6,329 | 29.8% |
| CONFIRMED | 6,328 | 29.7% |
| REFUTED | 22 | 0.1% |

### 스키마 및 단위 통일

- 물리적으로 같은 의미를 가진 컬럼을 Kepler 기준 이름으로 매핑
- 각 데이터의 라벨 체계를 공통 클래스 체계로 변환
- K2의 통과 깊이를 `%`에서 `ppm`으로 변환
- 데이터 출처를 식별할 수 있는 구분값 추가
- 중복되거나 결측률이 지나치게 높고 정보량이 낮은 컬럼 제거

## 결측치 처리

### 물리 법칙 기반 계산

측정값 사이의 물리적 관계를 이용해 결측치를 우선적으로 계산했습니다.

- 케플러 제3법칙을 이용한 궤도 반장축 계산
- 뉴턴의 중력 관계를 이용한 항성 질량과 표면중력 계산
- 행성·항성 반지름의 면적비를 이용한 통과 깊이 계산
- 궤도 기하학을 이용한 충격 매개변수 계산
- 역제곱 법칙을 이용한 입사 플럭스 계산
- 복사 평형 관계를 이용한 행성 평형 온도 계산

이 과정으로 7개 주요 특성에서 `13,463개`의 결측값을 보완했습니다.

### 머신러닝 회귀 추정

물리식만으로 계산하기 어려운 값은 Random Forest Regressor를 이용해 관련 특성으로부터 추정했습니다.

- 행성 반지름
- 항성 유효 온도
- 통과 지속시간

### 조건부 통계 추정

궤도 이심률처럼 조건에 따라 분포가 달라지는 값은 주기 등 관련 정보에 따라 추정하고, 항성 금속성·나이처럼 직접 계산하기 어려운 값은 데이터 출처와 분포를 고려해 보완했습니다.

### 전처리 결과

| 항목 | 처리 전 | 처리 후 | 개선 결과 |
| --- | ---: | ---: | ---: |
| 전체 결측값 | 90,142 | 19,967 | 77.8% 감소 |
| 결측률 | 15.13% | 3.76% | 75.2% 감소 |

최종적으로 `21,271개` 샘플과 `25개` 정제 컬럼을 가진 통합 데이터셋을 구성했습니다.

![Kepler, K2, TESS 데이터 통합과 결측치 복원](docs/images/presentation/04-data-integration.png)

## Feature Engineering

기본적인 행성·항성·궤도 특성에 물리적 의미를 가진 10개 파생 특징을 추가해 총 29개 특징을 모델 학습에 사용했습니다.

| 파생 특징 | 의미 |
| --- | --- |
| Planet–Star Ratio | 행성과 항성의 크기 비율 |
| Orbital Energy | 궤도 반장축 역수 기반 에너지 표현 |
| Transit Signal | 통과 깊이와 지속시간을 결합한 신호 강도 |
| Stellar Density | 항성 질량과 반지름 기반 밀도 |
| Planet Density Proxy | 행성 반지름과 궤도 거리 기반 밀도 근사 |
| Log Period | 궤도 주기의 왜도를 완화한 로그 특징 |
| Log Depth | 통과 깊이의 왜도를 완화한 로그 특징 |
| Log Insolation | 입사 플럭스의 왜도를 완화한 로그 특징 |
| Orbit Stability | 이심률과 충격 매개변수를 결합한 궤도 특징 |
| Transit SNR | 통과 신호 대 잡음비 근사 |

## 모델링 과정

표 형식 데이터에 강한 tree-based 모델을 중심으로 실험했습니다.

- Random Forest
- Extra Trees
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- Soft Voting Ensemble

단순히 가장 복잡한 모델을 선택하지 않고 교차 검증과 학습·테스트 성능 차이를 함께 확인했습니다. PCA와 높은 상관관계 특징 제거도 실험했지만, 물리적 의미가 있는 정보가 손실되면서 성능이 낮아졌습니다.

최종적으로 강한 정규화를 적용한 CatBoost가 판정이 명확한 두 클래스를 가장 안정적으로 구분했습니다.

## 최종 2-Model Architecture

```mermaid
flowchart TD
    A["관측 데이터 입력"] --> B["Model 1: 확정 행성 vs 오탐"]
    B --> C{"확신도 ≥ 0.96"}
    C -->|Yes| D["Model 1 결과 반환"]
    C -->|No| E["Model 2: 후보 여부 판별"]
    E -->|Candidate| F["CANDIDATE 반환"]
    E -->|Not Candidate| D
```

### Model 1: Confirmed vs False Positive

- 알고리즘: CatBoost
- Test Accuracy: **89.49%**
- 5-Fold CV: **89.51% ± 0.55%**
- Train–Test Gap: **1.04%p**

### Model 2: Candidate Detection

- 알고리즘: CatBoost + XGBoost + LightGBM Voting Ensemble
- Test Accuracy: **74.39%**
- Train–Test Gap: **1.98%p**

### Integrated System

- 3-Class Accuracy: **70.86%**
- Confidence Threshold: **0.96**
- Model 1 직접 판정 비율: **22.8%**

| 클래스 | 문서상 분류 성능 |
| --- | ---: |
| CONFIRMED | 73.58% |
| FALSE POSITIVE | 75.29% |
| CANDIDATE | 65.58% |

![2단계 분류 모델의 성능과 주요 인사이트](docs/images/presentation/05-model-results.png)

## 모델 해석

세 모델의 중요도를 종합했을 때 다음 특성이 판별에 큰 영향을 미쳤습니다.

| 순위 | 특성 | 중요도 | 해석 |
| ---: | --- | ---: | --- |
| 1 | 행성 반지름 | 13.68% | 통과 신호 크기와 직접적으로 연결되는 핵심 지표 |
| 2 | 적위 | 8.06% | 관측 위치와 미션별 관측 편향의 영향을 반영 |
| 3 | 항성 금속성 | 6.26% | 행성 형성 가능성과 관련된 항성 특성 |
| 4 | 행성·항성 크기 비율 | 5.87% | 통과 깊이에 영향을 주는 물리적 비율 |
| 5 | 행성 밀도 근사 | 5.24% | 행성 크기와 궤도 거리의 결합 정보 |

## AI Service

학습된 모델을 다른 서비스에서 사용할 수 있도록 FastAPI 기반 추론 API를 구현했습니다.

- Beginner Mode: 핵심 5개 값만 입력하고 나머지 특성은 자동 보완
- Expert Mode: 모델에서 사용하는 29개 값을 직접 입력
- 외계행성 상태 예측 API
- 미션별·통합 데이터 통계 API
- 모델 로드 상태를 확인하는 Health Check
- Swagger와 ReDoc 기반 API 문서 제공

![초보자와 전문가를 위한 입력 모드](docs/images/presentation/06-beginner-expert-modes.png)

## 결과 요약

- Kepler, K2, TESS 데이터 **21,271개 통합**
- 데이터셋별 컬럼명·단위·라벨 체계 표준화
- 결측값 **90,142개 → 19,967개**, 77.8% 감소
- 천체물리학 관계를 반영한 10개 파생 특징 설계
- CONFIRMED vs FALSE POSITIVE 이진 분류 정확도 **89.49%**
- 5-fold 교차 검증 **89.51% ± 0.55%**
- 과적합 격차 **1.04%p**로 감소
- CANDIDATE를 별도로 다루는 confidence 기반 2-model pipeline 구현
- FastAPI 기반 초보자·전문가용 추론 인터페이스 구현

## 한계

- `CANDIDATE`는 최종 판정이 아닌 중간 상태이므로 현재 특징만으로 참값을 완전히 학습하기 어려움
- 통합 후에도 약 3.76%의 결측값이 남아 있음
- 일부 파생 특징에 극단적인 이상치가 존재함
- 망원경별 관측 범위와 측정 방식의 차이로 인한 domain bias가 존재함
- 확정적인 외계행성 판별에는 분광 분석과 Light Curve 원본, ExoFOP·TFOP 등의 후속 관측 정보가 필요함
- 본 모델은 관측 우선순위를 보조하는 도구이며 천문학적 확정 판정을 대체하지 않음

## 향후 개선 방향

- Light Curve 시계열 데이터를 활용한 1D CNN·Transformer 모델 실험
- 분광 및 후속 관측 데이터 추가
- 불확실성이 높은 표본을 우선 검증하는 Active Learning 적용
- 망원경별 Domain Adaptation 검토
- MICE·KNN 기반 결측치 처리 방식 비교
- 클래스별 Recall과 불확실성 calibration을 고려한 평가 고도화

## Tech Stack

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Matplotlib
- Seaborn
- FastAPI
- Pydantic
- Uvicorn
- Joblib

## Repository Structure

```text
ExoVision-AI/
├── ai-service/          # FastAPI 기반 모델 추론 서비스
├── data_preprocessing/  # 데이터 통합 및 결측치 처리
├── datasets/            # 원본·통합·전처리 데이터
├── docs/                # 분석 및 프로젝트 상세 문서
├── model/               # 학습된 모델과 설정값
├── model_code/          # 최종 계층형 분류 모델
└── trial/               # 모델·전처리 실험 기록
```

## 상세 문서

- [외계행성 분류 파이프라인](docs/EXOPLANET_PIPELINE_README.md)
- [AI 모델 핵심 정리](docs/ai.md)
- [프로젝트 종합 발표 자료](docs/프로젝트_종합_발표자료.md)

## 활용 가능성

ExoVision AI는 외계행성 여부를 최종 확정하는 시스템이 아니라, 대규모 관측 데이터에서 후속 관측 가치가 높은 대상을 선별하는 의사결정 보조 시스템을 지향합니다.

모델의 확신도와 후보 판별 결과를 활용하면 제한된 망원경 관측 시간을 우선순위가 높은 후보에 배분하고, 연구자가 추가로 검토할 대상의 범위를 줄이는 데 활용할 수 있습니다.

---

**NASA Space Apps Seoul 2025 Hackathon · Team Exo-Vision**
