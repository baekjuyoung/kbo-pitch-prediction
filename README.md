# KBO Pitch Prediction

LG Aimers 9기에서 진행한 KBO 데이터를 활용한 머신러닝 기반 제구 성공 확률 예측 프로젝트입니다.

야구 경기 데이터를 분석하고 투수와 타자의 기록, 경기 상황 등을 활용하여 투구별 제구 성공 확률을 예측하는 모델을 개발했습니다. 데이터 전처리, 특성 생성, 모델별 성능 비교 및 앙상블을 통해 예측 성능을 개선하고자 했습니다.

- 활동: LG Aimers 9기
- 기간: 2026.08
- 주제: KBO 데이터를 활용한 제구 성공 확률 예측

<br>

## Tech Stack

### Language
- Python


### Data Analysis
- Pandas
- NumPy


### Machine Learning
- CatBoost
- LightGBM (모델 비교 및 중간 실험)


### Version Control
- Git
- GitHub

<br>

## 주요 기능

### 데이터 전처리 및 분석
- KBO 야구 경기 데이터 전처리
- 탐색적 데이터 분석을 통한 데이터 특성 파악
- 경기 상황 및 투구 관련 변수 분석


### Feature Engineering
- 투수 및 타자의 시즌별 기록 활용
- 구종별 투구 비율 및 경기 상황을 반영한 특성 생성
- 다양한 특성 조합을 활용한 예측 성능 비교


### 모델 학습 및 성능 개선
- CatBoost와 LightGBM을 활용한 모델 비교 실험
- 다양한 특성 조합 및 모델 설정 실험
- 서로 다른 Seed를 적용한 CatBoost 모델 학습
- 16개의 CatBoost 모델을 활용한 앙상블 구성


### 최종 예측
- 입력 데이터 전처리 및 특성 생성
- 학습된 모델을 활용한 제구 성공 확률 예측
- 앙상블을 통한 최종 예측 결과 생성

<br>

## 최종 모델 구성

최종 제출 모델은 서로 다른 Seed를 적용한 16개의 CatBoost 모델을 결합한 앙상블 방식으로 구성했습니다.

단일 모델에 의존하기보다 여러 모델의 예측 결과를 결합하여 예측 성능과 안정성을 개선하고자 했습니다.

<br>

## 프로젝트 구조

```text
kbo-pitch-prediction/
├── model/
│   ├── *.cbm
│   └── *.json
├── script.py
├── requirements.txt
├── .gitignore
└── README.md
```

- `model/`: 학습된 CatBoost 모델 및 예측 관련 설정 파일
- `script.py`: 데이터 전처리, 특성 생성 및 최종 예측 코드
- `requirements.txt`: 프로젝트 실행에 필요한 Python 라이브러리
- `.gitignore`: 데이터 및 불필요한 파일의 Git 추적 방지

<br>

## 데이터 공개 안내

본 저장소는 프로젝트의 최종 예측 코드와 학습된 모델을 기록하기 위해 작성되었습니다.

대회 제공 데이터 및 데이터 관련 CSV 파일은 포함하지 않았습니다. 따라서 저장소에 포함된 파일만으로는 기존 예측 환경을 완전히 재현할 수 없습니다.

