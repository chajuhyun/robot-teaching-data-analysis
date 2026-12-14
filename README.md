<div align="center">

# 제조 로봇 작업 단계 인식: 점수 0.93이 0.37이 되기까지

**로봇 관절 센서 시계열로 작업 단계를 인식하기 전에, 검증 방식부터 의심한 EDA와 1D-CNN 실험**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?logo=mysql&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)

</div>

## 데이터

AI Hub "제조 공정 자동화 구현 로봇 티칭 데이터"를 사용했어요. 데이터는 라이선스 때문에 레포에 넣지 않았어요.

| 항목 | 내용 |
|---|---|
| 규모 | CSV 324개, 372,562행, 시나리오 108개 (같은 시나리오를 3회 반복) |
| 환경 | 가상(Sim) 249개 파일 / 실제(Real) 75개 파일 |
| 신호 | 관절 6개의 각도·속도·토크·가속도, 손끝 위치, 약 0.1초 간격 |
| 라벨 | 동작 이름 95종 → 정리하면 65종 → 동작 규칙으로 묶어 **10개 작업 단계** |

## 핵심 발견: 데이터 누수

같은 모델이라도 데이터를 어떻게 나누느냐에 따라 점수가 완전히 달라졌어요. (작업 단계 10종, Macro F1)

| 분할 방식 | Macro F1 |
|---|---|
| 행을 무작위로 분할 | **0.93** |
| 시나리오 단위로 분할 (같은 시나리오가 train/val에 겹치지 않게) | **0.48** |
| 가상 데이터로 학습 → 실제 데이터로 평가 | **0.37** |

0.1초 간격 시계열이라 바로 옆 행이 거의 같아서, 무작위로 나누면 사실상 정답을 보고 시험을 치는 셈이었어요. 그래서 이후 설계를 **시나리오 단위 분할**과 **시간 기준 윈도우**를 전제로 정했어요.

![분할 방식별 성능](eda_out/10_baseline_split.png)

## 모델 실험 (`model_v2/train_cnn.py`)

- 20스텝 × 27개 센서 윈도우로 **1D-CNN**을 학습하고, 같은 분할에서 RandomForest, HistGradientBoosting과 비교
- train/val 분할은 SQL에서 시나리오 단위로 고정하고, val은 최종 평가에만 사용 (조기 종료는 train 안에서 떼어 낸 dev로)
- 정규화 값은 train에서만 계산해 **ONNX 모델 안에 포함** → 엣지 기기(Jetson)에서 센서 원본 값을 바로 넣을 수 있게

## 폴더 구조

```
eda_out/       EDA 그림과 요약 (분포, 상관, 클래스 불균형, Sim-Real 분포 차이)
mysql/         원본 적재, 윈도우 추출, 모델 출력 저장
model_v2/      1D-CNN 학습과 ONNX 내보내기
```

## 📄 자료

| 파일 | 내용 |
|---|---|
| [EDA_정리.pdf](docs/EDA_정리.pdf) | 로봇 티칭 데이터 EDA 정리 문서 |
