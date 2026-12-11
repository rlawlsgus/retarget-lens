# 모션 라벨러 (기본 자동 라벨)

RetLens의 기본 자동 라벨 규칙 파일과 그 데이터입니다. 계산 코드는 `retlens/motion_labeler/`에 있습니다.

| 파일 | 내용 |
|---|---|
| `motion_labeler.yaml` | 규칙 파일. 붙는 트랙과 라벨 이름, 색 |
| `motion_labeler.py` | 규칙 파일이 부르는 진입 파일 |
| `phase_emission.npz` | 단계(대기, 이동, 집기, 운반, 놓기, 조작) 점수 모델 |
| `phase_params.json` | 단계를 나누는 값(최소 길이 등)과 그 값을 고른 교차검증 결과 |
| `contact.yaml` | 손과 물체가 닿았는지 보는 거리와 시간 |

## 단계 모델의 학습 데이터

`phase_emission.npz`는 아래 두 공개 데이터셋으로 학습했습니다. 둘 다 Creative Commons Attribution 4.0 International(CC BY 4.0)입니다.

- AnDy dataset: P. Maurice, A. Malaisé, C. Amiot, N. Paris, G.-J. Richard, O. Rochel, S. Ivaldi, "Human movement and ergonomics: An industry-oriented dataset for collaborative robotics", The International Journal of Robotics Research 38(14), 2019. https://zenodo.org/records/3254403
- Manual Material Handling dataset (Scuola Superiore Sant'Anna): G. Bassani, A. Filippeschi, C. A. Avizzano, "A Dataset of Human Motion and Muscular Activities in Manual Material Handling tasks for Biomechanical and Ergonomic Analyses", IEEE Sensors Journal, 2021, doi:10.1109/JSEN.2021.3113123. https://zenodo.org/records/4633087
