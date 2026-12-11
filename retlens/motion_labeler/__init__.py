"""모션 라벨러: RetLens의 기본 자동 라벨 (configs/motion_labeler/motion_labeler.yaml이 부름).

사람 모션 하나에 단계(대기·이동·집기·운반·놓기·밀고 끌기·조작), 이동, 자세, 굽힘(EAWS), 왼손·오른손, 손 높이(EAWS),
발 지지, 물체 사건(들림·놓임) 트랙을 붙인다. 진입은 core.label, 갈래는 core 머리말.

    core            진입: 몸 라벨, 물체가 있으면 물체 상태를 더함. RetLens 골격·물체 → 라벨러 입력
    common          RetLens 골격 → 17관절 30 fps (retlens.autolabel.body.prepare), 바닥 z = 0
    pipeline        몸 라벨(단계 + 부위 레인), 물체 상태 덮기, 라벨 구간 행
    phases          단계: 작업별 순서 문법 + 점수 모델(emission, features)의 구간 Viterbi
    lanes           부위 레인: RetLens 동작 트랙(retlens.autolabel.segment) → 이동·자세·굽힘·손·손 높이·발 지지
    object_state    물체 상태: 손마다 집기·운반·놓기·밀고 끌기·열기·닫기, 물체 사건
    contact_signals 몸 부위 ~ 물체 거리·속력 신호 (contact, body_signals, objects)
    joints, util    22관절 이름, 프레임 구간 도구

데이터(단계 모델, 접촉 문턱)는 configs/motion_labeler/에 있다. 단계 모델의 학습 데이터와 라이선스는 그 폴더의 README.
"""

from .core import label  # noqa: F401
