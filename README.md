<div align="center">

<img src="retlens/app/icon.png" width="96" alt="RetLens 아이콘">

# RetLens

**사람 모션캡처를 휴머노이드 로봇에 옮겨 보고, 비교하고, 물리로 검증하고, 학습용 데이터셋으로 내보내는 Windows 프로그램**

![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6)
![Robot](https://img.shields.io/badge/robot-Unitree%20G1%20%2B%20any%20MJCF%2FURDF-orange)
![License](https://img.shields.io/badge/license-MIT-green)

[**⬇ 다운로드 (Releases)**](https://github.com/rlawlsgus/retarget-lens/releases/latest) · [사용 설명서](docs/manual.md) · [CMU 동작 목록](docs/cmu_motion_labels.md)

<img src="docs/images/hero.gif" width="900" alt="RetLens로 CMU 상자 들기 동작을 G1에 리타게팅해 자동 라벨과 함께 재생하는 화면">

</div>

## 무엇을 할 수 있나요

<table>
<tr>
<td width="50%" valign="top">

**리타게팅** — BVH·FBX·AMASS SMPL-X 파일을 열면 로봇 동작으로 바로 바꿔 사람 스켈레톤과 나란히 재생합니다. 기본은 Unitree G1이고, 다른 휴머노이드도 MJCF·URDF만 주면 다리·팔·관절 역할을 모델에서 찾아 리타게팅합니다. 디딤발 평평·스윙 발·품질 최적화·자기 관통 보정을 켤 수 있고, **추천 보정 찾기**가 조합 12가지 중 무결함 프레임이 가장 많아지는 보정을 골라 줍니다(예: 61% → 100%). 품질 최적화는 모든 프레임을 조금씩 움직여 논문 기준의 문제(발 미끄러짐, 바닥 뚫림 등)를 없앱니다.

<img src="docs/images/retarget.gif" alt="조깅 동작 리타게팅">

</td>
<td width="50%" valign="top">

**겹쳐 비교** — 같은 CMU 동작(02_01)을 BVH와 FBX로 각각 리타게팅해 겹친 모습입니다. 기준(A)은 회색 반투명, 대상(B)은 3 cm 넘게 벗어난 부위만 노랑 → 빨강으로 칠합니다. **비교** 탭에 부위별 차이 그래프와 표가 나옵니다.

<img src="docs/images/compare.gif" alt="BVH와 FBX 리타겟 겹쳐 비교">

</td>
</tr>
<tr>
<td valign="top">

**물리 검증** — 로봇이 그 동작을 자기 발로 할 수 있는지 MuJoCo로 시뮬레이션합니다. 왼쪽은 제어 없이 따라가다 넘어지고(11회), 오른쪽은 추적 정책(GMT)이 균형을 잡습니다(0회). 넘어진 시각과 첫 원인(지지면 이탈, 발끝 걸림 등)이 나옵니다.

<img src="docs/images/physics_off.gif" width="49%" alt="제어 없음: 넘어짐"> <img src="docs/images/physics_gmt.gif" width="49%" alt="추적 정책: 균형 유지">

</td>
<td valign="top">

**C3D 마커** — 광학 마커 원본을 같은 촬영의 리타겟 로봇 옆에 그리고, 빠진 마커·튐을 점검합니다.

<img src="docs/images/c3d.gif" alt="C3D 마커와 로봇">

</td>
</tr>
</table>

**구간 라벨** — 모션 옆에 라벨 파일(`<이름>.labels.csv`)이 있으면 타임라인 막대 아래에 트랙별 구간이 나오고, 지금 구간의 라벨이 3D 이름표에 뜹니다. 라벨 파일이 없으면 사람 동작을 보고 붙입니다. 기본으로 들어 있는 모션 라벨러가 단계(대기, 이동, 집기, 운반, 놓기 등), 자세, 손마다 하는 일을 붙이고, 모션과 함께 읽은 물체가 있으면 손이 그 물체를 집고 나르고 놓는 때도 찾습니다. 자기 규칙 파일이나 프로젝트의 라벨러(학습한 모델 등)를 대신 쓸 수도 있습니다. 구간은 끌어서 고치고, 같은 라벨의 구간만 골라 차례로 재생합니다. 아래는 예시 규칙으로 붙인 라벨입니다.

<img src="docs/images/labels.gif" alt="자동 라벨: 타임라인의 트랙별 구간과 3D 이름표의 지금 라벨">

**분석** — 관절각·골반 그래프와 지표 표를 모션마다 나란히 봅니다. 표의 첫 묶음 **데이터 품질**은 논문(PHUMA, GMR 등)이 쓰는 기준으로, 학습에 쓸 수 있는 **무결함 프레임** 비율과 문제별 비율(자세 어긋남, 관절 한계, 발 뜸, 바닥 뚫림, 발 미끄러짐, 몸 겹침)을 냅니다. 동작 종류와 상관없이 같은 기준이라 모션끼리, 데이터셋끼리 비교할 수 있습니다. 둘째 묶음은 원인을 찾을 때 보는 부가 지표(리타게팅 점수, 부드러움, 균형, QC 등)입니다.

<img src="docs/images/analysis.png" alt="분석 탭: 골반 높이 그래프와 지표 표">

**데이터셋** — 폴더 아래 모든 모션을 리타게팅·측정해(물리 검사, 자동 라벨 선택) 한 표에서 정렬하고 거릅니다. 기준을 넘는 모션은 로봇 모션(npz·csv·GMR pkl)·라벨·목록 파일로 한 폴더에 내보내고, 문제 구간만 잘라 낼 수도 있습니다.

<img src="docs/images/dataset.png" alt="데이터셋 탭: CMU 예제 6개의 점수, QC, 라벨, 물리 결과">

## 설치

1. [**Releases**](https://github.com/rlawlsgus/retarget-lens/releases/latest)에서 `RetLens-<버전>-win64.zip`을 받아 원하는 폴더에 풉니다.
2. `RetLens\RetLens.exe`를 실행합니다. "Windows의 PC 보호" 창이 뜨면 **추가 정보 → 실행**을 누릅니다(코드 서명 전이라 뜹니다).
3. **이 PC에 설치할까요?**에서 **설치**를 누르면 다음부터는 시작 메뉴에서 엽니다(사용자 폴더 설치, 관리자 권한 불필요). 새 버전은 **도움말 > 업데이트 확인...**으로 받습니다([업데이트와 제거](docs/manual.md#업데이트와-제거)).
4. 끝입니다. BVH와 로봇 모션은 바로 열립니다(C3D는 같은 이름의 BVH가 옆에 있을 때). 아래 기능만 추가 프로그램이 필요하고, **파일 > 설치 도우미**가 PC를 점검해 필요한 것만 받아 줍니다.

| 기능 | 필요한 것 | 설치 도우미 |
|---|---|---|
| FBX 열기 | Blender 4.5 LTS | 자동 설치 |
| 물리 모드 "추적 정책 (GMT)" | GMT 추적 정책 (연구용) | 라이선스 동의 후 자동 설치 |
| 동영상 저장을 MP4로 | ffmpeg (없으면 GIF로 저장) | 직접 설치 (PATH나 `C:\ffmpeg\bin`) |
| AMASS SMPL-X 열기 | SMPL-X 모델 (등록 필요) | 사이트에서 받은 zip 가져오기 |

<img src="docs/images/setup.png" width="640" alt="설치 도우미: 있는 것은 건너뛰고, 없는 것만 설치할 수 있는지 점검">

이미 있는 프로그램은 그대로 쓰고, 설치는 필요하고 가능할 때만 합니다. 파일은 각 배포처에서 직접 받고 체크섬을 확인합니다.

## 사용 방법

1. **모션 열기** — 아래 **프로젝트** 패널에서 예제(`samples`)를 두 번 누르거나, 파일을 창에 끌어다 놓거나, `Ctrl+O`로 엽니다. 사람 모션은 처음 열 때 리타게팅에 수십 초가 걸립니다(다음부터는 바로 열림). 열어 둔 모션·라벨·비교 장면은 **작업 세션**(`.retlens`)으로 저장해 그대로 다시 엽니다([작업 세션](docs/manual.md#작업-세션)).
2. **재생** — `Space` 재생/일시정지, `←/→` 한 프레임, 타임라인을 끌어 이동합니다. 여러 모션은 같은 시간축에서 함께 재생됩니다. `Ctrl`·`Shift`+클릭으로 여러 개를 고르고, 타임라인 왼쪽의 이름을 끌어 순서를 바꿉니다. 거의 모든 작업은 `Ctrl+Z`로 되돌립니다. 라벨이 있으면 구간이 막대 아래에 나옵니다([구간 라벨](docs/manual.md#구간-라벨), [자동 라벨](docs/manual.md#자동-라벨)).
3. **살펴보기** — 계층 패널(모션마다 무결함 프레임과 QC)에서 모션을 고르면 **인스펙터**에 무결함 프레임과 많은 문제, QC와 그 이유, 문제 구간, 라벨이 나옵니다. 타임라인의 **문제 ▶**(`N`)로 문제가 있는 곳을 차례로 봅니다. **분석** 탭에서 그래프와 지표 표를 봅니다. FBX에 물체가 함께 담겨 있거나 촬영마다 따로 내보낸 물체 FBX(`<촬영>_Prop.fbx`)가 있으면 물체와 궤적을 그리고, 로봇 손이 물체에 닿는지 잽니다([물체](docs/manual.md#물체-fbx)).
4. **비교** — 모션을 두 개 열고 툴바의 **겹쳐 비교**(`O`)를 누릅니다. **비교** 탭에 부위별 차이 그래프와 표가 나옵니다. 폴더째 보려면 **파일 > 폴더 일괄 처리...**로 **데이터셋** 탭의 표를 만들고, **내보내기...**로 데이터셋을 씁니다([데이터셋 일괄 처리](docs/manual.md#데이터셋-일괄-처리), [데이터셋 내보내기](docs/manual.md#데이터셋-내보내기)).
5. **물리** — 툴바의 **물리 모드**(`P`)를 켜고, 그 ▾에서 균형 제어(보조 힘 / 없음 / 추적 정책)를 고릅니다. 기본은 MuJoCo의 골반 보조 힘이라 따로 설치할 것이 없습니다. 넘어진 시각은 타임라인에 빨간 표시로 나옵니다.
6. **저장** — 모션 우클릭 > **다른 이름으로 저장...**(`Ctrl+Alt+S`)으로 로봇 모션(npz·csv·pkl)과 라벨을 씁니다. 타임라인에서 뺄 시간(`Shift`+드래그 후 `Shift+Delete`, 막대 끝 끌기)과 나눌 곳(`K`)을 표시하면 그대로 잘라·나눠 저장합니다(원본은 그대로, [시간 잘라내기와 다른 이름으로 저장](docs/manual.md#시간-잘라내기와-다른-이름으로-저장)). **파일 > 선택한 모션 동영상 저장**(`Ctrl+E`)은 로봇과 사람 뼈대를 나란히 그린 MP4를 몇 초 만에 만듭니다.

그림의 번호가 위 1–5단계의 번호입니다.

<img src="docs/images/window.png" alt="RetLens 화면: 1 프로젝트, 2 타임라인, 3 인스펙터, 4 겹쳐 비교, 5 물리 모드">

자세한 설명은 [**사용 설명서**](docs/manual.md)에 있습니다.

## 지원 형식

| 형식 | 열면 | 비고 |
|---|---|---|
| BVH | 리타게팅 후 재생 | CMU, Vicon, OptiTrack, Xsens, Rokoko 등 |
| FBX | 리타게팅 후 재생 | MotionBuilder, Shogun, Motive, Mixamo, 3ds Max Biped 등의 바이너리 FBX. 따로 내보낸 물체 FBX(`<촬영>_Prop.fbx`)도 함께 그림. Blender 4.5 필요 |
| AMASS SMPL-X (`.npz`) | 리타게팅 후 재생 | SMPL-X 모델 필요 |
| C3D | 마커 + 같은 촬영의 리타겟 | 같은 이름의 BVH·FBX·AMASS 파일을 C3D 폴더에서 먼저 찾아 씀 |
| 로봇 모션 (`.npz`, Unitree `.csv`, GMR `.pkl`) | 그대로 재생 | 물리 결과(`*_sim.npz`)도 지표와 함께 열림 |
| 구간 라벨 (`.labels.csv` 등) | 타임라인에 구간 | 모션 옆에 두면 함께 열림. 자동 라벨은 기본 모션 라벨러나 자기 규칙 파일(YAML·JSON) |

## AI·스크립트로 쓰기

- **`retlens-cli.exe`** — 창 없이 리타게팅·QC·지표·비교·물리·자동 라벨·일괄 처리를 돌리고 JSON으로 결과를 냅니다.

  ```powershell
  # RetLens 폴더에서
  .\retlens-cli.exe inspect walk.bvh            # QC, 지표, 리타게팅 점수
  .\retlens-cli.exe compare walk.bvh walk.fbx   # 겹쳐 비교 수치와 가장 다른 순간
  .\retlens-cli.exe batch motions --csv all.csv # 폴더 일괄 처리 표
  .\retlens-cli.exe export motions --out ds     # 기준을 넘는 모션을 데이터셋으로
  .\retlens-cli.exe setup                       # 설치 도우미 점검 결과
  ```

- **로컬 HTTP API** — 떠 있는 창을 `http://127.0.0.1:8765`에서 조작합니다(이 PC에서만, 토큰 필요).
- **Claude Code 스킬** — 환경 설정의 "Claude Code에 스킬 설치"를 누르면 Claude가 RetLens를 다루는 법을 알게 됩니다.

## 요구 사항

- Windows 10 / 11 64비트, WebGL이 되는 GPU
- 물리 모드와 동영상 저장은 MuJoCo로 돌아갑니다. 따로 설치할 것이 없습니다.
- Isaac Sim은 개발용 기능입니다. 환경 설정 > 개발용을 켤 때만 나옵니다(NVIDIA RTX GPU, Isaac Sim 6.1 필요).

<details>
<summary><b>소스에서 실행 (개발자)</b></summary>

[Miniconda](https://docs.conda.io/en/latest/miniconda.html)가 필요합니다. `setup_env.ps1`이 conda-forge 환경 `retlens`를 만들고, 로봇 모델이 든 [GMR](https://github.com/YanjieZe/GMR)을 저장소 옆 `..\GMR`에 받습니다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
conda activate retlens
powershell -ExecutionPolicy Bypass -File scripts\install_gmt.ps1   # MuJoCo 물리 모드의 G1 모델(GMT, 연구용 라이선스)
python tools\editor.py                       # RetLens 창 (scripts\editor.bat도 같음)
python -m pytest tests                       # 테스트
python tools\fetch_samples.py cmu            # 예제 CMU BVH -> data\raw\cmu_bvh
powershell -ExecutionPolicy Bypass -File scripts\build_retlens.ps1 -Samples   # dist\RetLens 빌드
```

CMU C3D 예제는 [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu/)에서 같은 번호의 C3D를 받아 `data\raw\cmu_c3d`에 두면 빌드에 들어갑니다.

</details>

## 라이선스와 고지

- RetLens는 [MIT 라이선스](LICENSE)입니다.
- 함께 들어 있는 것: [GMR](https://github.com/YanjieZe/GMR) 리타게팅 코드(MIT), [Unitree](https://github.com/unitreerobotics) G1 로봇 모델(BSD-3-Clause), GMT의 G1 MuJoCo 모델(Apache-2.0). 고지는 프로그램의 `_internal\licenses`에 있습니다.
- 사용자가 따로 받는 것: Blender(GPL), [GMT](https://github.com/zixuan417/humanoid-general-motion-tracking)(코드 Apache-2.0, 공개 모델은 연구용), Isaac Sim(NVIDIA Omniverse License Agreement), SMPL-X 모델(비상업 라이선스). 각 라이선스는 설치 도우미가 설치 전에 보여 줍니다.
- 예제와 화면의 동작 데이터는 [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/)에서 가져왔습니다. The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
