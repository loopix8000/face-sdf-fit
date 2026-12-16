# face-sdf-fit

Measure toon face shadows under moving light, align two faces and refine a directional SDF texture. The demo runs with Python, NumPy and Pillow, without a 3D application.

두 얼굴에 같은 방향으로 빛을 비춰 **그림자가 들어오는 각도**와 **그늘이 얼마나 짙어지는지**를 비교합니다. 얼굴 윤곽과 눈 구멍을 기준으로 피부를 정렬하고, 광원 방향별 오차를 작업 모델의 UV에 옮깁니다. 카메라와 광원 고도를 고정한 정면 렌더를 사용합니다.

## 바로 실행하기

Python 3.10 이상에서 저장소를 내려받고 다음 명령을 실행합니다.

```sh
git clone https://github.com/loopix8000/face-sdf-fit.git
cd face-sdf-fit
python -m pip install .
python -m face_sdf_fit demo demo
```

출력 폴더는 매번 새 이름으로 지정합니다. `demo/metrics.json`에는 각 단계별 오차와 선택한 단계, 검증용 각도별 오차가 담깁니다. `demo/best.npy`가 선택된 부동소수점 RGBA 맵입니다.

| 합성 예제, 128 × 128 | 보정 전 | 5회 보정 후 |
| --- | ---: | ---: |
| 얼굴 전체 검증 오차 | 2.135 %p | 0.042 %p |
| 광원 쪽 눈 주변 검증 오차 | 2.587 %p | 0.028 %p |

예제는 같은 형태의 두 합성 얼굴에 전환각과 음영 깊이를 다르게 설정합니다. 이 수치는 계산 과정을 재현하기 위한 예시입니다. 실제 얼굴에서의 오차는 모델과 셰이더에 따라 달라집니다.

## 자신의 렌더 비교하기

1. 참조와 작업 모델을 정면에서 같은 해상도로 촬영합니다. 배경을 투명하게 두고 피부만 렌더합니다. 눈썹, 눈동자, 귀, 머리카락을 숨겨 양쪽 눈 구멍이 알파에 드러나야 합니다. 카메라, 노출, 광원 고도와 색 관리를 고정합니다.
2. 각각의 폴더에 **8비트 RGBA PNG 101장**을 넣습니다. 정면은 `0.png`, 화면 오른쪽에서 오는 빛은 `4.png`, 왼쪽은 `-4.png`처럼 부호 있는 정수로 이름을 붙입니다. 양수에는 + 기호를 붙이지 않습니다.
3. 아래 명령으로 보정량과 입력 렌더의 오차를 확인합니다.

| 용도 | 광원각 |
| --- | --- |
| 보정용 73장 | 0°, 양쪽 4°부터 144°까지 4° 간격 |
| 검증용 28장 | 양쪽 30°, 45°, 55°, 62°, 70°, 74°, 78°, 81°, 83°, 85°, 87°, 90°, 95°, 105° |

```sh
python -m face_sdf_fit analyze reference current output
```

- `valid.npy`는 정렬 후 양쪽에 공통으로 보이는 피부입니다. 경계의 3픽셀을 제외합니다.
- `delta.npy`는 작업 화면 해상도의 RGBA 보정량입니다. R은 오른쪽 광원, G는 왼쪽 광원, B는 0, A는 그늘 깊이 변화량입니다.
- `metrics.json`의 `train_pp`와 `validation_pp` 순서는 전체, 광원 쪽 눈 주변입니다. `angles`의 각 행은 부호 있는 각도, 전체 오차, 눈 주변 오차입니다. `midpoint_deg`는 오른쪽 전체와 눈, 왼쪽 전체와 눈 순서이며 측정 가능한 화소가 없으면 null입니다.

## UV 맵에 반영하기

```sh
python -m face_sdf_fit analyze reference current output-uv --atlas atlas.npy --triangles triangles.npy
```

| 파일 | 배열 규격 |
| --- | --- |
| `atlas.npy` | (높이, 너비, 4) 실수 배열. 맨 위 행이 첫 행입니다. |
| `triangles.npy` | (2, 삼각형 수, 3, 2). 첫 묶음은 각 꼭짓점의 작업 화면 (x, y), 두 번째는 같은 순서의 텍스처 (x, y)입니다. |
| `candidate.npy` | 위 명령이 만드는 다음 후보 맵입니다. 다시 렌더한 후 오차를 측정합니다. |

두 좌표계 모두 왼쪽 위 모서리가 (0, 0), 첫 화소 중심이 (0.5, 0.5)입니다. Blender의 UV (u, v)는 (u × 너비, (1 − v) × 높이)로 바꿉니다. UV 심에서는 면의 각 코너별 UV를 사용합니다. 화면 좌표가 렌더의 원본 크기이고 분석 이미지가 60% 크기라면 `--scale 0.6`을 지정합니다.

가시 표면만 삼각형으로 보내세요. 깊이 검사와 가려진 면 제거는 렌더러가 담당합니다. UV가 겹치면 나중에 처리한 삼각형의 값이 남습니다. B는 유지하고 R/G는 범위를 제한하지 않습니다. A는 0~1로 제한합니다.

기본값은 R/G가 1 변할 때 전환각이 187.5° 증가하고 A가 1 변할 때 그늘이 6.25%p 깊어지는 셰이더용입니다. 다른 셰이더는 `--degrees-per-unit`, `--depth-per-unit`으로 조절합니다. A를 음영에 쓰지 않는 0~1 맵은 `--depth-per-unit 0`으로 보정량을 끕니다. 두 번째 렌더부터 `--iteration 2`처럼 현재 보정 횟수를 지정합니다.

## 반복 보정 API

```python
from face_sdf_fit import fit
from face_sdf_fit.demo import fixture

reference, render, atlas, triangles = fixture()
best, report = fit(reference, render, atlas, triangles, steps=5)
print(report["chosen"], report["after"]["validation_pp"])
```

자신의 렌더러를 연결하려면 `reference(angle)`가 참조 RGBA 배열을, `render(atlas)`가 작업 모델의 `read(angle)` 함수를 반환하게 합니다. 두 이미지 모두 uint8입니다. 맵이 바뀔 때마다 새 렌더가 필요합니다. Blender용 장면 구성과 모델, 셰이더, 원본 렌더는 포함하지 않습니다.

1. 얼굴과 눈의 경계점을 얇은 판 스플라인으로 정렬합니다. 같은 모델의 정면 밝기 Y₀를 기준으로 표시 RGB의 상대 변화율 `100 × (Y₀ − Y) / max(Y₀, 50)`을 구합니다. 두 모델의 변화율 차이에 절댓값을 취해 평균합니다.
2. 각도별 응답의 기울기를 이용한 최소제곱 추정과 잔차 면적을 섞어 전환각을 보정합니다. 밝기 변화가 작거나 여러 번 반전되는 곳은 가중치를 낮춥니다. 양쪽 모델에서 충분히 어두운 표본으로 그늘 깊이를 추정합니다.
3. 첫 두 후보와 원본 중 전체와 눈 주변의 보정용 오차 합이 가장 작은 맵을 고릅니다. 이후 전체 오차가 줄고 눈 오차가 커지지 않을 때만 갱신합니다. 개선이 미미하면 일찍 멈춥니다. 검증용 28장은 선택을 마친 뒤에만 측정합니다.

눈이 가려지거나 얼굴 윤곽이 잘린 경우 정렬 결과를 신뢰하기 어렵습니다. 밝은 반사, 광원 고도 변화, 뒷면 음영은 이 방식으로 복원하기 어렵습니다. 처음에는 576 × 648 정도의 분석 해상도를 권합니다.

## 검증 및 라이선스

```sh
python -m unittest discover -s tests -v
```

[MIT](LICENSE) © 2026 loopix8000
