# YOLO26 + CLIP 재실자 탐지 실험

YOLO26n 원안의 `person` 상자와 좌표를 재사용한다. 이전 `conf=0.35` 실험과 동일한 신뢰도 하한을 먼저 적용한다. 원본 영상 또는 FFV1 복구 영상의 상자를 사방으로 10% 확장하고, 정사각형으로 패딩한 뒤 OpenAI CLIP ViT-B/32에 입력한다. 사람, 빈 의자, 걸린 외투의 여러 영어 문장에 대해 코사인 유사도를 계산하고 클래스별 최댓값을 사용한다.

`빈 의자 점수 - 사람 점수 >= 0.01` 또는 `외투 점수 - 사람 점수 >= 0.05`일 때 후보를 제거한다. 두 기준은 이 CCTV 영상의 첫 표본을 보고 선택한 코사인 유사도 차이다. 별도 학습이나 가중치 업데이트는 없다. YOLO에 잡히지 않은 실제 사람은 이 단계에서 복구할 수 없다.

## 재현

아래 명령은 `C:\Users\w0102\OD_YOLO`에서 실행한다. 기존 가상 환경의 PyTorch, torchvision, OpenCV, Pillow와 이 폴더의 `deps`, `hf_cache`를 사용한다.

```powershell
.\.venv\Scripts\python.exe -B .\improved\run_yolo_clip.py --output .\improved\results_repeat
.\.venv\Scripts\python.exe -B .\improved\run_yolo_clip.py --offset 125 --output .\improved\results_offset_repeat
.\.venv\Scripts\python.exe -B .\improved\verify_experiment.py
```

기본 실행은 처리 가능 프레임 목록에서 250프레임마다 하나를 고르고 기존 대표 장면 3개를 추가한다. `--full`은 원안과 같은 복구 매핑을 사용해 전체 처리 가능 프레임을 점수화한다. `--conf 0.25`는 원안 신뢰도를 그대로 사용하고, `--margin`은 의자 및 외투와 사람의 점수 차이 기준을 조정한다. 출력 디렉터리는 실험마다 새 이름을 지정한다. `--full`은 프레임별 CSV와 대표 장면 이미지를 만든다.

`--offset 125`로 표본의 시작점을 125프레임 옮긴다. 두 표본이 공유하는 대표 장면 3개는 별도 표본 집계에서 제외한다. `--chair-margin`과 `--coat-margin`으로 각 기준을 조정할 수 있고, `--margin`은 두 기준에 같은 값을 적용한다.

| 폴더 | 프롬프트 | 코사인 유사도 차이 기준 |
|---|---|---|
| `results` | 초기 | 의자와 외투 모두 0.02 |
| `results_refined` | 외투가 의자에 걸친 모습을 반영 | 의자와 외투 모두 0.02 |
| `results_final` | 개선 | 의자 0.01, 외투 0.05 |
| `results_offset` | 개선 | 의자 0.01, 외투 0.05 |

`verify_experiment.py`는 이전 `conf_035` 파일과 YOLO 후보가 일치하는지 확인하고, `review_labels.csv`와 `offset_labels.csv`의 육안 판독 결과로 후보 유지 수를 집계한다. 판독 단위는 YOLO 상자이며, 동일 인물이나 물체가 여러 프레임에 나타날 수 있다.

- `candidate_scores.csv`에는 원안의 모든 표본 상자, CLIP 유사도와 판정을 기록한다.
- `detections.csv`에는 두 단계를 통과한 상자를 기록한다.
- `frame_counts.csv`에는 원본 프레임 번호와 최종 검출 수를 기록한다.
- `comparison_*.jpg`에는 원안, `0.35`, CLIP 결합 결과를 왼쪽부터 표시한다.
- `review_*.jpg`에는 판정과 유사도 표시를 뺀 후보 크롭을 기록한다. CCTV 영상에서 파생한 이미지다.
- `summary.json`에는 가중치 식별자, 프롬프트, 처리 수와 실험 시간을 기록한다.

## 실험 결과

| 검증 단위 | YOLO 0.25 | YOLO 0.35 | YOLO 0.35 + CLIP |
|---|---:|---:|---:|
| 대표 오탐 상자 | 4 | 3 | 0 |
| 첫 표본 전체 검출 상자, 219프레임 | 368 | 271 | 265 |
| 별도 시점 표본 전체 검출 상자, 216프레임 | 362 | 271 | 267 |
| 육안 확인한 실제 사람 상자, 두 표본 합계 | 71 | 46 | 46 |

두 표본에서 CLIP이 추가로 제외한 10개 상자를 모두 확인했다. 빈 의자 1개와 외투 9개였다. 별도 시점 표본에서 확인한 빈 의자 오탐 중 1개는 최종 방식에서도 남았다. 첫 표본으로 점수 기준을 정했고, 별도 시점은 같은 녹화에서 뽑았다. 영상 전체 53,964프레임의 정답 라벨과 다른 영상 검증이 없어 전체 Precision, Recall, 인원수 오차는 산출하지 않았다.

`verified_comparison.json`에서 표본 집계와 판독 범위를 확인할 수 있다. 원안과 신뢰도 실험의 기존 결과를 읽고, CLIP 출력만 이 폴더에 생성했다.

[CLIP 논문 및 사전학습 모델](https://arxiv.org/abs/2103.00020) · [고정 모델 리비전](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)
