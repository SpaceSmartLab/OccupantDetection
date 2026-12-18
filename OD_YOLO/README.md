# CCTV 영상 재실자 탐지 실험

- `baseline/`에는 원안 실행 코드, 공식 가중치, 패키지 버전 목록과 `results/`를 둔다.
- `improved/`는 후속 개선안의 코드 및 출력용 폴더다.

## 원안 정의

Ultralytics의 공식 COCO 사전학습 `yolo26n.pt`를 사용한다. `person`(COCO 클래스 0)만 선택하고, 추론 임계값과 전처리 및 탐지 후처리는 설치된 Ultralytics의 기본값을 사용한다. 읽을 수 있는 프레임을 모두 처리한다. 추가 학습, ROI 제한, 추적 또는 시간축 보정은 적용하지 않는다. 비교 시 실제 적용 설정과 가중치 해시는 `summary.json`을 기준으로 한다.

공식 문서: <https://docs.ultralytics.com/models/yolo26/> · <https://docs.ultralytics.com/modes/predict/>

## 재실행

`C:\Users\w0102\OD_YOLO`에서 PowerShell로 실행한다. 원본 H.264 영상에서 디코딩 오류가 발생했으므로 `recover_baseline.py`를 사용한다. 최종 결과는 OpenCV로 처리한 앞 31,433프레임과 FFmpeg로 읽어 FFV1 무손실 영상에 저장한 후 처리한 나머지 구간을 결합했다. 두 구간에 같은 YOLO26 추론 코드를 적용했다.

```powershell
$env:YOLO_OFFLINE = 'true'
.\.venv\Scripts\python.exe .\baseline\recover_baseline.py 'C:\Users\w0102\OneDrive\문서\RawData_lab.mp4' --prefix .\baseline\prefix_partial --work .\baseline\recovery_repeat --output .\baseline\results_repeat
```

모든 프레임을 다시 추론하려면 새 작업 및 출력 디렉터리를 지정하고 `--prefix`를 생략한다. 이 경우 첫 프레임부터 FFmpeg로 디코딩한다. `recovery_work/source_decode.log`에는 FFmpeg 디코딩 기록이, `source_indices.json`에는 복구된 프레임의 원본 번호가 있다.

## 결과 파일

- `detections.mp4`는 사람 경계 상자와 신뢰도를 표시한 H.264 영상이다. 오디오를 포함하지 않는다.
- `frame_counts.csv`는 원본 프레임 번호, 상대 시각, 탐지 수, 디코딩 상태와 결과 영상 프레임 번호를 기록한다. `decode_failed`는 탐지 수와 결과 영상 프레임 번호가 공란이다.
- `detections.csv`는 탐지마다 원본 영상 픽셀 좌표(`x1,y1,x2,y2`)와 신뢰도를 기록한다.
- `summary.json`은 입력 및 가중치 SHA-256, 라이브러리 버전, 추론 설정, 탐지 집계와 디코딩 실패 프레임 번호를 기록한다. 속도 수치는 FFmpeg 복구 구간의 모델 추론 시간에 해당한다.

프레임 번호는 0부터 시작하고 시각은 첫 프레임 기준이다. 결과 영상에서는 디코딩 실패 프레임이 생략되므로 원본과 대응할 때 `output_frame_index`를 사용한다. 동일 인물이 여러 프레임에 걸쳐 감지되면 프레임마다 집계된다. 개선안의 Precision, Recall, mAP나 인원수 오차를 비교하려면 동일한 디코딩 가능 프레임과 정답 라벨을 사용한다.
