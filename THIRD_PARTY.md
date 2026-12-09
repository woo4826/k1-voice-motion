# 출처와 배포 조건

## 시뮬레이션과 코드

- ROBOTIS AI Sapiens의 K1 Rev.2 MJCF·메시, `walk_default` 정책과 대응 설정은 `0f1ca21e657c27aacd8a84d9ad3f1c7284c1aa03`에서 설정 명령으로 받습니다. upstream은 Apache-2.0이며 그 고지를 [동봉했습니다](licenses/Apache-2.0.txt). [ROBOTIS AI Sapiens](https://github.com/ROBOTIS-GIT/ai_sapiens)
- [`k1_voice/_vendor/cyclo_csv_to_npz.py`](k1_voice/_vendor/cyclo_csv_to_npz.py)는 ROBOTIS Cyclo MJLab의 코드입니다. 검토한 upstream은 `8630d1d9d38067c6aa273dbca854b73e6da21915`입니다. 로컬 자산 기본 경로를 이 저장소용으로 바꿨고 [Cyclo MJLab의 Apache-2.0 전문과 저작권 고지](licenses/ROBOTIS-Cyclo-MJLab-Apache-2.0.txt), HybridRobotics Whole Body Tracking의 MIT 출처 고지를 보존했습니다. [Whole Body Tracking MIT 전문](licenses/HybridRobotics-MIT.txt) [Cyclo MJLab](https://github.com/ROBOTIS-GIT/cyclo_mjlab) · [Whole Body Tracking](https://github.com/HybridRobotics/whole_body_tracking)
- MuJoCo·ONNX·Kiwi는 설치 시 사용하는 독립 패키지입니다. 프로젝트 자체 코드와 문서의 재사용 라이선스는 미지정입니다. 동봉한 제삼자 라이선스는 해당 요소에 적용됩니다.

## 음성 모델

- Apple Silicon의 MLX Whisper는 `mlx-community/whisper-large-v3-turbo`의 `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb`를, Faster Whisper는 `Systran/faster-whisper-small`의 `536b0662742c02347bc0e980a01041f333bce120`을 받습니다. 본 저장소는 모델 파일 대신 다운로드 위치와 지문을 제공합니다. [MLX 모델](https://huggingface.co/mlx-community/whisper-large-v3-turbo) · [CTranslate2 모델](https://huggingface.co/Systran/faster-whisper-small) · [OpenAI Whisper 라이선스](https://github.com/openai/whisper/blob/main/LICENSE)
- 팔 전환 시연의 음성은 Supertonic 3의 공개 F4 프리셋으로 합성했습니다. 저장소에는 시연 영상만 들어 있으며 합성 모델이나 음색 프리셋은 포함하지 않습니다. [Supertonic 3 모델 카드](https://huggingface.co/Supertone/supertonic-3) · [고정 버전 라이선스와 출력 조건](https://huggingface.co/Supertone/supertonic-3/blob/3cadd1ee6394adea1bd021217a0e650ede09a323/LICENSE)
