# Mediflow MedVLM

공개 의료 QA·VQA 데이터의 정제, 고정 분할, 로컬 LoRA/QLoRA 학습과 학습 전후 평가를
수행하는 연구용 파이프라인이다. 기존 VQA·보고서 초안·시계열 영상 비교 계약에
이미지 없는 TEXT_QA를 추가했다.

실제 수행 결과는 [v1–v5 결과 색인](reports/public_summary/INDEX_KO.md)에 있다.
사용자가 추가 승인한 **LoRA 22체크포인트와 전체 보존 평가 기록 62,998건**은
[GitHub Release](https://github.com/Phjrab/mediflow-medvlm/releases/tag/medvlm-results-20261113)에서 받는다.
[배포 범위·검증·재로드 안내](reports/public_summary/RELEASE_20261113_KO.md)를 함께 확인한다.

## 현재 범위

- 비식별화된 study ID와 검증된 영상 참조를 사용하는 공통 데이터 계약
- TEXT_QA·VQA·보고서·시계열 비교 작업 타입
- 원본/정답/모델 입력 분리, source manifest, 중복·이미지·split 감사
- native Transformers/PEFT 학습, assistant-only loss, adapter 저장·재로드·strict resume
- frozen 평가, 실패를 포함한 분모, baseline/tuned paired 비교
- 검증된 SSH 호스트에 대한 별도 Jetson 조사·제한된 추론 명령

구현·실제 확보·실제 학습·실제 평가 상태는 각각 기록한다. 현재 실행 결과는
`reports/public_summary`와 `docs/agent/HANDOFF.md`를 확인한다. DICOM 수집·임상 배포는 포함하지 않는다.
의료전문가의 검토, 기관의 검증, 관련 규제 검토 없이 진단·치료 결정에 사용해서는 안 된다.

## 개발 환경과 첫 실행

Python 3.10 이상을 사용한다. 다음 명령은 체크아웃에서 개발 의존성을 설치하고 CLI의 진입점과 기본 계약을 확인한다. macOS arm64에서 Python 3.12로 확인했다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,kiosk]'
medvlm --help
python scripts/kiosk_terminal.py --help
PYTHONPATH=src:tests python -m unittest test_domain test_validation test_workflows -v
```

Ubuntu에서는 같은 설치 후 `python -m pytest`로 전체 테스트를 실행한다. Python 3.10·3.11·3.12의 공식 검사가 통과했다. Linux 작업자 감독 검사 일부는 `/proc`의 프로세스 신원을 사용한다. [통합 검사 기록](https://github.com/Phjrab/mediflow-medvlm/actions/runs/47531145292)

## 학습과 평가

- **로컬 사진 워크플로**는 기존 안구·두피 분류기로 라벨 후보를 만들고, 검수와 VQA 학습 준비·실행·재개를 지원한다. 실행할 호스트에 모델과 로컬 설정을 먼저 준비한다. [설정 예제](configs/kiosk_terminal.example.json) · [시작 안내](docs/research/LOCAL_PHOTO_START_KO.md) · [터미널 메뉴](docs/research/KIOSK_TERMINAL_KO.md) · [연속 실행](docs/research/KIOSK_UNATTENDED_KO.md)
- **공개 벤치마크 파이프라인**은 출처와 사용 조건을 확인한 데이터로 분할을 고정하고, 기본 모델과 튜닝 모델을 비교한다. GPU 학습에 사용한 의존성은 별도로 고정돼 있다. 원본 데이터, 기본 모델과 로컬 설정은 각 실행 환경에 준비한다. [데이터 준비](docs/research/DATA_PREPARATION.md) · [영상 자료](docs/research/VISION_SOURCES.md) · [학습 절차](docs/research/TRAINING.md) · [GPU 환경](configs/requirements-training.lock.txt)
- **Jetson** 인벤토리와 제한된 추론은 운영자가 제공한 신뢰 호스트와 SSH 계정을 사용한다. 대상이 설정되지 않으면 연결 전에 중단하고 상태를 기록한다. [장치 검증 계획](docs/research/JETSON_DEPLOYMENT_VALIDATION_PLAN_KO.md)

## 결과와 저장소 구성

v1–v5의 저장된 결과, v6의 준비·첫 시드 실행 상태, 키오스크 홀드아웃 평가는 서로 다른 실험 기록이다. 키오스크 보고서의 312장 중 안구 32장은 참조 라벨이 없어 기존 분류기와의 일치만 보고했다. 임상 배포와 전문가 검토는 별도 검증이 필요하다. [v1–v5 결과 색인](reports/public_summary/INDEX_KO.md) · [v6 첫 시드 기록](reports/public_summary/v6/recorded_first_seed_status_20261116.json) · [키오스크 평가와 분모](results/kiosk-heldout-20261128/README.md)

`src/mediflow_medvlm`은 데이터·학습·평가·키오스크 구현, `scripts`는 실행 진입점, `configs`는 예시와 의존성, `tests`는 회귀 검사다. `reports/public_summary`와 `results`에는 공개용 기록을 둔다. 새 작업은 `main`에서 브랜치를 만들어 PR로 검토한다. 통합 시 사용한 기존 연구 브랜치 8개와 기존 초안 PR은 보존했다. [브랜치 정리 기록](docs/maintenance/branch-cleanup-20261205.md)

## 개인정보와 데이터

환자 이름, MRN, 생년월일, 원본 DICOM UID 등 식별자를 요청·프롬프트·로그에 넣지 않는다.
`study_id`에는 기관 내부에서만 역매핑 가능한 가명 식별자를 사용한다. 자세한 구현 및
운영 기준은 다음 문서를 확인한다.

- [아키텍처](ARCHITECTURE.md): 모듈 경계와 모델 어댑터 계약
- [데이터 거버넌스](DATA_GOVERNANCE.md): PHI 처리와 로그 정책
- [평가 프로토콜](EVALUATION.md): 모델·프롬프트 변경 전 검증 기준
