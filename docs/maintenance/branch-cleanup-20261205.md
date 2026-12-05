# 브랜치 정리 기록

2026-12-05에 기본 브랜치와 작업 브랜치 8개를 확인했다. 원래 작업 이력은 그대로 두고 공개용 통합 스냅샷을 `main`의 단일 자식 커밋으로 검증하기로 했다. 원래 브랜치와 기존 초안 PR은 보존하며 아카이브 태그를 추가하지 않는다.

## 최종 결과

[PR #3](https://github.com/Phjrab/mediflow-medvlm/pull/3)은 `9d2bc9b`로 squash 병합됐다. 커밋의 부모는 이전 main `87df64d` 하나이고, 파일 트리는 검사를 통과한 `6b2eefe`와 동일하다. 원격에서 원래 작업 브랜치 8개와 초안 #2를 다시 확인했다. 새 PR의 임시 브랜치만 `archive/chore/sanitized-consolidation-20261205`로 백업하고 원격 태그가 `6b2eefe`인 것을 확인한 뒤 삭제했다. 제품 통합 전후의 원격 브랜치 수는 9개로 같다.

Ubuntu Python 3.10·3.11·3.12에서 push와 PR의 검사 6개가 모두 통과했다. Python 3.10 PR 실행에서 1,503개 통과, 71개 건너뜀, 하위 검사 257개 통과를 확인했다. 별도 macOS 비교에서 정제 전과 정제 후 같은 45개 테스트가 실패했고 추가 실패는 없었다. 최종 `main`의 Git blob 329개를 점검해 정제 대상 값이 남지 않았음을 확인했다. 문맥이 다른 연구 캠페인 식별자 한 건은 아래 검증 근거에 따라 보존했다. [PR 검사](https://github.com/Phjrab/mediflow-medvlm/actions/runs/47531145292) · [push 검사](https://github.com/Phjrab/mediflow-medvlm/actions/runs/47531141450)

| 브랜치 | 분류 | 조치 | 백업 태그 | 관련 PR | 근거 |
|---|---|---|---|---|---|
| `main` | BASE | 유지 | — | 통합 PR | 스냅샷의 부모 `87df64d` |
| `codex/medical-finetune-v1-20261023` | CONTAINED | 원본 보존 | — | 통합 PR | `8eac1ff`는 다음 telemetry 작업에 포함 |
| `codex/forge-telemetry-20261115` | CONTAINED | 원본 보존 | — | 통합 PR | `bf5c8d7`는 loss recovery에 포함 |
| `codex/phi-t5-loss-recovery-20261116` | CONTAINED | 원본 보존 | — | 통합 PR | `ff823fb`는 first-seed gate에 포함 |
| `codex/recorded-first-seed-gate-20261116` | CONTAINED | 원본 보존 | — | #2 | `88a5e8b`는 supervisor에 포함되며 기존 PR의 기준 브랜치 |
| `codex/v6-continuous-supervisor-20261128` | OPEN | 스냅샷 기준 트리, 원본 보존 | — | 통합 PR | `b86006d`의 코드·설정·보고서가 기준 |
| `codex/v6-additional-reload-fix-20261127` | OPEN | 중복 수정 대조, 원본 보존 | — | 통합 PR | `0c82b8c`의 수정은 first-seed gate에도 반영됨 |
| `codex/kiosk-terminal-workflow-20261126` | OPEN | 스냅샷에 반영, 원 PR 유지 | — | [#2](https://github.com/Phjrab/mediflow-medvlm/pull/2) | PR의 시작 tip `b859d19`, 의존성 갱신 후 `dfc8c52` |
| `codex/kiosk-heldout-results-20261128` | OPEN | 평가 결과 반영, 원본 보존 | — | 통합 PR | `018d673`의 평가 지표·학습 추이·결과 그래프 |

## 충돌과 공개 범위

재로딩 변경을 먼저 대조했다. 충돌한 스크립트와 테스트에서 필요한 복구 처리는 supervisor에 이미 포함돼 두 tip을 합친 로컬 결과가 supervisor의 트리와 일치했다. 키오스크와 평가 결과는 그 위에 순서대로 적용됐다. 공개 스냅샷에서는 사용자 경로, 장치 주소와 운영 로그의 경로 정보를 일반화한다. 원래 브랜치는 새 통합 커밋의 부모로 연결하지 않는다.

기존 네 tip에서 변경된 324개 경로와 고유 이력을 검사했다. 확인한 바이너리 이미지 10개는 결과 그래프였고 CSV 9개는 평가·학습 표였다. 공개 벤치마크 샘플의 해시 식별값도 일부 남는다. 검사에서 환자 원본 영상·DICOM, 원본 데이터셋, 모델 가중치와 유효 자격증명의 증거는 발견되지 않았다. 문서와 코드에서 확인한 운영 대화·예약 식별자와 승인 문구도 정제 대상에 포함했다.

## 검증

기존 supervisor tip은 Ubuntu의 Python 3.10·3.11·3.12에서 통과했다. 키오스크의 개발 테스트에는 NumPy와 Pillow가 필요하며 한 테스트가 체크아웃의 스크립트를 사용한다. 개발 및 CI 명령을 `python -m pip install -e '.[dev,kiosk]'`로 맞추고 키오스크 테스트 171개가 통과하는 것을 확인했다. 운영 장치나 실제 모델을 이용한 성능 평가는 이번 정리의 검증 범위에 포함하지 않았다.

기존 #2의 `dfc8c52`에서 Ubuntu Python 3.12 검사는 1,441개 통과, 71개 건너뜀, 1개 실패였다. 일반 설치에서 체크아웃의 `kiosk_autorun.py`를 찾지 못해 종료 신호 전달 테스트가 실패했다. 새 스냅샷에서 사용하는 editable 설치로 같은 테스트를 통과했다. [기존 PR 실행 결과](https://github.com/Phjrab/mediflow-medvlm/actions/runs/47528120849/job/145699105891)

공개본의 장치 설정은 호스트와 계정을 명시하거나 환경으로 제공한다. 설정이 없으면 연결 전에 중단하는 경우를 포함해 관련 테스트 5개가 통과했다. 복구 승인 비교는 원래와 동일한 세 필드를 결합해 고정 해시와 대조한다. 실제 기존 영수증의 판정 결과, 감독 코드의 두 단계 소스 해시, 운영 이벤트 33개의 상태와 실패 횟수를 대조했다. 연구 매니페스트의 캠페인 식별자는 공개 프로젝트 접두어를 공유하지만 별도 값이며 과거 영수증에 고정된 소스와 일치한다. macOS에서는 기존 supervisor와 로컬 통합 후보 양쪽에서 Linux 프로세스 신원 및 작업자 종료 검사가 실패했다. 공식 테스트 환경은 Ubuntu다.

[정제 PR #3](https://github.com/Phjrab/mediflow-medvlm/pull/3)의 첫 Ubuntu Python 3.10 실행에서 1,502개가 통과하고 신호 처리 테스트 1개가 실패했다. 자식 프로세스는 `SIGINT`를 받아 번호 `2`를 남겼지만 테스트가 Python 버전별로 다른 `str(signal.SIGINT)`와 비교했다. 후속 커밋이 신호 번호를 직접 비교하며 종료 코드·자식 정리·작업 상태 검사도 계속 수행한다. PR은 원래 작업 이력을 연결하지 않고 squash 방식으로 단일 스냅샷을 반영하도록 준비했다. [첫 Python 3.10 실행](https://github.com/Phjrab/mediflow-medvlm/actions/runs/47529755777/job/145704076794)
