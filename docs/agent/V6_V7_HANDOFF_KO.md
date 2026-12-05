# V6/V7 R2 감독 인계

2026-11-14 사용자 채택 지시: `docs/research/V6_V7_R2_INSTRUCTIONS.txt` 전체 및 같은 날 모델·추론 강도 자율 위임. 기존 v1~v5와 2026-11-13 Release는 보존한다. 이 문서는 현재 실행 인계이며 V6/V7 완료 보고가 아니다.

## 최신 등록 — 2026-11-15 08:01 KST

`v6-common_train_freeze`가 실제 성공했다(2026-11-15 07:18:54 KST 완료, attempt1/failure0/recovery0). 07:37 예약의 단일 tick이07:38:27 KST에 완료를 반영했다. 실제 공통 train은 text7,997/VQA1,979이며 원본 행·전체 정답·공통 순서와 freeze identity를 보존했다. [동결 결과](../../reports/public_summary/v6/common_train_freeze_results.json)를 참고한다.

첫 seed 본학습10개와 CPU terminal 집계를 Sol/high 구현·Astra/high 독립검토 후 **등록 완료·실제 본학습 미실행** 상태로 등록했다. source commit `cab4a59887d42845909988d066c238574a275b4e`, worker source hash `b6fcf38c8c1cbc48abf5fe85797dc15fe416ac9f2dac6e165523878fbdf95634`, aggregate source hash `a58d62fe7d6c3b6be359dff9f7a0cd4b608f7edbbe141ca90e5ef5da1ab22e0b`, aggregate config hash `cb6a63b3af8e91cc407df45a369303d6986d15acd088ca8cc0263794a9669edd`, manifest `6282505feec5c200f498abba8e127cc469020bf19db6e56a87395d66a2a9c6d1`다. 총53개는 SUCCEEDED31/PENDING11/IMPLEMENTATION_PENDING11이며 현재 worker는 없다. 기존561파일·다른42state와 모든누적횟수를 보존했다.

새 작업은 `v6-first-seed-T1`~`T6`, `v6-first-seed-V1`~`V4`이며 모두 실제 성공한 common freeze에 독립 의존한다. aggregate `v6-first_seed_final`은10개 terminal을 기다린다. 다음 예약 대상은 `v6-first-seed-T1`이다. workspace `outputs/v6_v7/first_seed/registration-receipt.json`과 `prepared-activation.json`에 실제 명령·identity를 저장했다. **등록을 반복하지 않는다.** 기존 coordinator1602f35·service·deployment_receipt를 유지한다. 이번 tick1회/등록후 추가tick0/GPU실행0이며 정상 worker는 한 번 확인 후 종료한다.

첫 seed20261023, 독립 원본Base·한 pass·effective16·text500updates/마지막13개·VQA124updates/마지막11개를 유지한다. 완전한 final checkpoint와 학습 child 종료 뒤 fresh child reload만 완료로 인정한다. 재로드 probe는 학습 표본 sanity check이며 독립 성능평가가 아니다. 부분 optimizer/RNG resume은 미지원으로 실패 attempt를 보존한 뒤 같은 허용횟수 내 원본Base에서 재실행한다. 두 번 실패하면 실제 Astra 분석 뒤에만 마지막 복구를 허용한다. 새 recovery를 등록할 때 검증된 새 source의 supervisor를 사용하고 기존 누적횟수를 초기화하지 않는다.

검증은 설치본 전체830passed/52skip/32subtests, 마지막 receipt-reuse 수정 후 정확한 최종 설치본114passed/4torchskip, 독립 native CPU185passed다. 실제10개 고정 설정의 표본·토큰·순서와 수치 partial-batch 평균을 확인했다. [구현 범위·제한](../../reports/public_summary/v6/FIRST_SEED_IMPLEMENTATION_KO.md), [기계 판독 집계](../../reports/public_summary/v6/first_seed_implementation.json), [실제 모델 선택 내역](../../reports/public_summary/v6/orchestration_log.json)에 근거를 보존했다.

**다음 미시작 구현:** 10셀 first-seed terminal 뒤 `v6-validation_caps`, 전체 공통 dev, family 선정, 추가seed≤8, test·보고 순으로 진행한다. 평가 조건을 먼저 동결하고 test를 선택에 사용하지 않는다. 지금 평가·추가seed·V7은 미시작이다. V6 terminal 뒤 V7 P0/P1/R0/R1을 별도 진행한다. GPU상한null·Jetson미실행·원본/새가중치비공개를 유지한다.

네이티브 예약은 20분 설정 ACTIVE다. 2026-11-15 08:01 KST 조회에서 다음 등록 시각은 **2026-11-15T08:02:28.961000+09:00**이며 활성 턴 때문에 지연될 수 있다. OS service는 launcher이고 별도20분 timer는 없다. 직전 전달HEAD338deab 실제CI43647223457는SUCCESS다. 이번 전달HEAD CI는 workspace `outputs/v6_v7/git_receipt.json`의 별도 실제 조회를 우선하며 이전 CI를 새 HEAD 성공으로 사용하지 않는다. 최종완료 조건 미충족으로 예약을 유지한다.

## 최신 등록 — 2026-11-15 07:14 KST

`v6-preflight_smoke` CPU 집계가 실제 성공했다(완료 2026-11-15 06:29:23 KST, attempt1/failure0/recovery0). 고유8모델·텍스트6/VLM4 native GPU smoke10개 성공과 준비8·CPU10의 artifact 연결을 확인했다. 06:48 예약의 단일 tick이 완료를 반영했으며 추가 tick은 없다. [집계 실행 결과](../../reports/public_summary/v6/preflight_gate_results.json)를 참고한다.

다음 `v6-common_train_freeze`만 구현·검증 후 기존 supervisor `activate`로 등록했다. **등록 완료·실제 동결 worker 미실행**이며 현재 worker는 없다. 전체43개는 SUCCEEDED30 / PENDING1 / IMPLEMENTATION_PENDING12다. source commit `537bccc43785ca1861ff0c1e5b2707f77e70a1d1`, source hash `01279d04181e2dfc2e32875943f131ccaf08db3ea958a04fcef49b4c8860547f`, config hash `909b55c9e5e9a8de3c5a30559214f4995442cc12944f72845b05efdf28525ce8`, 활성 manifest `aecfc0e6ef3b44e9641223441602d93fa6c3130f3cbb41919c8c8e94ad7b9da5`다. 기존520파일·다른42개 state record·모든 누적 시도/실패/복구 횟수를 보존했다.

workspace `outputs/v6_v7/common_train_freeze/registration-receipt.json`과 `prepared-activation.json`에 실제 등록·명령·identity를 저장했다. **다시 등록하지 않는다.** 기존 coordinator1602f35·service·deployment_receipt를 유지한다. 다음 예약의 단일 tick이 CPU 동결을 실행하며 단독 queue 소유자는 supervisor다. worker 정상 실행 중이면 한 번 확인하고 종료한다.

계획은 text7,997/VQA1,979, 원본 행 bytes/순서 보존, 축별 공통 seed 순서, 독립 원본Base·한 pass·effective16·마지막 실제13/11개 loss 평균이다. GPU smoke adapter를 이어 쓰지 않는다. 보호 metadata11,350개·역사참조14개와 split 연결을 검증하고 기존 semantic test 후보188개를 보존했다. 전체 설치717passed/47optional-skipped/32subtests, 마지막 test-only import 격리 뒤 같은 runtime의 설치본56 및 Astra 독립 native56이 통과했다. 원본 ancestor audit 재수행·완전한 오염 제거·임상 정합성은 주장하지 않는다. [공통 동결 계획과 제한](../../reports/public_summary/v6/COMMON_TRAIN_FREEZE_KO.md), [구현 집계](../../reports/public_summary/v6/common_train_freeze_implementation.json)에 세부 근거가 있다.

**다음 구현:** 실제 동결 성공 뒤 `v6-first_seed_final`을 미시작 범위에서10셀로 세분화한다. 단일 supervisor가 개별 queue·누적 복구를 소유해야 하며 단계 내부에 별도 queue를 만들지 않는다. 고정 common freeze/recipe·정확한 seed순서/partial divisor·한 pass final checkpoint·fresh-process reload를 준수한다. 현재 본학습 worker 구현·본학습·validation cap·전체dev·family선정 추가seed≤8·test·V7은 미시작이다. 정상 identity를 보존하고 V6 terminal 뒤 별도V7 네 조건을 진행한다.

20분 네이티브 예약은 ACTIVE다. 07:14 조회에서 다음 등록 시각은 **2026-11-15T07:14:58.930000+09:00**이며, 활성 채팅 턴 동안 실행이 지연될 수 있다. OS service는 launcher이고 별도20분 타이머는 없다. 최신 scheduler receipt를 우선한다. 이전 전달HEAD505de28의 실제CI43642794688는SUCCESS다. 이번 전달HEAD의 CI는 workspace `outputs/v6_v7/git_receipt.json`에 별도 실제 조회하며 이전 CI를 새 HEAD의 성공으로 쓰지 않는다. 최종완료 조건 미충족으로 예약을 유지한다.

## 최신 등록 — 2026-11-15 06:24 KST

고유8모델의 텍스트6·VLM4, **native GPU smoke10개 모두 SUCCEEDED**다. 각20updates/320표본/제외0·대상projection adapter 변화·fresh-process reload를 검증했다. 총22시도와12실패는 그대로 보존했다. [실제 GPU 결과](../../reports/public_summary/v6/NATIVE_GPU_SMOKE_KO.md)를 참고한다. 공통 train 동결·V6 본학습·평가·추가seed 및 V7은 아직 미시작이다.

다음 미시작 CPU 집계 `v6-preflight_smoke` 하나만 supervisor `activate`로 등록했다. source commit `5b5cc75b38a1d0e95a11ab4071ea74dce6f470c0`, source hash `d28ab790165ec3e7b66022a207c1fc32125ccde6c49c63f2038661c23f842dfb`, config hash `39ea7e06e91e361b28e19e66457e8dfb7d9cd0e19d2bb88ab647e89ca4c47d6b`, 활성 manifest `fd9395b6772c607447b497153e2f21cc009e8461a3a7edc460640585b1c97457`다. 기존500파일 SHA와 다른42개 state record, 모든 누적 시도·실패·복구 횟수를 보존했다. 전체43개는 SUCCEEDED29 / PENDING1 / IMPLEMENTATION_PENDING13이다. **등록 완료·실제 gate worker 미실행**이며 현재 worker는 없다. 이 예약의 tick은 한 번뿐이고 등록 뒤 추가 tick·GPU worker는 만들지 않았다.

등록 영수증은 workspace `outputs/v6_v7/preflight_gate/registration-receipt.json`, 검토는 `astra-review.json`, 설정·명령은 `prepared-activation.json`이다. 다시 등록하지 않는다. 기존 coordinator1602f35·OS service·deployment_receipt의 명령을 유지한다. 다음 단일 예약 tick이 CPU gate를 시작하며 queue·복구 횟수는 계속 supervisor만 변경한다.

집계는 준비8·CPU10·GPU10의 실제 terminal 기록과 receipt/artifact SHA, 고정 model/data/config/source 연결, 전정답·gradient·adapter·fresh reload 증거를 재검증한다. 실패·차단 셀이 생긴 경우 이를 명시하며 감사 성공을 모든 셀 성공으로 바꾸지 않는다. 원본 base shard 전체를 다시 읽지는 않으며 준비 provenance와 실제 GPU loader의 기존 full-weight 검증 증거를 연결한다. saved adapter/processor/output bytes는 직접 재해시한다. GPU 라이브러리 import·GPU 연산·dev/test 조회·공통 train 동결·smoke adapter 본학습 재사용은 없다.

검증: Sol/high 구현 후 core/native 각각50passed, Astra/high 독립50passed와3변조·race검사, 일반 설치본 전체661passed/47optional-skipped/32subtests/기존Pillow경고6. 실제28개 선행 작업 읽기 전용 감사도10개 지원 셀을 확인했다. 정확한 source/test SHA를 승인한 snapshot으로 등록했으며 [구현 집계](../../reports/public_summary/v6/preflight_gate_implementation.json)에 공개 요약을 기록했다.

**다음 구현:** gate 성공 뒤 `v6-common_train_freeze`를 미시작 범위에서 구현한다. 지원 모델의 축별 전체 적격 교집합과 보호셋/group 경계, 표본·토큰·updates·recipe를 동결해야 하며 아직 이를 완료했다고 보지 않는다. 이후 first-seed10조건 queue 세분화·final checkpoint/fresh reload·평가·validation선정 추가seed≤8·별도V7 네 조건은 기존 R2를 유지한다.

네이티브 예약은 20분 설정 ACTIVE다. 06:24 조회의 앱 등록 다음 시각은 **2026-11-15T06:24:28.884000+09:00**이며 활성 채팅 턴 동안 실행이 지연될 수 있다. 최신 scheduler receipt를 우선한다. OS service는 launcher이고 별도20분 타이머는 없다. 이전 전달HEAD3c1e5f2의 실제CI43629717925는SUCCESS. 이번 전달HEAD CI는 workspace `outputs/v6_v7/git_receipt.json`에 실제 조회 결과를 따로 기록하며, 다음 점검에서 pending이면 해당HEAD를 확인한다. 최종 완료 조건은 미충족이므로 예약을 유지한다.

## 최신 복구 등록 — 2026-11-15 03:59 KST

이번 예약에서 supervisor tick을 한 번 호출해 V4의 두 번째 실패를 반영했다. 실제 native GPU smoke 성공은 T2·T5·T6·V1의4개다(각20updates/320표본/새process재로드). T3/T4는 backward OOM, V2/V3는20updates 뒤 fresh reload OOM, V4는 학습 전 native image merge shape 오류로 각각2회 실패했다. V6 본학습·공통 train 동결·평가·V7은 미시작이다.

worker가 없는 상태에서 T1의 기존 PEFT 검증 수정(f7eece1)을 마지막 복구로 등록했다. 이어 실제 Astra/high 진단·검토와 Sol/high 구현으로 Gemma 전정답 CE의64token 단위 재계산, 같은 lease를 상속한 학습 child 종료 후 reload child 실행, SmolVLM의 projected crop feature 결합을 수정했다. 설치 환경·정답·표본·seed·processor·recipe는 그대로다. CPU에서 원래 GC도 모델 참조를 해제하므로 추가 GC만으로 해결됐다고 주장하지 않고, 프로세스 종료로 GPU lifetime 중첩을 제거한다. 수학적 정답 평균은 유지하되 부동소수점 연산 순서는 달라질 수 있다.

수정 source commit `7896177f3f56547bd50fdbbe51a7c205f3c8fb8c`, source hash `befad7f25b1ea9cc5e0dfd82bb3e3a74fbd8605a09e16af59b6b13100f31dde8`다. T3/T4/V2/V3/V4만 supervisor `authorize-recovery`로 새 immutable source/config에 순차 연결했고 활성 manifest는 `7f35bcd93c46e3c30687040540b48f307c23f5f9ed9a33e3c3a97cdeb7e000bc`다. 모든 기존 실패·누적 횟수·성공 job과 baseline343파일 SHA를 보존했다. 현재 전체43개는 SUCCEEDED23 / PENDING6 / IMPLEMENTATION_PENDING14. PENDING6개 모두 attempts2/failure2/recovery1이며 다음 실행이 마지막 허용 시도다. 기존 coordinator1602f35와 단일 queue 소유권을 유지한다.

**복구는 등록 완료, GPU 재실행은 아직0회다.** `outputs/v6_v7/recovery/native-runtime-20261115/registration-receipt.json`이 최종 등록 근거다. `prepared-recoveries.json`은 생성 당시 후보 기록이며 다시 등록하지 않는다. T1 등록 영수증은 `outputs/v6_v7/recovery/gpu-target-coverage/T1-registration-receipt.json`이다. 현재 worker는 없고 다음 단일 예약 tick 대상은 `v6-native-smoke-T1`이다. 이 턴에서는 추가 tick·별도 GPU worker를 만들지 않았다. 정상 worker는 한 번 확인하고 종료한다.

검증: noneditable 전체611passed/47optional-skipped/32subtests/기존Pillow경고6; 독립 Astra/high native CPU72passed/1optional-skipped; 새5config의 실제 고정 data/source/recipe validation 통과. 전체 CUDA 메모리 적합성과 수정 후 fresh reload 성공은 다음 실제 시도로만 판정한다. 검토·진단·소스 및 테스트 SHA·등록·보존 근거는 위 recovery 폴더, 공개 집계는 [runtime 복구 기록](../../reports/public_summary/v6/native_runtime_recovery.json)에 있다.

네이티브 예약은 실제20분 간격 ACTIVE, 조회 당시 다음 시각은 **2026-11-15 04:01:28 KST**다. OS service는 launcher이며 별도20분 타이머가 아니다. 이전 전달 HEAD c50ff3d의 실제CI43602092164는SUCCESS. 이번 전달 HEAD의 실제 CI 상태는 `outputs/v6_v7/git_receipt.json`에서 별도 확인하며 이전 CI를 현재 성공으로 쓰지 않는다. 아직 최종 완료 조건을 만족하지 않아 예약을 유지한다.

## 최신 복구 준비 — 2026-11-14 22:52 KST

T1 native GPU smoke가 `GPU_CONFIG_TARGET_COVERAGE_MISMATCH`로 실제 두 번 종료했다(각 step0). PEFT는 대상20개 이상에서 exact 경로 목록을 동등한 suffix 목록으로 줄인다. 기존 검증의 문자열집합 비교가 이를 거부했으며, Astra/high가 pinned native10셀 meta에서 모두 재현했다. 실제 adapter 경로는 계획과 일치했다. 수정은 PEFT matcher로 전체 native tree에서 selector를 확장하여 정확한 대상집합을 요구하고, 기존 실제경로·shape·rank·count·NF4·frozen 검사를 유지한다. 이는 실제 GPU 학습 성공을 뜻하지 않는다.

수정 source commit `f7eece1a425aebbc7e4e6e9829f00e2de2a1f059`, source hash `9e3c0a3af52b674bd188c6355d0349a99c6f90872051e98c76a1ce3ae1d21cb8`. 기존 coordinator1602f35·서비스를 유지하고, 새 supervisor의 `revise-gpu-source`로 **미시작9개만** 수정 source와 새 immutable config에 연결했다. 활성 manifest는 `a864a2447e112a6a5583de88d84f4293976dafd0927aaed829dc30c956b82124`. config는 source_files/source_hash/config_hash 외 모든 내용이 동일하며 기존 config를 덮어쓰지 않았다. 43개 state record 전체와 기존241개 파일 bytes를 보존했다. 이번 heartbeat tick은 한 번이고 수정 뒤 GPU 실행은0회다.

등록 시 살아 있는 worker와 worker/GPU lease가 없음을 supervisor가 확인했다. T1의 state는 아직 `RUNNING / attempts2 / failure_count1 / recovery_attempts1`로, 두 번째 실제 exit를 다음 **예약 tick**이 반영한다. 직접 state를 고치거나 추가 tick을 호출하지 않는다. 다음 tick은 T1을 `ANALYSIS_REQUIRED / failure_count2`로 반영하고 수정된T2를 시작할 수 있다. 정상 worker가 있으면 한 번 확인하고 종료한다.

T1 마지막 허용 복구는 **준비만 했으며 등록·실행하지 않았다.** workspace `outputs/v6_v7/recovery/gpu-target-coverage/registration-receipt.json`에 `T1_registration_command`, `T1_registration_cwd`, `T1_registration_env`, preconditions가 있다. worker가 없는 점검에서 exact hold(attempts2/failure2), 현재 manifest가 위a864와 동일함, bound error signature·Astra 근거·기존파일/새소스/새config hash 보존을 확인하고 해당 `authorize-recovery` 명령을 실행한다. 후보는 `T1-revised-manifest.json`, 분석은 `T1-analysis-receipt.json`이며 예상 다음 manifest는 `43e8bd85f2592d6506fb57477133e1b473720f21e1e2385a316624ee7c2aca9f`다. 이 등록도 worker를 시작하지 않는다. 다른 정당한 source revision으로 parent manifest가 달라졌다면 후보를 강제 적용하지 말고 최신 manifest의 나머지 job을 보존하여 재검증한다. 누적 횟수는 초기화하지 않는다.

검증: native CPU 독립87passed/1optional-skipped, 실제10셀 meta 수정검사, core supervisor231passed/1skip, 일반 wheel 전체598passed/28optional-skipped/32subtests/기존Pillow경고6. Astra/high 최종 SHA 승인을 받았고 snapshot bytes가 같다. private 근거는 위 recovery 폴더의 `astra-final-review.json`, `candidate-all10-meta.json`, `noneditable-test-receipt.json`, `prepared-candidates.json`, `registration-receipt.json`이다. 공개 집계는 [GPU 오류·수정 기록](../../reports/public_summary/v6/native_gpu_source_recovery.json)이다.

네이티브20분 예약은 ACTIVE, 확인 당시 다음23:01:28 KST. 현재 native GPU 성공0, 본학습·평가·공통 train 동결은 아직 미실행이다. 완료19개(CPU10 포함)와 향후 V6/V7 범위, 무제한 시간상한, Jetson 금지 및 비공개 데이터/새가중치 제한을 유지한다. 이전 전달HEAD21e47e7 실제CI43599136106은SUCCESS였고, 이번 새 전달HEAD의 실제CI는 workspace git_receipt에서 별도 확인한다.

## 최신 등록 — 2026-11-14 22:17 KST

CPU native preflight10개가 모두 최초 시도에 성공했다. 텍스트6경로의 잠정 적격 교집합은7,997개, VLM4경로는1,979개다. 제외는 context overflow이며 정답을 자르지 않았다. 아직 공통 train 동결·GPU native smoke·본학습·평가 완료가 아니다.

다음 미시작 `v6-native-smoke-T1..T6,V1..V4` 10개를 기존 supervisor의 `activate`로 등록했다. 활성 manifest hash는 `30d28fbfbb110c1f5c577ec2bc84bddb0cb8aaca7220da302c8b0bc0d24a3b87`, GPU source commit은 `9634b0f4e1b56fb1cefe13ce1084ce32dd737eea`, source hash는 `a0b8e6de3cdbae6b9952879f5ceb060d1188e1130dac795738504146cb164a62`다. 기존19개 성공 결과를 포함한 state33개와 파일262개 bytes를 보존했고 모든 누적 시도·실패·복구 횟수도 유지했다. 전체43 jobs는 SUCCEEDED19 / PENDING10 / IMPLEMENTATION_PENDING14다. 이번 heartbeat의 tick은 한 번뿐이며 등록 후 추가 worker를 실행하지 않았다.

현재 worker는 없고 다음 단일 tick은 `v6-native-smoke-T1`을 시작한다. 기존 OS coordinator1602f35·서비스·deployment_receipt의 상태/재개 명령을 유지한다. 새 job만 위 immutable snapshot의 `campaign_gpu_smoke`를 사용한다. 각 셀320개 train·20updates, strict native NF4/LoRA projection, 전정답 마스킹, finite gradient·각 projection adapter 변화, 저장한 processor, 새 프로세스의 held-TRAIN greedy generation을 확인한다. actual CUDA/NF4/VRAM fit은 아직 미검증이다. smoke adapter를 본학습에 이어 쓰지 않는다.

GPU lease는 supervisor wrapper 소유이며 reload가 동일 worker/GPU lock FD를 상속한다. 공유 GPU 원장 `runtime/gpu_budget.json`의 native_smoke_train/reload phase로 누적하고 5개 시간 상한은 모두null이다. 같은 config의 허용된 복구는 원본 Base에서 다시 시작하며 이전 private attempt directory와 diagnostics를 보존한다. 부분 optimizer/RNG resume은 이 smoke에 없으며 완료 marker가 검증된 output만 재사용한다. 생존 worker를 임의 재시작하지 않는다.

검증: 실제 pinned processor 저장/재로드 및 CPU PEFT runtime9검사/15subtests, CPU worker29검사, 일반 wheel 전체523passed/24optional-skipped/32subtests/기존Pillow경고6. Astra/high의 최종 SHA 검토가 승인했고 CPU10 실제 receipt로 설정320개·shared ledger binding도 검증했다. 근거는 workspace `outputs/v6_v7/gpu_smoke/`의 `astra_review.json`, `noneditable-test-receipt.json`, `registration-receipt.json`, `deployment-native-gpu-smoke.json`이다. [CPU 결과](../../reports/public_summary/v6/NATIVE_PREFLIGHT_KO.md)와 [GPU 구현/등록 집계](../../reports/public_summary/v6/native_gpu_smoke_implementation.json)를 참고한다.

다음 미시작 구현은 GPU10 결과 뒤 aggregate `v6-preflight_smoke` gate와 supported-model common train/recipe freeze다. 이후 first-seed/final checkpoint/evaluation/extra-seed/V7은 여전히 미구현·미시작이다. 실제 GPU 오류의 source 복구가 필요하면 frozen config에 source hash도 있다는 점을 확인하고, 근거 있는 supervisor recovery 절차로 처리한다. 기존 config/manifest/state를 직접 수정하지 않는다.

네이티브20분 예약 ACTIVE, 확인 당시 다음시각22:19:58 KST다. 이 값은 역사 기록이며 최신 scheduler receipt를 우선한다. 이전 전달HEAD33087ef의 실제 CI43581444434는SUCCESS. 새 전달HEAD CI는 git receipt에 실제 조회 결과로 기록하며 성공을 미리 가정하지 않는다.

## 최신 등록 — 2026-11-14 18:36 KST

고유8개 모델의 준비가 모두 성공했다. V1/V4는 각각 시도3회·실패2회·복구2회를 그대로 유지한다. 이번 18:19 예약의 tick은 한 번뿐이며 V4 성공을 검증한 뒤 worker가 없는 미구현 gate에서 다음 코드를 구현했다. 새 작업을 이 턴에 실행하지 않았다.

`refine-preflight`로 미시작 gate를 세분화했다. 활성 manifest hash는 `5c6d818fdf9a43d2fe4c74ed80f499986d8098c272126949a9f62895e7e9746c`, 새 source commit은 `2ff65d4d6435e14f0c5052044265308c399bf147`, source hash는 `19acab068e17abef54e9983d30d7b3e562e61b051f43f67d4fb91f8bb1146054`다. 기존23개 state record와 기존 파일131개의 bytes를 보존했다. 전체43 jobs 중 새 CPU10개는 `PENDING`, 새 GPU smoke10개와 aggregate gate는 `IMPLEMENTATION_PENDING`이다. 고유8모델/텍스트6·VLM4, 본학습10+추가최대8, V7별도4 범위는 변하지 않았다.

다음 단일 tick의 대상은 `v6-native-preflight-T1`이다. 기존 OS coordinator를 교체하지 않았다. 각 새 job은 위 immutable snapshot의 `campaign_preflight`를 사용하고, worker/queue/복구 횟수는 같은 supervisor가 소유한다. 등록을 반복하거나 별도 worker를 시작하지 말고 아래의 기존 점검 명령을 한 번 사용한다.

CPU worker는 기존 train 텍스트8,000개 또는 SLAKE1,979개 전체를 native processor로 검사하며 정답을 자르지 않는다. template 날짜는 `2026-11-14`, context 적격성은2048로 고정한다. 파일·모델·소스·환경 version을 확인하고 적격/제외 IDs와 source/task/label별 이유를 private에 저장한다. 알려지지 않은 encoder 오류·파일 변조·mask 위반은 셀 실패다. 완료 directory marker와 artifact SHA가 맞으면 receipt 작성 직전 중단도 동일 identity로 복구한다. CPU/meta 성공은 weights/CUDA/gradient/update/reload/본학습 성공을 뜻하지 않는다.

실제 native8모델 meta 구조·template와 SmolLM3 고정 날짜20사례를 검증했다. native contract12검사, CPU worker28검사, supervisor refinement89검사를 통과했고, 일반 wheel 설치 전체495passed/14optional-skipped/30subtests를 확인했다. Astra/high의 최종 검토와 source bytes가 일치한다. private 근거는 workspace `outputs/v6_v7/preflight/`의 `native_contracts_cpu_20261114.json`, `astra_review_20261114.json`, `noneditable-test-receipt.json`, `deployment-preflight.json`, `registration-receipt.json`이다. 공개 집계는 `reports/public_summary/v6/native_preflight_implementation.json`이다.

**다음 미시작 구현:** CPU jobs 이후 GPU smoke10개의 실행부를 개별 활성화한다. 새 strict projection 경로와 frozen native template를 실제 quantized loader에 적용하고, 모든 계열의 finite gradient·adapter 변화·20 updates·fresh reload를 검증해야 한다. 지금 역사 training loader/runner는 바꾸지 않았다. 모든 native eligibility와 지원 가능한 smoke 결과 뒤 공통 train을 동결한다. 기존 `v6-preflight_smoke` aggregate는 자식 결과를 검증하는 미구현 gate이며, CPU 작업 성공만으로 자동 성공시키지 않는다. first-seed/final checkpoint/평가/추가seed/V7은 여전히 미시작이다.

20분 네이티브 예약은 ACTIVE이며 등록 확인 당시 다음 시각은18:39:58 KST였다. 최신 시간은 scheduler receipt를 우선한다. 기존 전달 HEAD780cfc2의 실제 CI43576060020은 성공했다. 새 전달 HEAD CI는 `outputs/v6_v7/git_receipt.json`에서 별도 확인한다.

## 실행 경로와 감독 책임

- 작업 저장소는 체크아웃에서 `git rev-parse --show-toplevel`로 확인한다.
- 비공개 데이터 디렉터리는 실행 환경의 `MEDVLM_DATA_ROOT`를 사용한다.
- 감독 상태: data root의 `v6_v7/{manifest.json,state.json}`. 활성화 뒤에는 `state.manifest_path`가 가리키는 versioned manifest를 사용하며 최초 manifest.json은 보존한다. queue·다음 단계·누적 실패 횟수는 `campaign_supervisor`만 변경한다.
- 네이티브 예약 ID는 비공개 운영 기록에서 확인한다. 20분 간격의 실제 활성화·다음 시각은 `outputs/v6_v7/scheduler_receipt.json` 및 앱 저장 상태로 확인한다.
- OS 서비스는 운영 환경의 `MEDVLM_SUPERVISOR_UNIT`에 지정한 설치 유닛을 사용한다. 독립 worker를 시작하는 oneshot이며 예약 타이머가 아니다. `KillMode=process`로 launcher 종료가 정상 worker를 종료하지 않게 한다. CPU 테스트에서도 launcher 종료 후 worker 생존을 검증한다.
- worker의 실제 source snapshot, Python, argv, cwd, config/data/model/source hash는 각 job 및 `attempts/<job>/<attempt>/launch.json`에 저장된다. 실행 중 source·config·환경은 수정하지 않는다.

호스트에서 다음 명령을 한 번 호출한다. 기본 shell sandbox에서는 호스트 PID·systemd bus가 보이지 않을 수 있으므로 필요한 실행 권한으로 실제 호스트에서 확인한다.

```bash
systemctl --user start "${MEDVLM_SUPERVISOR_UNIT:?set the installed unit name}"
```

`outputs/v6_v7/deployment_receipt.json`의 `status_argv`는 읽기 전용 상태 조회, `tick_argv`는 같은 supervisor의 직접 재개 명령이다. 두 경로가 같은 lock을 사용한다. `state.json` 직접 편집, 별도 학습 launcher, 예약별 새 queue 생성은 금지한다. 상태·PID만으로 성공을 주장하지 않고 artifact receipt SHA까지 확인한다.

## 이번 초기 실행과 다음 미시작 범위

초기 GPU job은 `v6-engineering-t1-smoke-20261114`다. 기존 MIX8000 중 seed 고정 320개/validation8, 20 updates, accumulation16, 같은 Qwen3-1.7B base로 기존 엔진의 독립 실행·저장·새 process reload를 확인한다. 신규 run/config를 사용하며 기존 결과를 덮어쓰지 않는다. **V6 공통 train 동결·본학습 또는 전체 10개 native smoke 통과로 세지 않는다.** 성공 receipt에는 실제 step20·320표본·제외0·adapter 변화·final reload가 필요하다.

그 뒤 고유 8개 모델의 revision·권한·native tokenizer/processor·파일 hash를 준비한다. 한 모델의 실패가 다른 준비 job을 막지 않는다. 실패 모델을 성공 모델로 바꾸거나 모델 수를 줄여 완료했다고 쓰지 않는다.

나머지는 `IMPLEMENTATION_PENDING` gate로 명시돼 있다. 예약 점검은 정상 worker가 있으면 한 번 확인 후 끝낸다. worker가 없고 미구현 gate에 도달하면 다음 미시작 범위만 구현·검증한 후 새 source snapshot으로 등록한다. 구체적 우선순위는 `docs/research/V6_V7_ARCHITECTURE_AUDIT_KO.md`다.

1. Phi fused projection, Qwen3.5 linear attention, native multimodal 경로, SmolLM3 날짜·no-thinking 결정성, 전체 정답 mask와 gradient/adapter 검증.
2. 보호셋·group 경계 확인 및 모든 지원 모델의 2048 input+target 적격 교집합. 본학습 중 truncation/추가 제외 금지. 각 native 경로의 20-update smoke.
3. 공통 train·recipe 동결 → 10개 first-seed 본학습 → validation cap 보정 한 번 → 전체 공통 dev → 서로 다른 계열 2개씩 selection 동결 → 추가 seed 최대8조건 → test·보고. 검증 전에 test를 조회해 selection하지 않는다.
4. final checkpoint·실제 fresh final reload, full-token likelihood scorer, 실패 포함 예정 분모, paired/group bootstrap 및 resource 기록을 구현한다. 기존 minimum-validation-loss selection을 새 final 선택으로 재해석하지 않는다.
5. V6 terminal 후 V7 P0/P1/R0/R1 독립 base 학습·평가. core/M 동일, replay20%, N 공식 및 최소800, 기존 v4 random 연결 고정, 71762 원본 parent unknown·개별 QA 임상 정합성 미검증 유지.

`activate --manifest <새 manifest>`는 미시작 pending job의 실행 부분만 허용한다. job/cell/run/phase/dependencies 및 이미 시작된 identity를 보존하며 revision audit를 남긴다. 세부 실험은 기존 선언된 8모델/10셀, V6 최대18본학습, V7 최대4조건 안에서만 추가한다. 미구현을 FAILED나 완료로 바꿔 예약을 종료하면 안 된다. 현재 미래 job은 단계별 placeholder이므로 실제 10셀/추가8조건을 등록하기 전 supervisor가 조건별 queue와 복구 횟수까지 소유하도록 미시작 gate의 세분화 등록을 구현·검증한다. 단일 단계 worker 안에 별도 queue owner를 만들지 않는다.

## 복구 및 추론 모델

최초 시도+기술 복구 최대2회는 영속 state에 누적한다. PID뿐 아니라 boot ID와 process start ticks를 검사한다. 늦은 heartbeat만으로 살아 있는 worker를 종료하지 않는다. 완료되지 않은 checkpoint·바뀐 identity에서 resume하지 않는다.

2회 실패 후에는 `ANALYSIS_REQUIRED`로 보류하고 실제 Astra 분석 후 `authorize-recovery --job-id ... --analysis-receipt ...`로 남은 1회만 허용한다. 분석 receipt는 실제 호출 모델·강도·원인·결과·누적 실패 수와 근거 artifact SHA를 기록한다. 실패 횟수를 초기화하지 않는다.

### 2026-11-14 Qwen3.5 준비 복구 인계

`prepare-V1`의 두 worker exit는 모두 실패다. Hub 접근·고정 revision 확인은 성공했지만 `model.safetensors-00001-of-00001.safetensors`를 기존 파일명 allowlist가 인식하지 못했다. 기존 failure의 `resolve_pin` 단계명은 실제 실패 위치보다 앞선 값이다. Astra medium 분석과 로컬 CPU native config/tokenizer/processor 확인을 완료했다. 6개 성공 준비 결과, 모델 pin, 기존 snapshot·attempt는 보존한다.

수정 코드와 검증 결과는 Git 이력에 보존하고, 실제 등록용 후보는 작업 폴더의 `outputs/v6_v7/recovery/prepared_recovery.json`에 저장한다. 이 후보 파일의 존재는 등록·복구 성공을 뜻하지 않는다. 이번 점검에서는 추가 tick이나 마지막 시도를 실행하지 않았다. 다음 예약의 **단일 tick**이 두 번째 실패를 영속 상태에 반영하면 V1은 `ANALYSIS_REQUIRED`가 되고 나머지 준비 job은 계속 진행할 수 있다. 정상 worker가 있으면 통상 규칙대로 해당 점검을 끝낸다.

worker가 없는 점검에서 V1의 `failure_count=2`, `attempts=2`, `ANALYSIS_REQUIRED` 및 후보의 원본 job/manifest hash가 현재 상태와 일치하는지 확인한다. 후보에 기록된 수정 snapshot의 supervisor로 `authorize-recovery --job-id prepare-V1 --analysis-receipt <검증된 분석 receipt> --manifest <수정 manifest>`를 실행한다. 이 연산은 해당 실패 job의 `cwd/source_files/source_hash`만 변경하며 나머지 job, argv, config/data/model identity와 누적 횟수를 보존한다. 이전 manifest와 실행 snapshot을 수정하지 않는다. 기존 OS launcher는 versioned manifest를 읽으므로 서비스 교체는 필요 없다. 이 등록 자체는 worker를 실행하지 않으며 다음 예약의 tick이 남은 마지막 시도를 시작한다. 후보·분석이 변경됐거나 검증되지 않았으면 등록하지 않는다.

**2026-11-14 08:28 UTC 갱신:** V1 수정 snapshot은 08:21 UTC에 supervisor API로 등록됐다. 현재 versioned manifest는 `f5025fc060467924da8ceafb9874cec6a1d402f08d732a43f36d7b977dd6eacb`, V1 source commit은 `f45378c847498682132de00300f367dedd480fb4`다. `outputs/v6_v7/recovery/prepare-V1-registration-receipt.json`과 `prepared_recovery.json`은 `REGISTERED_NOT_STARTED`를 기록한다. 위 준비 절차를 다시 실행하지 말고 현재 state와 등록 receipt를 우선 확인한다. 두 기존 시도·실패는 유지됐고 마지막 시도는 다음 단일 tick의 대상이다.

V4도 두 번의 `native_assets` ImportError 뒤 보류됐다. Astra medium은 SmolVLMProcessor가 필수로 요구하는 `num2words` 누락을 확인했다. worker가 없는 상태에서 공식 PyPI SHA256과 대조한 `num2words==0.5.14`, `docopt==0.6.2`만 추가했고 기존 배포판은 변경·삭제하지 않았다. 전체 환경 전후 목록, 설치 artifact hash, native processor·합성 이미지 CPU 검증, V1 native 재확인은 `outputs/v6_v7/recovery/v4/`에 있다. 기존 모델·source snapshot·argv·config/data identity는 유지한다. 저장소 train extra와 training lock은 재현을 위해 추가 의존성을 선언한다.

V4 최종 Astra 검토 후 08:27 UTC에 남은 1회 복구를 supervisor API로 등록했다. `outputs/v6_v7/recovery/v4/registration-receipt.json`을 확인한다. V1/V4 모두 `PENDING`, `attempts=2`, `failure_count=2`이며 실제 세 번째 실행은 아직 시작하지 않았다. 이번 점검에서 tick은 한 번뿐이며 별도 launcher는 없다. 기존 queue 순서대로 V1 다음 V4가 진행된다. 후속 정상 worker는 한 번 확인하고 종료한다. 이 환경 의존성 수정과 native CPU 검증을 본학습·GPU smoke·full weights 검증 성공으로 세지 않는다.

상태 수집은 local Python, 필요 시 Luna low/medium. 일반 구현은 Sol medium, 학습 pipeline은 Sol high. 아키텍처·누수·반복 오류는 Astra medium/high, 복잡한 종합 설계는 Astra high/xhigh. 현재 채팅 모델을 바꿨다고 주장하지 않는다. 실제 subagent 호출 모델/effort와 결과는 `reports/public_summary/v6/orchestration_log.json`에 누적한다. 네이티브 heartbeat의 모델/effort override는 현재 도구가 노출하지 않는다.

## 종료 조건과 공개 범위

GPU 시간 상한 5개는 모두 null/unlimited다. 유한 모델·데이터·seed·1 pass 범위만 제한한다. Jetson은 `docs/research/JETSON_DEPLOYMENT_VALIDATION_PLAN_KO.md` 계획만 있으며 접속·실행 금지다. 사람 검토는 실제 없으면0건이다.

코드·집계 보고서만 기존 feature branch에 commit/push하며 main 병합은 하지 않는다. 원본 데이터·새 V6/V7 가중치·optimizer/RNG·비공개 예측을 공개하지 않는다. 11/13 승인 Release는 보존하며 새 가중치 공개 승인으로 확대하지 않는다.

모든 선언 셀의 실제 terminal 사유, V6/V7 최종 보고서·재현 명령·보존 검증 및 최종 HEAD의 실제 GitHub CI가 있어야 `finalize --receipt ...`를 호출한다. `ready_to_stop_scheduler=true`를 확인한 뒤 **이 campaign의** 네이티브 예약만 PAUSED로 바꾸고 실제 상태를 재확인한다. 서비스는 worker가 없음을 확인한 뒤 정리한다. 미실행·차단·실제 수행을 최종 보고에서 분리한다.


## 공개본 정제 기록

`reports/public_summary/v6/orchestration_log.json`에서 실행 환경의 에이전트 경로를 처음 등장한 순서대로 `agent-01`부터 `agent-19`까지 표기했다. 33개 이벤트 중 30개가 이 별칭을 사용한다. 같은 경로는 같은 별칭을 사용하며 이벤트 순서, 결과, 상태와 누적 실패 횟수를 보존했다. 실행 경로, 예약 ID, 서비스 유닛 이름과 내부 채팅 식별자는 운영 환경에서 확인한다. 원래 승인 영수증은 대화 ID, 메시지 ID와 승인 원문 세 필드의 결합 SHA-256으로 대조한다.

공개용 `configs/runtime.example.yaml`에서는 장치 호스트와 계정을 비워 두었다. 장치 실행 시 신뢰한 호스트와 계정을 `--host`와 `--user`로 지정하거나 `MEDVLM_JETSON_HOST`와 `MEDVLM_JETSON_USER`를 설정한다. 두 값 중 하나라도 없으면 인벤토리 실행은 연결을 시도하기 전에 `DEVICE_TARGET_UNCONFIGURED`를 기록한다.

v2 검증 당시 예제 파일의 SHA-256은 `reports/public_summary/v2/resource_policy_verification.json`의 `owned_files`에 보존되어 있다. 이 기록은 릴리스 manifest의 `source_results_commit`인 `c0bd28c` 시점의 파일로 검증한다. 공개 정제 당시 예제 파일의 SHA-256은 `37126f935d8d6130561915a4d9a79269ef334b656cd38a0187c5720464c19f38`이다.
