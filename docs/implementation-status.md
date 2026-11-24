# WooRam Staff AI 구현 현황

> 검증 기준일: 2026-11-05 (KST)  
> 기준 브랜치: `feature/prediction-contract`  
> 기준 커밋: `1ce0933`  
> 현재 단계: Phase 4 — RAG and Review Draft

이 문서는 WooRam Staff AI에서 실제로 구현된 기능, 데모 수준으로 구현된
기능, 아직 설계 단계에 머문 기능을 구분하기 위한 현황 문서다. 기존
`README.md`는 초기 scaffold 상태를 설명하고 있어 현재 구현 현황의 기준으로
사용하지 않는다.

## 1. 현재 시스템 구성

```text
직원용 Spring Boot + Thymeleaf Workbench
                    ↓
                 FastAPI
  ┌─────────────────┼─────────────────┐
예측·SHAP 데모   문서 추출 데모   Evidence RAG
                                      ↓
                       BGE-M3 + BM25 + Qdrant
                                      ↓
                              Ollama 답변 생성
                                      ↓
                    직원 검토 액션 + 관리자 감사 화면
```

## 2. RAG 청크 수의 관계

`64`, `81`, `127`은 누적된 청크 수가 아니다. 공식문서 청킹 전략을
교체하면서 공식문서 청크 64개가 81개로 대체됐다.

### 이전 page-first 기준

```text
공식문서 청크 64개
+ 합성 내부 가이드 청크 46개
= 이전 통합 청크 110개
```

### 현재 heading-aware 기준

```text
공식문서 청크 81개 (`official-heading-v1`)
+ 합성 내부 가이드 청크 46개 (`synthetic-structure-v1`)
= 현재 통합 청크 127개
```

현재 파일을 직접 집계한 결과는 다음과 같다.

| 구분 | 청크 수 | 청킹 버전 |
| --- | ---: | --- |
| `OFFICIAL_PUBLIC` | 81 | `official-heading-v1` |
| `SYNTHETIC_INTERNAL` | 46 | `synthetic-structure-v1` |
| 전체 | 127 | 두 전략의 통합 결과 |

Corpus는 금융위원회 공식문서 5개와 프로젝트에서 작성한 합성 내부 가이드
2개로 구성되며 총 69페이지다. 현재 통합 청크 파일은 상위 작업공간의
`_workspace/wooram-staff-ai/06_all-rag-chunks.jsonl`이다.

## 3. 기능별 구현 상태

| 기능 | 상태 | 현재 구현 | 한계 |
| --- | --- | --- | --- |
| RAG corpus와 청킹 | 구현됨 | 공식 81개와 합성 46개를 127개로 통합 | 공식 PDF 원문은 저장소에서 재배포하지 않음 |
| BGE-M3 Dense 검색 | 구현·검증됨 | 1024차원 임베딩과 Qdrant 검색 | 모델 로딩 비용이 크고 로컬 환경 의존 |
| BM25 검색 | 구현됨 | 로컬 청크에 대한 키워드 검색 | 형태소 분석기 대신 단순 토큰 규칙 사용 |
| Hybrid RRF | 구현됨 | Dense와 BM25 순위를 결합 | 운영 데이터 기반 가중치 최적화는 미수행 |
| Cross-Encoder rerank | 평가 도구 구현 | 수동·평가 스크립트에서 비교 가능 | 기본 FastAPI 검색 경로에는 적용하지 않음 |
| Ollama 답변 생성 | 구현·검증됨 | 검색 근거만 전달해 직원 검토용 답변 생성 | 로컬 모델 품질과 실행 환경에 의존 |
| LangGraph workflow trace | 구현됨 | guard·청크 로딩·BM25·Dense·fusion·generation 단계 기록 | 2026-11-24 커밋. 노드별 소요 시간 기록이며 외부 관측 도구와는 미연동 |
| 개인정보 요청 차단 | 데모 구현됨 | 민감정보 키워드가 포함된 RAG 질문을 거절 | 범용 PII 탐지·마스킹 또는 DLP가 아님 |
| 감사 이벤트 | 데모 구현됨 | 조회·근거 확인·검토 액션을 이벤트로 표시 | DB 영속 저장과 실제 사용자 연계 없음 |
| 직원 검토 액션 | 데모 구현됨 | 초안 확인 완료·추가 서류 요청·메모 저장 | 프로세스 메모리에만 저장되어 재시작 시 소멸 |
| 수정·반려 흐름 | 설계 단계 | 제품 명세와 계획에 존재 | 현재 API와 UI에는 완전한 수정·반려 기능 없음 |
| 실제 XGBoost 추론 | 미구현 | C001~C003 결정론적 데모 결과 사용 | 레거시 모델과 실제 피처 미연결 |
| 실제 TreeSHAP | 미구현 | 고정된 SHAP 형태의 데모 요인 표시 | 실제 모델 출력에 대한 SHAP 계산 아님 |
| 실제 VLM/OCR | 미구현 | 합성 문서의 고정 추출 결과 사용 | 실제 PDF·이미지 인식 경로 없음 |
| Bounding Box UI | 데모 구현됨 | 고정 좌표를 클릭해 원문 위치 강조 | 실제 VLM 좌표 결과와 연결되지 않음 |
| 인증·접근통제 | 운영형 미구현 | 데모 고객 ID 기반 화면 | SSO·RBAC·실사용자 세션 없음 |

## 4. 개인정보 요청 차단

FastAPI RAG workflow와 수동 검색 도구에는 다음 민감정보 관련 키워드가
등록돼 있다.

- 주민등록번호
- 계좌번호
- 카드번호
- 전화번호·휴대폰번호
- 주소
- 실제 고객 정보 요청

키워드가 감지되면 RAG 검색과 답변 생성을 진행하지 않고
`REFUSED_SENSITIVE_REQUEST` 상태, 빈 citation과 빈 evidence를 반환한다.
LangGraph trace에는 `pii_guard_triggered=true`가 기록된다.

정확한 설명:

> 개인정보 관련 키워드가 포함된 RAG 질의를 규칙 기반으로 차단했다.

피해야 할 설명:

> 개인정보를 자동 탐지하고 마스킹하는 운영형 보안 시스템을 구현했다.

## 5. 감사 이벤트

FastAPI는 다음과 같은 데모 감사 이벤트를 반환하고, 관리자 화면은 이를
`Recent Audit Events` 목록으로 표시한다.

- 예측 결과 조회
- 문서 근거 조회
- RAG 근거 조회
- 검토 초안 생성
- 직원 검토 필요 상태
- 직원 검토 액션 제출

기본 이벤트의 행위자와 발생 시각은 데모 값이다. 직원이 검토 액션을
제출하면 해당 프로세스의 메모리에 액션이 저장되고 감사 이벤트 하나가
추가된다. 데이터베이스 저장, 실제 로그인 사용자 연결, 변경 불가능한 감사
저장소는 아직 구현되지 않았다.

정확한 설명:

> 조회·RAG 근거 확인·직원 검토 액션을 감사 이벤트로 구조화하고 관리자
> 화면에서 확인하는 데모 흐름을 구현했다.

## 6. 직원 검토 액션

현재 실제 API와 UI가 제공하는 액션은 다음 세 가지다.

| 액션 | 적용 조건 | 변경 상태 |
| --- | --- | --- |
| 검토 초안 확인 완료 | 문서 누락·불일치가 없을 때 | `draft_accepted` |
| 추가 서류 요청 | 문서 누락·불일치·저신뢰가 있을 때 | `documents_requested` |
| 검토 메모 저장 | 항상 가능 | `memo_saved` |

문서 문제가 있는 고객은 `검토 초안 확인 완료`가 비활성화되고 `추가 서류
요청`이 활성화된다. 선택된 액션은 FastAPI 프로세스 메모리에 저장되므로
서버 재시작 시 사라진다.

따라서 현재 상태는 완전한 `승인·수정·반려 시스템`이 아니라 다음과 같이
표현해야 한다.

> AI 검토 초안을 직원이 확인하고, 문서 이슈에 따라 완료 또는 추가 서류
> 요청을 선택하는 Human-in-the-loop 데모를 구현했다.

## 7. 검증 결과

2026-11-05에 현재 작업 트리에서 FastAPI 테스트를 다시 실행했다.

```powershell
$env:PYTHONPATH='ai'
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai\tests -v
```

결과:

```text
Ran 32 tests
OK
```

검증 범위:

- 예측 결과와 SHAP 형태의 계약
- 실패 결과와 실제 저신용 등급 분리
- 문서 4개 필드와 Bounding Box 계약
- RAG 근거 반환
- 개인정보 요청 거절
- 근거 부족 답변 보류
- Ollama 생성 경로
- 직원 검토 액션 상태 변경
- 비활성 액션 차단
- 검토 액션의 감사 이벤트 생성

Docker 데몬은 검증 시점에 실행되지 않아 전체 컨테이너 흐름을 당일 다시
실행하지 않았다. 이전 체크포인트에는 BGE-M3 Dense 검색, Qdrant, Ollama,
FastAPI와 Spring Web을 Docker Compose에서 연동한 검증 기록이 있다.

## 8. 현재 작업 트리 상태

2026-11-05 기준으로 아래 파일에 커밋되지 않은 LangGraph RAG 변경이 있었고,
2026-11-24에 한 커밋으로 정리했다.

- `ai/app/contracts.py`
- `ai/app/rag.py`
- `ai/requirements.txt`
- `ai/tests/test_api.py`
- `docker-compose.yml`

`ai/app/rag.py`의 LangGraph 생성 노드에 있던 깨진 한글 응답 문자열 3개는
같은 파일의 이전 함수에 남아 있던 정상 문장으로 복구했다. 근거 부족 응답과
답변 생성 사유 문장을 정확히 비교하는 회귀 테스트를 추가했고, 이 테스트가
수정 전에는 실패하고 수정 후에는 통과하는 것을 확인했다. 수정 후 FastAPI
테스트는 `Ran 33 tests OK`다.

## 9. 자소서에서 사용할 수 있는 표현

다음 표현은 현재 구현 상태와 일치한다.

> 공식문서 5개와 합성 가이드 2개를 127개 근거 청크로 구성하고,
> BGE-M3 Dense 검색과 BM25를 RRF로 결합한 Evidence RAG를 구현했습니다.
> 개인정보 관련 질의를 규칙 기반으로 차단하고, AI 검토 초안 이후 직원이
> 완료·추가 서류 요청·메모 저장을 선택하는 데모 흐름과 관리자 감사 이벤트
> 화면을 구성했습니다.

다음 표현은 현재 구현 범위를 넘어가므로 사용하지 않는다.

- 운영형 개인정보 탐지·마스킹 시스템을 구축했다.
- 감사 로그를 데이터베이스에 영속적으로 저장했다.
- 완전한 승인·수정·반려 프로세스를 구현했다.
- 실제 XGBoost와 TreeSHAP을 연동했다.
- 실제 VLM/OCR로 고객 문서를 인식했다.
- 실제 조직 계정과 권한 체계를 구축했다.
- 전체 시스템을 현재 운영하고 있다.

## 10. 관련 문서

- 최신 실행 체크포인트: `_workspace/wooram-staff-ai/CURRENT.md`
- 실제 corpus manifest: `_workspace/wooram-staff-ai/06_rag-corpus-manifest.json`
- 현재 통합 청크: `_workspace/wooram-staff-ai/06_all-rag-chunks.jsonl`
- RAG 구현·평가 기록: `_workspace/wooram-staff-ai/06_rag-portfolio-results.md`
- 제품 기능 명세: `docs/harness/wooram-staff-ai/staff-product-spec.md`
- 전체 계획: `wooram-staff-ai/docs/final-project-plan.md`
- 구현 저장소 README: `wooram-staff-ai/README.md` — 현재 상태보다 오래돼
  있으므로 구현 현황의 기준으로 사용하지 않는다.
