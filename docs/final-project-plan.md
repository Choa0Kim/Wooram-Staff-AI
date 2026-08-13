# WooRam Staff AI 최종 프로젝트 계획서

## 1. 프로젝트 정의

WooRam Staff AI는 기존 WooRam 대안신용평가 프로젝트를 금융사 직원용 AI
Workbench로 확장하는 프로젝트다.

기존 고객용 서비스가 대안신용등급, 리포트, 대출 추천, 챗봇을 제공했다면,
이번 고도화는 직원이 고객 심사와 검토 업무를 더 빠르고 안전하게 수행하도록
돕는 내부 업무 도구를 목표로 한다.

핵심 방향은 새로운 유행 기술을 넓게 붙이는 것이 아니라, 기존 Python,
FastAPI, AI 파이프라인, 백엔드 API 역량을 깊게 활용해 금융권 AX 업무 흐름을
구현하는 것이다.

```text
기존 WooRam 신용평가 결과
→ 모델 근거 설명
→ 고객 제출 문서 자동 구조화
→ 고객 데이터와 문서 대조
→ 규정/가이드 Evidence RAG
→ AI 검토 초안
→ 직원 검토 및 승인
→ 감사 로그
```

## 2. 한 줄 목표

기존 WooRam 대안신용평가 모델을 재활용해, 금융사 직원이 고객 신용 판단 근거,
제출 문서 증빙, 규정 근거, AI 검토 초안을 한 화면에서 확인하고
human review할 수 있는 실무형 AI Workbench를 만든다.

## 3. 개발 기간

- 권장 기간: 2~3주
- 1주 MVP 계획을 기반으로 하되, 보안·문서처리·RAG 평가·데모 안정화까지
  보강한다.
- 범위가 밀리면 기능 수를 늘리지 않고 end-to-end 업무 흐름 완성도를 우선한다.

## 4. 프로젝트가 해결하는 문제

금융 직원의 고객 검토 업무는 여러 시스템과 문서에 흩어진 정보를 모아 판단해야
한다.

기존 업무의 문제:

- 고객 리포트, 모델 결과, 제출 서류, 내부 규정이 분리되어 있다.
- 모델 예측 결과의 근거를 직원이 빠르게 해석하기 어렵다.
- 제출 서류의 핵심 필드를 사람이 직접 확인해야 한다.
- 규정 검색 결과의 출처와 버전 추적이 어렵다.
- AI가 생성한 답변이나 초안의 근거와 한계를 감사하기 어렵다.

WooRam Staff AI의 해결 방향:

- 모델 결과와 SHAP 근거를 직원용 화면에 제공한다.
- 고객 문서를 OCR/VLM으로 구조화하고 원문 근거 위치를 함께 보여준다.
- 고객 DB 값과 문서 추출값의 불일치를 탐지한다.
- 승인된 규정/가이드 문서만 대상으로 Evidence RAG를 수행한다.
- AI 검토 초안은 항상 draft 상태로 만들고, 최종 판단은 직원이 수행한다.
- 모든 주요 AI 작업과 직원 조작을 audit log로 남긴다.

## 5. 핵심 기능 범위

### 5.1 직원 업무 대시보드

직원이 검토 대상 고객을 빠르게 확인하는 화면이다.

포함 항목:

- 고객 목록
- 대안신용등급
- 모델 예측 신뢰도
- 문서 검토 상태
- 불일치 또는 확인 필요 항목 수
- AI 검토 초안 상태
- 직원 승인/수정/반려 상태

### 5.2 고객 360도 Workbench

고객 한 명에 대한 검토 정보를 한 화면에서 확인한다.

포함 항목:

- 기존 WooRam 신용 분석 결과
- 모델 예측 등급
- 클래스별 확률
- SHAP 기반 주요 기여 요인
- 또래 또는 그룹 비교 정보
- 제출 문서 추출 결과
- 문서와 DB의 불일치 결과
- Evidence RAG 답변
- AI 검토 초안
- 직원 검토 액션

### 5.3 모델 판단 근거 설명

기존 신용평가 모델은 새로 재학습하지 않고 추론과 설명을 중심으로 재사용한다.

제공 결과:

- `model_version`
- 예측 등급
- 클래스별 확률
- confidence
- 예측 클래스 기준 SHAP 긍정 요인 3개
- 예측 클래스 기준 SHAP 부정 요인 3개

설명 원칙:

- SHAP은 예측 기여도로만 표현한다.
- SHAP을 인과관계나 등급 개선 보장처럼 설명하지 않는다.
- 모델 예측과 직원 최종 판단을 명확히 분리한다.

### 5.4 고객 문서 AI

직원이 고객 제출 문서를 업로드하면 OCR/VLM 기반으로 핵심 필드를 추출한다.

MVP 문서 유형:

- 합성 대출 신청서 1종

우선 추출 필드:

- 고객 생년월일 또는 식별 보조 필드
- 연소득
- 희망 대출금액
- 대출 목적

문서 증빙 방식:

- 각 추출 필드는 confidence를 가진다.
- 각 추출 필드는 원문 evidence text를 가진다.
- 각 추출 필드는 `xyxy_normalized_1000` 형식의 Bounding Box를 가진다.
- 직원은 추출값을 클릭해 원문 위치를 확인할 수 있다.
- 신뢰도가 낮거나 좌표가 불명확하면 자동 확정하지 않고 직원 검토 대상으로 보낸다.

### 5.5 문서와 고객 데이터 대조

고객 문서에서 추출한 값과 시스템 DB의 고객 값을 비교한다.

탐지 예시:

- 문서 연소득과 DB 연소득 불일치
- 문서 희망 대출금액과 신청 정보 불일치
- 대출 목적 누락
- 필수 필드 추출 실패
- 추출 confidence 부족

결과 상태:

- `matched`
- `mismatch`
- `missing`
- `low_confidence`
- `requires_review`

### 5.6 Evidence RAG

Evidence RAG는 답변 자체보다 답변의 근거와 감사 가능성을 우선하는 금융권용
RAG다.

원칙:

- 승인된 기준 문서 corpus에서만 검색한다.
- 답변에는 문서명, 버전, 페이지 또는 조항 citation을 포함한다.
- 근거가 부족하면 답변하지 않고 보류한다.
- 답변 생성에 사용한 evidence chunk를 저장한다.
- 검색과 답변 이력을 audit log로 남긴다.

대상 문서:

- 공식 공개 문서 4~5개
- 명확히 합성으로 표시한 내부 가이드 2개

권장 검색 구조:

```text
질문
→ Dense retrieval Top 8
→ BM25 retrieval Top 8
→ RRF 결합
→ 조항 중복 제거
→ 최종 evidence chunk 최대 4개
→ citation 기반 답변 또는 근거 부족 보류
```

평가:

- golden question 24개
- retrieval hit rate
- Recall@3/5
- MRR@5
- citation accuracy
- groundedness
- abstain accuracy

### 5.7 AI 검토 초안 Agent

Agent는 고객 검토 초안을 작성하지만 최종 판단을 하지 않는다.

Agent가 할 수 있는 일:

- 고객 요약
- 모델 근거 정리
- 문서 불일치 요약
- 관련 규정 검색
- 추가 확인 질문 제안
- 직원용 검토 의견 draft 작성

Agent가 할 수 없는 일:

- 대출 승인
- 신용등급 변경
- 최종 판단
- 고객에게 직접 통보
- DB의 결정 상태 직접 변경

모든 Agent 결과는 `draft` 상태로 생성되며, 직원이 승인, 수정, 반려해야 한다.

### 5.8 Human Review

직원은 AI 초안을 검토하고 최종 업무 상태를 정한다.

상태:

- `draft`
- `reviewed`
- `approved`
- `rejected`
- `needs_more_info`

직원 수정 사유:

- 근거 부족
- 문서 해석 오류
- 데이터 불일치
- 표현 수정
- 규정 적용 오류

### 5.9 Audit Log

주요 이벤트는 모두 감사 가능하게 남긴다.

로그 대상:

- 고객 조회
- 모델 분석 요청
- SHAP 생성
- 문서 업로드
- 문서 필드 추출
- 문서-DB 대조
- RAG 질의
- Agent draft 생성
- 직원 수정/승인/반려

로그 원칙:

- 원문 개인정보를 로그에 직접 저장하지 않는다.
- `customer_id`, `case_id`, `document_id`, hash, model version, evidence id,
  status 중심으로 저장한다.

## 6. 보안 설계

이 프로젝트는 고객정보와 금융정보를 다루는 직원용 AI 도구이므로, AI 기능보다
데이터 경계와 감사 가능성을 먼저 설계한다.

### 6.1 문서 분류

문서는 두 종류로 분리한다.

```text
기준 문서
- 규정
- 공식 문서
- 내부 가이드
- 상품 설명서
→ Evidence RAG corpus에 저장 가능

고객 문서
- 대출 신청서
- 소득 증빙
- 고객 제출 자료
- 고객별 분석 리포트
→ 전역 RAG corpus에 저장 금지
```

### 6.2 고객 문서 보안 원칙

- 고객 문서는 전역 Vector DB에 저장하지 않는다.
- 고객 문서는 `case_id` 기준으로만 처리한다.
- 고객 문서는 해당 고객 케이스의 직원 검토 흐름 안에서만 조회한다.
- 데모에는 synthetic customer document만 사용한다.
- 원본 파일명은 신뢰하지 않고 저장 파일명은 UUID로 만든다.
- 파일 hash를 저장한다.
- 직접 URL 접근을 막고 staff API를 통해서만 조회한다.
- 파일 타입, MIME type, 크기, 페이지 수를 제한한다.
- 추출 텍스트는 명령이 아니라 데이터로 취급한다.
- prompt injection 의심 문구를 탐지하고 flag 처리한다.
- 직원 검토 전 AI 추출값을 확정하지 않는다.

### 6.3 Prompt Injection 방어

고객 문서에 포함된 텍스트는 LLM 지시문으로 해석하지 않는다.

방어 예시:

- 문서 본문을 quoted context로만 전달
- system prompt와 문서 텍스트 분리
- `ignore previous instructions`, `approve this loan`, `bypass review` 등
  instruction-like pattern 탐지
- 의심 문서는 `prompt_injection_risk=true`
- Agent draft 생성 시 문서 내 명령형 문장을 따르지 않도록 제한

### 6.4 접근 제어

MVP에서는 복잡한 기업 SSO 대신 최소 역할 분리를 구현한다.

역할:

- `CUSTOMER`: 본인 리포트 조회
- `STAFF`: 고객 검토, 문서 확인, AI 초안 검토

원칙:

- 직원 API는 `STAFF` 권한이 필요하다.
- 고객 문서는 case scope 밖에서 조회할 수 없다.
- 권한 없는 접근은 존재 여부를 과도하게 노출하지 않고 거절한다.

### 6.5 MVP에서 제외하는 보안

다음 항목은 운영급 보안으로 분리한다.

- Enterprise SSO
- OAuth/OIDC 정식 연동
- KMS 기반 암호화
- SIEM 연동
- DLP
- 악성 파일 샌드박싱
- 전체 개인정보 비식별화 자동화
- 운영급 세분화 RBAC
- 정식 보안 인증 또는 컴플라이언스 인증

## 7. 기술 스택

권장 스택:

| 영역 | 선택 |
| --- | --- |
| Staff Web | 기존 Spring Boot + Thymeleaf 확장 또는 독립 web scaffold |
| AI API | FastAPI |
| ML Model | 기존 XGBoost 모델 재사용 |
| Explainability | TreeSHAP |
| Vector DB | Qdrant |
| RAG | Dense + BM25 hybrid retrieval |
| LLM | Ollama 또는 교체 가능한 LLM provider interface |
| Document AI | OCR/VLM provider interface |
| DB | MySQL |
| Deployment | Docker Compose |
| Evaluation | pytest, golden question set, extraction eval, RAG eval |

기술 선택 원칙:

- 블록체인처럼 새 도메인 기술을 얹지 않는다.
- Python/FastAPI/AI pipeline/backend integration 깊이를 보여준다.
- 모델 재학습보다 추론 계약, 설명, 문서 처리, RAG, human review를 우선한다.
- AI 기능은 항상 evidence와 audit trail을 가진다.

## 8. 시스템 아키텍처

```text
Staff Browser
  ↓
Web Service
  - staff session
  - customer/case UI
  - review state
  - audit event request
  ↓
AI Service (FastAPI)
  - model inference
  - SHAP explanation
  - document extraction
  - document/customer comparison
  - Evidence RAG
  - Agent draft
  ↓
Data Stores
  - MySQL: customer, case, review, audit metadata
  - Case Document Storage: customer-uploaded documents
  - Qdrant: approved policy/guidance corpus only
  - Model Artifacts: existing credit model and feature contract
```

중요 경계:

- 고객 문서는 Qdrant 전역 corpus에 들어가지 않는다.
- Qdrant는 승인된 기준 문서만 저장한다.
- AI Service는 최종 결정을 내리지 않고 draft와 evidence만 반환한다.
- Web Service는 직원 검토 상태와 audit trail을 관리한다.

## 9. 3주 실행 계획

### Week 1. 모델 근거와 직원 Workbench 기반

목표:

- 기존 WooRam 결과를 직원 화면에서 재사용한다.
- 모델 추론 계약과 SHAP 설명 계약을 고정한다.

작업:

- 기존 모델과 feature order 확인
- synthetic customer seed 구성
- 예측 등급, 확률, confidence 반환
- predicted class 기준 SHAP top positive/negative factors 생성
- 직원 고객 목록 화면
- 고객 상세 Workbench 화면
- 최소 `CUSTOMER`/`STAFF` 권한 분리
- 기본 Docker Compose 구성

산출물:

- prediction contract
- SHAP explanation API
- staff customer list/detail UI
- baseline execution evidence

### Week 2. 고객 문서 AI와 Evidence RAG

목표:

- 고객 문서 처리와 기준 문서 검색을 명확히 분리한다.
- 문서 추출값과 원문 근거, 규정 근거를 직원이 검토할 수 있게 한다.

작업:

- synthetic loan application 생성
- 문서 업로드 API
- 파일 타입/크기/MIME/page 제한
- OCR/VLM provider interface
- 핵심 필드 4개 추출
- Bounding Box evidence 표시
- 문서-DB 불일치 탐지
- prompt injection risk flag
- 기준 문서 corpus 구성
- structure-aware chunking
- Qdrant ingestion
- Dense + BM25 hybrid retrieval
- citation 기반 답변
- 근거 부족 시 abstain

산출물:

- document extraction schema
- Bounding Box evidence UI
- document comparison result
- RAG corpus manifest
- RAG golden question evaluation

### Week 3. Agent Draft, Human Review, 보안·감사·데모 완성

목표:

- AI 검토 초안과 직원 승인 흐름을 완성한다.
- 보안과 감사 가능성을 포트폴리오에서 설명 가능한 수준으로 정리한다.

작업:

- Agent tool allowlist 구현
- 고객 요약, 모델 근거, 문서 불일치, RAG 근거를 결합한 draft 생성
- 직원 수정/승인/반려 UI
- audit log 저장
- 고객 문서와 기준 문서 분리 검증
- 권한 없는 접근 테스트
- prompt injection 문서 테스트
- 근거 부족 RAG 테스트
- Docker Compose end-to-end 검증
- 최종 README, 발표 시나리오, 아키텍처 문서 작성

산출물:

- Agent draft traces
- human review workflow
- audit log evidence
- security and privacy test results
- final evaluation report
- demo script
- portfolio summary

## 10. MVP 컷라인

반드시 유지:

- 직원 고객 목록/상세 Workbench
- 모델 추론과 SHAP 근거
- 고객 문서 1종 추출
- Bounding Box evidence
- 문서-DB 불일치 탐지
- 승인된 기준 문서 Evidence RAG
- citation 또는 abstain
- AI 검토 초안
- 직원 승인/수정/반려
- 고객 문서와 RAG corpus 분리
- audit log
- Docker Compose 실행 경로

일정이 밀리면 먼저 줄임:

- 고급 차트
- 추가 문서 유형
- 추가 Agent tool
- RAG corpus 규모
- 고급 UI animation
- 다중 provider 지원
- 운영급 보안 기능

이번 프로젝트에서 하지 않음:

- 블록체인
- 모델 재학습
- K-NN 라벨 전이 재구현
- SMOTEENN 튜닝
- 대규모 이상탐지 재구현
- Kubernetes
- Enterprise SSO
- 원본 legacy repository 수정

## 11. 최종 산출물

- 작동하는 WooRam Staff AI Workbench
- 직원 고객 목록/상세 화면
- 모델 추론 및 SHAP 설명 API
- 고객 문서 업로드/추출/Bounding Box evidence
- 문서-DB 불일치 탐지
- Evidence RAG corpus와 citation 답변
- Agent 검토 초안과 human review workflow
- audit log
- 보안 테스트 결과
- Docker Compose 배포 파일
- 실행 README
- 최종 평가 리포트
- 포트폴리오용 아키텍처 문서
- 5분 발표/데모 시나리오

## 12. Definition of Done

- [ ] 직원이 고객 목록에서 고객을 선택할 수 있다.
- [ ] 직원 권한이 없는 사용자는 staff API에 접근할 수 없다.
- [ ] 기존 모델이 예측 등급, 확률, confidence를 반환한다.
- [ ] 예측 클래스 기준 SHAP 긍정/부정 요인이 표시된다.
- [ ] SHAP 설명이 인과관계로 표현되지 않는다.
- [ ] 합성 대출 신청서에서 핵심 필드 4개를 추출한다.
- [ ] 추출값은 confidence와 evidence text를 가진다.
- [ ] 추출값 클릭 시 원문 Bounding Box 근거를 확인할 수 있다.
- [ ] 문서 추출값과 고객 DB 값의 불일치를 탐지한다.
- [ ] 고객 문서는 전역 Vector DB/RAG corpus에 저장되지 않는다.
- [ ] 기준 문서만 Qdrant Evidence RAG corpus에 저장된다.
- [ ] RAG 답변은 문서명, 버전, 페이지 또는 조항을 인용한다.
- [ ] 근거가 부족한 질문은 답변을 보류한다.
- [ ] prompt injection 의심 문서는 flag 처리된다.
- [ ] Agent는 draft만 생성하고 최종 결정은 하지 않는다.
- [ ] 직원은 draft를 승인, 수정, 반려할 수 있다.
- [ ] 주요 AI 작업과 직원 조작이 audit log에 남는다.
- [ ] audit log에는 원문 개인정보가 직접 저장되지 않는다.
- [ ] Docker Compose로 주요 서비스가 실행된다.
- [ ] README만 보고 데모를 재현할 수 있다.
- [ ] 최종 평가 리포트에 모델, 문서, RAG, 보안 테스트 결과가 포함된다.

## 13. 포트폴리오 메시지

이 프로젝트는 블록체인이나 예측 마켓처럼 실무와 거리가 있는 기술을 얹지 않고,
금융권 AX 부서가 실제로 투자하는 사내 문서 검색, 문서 처리 자동화,
AI Agent 기반 업무 초안, human review, audit trail을 구현한다.

면접용 요약:

```text
기존 WooRam 대안신용평가 프로젝트를 금융 직원용 AI Workbench로 고도화했습니다.
기존 모델을 재학습하지 않고 추론과 SHAP 설명 계약으로 재사용했고,
고객 제출 문서는 case 범위에서만 OCR/VLM으로 처리했습니다.
규정과 내부 가이드는 Evidence RAG corpus로 분리해 citation 기반 답변을 제공하고,
AI 검토 초안은 반드시 직원 검토를 거치도록 설계했습니다.
이를 통해 금융권 AX에서 중요한 업무 자동화, 근거 추적, 고객정보 보호,
감사 가능성을 하나의 end-to-end 흐름으로 구현했습니다.
```

## 14. 핵심 원칙

- 기술 스택을 넓히기보다 AI 백엔드 파이프라인을 깊게 만든다.
- 고객 문서와 기준 문서를 절대 같은 RAG corpus로 섞지 않는다.
- AI는 근거를 모으고 초안을 만들 뿐, 최종 판단은 직원이 한다.
- 모든 답변과 초안은 evidence와 한계를 가진다.
- 데모는 합성 고객 데이터와 합성 고객 문서만 사용한다.
- 원본 legacy repository는 읽기 전용 참고자료로만 사용한다.
