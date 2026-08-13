# WooRam Staff AI

WooRam Staff AI는 기존 WooRam 대안신용평가 프로젝트를 금융사 직원용 AI
Workbench로 확장하는 프로젝트입니다.

기존 고객용 서비스가 대안신용등급, 리포트, 대출 추천, 챗봇을 제공했다면,
이 프로젝트는 직원이 고객 검토 업무에서 모델 근거, 제출 문서, 규정 근거,
AI 검토 초안을 한 화면에서 확인하고 human review할 수 있게 만드는 것을
목표로 합니다.

## 핵심 목표

```text
기존 WooRam 신용평가 결과
→ 모델 확률과 SHAP 근거 확인
→ 고객 제출 문서 추출 및 원문 증빙 확인
→ 고객 DB와 문서 값 대조
→ 규정/가이드 Evidence RAG 검색
→ AI 검토 초안 생성
→ 직원 승인/수정/반려
→ 감사 로그 기록
```

## 프로젝트 원칙

- 기존 Web-Server와 LLM 저장소는 읽기 전용 참고자료로만 사용합니다.
- 실제 구현은 이 저장소에서만 진행합니다.
- 실제 고객정보나 고객 문서는 커밋하지 않습니다.
- 고객 제출 문서는 전역 RAG/Vector DB corpus에 저장하지 않습니다.
- 기준 문서만 Evidence RAG corpus에 저장합니다.
- AI 결과는 항상 직원 검토가 필요한 `draft`로만 생성합니다.
- 모델 확률, SHAP, 문서 추출 신뢰도, RAG 근거 상태를 서로 다른 지표로
  표시합니다.

## 저장소 구조

```text
.
├── ai/                  # FastAPI 기반 AI API
├── web/                 # Spring Boot + Thymeleaf 직원 화면
├── data/
│   ├── synthetic/       # 합성 고객/문서 데이터
│   └── rag/             # 승인된 기준 문서 corpus manifest
├── eval/                # 문서 추출/RAG/데모 평가 자산
├── infra/               # 로컬 인프라 초기화 자료
├── docs/                # 아키텍처와 운영 문서
├── docker-compose.yml
└── .env.example
```

## 서비스 구성

```text
Staff Browser
  ↓
Spring Boot Web
  - 직원 화면
  - 세션/권한
  - 검토 상태
  - 감사 이벤트
  ↓
FastAPI AI
  - 모델 추론
  - SHAP 설명
  - 문서 추출
  - 문서-고객 데이터 대조
  - Evidence RAG
  - AI 검토 초안
  ↓
MySQL / Qdrant / Ollama
```

## 로컬 실행 목표

최종 목표 명령은 다음입니다.

```bash
docker compose up --build -d
```

현재는 초기 scaffold 단계입니다. 모델 추론, SHAP, 문서 추출, RAG,
전체 Compose 연동은 구현 및 검증이 완료된 뒤에 동작한다고 표시합니다.

## 검증 명령

AI 계약 테스트는 저장소 루트에서 다음 명령으로 실행합니다.

```powershell
$env:PYTHONPATH='ai'
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai\tests
```

Compose 설정 파싱은 다음 명령으로 확인합니다.

```powershell
docker-compose config --quiet
```

## 브랜치 관리 규칙

- `main`: 데모 가능한 안정 상태만 유지합니다.
- `docs/*`: 문서와 계획 변경 브랜치입니다.
- `feature/*`: 기능 구현 브랜치입니다.
- `fix/*`: 버그 수정 브랜치입니다.
- 커밋 메시지와 PR 제목은 한국어로 작성합니다.
- 원격 push는 반드시 사용자 승인 후 진행합니다.

예시:

```text
문서: 프로젝트 기반 구조 정리
기능: 예측 결과 계약 추가
기능: SHAP 설명 API 구현
테스트: 문서 추출 계약 검증 추가
인프라: Docker Compose 실행 환경 추가
```

## 현재 상태

- 독립 구현 저장소 scaffold가 생성되었습니다.
- FastAPI health endpoint와 기본 계약 모델이 있습니다.
- Spring Boot 직원 화면 scaffold가 있습니다.
- Docker Compose 초안이 있습니다.
- 전체 서비스 실행, 모델 추론, SHAP, VLM/OCR, Evidence RAG 통합은 아직
  완료되지 않았습니다.
