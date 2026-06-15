# 문법 제약 디코딩 기반 경량 LLM 프로세스 모델 생성 — 프로세스마이닝 기말 레포트 프로젝트

Berti et al. (2025, *Process Science*)는 RL(GRPO)로 LLM의 invalid 생성을 줄였으나,
결론에서 "structured decoding methods ensuring validity by construction"을 future work로 남김.
본 프로젝트는 그 지점을 XGrammar 제약 디코딩으로 직접 구현하고, 동일 데이터셋·동일 지표로 비교한다.

## 데이터
- `pmodel-collection/` — Berti 논문 공개 코퍼스 (github.com/fit-alessandro-berti/pmodel-collection)
  - 텍스트 설명 1,312개 + 참조 POWL 모델 (o4-mini / gpt-4.1-mini 두 버전)
- `test_ids.json` — seed=42로 샘플링한 평가용 30개 (논문의 held-out 평가 방식과 동일하게 K=4 샘플)

## 파일 구성
| 파일 | 역할 | 실행 위치 |
|---|---|---|
| `powl_schema.json` | XGrammar가 강제할 POWL JSON 스키마 (재귀: activity/silent/xor/loop/partial_order) | - |
| `json2powl.py` | JSON→pm4py POWL 변환 + 구조 검증 (XOR arity, LOOP body/redo, DAG 검사 — 논문 S1~S6 대응) | - |
| `evaluate.py` | footprints 유사도(논문 D2 식), activity jaccard, replay F-score | - |
| `generate_vllm.py` | **GPU에서 실행** — Qwen3-4B, 무제약 vs XGrammar 제약, 30문항×K=4 | GPU 서버 |
| `eval_runs.py` | 생성 결과 일괄 평가 → results.csv, results_summary.json | 아무데나 |
| `baseline_gpt41mini_vs_o4mini.json` | (측정 완료) 상용 모델 간 합치도 베이스라인 | - |

## 실행 순서
```bash
# GPU 서버에서
pip install vllm pm4py
python generate_vllm.py --model Qwen/Qwen3-4B-Instruct-2507   # outputs/ 생성
python eval_runs.py                                            # results_summary.json
```
약 240회 생성(2조건×30×4) — 4B 모델 기준 단일 GPU 수십 분 내.

## 이미 확보된 결과 (샌드박스에서 측정 완료)
- 파이프라인 자체 검증: self-similarity=1.000, self replay F=1.000, 사이클 검출 정상
- **상용 모델 간 합치도 (gpt-4.1-mini vs o4-mini, 30문항)**:
  footprints 유사도 mean **0.291** / median 0.293 / min 0.060 / max 0.786,
  activity jaccard **1.000**
  → 같은 텍스트도 구조 해석이 크게 갈리는 다해(多解) 문제임을 보여주는 핵심 근거.
  생성 모델의 footprints 유사도를 절대 기준이 아니라 "이 상한선 대비"로 해석해야 함.

## 예상 결과 스토리 (가설)
1. **invalid rate**: 무제약 ≫ 0 vs XGrammar = 0 (구조적 보장) — 논문 Table 1의 Base 889/1248 invalid와 대비
2. footprints 유사도·replay F: 제약 디코딩이 무제약 대비 동등 이상 (스키마가 탐색공간을 유효 영역으로 한정)
3. 4B 경량 모델 + 제약 디코딩이 학습 없이도 논문의 SFT 단계 수준에 근접하는지가 관전 포인트

## 레포트 목차 (참고 PDF 분량/수준: 20~25p)
1. 서론 — 텍스트→프로세스 모델 자동 생성의 동기, RL 방식의 비용 문제
2. 이론적 배경 — POWL/Petri net, footprints, 제약 디코딩(XGrammar), Berti·Kourani 논문 요약
3. 분석 설계 — 데이터셋, JSON 스키마 설계, 검증기(S1~S6 대응), 평가 프로토콜(K=4)
4. 결과 — invalid rate / footprints / replay F-score 표 + 상용 모델 간 합치도 0.29 논의
5. 확장 제안 (아이디어만): **경량 모델 파인튜닝**
   - 본 코퍼스 1,000개 학습분으로 SFT(LoRA, Qwen3-4B) 후 제약 디코딩과 결합
   - 가설: SFT는 "스키마 내에서의 의미적 선택"을 개선하고, XGrammar는 구조 유효성을 담당
     → 논문의 Stage A(judge로 validity gap 해소)가 불필요해져 RL 커리큘럼을 Stage B(footprints)부터 시작 가능
   - 비용 비교: GRPO 전체 커리큘럼 대비 SFT+제약 디코딩의 GPU 시간 추정
6. 결론 및 한계 — footprints의 표현 한계(논문도 인정), pm4py footprints의 parallel 정의 차이 명시

## 주의사항
- pm4py footprints는 양방향 직접계승을 parallel로 분류 (Berti 정의와 미세하게 다름).
  생성/참조 양쪽에 동일 적용하므로 비교는 유효하나, 레포트 한계 절에 명시할 것.
- 무제약 조건의 출력은 마크다운 펜스(```json)가 붙을 수 있음 — json2powl이 파싱 실패로 잡아내며
  이것이 곧 invalid rate에 반영됨 (의도된 측정).
