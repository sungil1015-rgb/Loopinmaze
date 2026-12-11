# LoopInMaze: Looped vs. Depth-Compressed vs. Untied Transformers on 2D & Autoregressive Mazes

유효 깊이(`16층`)를 똑같이 맞춘 상태에서 **루프 모델(`ouro`)**, **기저 혼합(`basis2-16`)**, **무작위 깊이 해싱(`hash2-16`)**, **일반 비공유 모델(`deep-16`)**이 미로를 풀 때 **내부에서 무엇이 다르게 작동하고, 왜 일반화 성능이 갈리는지**를 3-시드(`seed = 0, 42, 123`) 통제 실험으로 분석한 저장소입니다.

---

## 1. 연구 질문과 두 가지 실험

**핵심 질문**: *"루프 트랜스포머의 강점은 단순히 파라미터 수가 적어서 생기는 압축 효과인가, 아니면 같은 블록을 반복 적용하는 순환 구조 고유의 특성인가?"*

같은 `15×15` 유일 최단경로 미로(`d = 4..42` 학습 → `d = 50, 58` 긴 경로 외삽 · `19×19` 큰 미로 외삽)를 두 가지 방식으로 풀게 해 비교했습니다.

| 비교 항목 | ① 2D 병렬 미로 (`scripts/train.py`) | ② 1D 자기회귀(AR) 미로 (`scripts/train_qa_maze_lm.py`) |
| :--- | :--- | :--- |
| **입력 → 출력** | `15×15` 격자 전체 → 225칸 최단경로 여부(`0/1`) 병렬 분류 | 미로 지도 프롬프트(`obs225`) → 다음 이동(`U/D/L/R`) 한 스텝씩 생성 |
| **어텐션 · 위치** | 양방향 어텐션 · `2D RoPE` | 인과적(Causal) 어텐션 · `1D RoPE` |
| **드러난 핵심 차이** | 루프만 **벽 토큰을 작업 메모리로 조직화** (벽에 손실을 걸어도 유지) | 루프(`1x16`)는 **초반 4층에 좌표를 끝내고 중반 8층 동안 지도를 조회** |

---

## 2. 보고서 바로가기

1. **2D 병렬 미로 보고서** *(벽 작업 메모리 · 무위치 레지스터 `R=8` · 전 토큰 감독 `wall_target=0` · 동파라미터 3자 비교)*
   - 마크다운: [LOOP_WALL_REGISTER_FINDINGS.md](LOOP_WALL_REGISTER_FINDINGS.md)
   - 단일 파일 HTML(그림 내장): [outputs/analysis/loop_wall_register_report.html](outputs/analysis/loop_wall_register_report.html) · GitHub Pages용: [docs/index.html](docs/index.html)
2. **1D 자기회귀(AR) 미로 보고서** *(층별 내부 계산 순서 · 인과 차단 · 반사실적 1칸 지도 편집 · 실패 기록)*
   - 마크다운: [AR_MAZE_LOOP_MECHANISM_FINDINGS.md](AR_MAZE_LOOP_MECHANISM_FINDINGS.md)

*(GitHub `Settings → Pages → Branch: main / docs`를 켜면 `docs/index.html`을 웹 페이지로 바로 볼 수 있습니다.)*

---

## 3. 비교 모델 4종 (모두 유효 깊이 `16층`, 기본 `dim = 128`, `heads = 4`)

`ouro-2x8`, `basis2-16`, `hash2-16` 세 모델은 **어텐션·FFN 행렬 파라미터 수(`426,752`개)와 연산량이 정확히 같고**, 2블록 분량의 가중치를 16층에 배치하는 방식만 다릅니다.

| 계열 | 대표 모델 (2D 총 파라미터) | 16층 가중치 구성 방식 |
| :--- | :--- | :--- |
| **엄격한 루프** | `ouro-1x16` (`0.214M`), `ouro-2x8` (`0.427M`), `ouro-4x4` (`0.854M`), 대형 `1x16_d512` (`3.22M`), `2x8_d384` (`3.54M`) | `M`개 블록을 `K`회 그대로 반복 재사용 |
| **기저 혼합** | `basis2-16` (`0.431M`, 행렬 `426,752`) | 2개 기저 가중치를 층마다 다른 비율로 섞어 사용 (비순환) |
| **무작위 깊이 해싱** | `hash2-16` (`0.431M`, 행렬 `426,752`) | 2블록 공유 버퍼에서 층마다 무작위 인덱스·부호로 추출 (단순 압축) |
| **비공유 표준** | `deep-16_d64` (`0.854M`), `deep-16_d128` (`3.413M`) | 16개 독립 블록을 순서대로 적용 |

---

## 4. 핵심 결과 요약 (3-시드 평균)

> 평가 점수 `Exact%`는 미로의 최단경로를 **단 한 칸도 틀리지 않고** 맞힌 비율입니다(`n = 4,096`).

### ① 2D 병렬 미로: 동파라미터(`0.43M`) 3자 비교 vs 비공유(`deep-16`)
| 핵심 지표 | `ouro-2x8` (루프) | `basis2-16` (기저 혼합) | `hash2-16` (해싱 압축) | `deep-16` (`3.41M`, 비공유) |
| :--- | :---: | :---: | :---: | :---: |
| **긴 경로 외삽 `ood_d58` (`100k` / `1M`)** | **`80.5%` / `78.5%`** | `23.0%` / `29.0%` | `46.4%` / `54.1%` | `72.7%` / `49.5%` |
| **큰 미로 제로샷 `19×19` (`100k` / `1M`)** | **`83.8%` / `88.4%`** | `70.8%` / `79.4%` | `23.7%` / `26.4%` | `74.7%` / `89.0%` |
| **벽만으로 미로 복원 (`16층`, 통로 정보 0%)** | **`19.0%`** *(대형 `43~52%`)* | `6.1%` | `0.0%` | `5.5%` |
| **벽 기억만 지웠을 때 낙폭 (`100k wall_target=0`)** | **`-21.2%p`** | `-30.9%p` | `-4.2%p` | **`-1.2%p`** *(의존 소멸)* |
| **전 토큰 감독 `1M wall_target=0` (`ood_d58` / `19×19`)** | **`91.4%` / `83.8%`** | `69.1%` / `56.3%` | `49.4%` / `19.8%` | `42.9%` / `85.3%` |

- **한 줄 결론**: 벽에 출력 손실을 걸어 모든 칸을 감독(`wall_target = 0`)해도 루프 모델만 벽 토큰을 작업 메모리로 유지합니다(`deep-16`은 벽 에너지의 `96~98%`가 `0` 출력 축에 눌려 벽 의존도가 사라짐). 이 현상은 단순 압축(`hash2-16`)에서는 전혀 나타나지 않으며, **같은 블록을 반복하는 순환 구조 고유의 특성**입니다. *(세부 프로빙·국소 조향·레지스터 `R=8` 분석은 2D 보고서 참조)*

### ② 1D 자기회귀(AR) 미로 (`obs225`, `1M`, 3-시드)
- **성능 역전**: 학습 범위(`test_id`, `d≤42`)는 `deep-16`(`97.0 ± 0.8%`)이 `ouro-1x16`(`90.0 ± 1.0%`)보다 높지만, 긴 경로 외삽 `ood_d58`에서는 `ouro-1x16`이 `100k(52.3%) · 300k(66.4%) · 1M(61.3%)` 전 구간 단독 1등입니다(`1M deep-16 47.5%`).
- **계산 순서의 X자 교차**: `ouro-1x16`은 초반 `L1–4`에서 현재 좌표를 끝내고(`R² = 99.7%`) 중반 `L5–12` 내내 프롬프트 지도 위의 현재 칸을 집중 조회(`13.09%` vs `deep-16 2.26%`)합니다. 그래서 후반 `L9–16`에서 과거 행동 참조를 완전히 차단해도 `ouro-1x16`은 **`99.79%`**로 그대로 유지되지만, `deep-16`은 **`58.71%`**로 급락합니다.
- **반사실적 1칸 지도 편집**: 프롬프트 지도에서 앞길 1칸을 벽으로 막으면 `ouro-1x16`이 `deep-16`보다 벽 회피율이 `+10.3%p` 높고(`ID 51.0% vs 40.7%`, `OOD 갈림길 72.8% vs 61.0%`), OOD 지름길 개방 후 완주율도 `91.3% vs 80.5%`로 앞섭니다.

---

## 5. 폴더 구조

```text
loopinmaze/
├── README.md
├── LOOP_WALL_REGISTER_FINDINGS.md          # 2D 병렬 미로 최종 보고서 (3-시드)
├── AR_MAZE_LOOP_MECHANISM_FINDINGS.md      # 1D AR 미로 최종 보고서 (3-시드)
├── requirements.txt                        # 최소 의존성 (torch, numpy, matplotlib)
├── docs/
│   └── index.html                          # GitHub Pages용 단일 파일 HTML 보고서
├── loopinmaze/                             # 핵심 모델 · 데이터 · 학습 라이브러리
│   ├── config.py                           # ModelConfig, TrainConfig, 아키텍처 파싱
│   ├── model.py                            # 2D Loop / Basis / Hash / Untied + 2D RoPE + Register
│   ├── qa_maze_lm.py                       # 1D AR Loop / Basis / Hash / Untied + obs225 + RoPE
│   ├── data.py                             # 미로 데이터 로더 및 GPU 상주 배치
│   ├── trainer.py                          # 2D 병렬 미로 학습 루프
│   └── eval_utils.py                       # 미로 Exact-Match 및 지표 계산
├── scripts/                                # 데이터 생성 · 학습 · 3-시드 평가 · 시각화 · HTML
│   ├── generate_maze_dataset.py            # 독립 실행 미로 데이터셋 생성기 (quick/100k/1m)
│   ├── smoke_test.py                       # 모델 구조/속도 최소 검증 (데이터셋 불필요)
│   ├── train.py                            # 2D 병렬 미로 학습 엔트리포인트
│   ├── train_qa_maze_lm.py                 # 1D AR 미로 학습 엔트리포인트
│   ├── eval_*.py / analyze_*.py            # 2D 및 1D AR 3-시드 평가·인과 개입 스크립트
│   ├── viz_*.py                            # 보고서 수록 그림 생성 스크립트 4종
│   └── build_wall_register_html.py         # 단일 파일 HTML 보고서 재빌드
└── outputs/analysis/                       # 보고서 수록 HTML, PNG 7종, 3-시드 확정 JSON 13종
```

---

## 6. 처음부터 재현하기

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 모델 구조·순전파/역전파 스모크 테스트 (데이터셋 불필요)
python scripts/smoke_test.py

# 3. 독립 미로 데이터셋 생성 (유일 최단경로 + 8방향 D4 대칭 중복 제거)
python scripts/generate_maze_dataset.py --preset quick   # 빠른 테스트용 (~2초)
python scripts/generate_maze_dataset.py --preset 100k    # 본 실험 규격 100k (또는 1m)

# 4. 2D 병렬 미로 학습 (eval_*.py 기본 경로와 일치하는 --save_dir 지정)
python scripts/train.py \
  --arch ouro-2x8 --dim 128 --n_heads 4 \
  --attn_mask_mode global --wall_loss_target -100 \
  --dataset_path data/maze15_master_100k.pt \
  --train_size 100000 --total_steps 20000 --seed 42 \
  --save_dir outputs/maze15_master_100k/ouro-2x8_d128_h4_s42

# 5. 1D AR 미로 학습 (obs225, 1M)
python scripts/train_qa_maze_lm.py \
  --arch ouro-1x16 --prompt_format obs225 \
  --dataset_path data/maze15_master_1m.pt \
  --train_size 1000000 --total_steps 40000 --seed 42 \
  --save_dir outputs/maze15_qa_lm_obs225_1m_40k/ouro-1x16_d128_h4_s42

# 6. 단일 파일 HTML 보고서 재빌드
python scripts/build_wall_register_html.py
```

### 평가 스크립트(`eval_*.py`)용 체크포인트 경로 규칙

아래 `--save_dir` 규칙에 맞춰 3-시드(`s0`, `s42`, `s123`)를 학습해 두면 보고서의 평가 스크립트를 수정 없이 그대로 실행할 수 있습니다.

| 실험 조건 | `--save_dir` 경로 규칙 | 대응 평가 스크립트 |
| :--- | :--- | :--- |
| **2D `100k global` (Core-4)** | `outputs/maze15_master_100k/{arch}_d128_h4_s{seed}` | `eval_md_all_3seed.py`, `eval_2d_dual_state_proofs.py` |
| **2D `100k global` (확장·압축 모델)** | `outputs/maze15_master_100k_regctrl/{arch}_d{dim}_h{h}_s{seed}` | `eval_md_all_3seed.py`, `eval_2d_{basis2,hash2}_full_suite.py` |
| **2D `100k no_wall / static_wall`** | `outputs/maze15_master_100k_{no_wall,static_wall}/{arch}_d128_h4_s{seed}` | `eval_md_all_3seed.py`, `eval_2d_dual_state_proofs.py` |
| **2D `100k R=8 / 2D 앵커 R=9`** | `outputs/maze15_master_100k_static_wall_{reg8,grid9}/{arch}_d128_h4_s{seed}` | `eval_md_all_3seed.py`, `eval_sw_grid9_3seed.py` |
| **2D `1M global`** | `outputs/maze15_master_1m_global/{arch}_d128_h4_s{seed}` | `eval_md_all_3seed.py`, `eval_2d_{basis2,hash2}_full_suite.py` |
| **2D `wall_target = 0` (`100k` Core-4 / 확장)** | `outputs/maze15_master_100k{_regctrl,}_wall_t0/{arch}_d{dim}_h{h}_s{seed}` | `eval_html_wall_t0_3seed.py`, `eval_2d_{basis2,hash2}_full_suite.py` |
| **2D `1M wall_target = 0`** | `outputs/maze15_master_1m_global_wall_t0/{arch}_d128_h4_s{seed}` | `eval_html_wall_t0_3seed.py`, `eval_2d_{basis2,hash2}_full_suite.py` |
| **1D AR `obs225` (`1M`, `40k`)** | `outputs/maze15_qa_lm_obs225_1m_40k/{arch}_d128_h4_s{seed}` | `eval_ar_counterfactual_map_edit.py`, `viz_ar_loop_vs_deep_mechanisms.py` |

> **참고**: 대용량 데이터셋(`data/`)과 학습된 체크포인트(`outputs/maze15_*`)는 Git 용량 제한으로 제외했으며, `scripts/generate_maze_dataset.py`로 동일 스키마의 데이터셋을 바로 생성할 수 있습니다. 보고서의 모든 3-시드 확정 수치는 `outputs/analysis/*.json`에 포함되어 있습니다.
