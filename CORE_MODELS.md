# LoopInMaze 표준 Core-8 모델 & 저장소 인덱스

현재 **2D Parallel Maze** (`1M`, `wall_target=0`) 및 **1D Causal AR Maze** (`1M`, `obs225/action`) 실험에서 공통 기준으로 사용하는 **확정 Core-8 모델 세트**와 정리된 폴더 구조입니다.

- **공통 규칙**: 기본 유효 깊이 `D_eff = 16`, 헤드당 차원 `head_dim = 32` (`dim / n_heads = 32`), Pre-RMSNorm + SwiGLU, `zero_init = True`, `bs = 128`, `bf16`.
- **시각화 통일 스타일**: `Loop = 실선(-)`, `Non-Loop = 점선(--)`.
- **Core-8 재편 배경**: 기존 Core-7에 비루프 + 16층 셔플 + 깊이 가중치 공유(`HeadHash2-16 + Shuffle`, `0.43~0.44M`)를 8번째 표준 모델로 추가하여, `Untied → +Shuffle → +HeadHash2 → Loop(Ouro 2×8)`의 단계적 귀납 편향 분해를 동일 기준에서 비교합니다.

---

## 1. 확정 Core-8 모델 목록 (`outputs/checkpoints/core7/` + `outputs/shuf_compress_pilot_1m/`)

| # | 모델 | `arch` / `dim` / `heads` | 파라미터 (2D / AR) | 시드 (2D / AR) | 체크포인트 경로 (2D / AR) | 역할 |
|---:|---|---|---|---|---|---|
| **1** | **Ouro 1×16 (d128)** | `ouro-1x16` / `128` / `4` | `0.214M` / `0.227M` | 5s / 5s | `outputs/checkpoints/core7/maze15_master_1m_global_wall_t0_lrtuned/` · `outputs/checkpoints/core7/maze15_qa_lm_obs225_base5_lrtuned_1m_40k/` | 단일 블록 강공유 루프 (`#1D4ED8`, 실선) |
| **2** | **Ouro 2×8 (d128)** | `ouro-2x8` / `128` / `4` | `0.427M` / `0.440M` | 5s / 5s | `outputs/checkpoints/core7/maze15_master_1m_global_wall_t0/` · `outputs/checkpoints/core7/maze15_qa_lm_obs225_base5_lrtuned_1m_40k/` | 2블록 균형 루프 (`#0D9488`, 실선) |
| **3** | **Ouro 4×4 (d128)** | `ouro-4x4` / `128` / `4` | `0.854M` / `0.867M` | 5s / 3s | `outputs/checkpoints/core7/maze15_master_1m_global_wall_t0/` · `outputs/checkpoints/core7/maze15_qa_lm_obs225_base5_lrtuned_1m_40k/` | 4블록 루프 (`#7C3AED`, 실선) |
| **4** | **Ouro 2×8 (d384)** | `ouro-2x8` / `384` / `12` | `3.543M` / `3.582M` | 3s / 3s | `outputs/checkpoints/core7/maze15_master_1m_global_wall_t0/` · `outputs/checkpoints/core7/maze15_qa_lm_obs225_isoparam_large_1m_40k/` | 동파라미터 대형 루프 (`#475569`, 실선) |
| **5** | **Full-16 Shuffle (d128)** | `deep-16` (`shuf1`) / `128` / `4` | `3.413M` / `3.426M` | 5s / 5s | `outputs/checkpoints/core7/full_shuffle16_1m_40k_60k/` (`2D 60k` / `AR 100k`) | 비공유 + `16!` 완전 셔플 (`#DB2777`, 점선) |
| **6** | **HeadHash2-16 + Shuffle (d128)** | `hhash2-16` (`shuf1`) / `128` / `4` | `0.431M` / `0.444M` | 5s / 5s | `outputs/shuf_compress_pilot_1m/2d_hhash2-16_d128_shuf1_lr8e4_60k_s*` · `ar_hhash2-16_d128_shuf1_lr8e4_100k_s*` | 비루프 깊이 가중치 공유 + `16!` 셔플 (`#16A34A`, 점선) |
| **7** | **Untied 16층 (d128)** | `deep-16` / `128` / `4` | `3.413M` / `3.426M` | 5s / 5s | `outputs/checkpoints/core7/maze15_master_1m_global_wall_t0/` · `outputs/checkpoints/core7/maze15_qa_lm_obs225_base5_lrtuned_1m_40k/` | 표준 비공유 기준선 (`#DC2626`, 점선) |
| **8** | **Untied 16층 (d64)** | `deep-16` / `64` / `2` | `0.854M` / `0.861M` | 3s / 3s | `outputs/checkpoints/core7/maze15_master_1m_global_wall_t0_lrtuned/` · `outputs/checkpoints/core7/maze15_qa_lm_obs225_base5_lrtuned_1m_40k/` | 소형 비공유 기준선 (`#D97706`, 점선) |

### 주요 대조 실험 (`outputs/checkpoints/ablations/`)
- **Chunk4 Shuffle**: `outputs/checkpoints/ablations/maze15_master_1m_global_wall_t0_layer_shuffle/`, `outputs/checkpoints/ablations/maze15_qa_lm_obs225_chunk4_1m_40k/`
- **Deep Supervision (`Untied + All-Layers` / `Random-Exit`)**: `outputs/checkpoints/ablations/deep_sup_ar_1m/` *(기각: AR OOD-14 60.4%)*
- **Layer Cosine Penalty (`2D Untied + layer_cos_weight`)**: `outputs/checkpoints/ablations/layer_cos_2d_1m_20k/` *(기각: L1 노름 팽창 치팅)*
- **Soft Weight Tying (`AR Untied + weight_tie_lambda`)**: `outputs/checkpoints/ablations/weight_tie_ar_1m_40k/` *(기각: w_cos=0.997에서도 OOD 35.2% 붕괴)*
- **Basis4 / Basis2 / HeadHash4 (셔플 없음)**: `outputs/checkpoints/ablations/maze15_qa_lm_obs225_depth_compress_1m_40k/`
- **Basis2-16 + Full-16 Shuffle 파일럿 (`0.43~0.44M`)**: `outputs/shuf_compress_pilot_1m/{2d,ar}_basis2-16_d128_shuf1_lr8e4_*_s42` *(계수 $\alpha_\ell$이 랭크-1로 붕괴하여 `Ouro 1×16`과 유사화; 대표 모델은 `HeadHash2-16 + Shuffle` 채택)*

### 과거 체크포인트 (`outputs/checkpoints/archive/`, 34개 폴더)
- 구 `100k` / `300k` 데이터셋 실험, `coord_edge` / `graph_maze`, `lr_search_*`, `narrow_bus_*`, `static_wall` / `no_wall_kv` / `coord_cot` / `aux_coord` 등

---

## 2. 정리된 저장소 구조

- **핵심 패키지**: `loopinmaze/` (`config.py`, `model.py`, `qa_maze_lm.py`, `trainer.py`, `data.py`, `eval_utils.py`)
- **현행 스크립트 (`scripts/`, 34개)**: 학습(`train.py`, `train_qa_maze_lm.py`) 및 Core-7 평가·프로브·깊이 확장·시각화 스크립트 + 의존 모듈
  - 구버전 일회성 스크립트 131개 → `scripts/archive/`
- **체크포인트 (`outputs/checkpoints/`)**:
  - `core7/` (5개 폴더) · `ablations/` (6개 폴더) · `archive/` (34개 폴더)
- **최신 마스터 보고서**: `outputs/reports/core9_unified_findings.md` (§1~§16)
  - 구버전 보고서/HTML 6개 → `outputs/reports/archive/`
  - 루트 구문서 및 `Dec 14` 스냅샷 7개 → `docs/archive/`
- **핵심 그래프 (`outputs/reports/figures/`)**:
  - Core-8 경로 길이 OOD 종합 4패널 (2장): `fig_core8_{2d,ar}_pathlen_ood_suite.png`
  - Core-8 OOD Pareto (2장): `fig_core8_{2d,ar}_path_vs_braid_ood.png` (AR OOD 곡선: `fig_core7_ar_ood_curves.png`)
  - Core-8 유효 깊이 확장 (2장): `fig_core8_depth_scaling_2d_ar.png`, `fig_core8_2d_pathlen_x_deff_heatmap.png`
  - 2D Core-8 내부 메커니즘 (2장): `fig_2d_core8_id_L1_16_linear_probe.png`, `fig_2d_core8_layer_cosine.png`
  - AR Core-8 커서 & OOD-14 층별 프로브 (8장): `fig_ar_core8_cursor_3metrics_storyboard.png`, `fig_ar_core8_self_coord_cursor_heads_heatmap.png`, `fig_ar_core8_ood14_L1_16_4panel.png`, `fig_ar_core8_ood14_L1_16_{1_self_coord,2_wall_mask,3_true_rem_dist,4_step_idx,5_next_act}.png`
  - 추론 깊이 확장 (5장): `fig_core7_depth_scaling_2d_ar.png`, `fig_core7_2d_pathlen_x_deff_heatmap.png`, `fig_depth_phase{1_2d_scaling,2_layer_selection,3_ar_diag}.png`
  - 기초 대조 (2장): `fig_wall_memory_2d_vs_ar.png`, `fig_core9_varA_pure_delta_mean_2d_ar.png`
  - 나머지 구버전·중복 그림 84장 → `outputs/reports/figures/archive/`
- **분석 JSON**: `outputs/analysis/` (임시 샤드 폴더 21개 → `outputs/analysis/archive_shards/`)
