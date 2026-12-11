# LoopInMaze: Looped vs. Depth-Compressed vs. Untied Transformers on 2D & Autoregressive Mazes

고정된 유효 깊이(`D_eff = 16`)에서 **엄격한 루프(`ouro-1x16 / 2x8 / 4x4`)**, **기저 혼합(`basis2-16`)**, **무작위 깊이 해싱(`hash2-16`, `hash1-16`)**, **비공유 표준 모델(`deep-16`)**의 내부 작동 원리와 일반화 차이를 3-시드(`seed = 0, 42, 123`) 통제 실험으로 분석한 연구 코드 및 보고서 저장소입니다.

---

## 보고서 바로가기

1. **2D 병렬 미로 — 벽 작업 메모리 · 순수 레지스터(`R=8`) · 전 토큰 감독(`wall_target = 0`) · 동파라미터 3자 비교**
   - 마크다운 보고서: [LOOP_WALL_REGISTER_FINDINGS.md](LOOP_WALL_REGISTER_FINDINGS.md)
   - 단일 파일 HTML 보고서 (이미지 내장): [outputs/analysis/loop_wall_register_report.html](outputs/analysis/loop_wall_register_report.html) · GitHub Pages용 사본: [docs/index.html](docs/index.html)
2. **1D 자기회귀(AR) 미로 — 다음 토큰 예측 관점의 루프 vs 비공유 메커니즘 · 반사실적 1칸 지도 편집 · 깊이 압축 대조**
   - 마크다운 보고서: [AR_MAZE_LOOP_MECHANISM_FINDINGS.md](AR_MAZE_LOOP_MECHANISM_FINDINGS.md)

*(GitHub Pages를 `Settings → Pages → Branch: main / docs`로 활성화하면 `docs/index.html`을 웹 페이지로 바로 열람할 수 있습니다.)*

---

## 핵심 결과 요약 (3-시드 확정)

### 1. 2D 병렬 미로: 동파라미터(`0.43M`, 행렬 파라미터 `426,752` 동일) 3자 분해
| 지표 | `ouro-2x8` (엄격한 루프) | `basis2-16` (기저 혼합) | `hash2-16` (무작위 해싱) | `deep-16` (`3.41M`, 비공유) |
| :--- | :---: | :---: | :---: | :---: |
| `100k global` (`ood_d58` / `19×19`) | **`80.5%` / `83.8%`** | `23.0%` / `70.8%` | `46.4%` / `23.7%` | `72.7%` / `74.7%` |
| `SharedWall L8` F1 (전 층 공통 벽 좌표계) | **`70.2 ± 0.8%`** | `47.1 ± 1.9%` | `32.5 ± 7.1%` | `48.1 ± 3.5%` |
| `L16` 벽 단독 미로 완전복원 (`id`) | **`19.0 ± 14.2%`** | `6.1 ± 1.9%` | `0.0 ± 0.0%` | `5.5 ± 2.7%` |
| `L8→L16` 벽 교차 읽기 F1 | **`87.5 ± 3.3%`** | `24.8 ± 13.3%` | `16.0 ± 21.9%` | `34.2 ± 6.9%` |
| `L8` 비경로 벽 `+2Δ` 국소 조향 (`대상/비대상`) | **`1.06%` (`14×`)** | `1.25%` *(1M `0.08%`)* | `0.03%` | `0.02%` |
| `SW + R=8` `Rewind L12←L4` (고정점 싱크) | **`0.0 ± 0.0%p`** | `-1.7 ± 2.4%p` | `-15.9 ± 10.0%p` | `-33.6 ± 26.9%p` |
| `100k wall_target=0` 벽 `E_out` / `Mean-Ablate` | **`31.0%`** / **`-21.2%p`** | `53.9%` / `-30.9%p` | `63.4%` / `-4.2%p` | `96.8%` / `-1.2%p` |
| `1M wall_target=0` (`ood_d58` / `19×19`) | **`91.4%` / `83.8%`** | `69.1%` / `56.3%` | `49.4%` / `19.8%` | `42.9%` / `85.3%` |

- **결론**: 벽 토큰을 전 층 공유 보조 작업 메모리(`c_t`)로 조직화하고 전 토큰 감독(`wall_target = 0`)에서도 직교 영공간(`62~87%`)을 보존하는 현상은 단순 파라미터 압축(`hash2-16` 기각)이나 부드러운 부분공간 공유(`basis2-16` 부분 기각)가 아닌 **동일 연산을 반복 적용하는 순환 구조 고유의 귀납 편향**입니다.

### 2. 1D AR 미로 (`obs225`, `1M`, 3-시드)
- **OOD 생존 역전**: `test_id`에서는 `deep-16`(`95.4%`)이 앞서지만, 긴 경로 `ood_d58`에서는 `ouro-1x16`(`74.9 ± 7.5%`)이 `deep-16`(`57.6 ± 12.6%`)을 크게 앞섭니다.
- **내부 작동 시점의 X자 교차**:
  - `ouro-1x16`은 초반 `L1–4`에서 과거 행동(`OldA`)으로 현재 좌표를 확정한 뒤 중반 `L5–12` 내내 **지도 위의 현재 칸 커서(`CurCell 24.4%`)**에 고정되며, `L9–16 OldA`를 차단해도 **`99.79 ± 0.11%`**를 유지합니다.
  - `deep-16`은 후반부(`L9–16`)까지 `OldA`에 의존해(`L9–16 OldA` 차단 시 **`58.71 ± 3.81%`**로 급락) 막판 `L13–16`에 지도를 조회합니다.
- **반사실적 1칸 지도 편집**: 갈림길 1칸의 벽·통로를 뒤집었을 때 `ouro-1x16`은 벽 충돌을 피하는 비율이 `deep-16`보다 `ID +26.4%p`, `OOD +22.8%p` 높습니다.

---

## 폴더 구조

```text
loopinmaze/
├── README.md
├── LOOP_WALL_REGISTER_FINDINGS.md       # 2D 병렬 미로 최종 보고서 (3-시드)
├── AR_MAZE_LOOP_MECHANISM_FINDINGS.md   # 1D AR 미로 최종 보고서 (3-시드)
├── requirements.txt
├── docs/
│   └── index.html                       # GitHub Pages용 단일 파일 HTML 보고서
├── loopinmaze/                          # 핵심 모델 · 데이터 · 학습 라이브러리
│   ├── config.py                        # ModelConfig, TrainConfig, 아키텍처 파싱
│   ├── model.py                         # 2D Loop / Basis / Hash / Untied + 2D RoPE + Register
│   ├── qa_maze_lm.py                    # 1D AR Loop / Basis / Hash / Untied + obs225 + RoPE
│   ├── data.py                          # 미로 데이터 로더 및 GPU 상주 배치
│   ├── trainer.py                       # 2D 병렬 미로 학습 루프
│   └── eval_utils.py                    # 미로 Exact-Match 및 지표 계산
├── scripts/                             # 학습 · 3-시드 평가 · 시각화 · HTML 생성 스크립트
│   ├── smoke_test.py                    # 모델 구조/속도 최소 검증
│   ├── train.py                         # 2D 병렬 미로 학습 엔트리포인트
│   ├── train_qa_maze_lm.py              # 1D AR 미로 학습 엔트리포인트
│   ├── eval_md_all_3seed.py             # 2D Part I/II 3-시드 통합 평가
│   ├── eval_register_controls_8models.py# 2D 8모델 벽 선형 프로빙
│   ├── eval_wall_probe_v2.py            # 2D 공정 입력(단순평균) 벽 프로빙
│   ├── eval_sw_grid9_3seed.py           # 2D 3×3 공간 앵커(R=9) 평가
│   ├── eval_2d_dual_state_proofs.py     # 2D Part III 이중 상태·인과 개입·알고리즘 해부
│   ├── eval_wall_t0_vs_baseline.py      # 2D wall_target=0 vs -100 비교
│   ├── eval_html_wall_t0_3seed.py       # 2D Part III Sec 7 전 토큰 감독 3-시드 평가
│   ├── eval_2d_basis2_full_suite.py     # 2D basis2-16 7조건 × 3-시드 전수 평가
│   ├── eval_2d_hash2_full_suite.py      # 2D hash2-16 8조건 × 3-시드 전수 평가
│   ├── analyze_reg8_timewarp_and_cleanup.py # 2D R=8 Time-Warp 및 노름 청소 분석
│   ├── eval_ar_wall_kv_stage0.py        # 1D AR Stage 0/1 벽 어텐션·제거 평가
│   ├── eval_ar_counterfactual_map_edit.py # 1D AR 반사실적 1칸 지도 편집 평가
│   ├── viz_*.py                         # 보고서 수록 그림 생성 스크립트 4종
│   └── build_wall_register_html.py      # 단일 파일 HTML 보고서 재빌드
└── outputs/analysis/                    # 보고서 수록 HTML, PNG 7종, 3-시드 확정 JSON 13종
```

---

## 빠른 시작

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 모델 구조 및 순전파/역전파 스모크 테스트 (데이터셋 불필요)
python scripts/smoke_test.py

# 3. 2D 병렬 미로 학습 예시 (데이터셋 준비 후)
python scripts/train.py \
  --arch ouro-2x8 --dim 128 --n_heads 4 \
  --attn_mask_mode global --wall_loss_target -100 \
  --dataset_path data/maze15_master_100k.pt \
  --train_size 100000 --total_steps 20000 --seed 42

# 4. 1D AR 미로 학습 예시 (obs225)
python scripts/train_qa_maze_lm.py \
  --arch ouro-1x16 --prompt_format obs225 \
  --dataset_path data/maze15_master_1m.pt \
  --train_size 1000000 --total_steps 40000 --seed 42 \
  --save_dir outputs/maze15_qa_lm_obs225_1m/ouro-1x16_s42

# 5. 단일 파일 HTML 보고서 재빌드
python scripts/build_wall_register_html.py
```

> **참고**: 대용량 데이터셋(`data/`, `4.6 GB`)과 모델 체크포인트(`outputs/maze15_*`, `4.4 GB`)는 Git 용량 제한으로 저장소에서 제외되어 있으며, 보고서의 모든 3-시드 확정 수치는 `outputs/analysis/*.json`에 그대로 수록되어 있습니다.
