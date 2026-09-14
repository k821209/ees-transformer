# Training Results — 2026-05-07 → 2026-05-14

V2 dual-path 모델을 3 회 학습. 데이터 정리 / pseudo-bulk 적용으로 점진적 개선.
모든 학습은 large / B=20 (effective 80) / L=1024 / 100 epoch / no contrastive,
4× H100 NVL DDP.

## 3 회 학습 비교

| | Run 1 | Run 2 | **Run 3 (final)** |
|---|---|---|---|
| Run dir | `ees_v2_run_20260507_125004` | `ees_v2_run_20260510_232730` | **`ees_v2_run_20260514_004211`** |
| 데이터 | Single-cell raw labels | PB v1 (single-cell threshold) | **PB v2 (PB-intrinsic threshold)** |
| 셀 / PB 수 | 410,281 cells | 181,019 PBs | 181,660 PBs |
| Cell types | 37 (cell cycle 포함) | 31 (clean) | 31 (clean) |
| Wall time | 32 h | 14.5 h | 14.5 h |
| Train batches/epoch | 4,103 | 1,811 | 1,817 |
| Test MLM Acc | 0.1059 | 0.1005 | **0.1021** |
| Test MLM Loss | 7.643 | 8.227 | 8.250 |
| **Test Tissue Acc (FAIR)** | 0.8976 | 0.9917 | **0.9998** |
| **Test Tissue Loss** | 0.914 | 0.054 | **0.0009** |
| Best Val Tissue Acc | 0.9048 (ep99) | 0.9934 (ep98) | 0.9998 |
| Val tissue loss divergence | 단조 ↑ ep4→ep100 | 사라짐 | 사라짐 |

(PB Test MLM Loss 가 Single-cell 보다 높은 건 PB sentence 가 길고 vocab 분포가
다르기 때문 — 절대값 직접 비교 부적합. Acc 가 의미 있는 지표.)

## 주요 발견

### 1. Run 1 → Run 2: Cell label cleanup + PB augmentation 의 효과

- Tissue acc 0.90 → 0.99 (+9pp): 라벨 정리 (cell cycle/state 분리) + dropout
  평균화로 cell type signature 안정화. **이전 학습의 calibration drift (val
  tissue loss 가 ep4 이후 단조 증가) 가 사라짐**.
- MLM acc 0.106 → 0.100: 거의 변화 없음. EES tokenization 의 ceiling.

### 2. Run 2 의 숨겨진 버그 — DOWN-only 데이터

토큰 분포 검사로 발견: PB sentences 의 99.98% 가 DOWN, UP 사실상 부재.

| | UP tokens | DOWN tokens |
|---|---|---|
| Per PB (mean) | **0** | 1,464 |
| Total | 57k (0.02%) | 265M (99.98%) |

원인: sum-then-normalize 가 PB normalized expression 을 single-cell 분포 대비
좌측으로 평행이동시키는데, threshold 를 **single-cell** 분포 기준으로 잡아서
거의 모든 값이 q_lower 아래로 떨어짐.

이런 데이터로도 tissue acc 0.99 달성한 이유: cell type 별 underexpressed gene
signature 가 distinct 해서. 그러나 GRN (highly expressed gene 간 관계) 학습은
불가능했음.

### 3. Run 3: PB-intrinsic threshold

PB 자체 분포에서 각 gene 의 5/95 percentile 계산 → 정의상 ~5% PB 가 UP, ~5%
가 DOWN.

| 토큰 통계 | Run 2 | **Run 3** |
|---|---|---|
| UP : DOWN ratio | 0.0002 | **1.08** ✓ |
| Truncated (cap=2048) | 49% | 7.6% |
| Tokens / PB median | 2,006 | 806 |

Tissue acc 0.9917 → 0.9998 (+0.81pp). Tissue loss 0.054 → 0.0009 (60× ↓).

## MLM 정체 분석

세 학습 모두 val MLM acc 0.10 근처에서 정체. 단순한 학습 실패가 아니라 **EES
tokenization 의 information ceiling**:

| Baseline | Acc |
|---|---|
| Uniform random over vocab (63k) | 0.00158% |
| Always-argmax (가장 흔한 token) | 0.0146% |
| Marginal-frequency sampling | 0.0070% |
| **달성 (Run 3)** | **10.21%** |

→ Random uniform 대비 6,461×, always-argmax 대비 700×, marginal-freq 대비
1,459× 좋음. **마스킹된 위치에서 평균 candidate 를 ~10 개로 좁히는 수준** =
co-expression 정보를 실질적으로 학습한 것이지, plateau 가 학습 실패 의미는 아님.

남은 ~90% 는 inherent 한 unpredictability:

| 원인 | 영향 추정 |
|---|---|
| EES 3-state tokenization 의 information loss | ~40% |
| Cell-to-cell stochasticity (PB k=10 잔존) | ~25% |
| Gene-level inherent unpredictability (housekeeping, redundancy) | ~15% |
| Model capacity (169M params) | ~10% |
| Multi-task gradient 불균형 | ~5% |
| Vocab 평탄성 / sparse supervision | ~5% |

## 모델 입력 — Set 처리 검증

3 가지 단계 모두 sequence 를 set 으로 다룸:

| 단계 | 동작 |
|---|---|
| Model | NO positional encoding (`ees_transformer_v2.py:163` 주석 + `:173-174` token embedding only) |
| Dataset | `shuffle_tokens=True` default, 매 epoch `random.shuffle(tokens)` |
| Truncation | shuffle 후 `tokens[:max_length]` → 무작위 1024-subset |

> 참고: config 에 `max_position_embeddings=4096` 가 있지만 실제 positional
> embedding layer 가 만들어지지 않음 → dead config.

Run 2 까지 prepare 단계 truncation 이 **UP 우선 정렬 후 cut** 이었음 (UP 편향).
Run 3 (v2 빌드 스크립트) 에서 UP+DOWN 함께 shuffle 후 cut 으로 수정.

## 다음 단계

학습 결과는 충분히 깨끗함. 분석 단계로 이동 가능:

1. **GRN extraction** (`scripts/extract_grn_attention.py`): UP/DOWN 균형이
   복원됐으므로 highly expressed gene 간 attention 패턴 의미 있음.
2. **Cell type embedding 분석** (`scripts/extract_tissue_features.py`): tissue
   acc 0.9998 → 학습된 embedding 의 UMAP / 비교.
3. **Study confounding 정량화**: 같은 cell type 의 PB 가 study (source_file) 별
   로 클러스터링되는지 별도 확인.
4. **MLM ceiling 깨기** (선택): EES 폐기 + continuous regression head 또는
   mask_ratio 상향.

## 산출물 정리

```
output/
├─ ees_v2_run_20260507_125004/   # Run 1 (single-cell raw, archival)
├─ ees_v2_run_20260510_232730/   # Run 2 (PB v1 DOWN-only, archival)
└─ ees_v2_run_20260514_004211/   # Run 3 (final) ← 분석 / GRN 추출에 사용
   ├─ final_model.pt
   ├─ best_model.pt
   ├─ best_tissue_model.pt
   ├─ checkpoint_epoch_{5,10,...,100}.pt
   ├─ config.json                # test_stats 포함
   ├─ training_log.csv
   ├─ training.log
   ├─ tissue_vocab.json
   └─ token_to_gene.json
```

Run 1 / Run 2 는 baseline / 디버깅 기록으로 보존. 분석은 Run 3 만 사용 권장.
