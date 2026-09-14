# Pseudo-bulking Strategy — 2026-05-10

## 배경

V2 학습 결과 (`output/ees_v2_run_20260507_125004/`) 에서 두 가지 비대칭이 관찰됨:

- **Tissue accuracy 0.90** — cell-level 고차 신호는 잘 학습
- **MLM val accuracy 0.106 (정체)** — gene-level 정밀 신호는 학습 실패

원인 가설: scRNA-seq 의 dropout (~95% zero) 때문에 같은 cell type 의 두 셀도
nonzero 유전자가 셀마다 크게 다름 → percentile 기반 EES token 도 cell 마다
noisy → MLM 이 안정된 co-expression 패턴을 학습할 수 없음.

해결: **pseudo-bulking** — 같은 (cell type, study) 그룹의 k 개 셀을 풀링해서
dropout 평균화 → 안정된 expression profile 에서 EES token 추출.

## 전략 비교

라벨 정리 검토 시 비교했던 4 옵션 중 (B) Random k-cell pooling 선택.

| 옵션 | 설명 | 장점 | 단점 | 채택 |
|---|---|---|---|---|
| A. Static (label, study) 풀링 | 그룹별 단일 평균 | dropout 거의 제거 | 샘플 ~150 → 학습 불가 | ✗ |
| **B. Random k-cell pooling** | 그룹 내 random k 셀 풀링 × N회 | dropout 완화 + 다양성 + augmentation | 구현 복잡도 중간 | **✓** |
| C. Hybrid (single + PB) | 둘 다 학습 | 정보 최대 | 변수 2개 동시 변경 → 효과 분리 X | ✗ |
| D. 적용 안 함 | single-cell 그대로 | 단순 | dropout 문제 미해결 | ✗ |

## 파라미터 결정

| 파라미터 | 값 | 사유 |
|---|---|---|
| Pool size `k` | **10** | scRNA-seq 표준. dropout 충분히 완화하면서 cell-level 다양성 유지. 모든 그룹 size ≥ 28 이라 k=10 가능. |
| Group | **(cleaned_label, source_file)** | study 간 batch effect 가 풀에 섞이지 않게. cleaned label (Leaf guard cell→Guard cell merge 반영) |
| Augmentation | **`n_pools = max(1, group_size // 2)`** | 각 셀 평균 ~5x 등장. 최소 1 풀 보장. |
| Sampling | **without replacement (within pool)** | 한 풀 안에서 같은 셀 중복 방지. 풀 간 셀 재사용은 자연스럽게 발생. |
| Normalization | **합산 후 log1p(CPM, target=1e4)** | pseudo-bulk 표준 (DESeq2 등). 셀별 정규화 후 평균보다 deep-sequencing 효과에 가까움. |
| Threshold | **기존 `gene_percentiles.csv`** | 전체 데이터 기반 per-gene q_lower/q_upper 재사용 → 전역 일관성. percentile 재계산 안 함. |
| `min_tokens` / `max_tokens` | 10 / 2048 | 원본 `prepare_ees_data_scrnaseq.py` 와 동일 |
| `seed` | 42 | 재현성 |

## (Cleaned label, source_file) 그룹 분포

```
Total: 363,361 cells -> 101 groups
group size: min=28, p10=335, median=1420, p90=12235, max=28850
groups <50:  2 (71 cells)    -- Hydathodes/SRP292306 28, Sieve element/SRP173393 43
groups <100: 3 (159 cells)
```

## EES Token 생성 흐름

```
For each (label, source_file) group:
    n_pools = max(1, group_size // 2)
    For pool_i in n_pools:
        sample k=10 cells without replacement from group
        pool_raw_sum  = sum of raw counts across sampled cells (gene-wise)
        pool_norm     = log1p(pool_raw_sum / lib_size * 1e4)
        for each gene g with valid percentile:
            if pool_norm[g] > q_upper[g]:  emit "{gene_id}_UP"
            elif 0 < pool_norm[g] < q_lower[g]:  emit "{gene_id}_DOWN"
        if 10 <= len(tokens) <= 2048: write sentence
```

## 산출물

원본 + clean 보존, `_pb` suffix 새 파일:

| 파일 | 설명 |
|---|---|
| `data/ees_sentences_pb.txt` | pseudo-bulk EES sentences (한 줄 = 한 PB) |
| `data/ees_cell_ids_pb.txt` | synthetic ID `PB_<label>_<source_file>_<idx>` |
| `data/cell_metadata_pb.csv` | `cell_id,tissue` (tissue = cleaned label) |
| `data/pseudobulk_manifest.csv` | 감사 로그: 각 PB 가 어떤 cell row index 들에서 만들어졌는지 |

원본 + 정리본 그대로 보존:
- `data/cell_metadata.csv`, `data/ees_sentences.txt`, `data/ees_cell_ids.txt`, `data/celltype_vocab.txt` (원본)
- `data/cell_metadata_clean.csv`, `data/ees_sentences_clean.txt`, `data/ees_cell_ids_clean.txt`, `data/celltype_vocab_clean.txt` (라벨 정리본)

`data/celltype_vocab_clean.txt` 는 PB 학습에서도 그대로 사용 (label 종류 동일).

## 예상 데이터 규모

```
sum over groups: max(1, group_size // 2) ≈ 363,361 / 2 ≈ 181,680 pseudo-bulks
cell-appearance avg ≈ 181,680 * 10 / 363,361 ≈ 5.0x
```

학습 데이터:
- single-cell (clean): 363,361 sentences
- pseudo-bulk: ~181,680 sentences (절반 크기)

epoch 시간 단축 가능성 있음. 직전 학습 (large/B=20/1024) 32h 기준 약 16h 예상.

## 학습 효과 가설

| 지표 | clean baseline (V2 직전) | pseudo-bulk 적용 | 가설 |
|---|---|---|---|
| MLM val acc | 0.106 (정체) | 상승 | dropout 노이즈 완화로 안정 패턴 학습 가능 |
| Val MLM loss | 7.64 | 감소 | 동일 |
| Val tissue acc | 0.90 | 유사 또는 약간 ↑ | 이미 잘 됨; cell-level 다양성 손실 없도록 augmentation 유지 |
| Val tissue loss divergence | epoch 4 후 단조↑ | 완화 | 셀 단위 outlier 줄어 calibration 개선 |
| 학습 시간 | 32 h | ~16 h | 데이터 절반 |

## 첫 시도 결과 (10/90 threshold) 와 재생성

### 첫 빌드 (10/90, single-cell 기준 percentile 재사용)

| 지표 | 값 |
|---|---|
| 생성된 PB | 181,660 |
| 셀당 등장 | 5.0× |
| 토큰/PB | 평균 1,739, median 2,048 (cap) |
| **Truncated (max_tokens=2048)** | **125,389 (69%)** |

**문제**: `gene_percentiles.csv` 의 q_lower=10%/q_upper=90% 는 **single-cell** 의
non-zero 분포 기준. PB 는 k=10 셀 합산 후 정규화 → dropout 평균화 → expressed
gene 수 증가 + 분포 좁아짐 → 같은 threshold 로는 너무 많은 gene 이 UP/DOWN 으로
emit 되어 **token 수가 ~3 배 증가**.

UP 우선 정렬 후 처음 2048 으로 자르므로 **DOWN 일부 영구 손실 → UP 편향**.

### 재생성 #1 (single-cell 5/95 threshold)

해결책 가설: 더 엄격한 percentile 사용. Single-cell 절차와 동일 패턴, 분포만
좁힘. Vocab 자체는 변경 없음.

| 변경 | from | to |
|---|---|---|
| Lower percentile | 10% | **5%** |
| Upper percentile | 90% | **95%** |
| Threshold 파일 | `gene_percentiles.csv` | `gene_percentiles_5_95.csv` (신규) |

결과:

| 지표 | 10/90 | 5/95 |
|---|---|---|
| 생성된 PB | 181,660 | 181,019 |
| Truncated (max=2048) | 125,389 (69%) | 88,676 (49%) |
| 평균 토큰/PB | 1,739 | 1,464 |
| Median | 2,048 (cap) | 2,006 |
| p10 | 677 | 215 |
| Min-tokens skip | 0 | 641 |

학습 진행 (option i). Test tissue acc 0.9917 / tissue loss 0.054 — 좋아 보였음.

### 💀 발견된 근본 버그 — single-cell threshold 자체가 부적합

학습 끝난 PB 데이터를 토큰 단위로 검사한 결과 충격 발견:

| 토큰 통계 | PB sentences |
|---|---|
| UP per PB (mean/median) | **0 / 0** |
| DOWN per PB (mean/median) | 1,464 / 2,006 |
| Total UP occurrences | **57,244 (0.02%)** |
| Total DOWN occurrences | 264,956,009 (99.98%) |
| Unique UP tokens seen | 2,541 / 31,588 (8%) |
| Unique DOWN tokens seen | 31,400 / 31,528 (100%) |

**원인 — sum-then-normalize 가 분포를 좌측으로 평행이동:**

PB normalize 방식:
```python
pool_sum = X[sampled].sum(axis=0)         # k=10 셀 raw 합산
lib = pool_sum.sum()                      # k=10 셀 lib_size 합산
norm = log1p(pool_sum / lib * 1e4)        # CPM-like
```

이 normalize 후 per-gene 값을 **single-cell distribution** 의 5/95 percentile
threshold 와 비교했음. 그런데 두 분포는 다른 scale:

- Single-cell: 한 셀 안에서 expressed 된 gene 의 raw / lib_size 비율
- PB (sum→norm): 10 셀 합산 후 평균화. dropout 평균화로 expressed gene 수는 ~3×
  많아지지만, **per-gene normalized 값은 single-cell 평균보다 좌측 이동** (k 셀
  중 일부만 expressed 인 gene 이 합산되면서 분모 lib 가 함께 커지므로 분자/분모
  비율이 single-cell 한 셀의 값보다 작아짐)

→ 거의 모든 PB 값이 single-cell q_lower 보다 작아 **모든 토큰이 DOWN 으로 분류**.
UP 정보를 학습에 거의 못 흘려보냈음에도 tissue acc 0.99 도달은, "각 cell type
의 underexpressed gene set 이 distinct" 하다는 signature 만으로 분류 가능했기
때문. GRN extraction (highly expressed gene 간 관계) 에는 부적합.

### 재생성 #2 — PB-intrinsic percentile (v2)

올바른 해결: threshold 를 **PB 자체 분포** 에서 계산. 정의상 각 gene 의 5% PB
가 UP, 5% 가 DOWN.

스크립트: `scripts/build_pseudobulk_ees_v2.py`

| 변경 | v1 (잘못) | **v2 (옳음)** |
|---|---|---|
| Threshold 분포 | single-cell non-zero | **PB 자체 non-zero** |
| Pass 수 | 1 (생성+emit) | 2 (생성→percentile→emit, same seed) |
| Threshold 파일 | `gene_percentiles_5_95.csv` | `gene_percentiles_pb.csv` (신규) |
| Truncation shuffling | UP 우선 → cut | UP+DOWN shuffle → cut (선택 편향 제거) |
| min_expressing | 50 cells | 50 PBs |

PB matrix 사이즈: 181,660 × 53,678, density **18.5%** (single-cell 5% 대비
~3.7× dense — dropout 평균화 효과 확인).

v2 결과:

| 지표 | v1 (single-cell 5/95) | **v2 (PB-intrinsic 5/95)** |
|---|---|---|
| PBs written | 181,019 | 181,660 |
| Skipped (<min_tok) | 641 | **0** |
| **Truncated (cap=2048)** | 88,676 (49%) | **13,793 (7.6%)** |
| Tokens/PB mean | 1,464 | **943** |
| Tokens/PB median | 2,006 (cap) | **806** |
| **UP / PB (mean)** | **0** | **490.1** ✓ |
| **DOWN / PB (mean)** | 1,464 | 452.5 |
| **Total UP : DOWN** | **0.0002** | **1.08** ← 균형 회복 |
| Valid genes | 31,595 (SC) | 36,534 (PB) |

PB-intrinsic percentile 의 q_upper range 가 0.080 - 6.154 (single-cell 0.51 -
658 대비) 로 훨씬 좁아진 것이 PB 분포의 dropout-averaged 특성을 정량적으로 보임.

스크립트:
```bash
# 1. 새 percentile 계산
conda run -n scrnaseq-llm python scripts/compute_gene_percentiles.py \
    --lower 5 --upper 95 \
    --output data/gene_percentiles_5_95.csv

# 2. PB 재생성
conda run -n scrnaseq-llm python scripts/build_pseudobulk_ees.py \
    --percentiles data/gene_percentiles_5_95.csv
```

`scripts/compute_gene_percentiles.py` 는 `prepare_ees_data_scrnaseq.py` 의
`compute_gene_percentiles_nonzero` / `normalize_counts` / `detect_if_normalized`
를 재사용하므로 정규화 / percentile 계산 의미가 single-cell 파이프라인과 일치.

## 학습 결과 (v2)

학습 run: `output/ees_v2_run_20260514_004211/` (large / B=20 / L=1024 / 100 ep)

| 지표 | v1 PB (DOWN-only) | **v2 PB (PB-intrinsic)** |
|---|---|---|
| Test Tissue Acc (FAIR) | 0.9917 | **0.9998** |
| Test Tissue Loss | 0.054 | **0.0009** (60× ↓) |
| Test MLM Acc | 0.1005 | 0.1021 |
| Test MLM Loss | 8.227 | 8.250 |
| Best Val Tissue Acc | 0.9934 | 0.9998 |

Tissue task 는 사실상 천장. MLM 정체는 별도 분석에서 EES tokenization (3-state +
set) 의 inherent ceiling 으로 해석됨 — random uniform 대비 ~6,400×, marginal-
frequency baseline 대비 1,427×, always-argmax 대비 686× 좋음 (vocab entropy
14.03 bits, effective ~16,776 candidates).

## 한계 / 후속 검토

1. **k 고정 vs 가변**: k=10 고정. 그룹 크기에 따라 가변 (예: k = max(5, min(20, group_size // 50))) 가능.
2. **pre-generated vs on-the-fly**: pre-generated. 매 epoch fresh pseudo-bulk 가 augmentation 효과 더 크지만 구현 복잡.
3. **합산 vs 평균 정규화**: 합산 후 정규화 채택. PB-intrinsic percentile 로 분포
   문제는 해결됐지만, mean-of-normalized 도 ablation 가치 있음.
4. **Label 외 condition / genotype 사용**: 그룹 키 `(label, source_file)` 에
   `Condition` (Normal/Stress 등) 추가 시 더 fine-grained pooling 가능하나
   그룹 크기 작아짐.
5. **MLM ceiling 해결**:
   - EES tokenization 폐기 / continuous expression regression head
   - mask_ratio 0.15 → 0.30, MLM weight 상향
   - k 증가 (k=30) 로 dropout 추가 완화
6. **Truncation 잔존 7.6%**: tokens/PB p90=1,844 < cap. 추가 strict (3/97) 또는
   max_length 1536 로 학습 시 거의 0 으로 만들 수 있음.

## 재현

```bash
conda run --no-capture-output -n scrnaseq-llm python scripts/build_pseudobulk_ees.py
```

옵션 (모두 default 있음):
```
--k 10                   (cells per pool)
--n_pools_div 2          (n_pools = group_size // 2)
--target_sum 1e4         (CPM-like normalization target)
--min_tokens 10
--max_tokens 2048
--seed 42
```

스크립트: `scripts/build_pseudobulk_ees.py`

## 학습 스크립트 변경 (예정)

`run_train_h200.sh` 를 PB 데이터로 다시 가리키도록 변경:
```
SENTENCES_FILE="${DATA_DIR}ees_sentences_pb.txt"
CELL_IDS_FILE="${DATA_DIR}ees_cell_ids_pb.txt"
CELL_METADATA_FILE="${DATA_DIR}cell_metadata_pb.csv"
CELLTYPE_VOCAB_FILE="${DATA_DIR}celltype_vocab_clean.txt"  # vocab 동일
```
