# docs/

이 프로젝트의 데이터 정리 / 학습 / 분석 의사결정 기록.

## 파일

| 파일 | 내용 |
|---|---|
| [`label_cleanup_20260510.md`](label_cleanup_20260510.md) | Cell type 라벨 품질 점검 + 보수적 정리 (37→31 types, 410k→363k cells). cell cycle/state/unknown 라벨 제거 + Leaf guard cell 통합. |
| [`pseudobulk_strategy_20260510.md`](pseudobulk_strategy_20260510.md) | Random k-cell pooling pseudo-bulk 전략 + 파라미터 결정 (k=10). v1 (single-cell threshold) 의 DOWN-only 버그 발견 → v2 (PB-intrinsic threshold) 로 fix. UP/DOWN ratio 0.0002 → 1.08. |
| [`training_results_20260514.md`](training_results_20260514.md) | 3 회 학습 결과 비교 (single-cell / PB v1 / PB v2) + MLM 정체 baseline 분석 + set-처리 검증. Final: test tissue acc **0.9998**. |

## 데이터 파일 계층

```
원본 (변경 없음)
  data/combined_quality40.h5ad             raw counts (410,281 cells x 53,678 genes)
  data/combined_quality40_metadata.csv.gz  full metadata (Celltype, source_file, ...)
  data/ees_sentences.txt                   single-cell EES (410k)
  data/ees_cell_ids.txt                    parallel cell IDs
  data/cell_metadata.csv                   cell_id,tissue (raw labels)
  data/celltype_vocab.txt                  37 raw labels
  data/ees_vocab.txt                       gene-state token vocab (63,121, 학습에 그대로 사용)
  data/gene_percentiles.csv                single-cell 10/90 percentile (legacy)

라벨 정리본 (label_cleanup_20260510)
  data/ees_sentences_clean.txt             single-cell EES (363k, 11.4% drop)
  data/ees_cell_ids_clean.txt
  data/cell_metadata_clean.csv             cell_id,tissue (cleaned labels)
  data/celltype_vocab_clean.txt            31 labels

Pseudo-bulk (pseudobulk_strategy_20260510, v2 final)
  data/ees_sentences_pb.txt                181,660 pseudo-bulk EES (PB-intrinsic 5/95)
  data/ees_cell_ids_pb.txt                 synthetic IDs (PB_<label>_<sf>_<i>)
  data/cell_metadata_pb.csv                pb_id,tissue
  data/pseudobulk_manifest.csv             각 PB 가 어느 cell row 들에서 만들어졌는지 감사 로그
  data/gene_percentiles_pb.csv             PB-intrinsic 5/95 threshold (v2 학습 사용)
  data/gene_percentiles_5_95.csv           single-cell 5/95 (v1 빌드 사용, archival)
```

## 학습 / 분석 산출물

```
output/
  ees_v2_run_20260507_125004/   Run 1: single-cell raw labels (32h, test tissue 0.8976)
  ees_v2_run_20260510_232730/   Run 2: PB v1 single-cell threshold (14.5h, 0.9917, DOWN-only 버그)
  ees_v2_run_20260514_004211/   Run 3: PB v2 PB-intrinsic threshold (14.5h, 0.9998) ← 분석 권장

  logs/                          torchrun 런타임 로그 (per-rank)
```

상세 비교: [`training_results_20260514.md`](training_results_20260514.md).

## 스크립트

```
scripts/
  prepare_ees_data_scrnaseq.py    원본 h5ad -> single-cell EES (셀당 1 sentence)
  clean_cell_labels.py            single-cell EES + label cleanup -> *_clean (37→31 labels)
  compute_gene_percentiles.py     h5ad -> per-gene non-zero percentile CSV (single-cell 기준)
  build_pseudobulk_ees.py         PB v1 빌드 (single-cell threshold 재사용; archival)
  build_pseudobulk_ees_v2.py      PB v2 빌드 (PB-intrinsic threshold, 2-pass)  ← final
  train_ees_v2.py                 V2 dual-path 학습 (DDP)
  extract_grn_attention.py        Attention -> gene regulation network
  extract_tissue_features.py      Cell type embedding 분석
  analyze_tissue_informative_genes.py
```

## 작업 순서 (2026-05-07 → 2026-05-14)

1. `2026-05-07` V2 dual-path 첫 학습 (single-cell raw labels, 100 ep, 32h) → fair tissue acc 0.90 / MLM acc 0.106 (정체)
2. `2026-05-10` Cell label 품질 점검 → 보수적 cleanup (37→31, 11.4% drop, `clean_cell_labels.py`)
3. `2026-05-10` Pseudo-bulk v1 전략 도입 (random k=10 pooling, single-cell 5/95 threshold) → 181k PB
4. `2026-05-11` PB v1 학습 완료 (14.5h, test tissue 0.9917) → 깨끗해 보였음
5. `2026-05-14` 토큰 분포 검사로 **DOWN-only 버그 발견** (UP 0.02%, DOWN 99.98%)
6. `2026-05-14` PB v2 — PB-intrinsic percentile + truncation shuffle fix → UP/DOWN 1.08 균형
7. `2026-05-14` PB v2 학습 완료 (14.5h, **test tissue 0.9998**, MLM 0.1021)
8. (다음) GRN extraction / cell type embedding 분석 — Run 3 모델 사용
