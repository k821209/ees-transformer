# Cell Type Label Cleanup — 2026-05-10

## 배경

V2 학습 (run `output/ees_v2_run_20260507_125004/`) 결과 검토 중 발견된 라벨 품질
이슈를 정리한다. V2 dual-path 모델은 100 에폭 학습 후 fair tissue accuracy
0.90 / test 0.8976 을 달성했지만, MLM val accuracy 는 0.106 으로 정체했고
val tissue loss 는 epoch 4 (0.383) 이후 epoch 100 (0.870) 까지 단조 증가.

라벨 품질을 점검하면서 다음 문제들을 확인.

## 발견된 문제

### 1. Cell type 이 아닌 라벨이 섞여 있음

총 46,920 cells (11.4%) 가 cell type identity 가 아닌 cell state / cell cycle
phase 로 라벨링되어 있음. 같은 cell type 의 셀이라도 cycle phase 에 따라 다른
라벨을 받기 때문에 학습 신호가 충돌.

| 라벨 | 셀 수 | 분류 |
|---|---|---|
| G2/M phase | 19,638 | cell cycle |
| S phase | 14,177 | cell cycle |
| G1/G0 phase | 9,471 | cell cycle |
| Stress response | 415 | cell state |
| Unknow (sic) | 3,219 | 미분류 + 오탈자 |

### 2. 명백한 동일 entity 의 라벨 분기

| 라벨 A | 셀 수 | 라벨 B | 셀 수 |
|---|---|---|---|
| Guard cell | 2,084 | Leaf guard cell | 946 |

### 3. 계층 라벨 중복 (해석 보존을 위해 정리하지 않음)

같은 organ 안에서 generic 라벨과 specific 라벨이 공존. 두 형태 모두 정보가
있기 때문에 합치지 않고 그대로 둠 — over-merging 시 specific 정보를 잃거나
잘못된 그룹핑을 만들 수 있음.

```
Root cap 계열 (76,814 cells):
  Root cap            13,203   ← generic
  Lateral root cap    42,066   ← specific
  Columella root cap  21,545   ← specific

Vascular 계열 (84,180 cells):
  Vascular tissue       13,286   (CRA002977_2 단독 — study confounding 위험)
  Phloem                 8,927
  Phloem pole pericycle 20,292
  Xylem pole pericycle  17,775
  Pericycle              3,232
  Phloem parenchyma      3,781
  Companion cell         4,668
  Sieve element          1,904
  Xylem                  3,690
  Protoxylem             6,523
  Metaxylem              4,067
  Root stele             6,738
  Root procambium       14,388

Epidermis 계열 (18,565 cells):
  Root epidermis         3,078
  Leaf epidermis         1,161
  Shoot system epidermis 14,326
```

### 4. 극심한 클래스 불균형

- 최대: Lateral root cap 42,066
- 최소: Hydathodes 28
- 비율: 1503 : 1

### 5. Study confounding (별도 평가 필요)

일부 라벨이 특정 study 에 강하게 종속:

- "Vascular tissue" 13,286 — `CRA002977_2` 단독
- "Shoot system epidermis" 14,326 — `CRA002977_2` 단독
- "Pericycle" (generic) 3,232 — `SRP171040` 단독

→ V2 의 fair tissue accuracy 0.90 중 일부는 cell type 이 아니라 batch effect
(어느 study 에서 왔는지) 를 학습한 것일 가능성. 이번 정리에서는 라벨 통합을
하지 않고 그대로 두지만, 학습 후 UMAP 으로 study vs cell type 클러스터링을
확인할 필요.

## 정리 정책 — 보수적

| 카테고리 | 처리 | 사유 |
|---|---|---|
| Cell cycle / stress / unknown (5종, 46,920 cells) | **삭제** | cell type 라벨이 아니므로 학습 신호 충돌 제거 |
| `Leaf guard cell` → `Guard cell` (946 cells) | **통합** | 명백한 동일 entity |
| Root cap / Vascular / Epidermis 계층 (3 그룹) | **유지** | specific 정보 보존; over-merging 금지 |
| Hydathodes 28, Stem cell niche 427 등 작은 클래스 | **유지** | 적지만 진짜 cell type — 정보 보존 |
| Study-specific 라벨 (Vascular tissue 등) | **유지** | 학습 후 batch effect 평가로 처리 |

## 결과

| 지표 | Before | After | Δ |
|---|---|---|---|
| 셀 수 | 410,281 | 363,361 | -46,920 (-11.4%) |
| Cell type 종류 | 37 | 31 | -6 (-5 drop, -1 merge) |

### 정리 후 cell type 분포 (31 classes, 내림차순)

```
42066  Lateral root cap
31618  Root cortex
29112  Root endodermis
28496  Mesophyll
27778  Root hair
26358  Non-hair
21545  Columella root cap
20292  Phloem pole pericycle
17775  Xylem pole pericycle
14388  Root procambium
14326  Shoot system epidermis
13286  Vascular tissue
13203  Root cap
 8927  Phloem
 6738  Root stele
 6523  Protoxylem
 5610  Shoot apical meristem
 4668  Companion cell
 4067  Metaxylem
 3781  Phloem parenchyma
 3690  Xylem
 3559  Meristematic cell
 3232  Pericycle
 3078  Root epidermis
 3030  Guard cell
 1904  Sieve element
 1718  Bundle sheath
 1161  Leaf epidermis
  977  Leaf pavement cell
  427  Stem cell niche
   28  Hydathodes
```

## 산출물

원본은 보존하고, `_clean` suffix 로 새 파일 생성.

| 원본 (변경 없음) | 정리본 |
|---|---|
| `data/cell_metadata.csv` | `data/cell_metadata_clean.csv` |
| `data/ees_sentences.txt` | `data/ees_sentences_clean.txt` |
| `data/ees_cell_ids.txt` | `data/ees_cell_ids_clean.txt` |
| `data/celltype_vocab.txt` | `data/celltype_vocab_clean.txt` |
| `data/ees_vocab.txt` | (변경 없음 — gene token vocab 은 셀 제거에 영향 없음) |

EES gene token (`AT...UP`, `AT...DOWN`) 은 per-gene non-zero percentile 로 만들어진다. 셀 11.4% 제거가 percentile 에 미치는 영향은 미미하므로 sentences 는 재생성하지 않고 행 단위 필터만 수행.

## 재현

```bash
conda run -n scrnaseq-llm python scripts/clean_cell_labels.py
```

스크립트: `scripts/clean_cell_labels.py`
정책 (drop / remap) 은 스크립트 상단 상수에 인라인.

## 후속 작업

1. `run_train_h200.sh` 가 `_clean` 파일을 가리키도록 변경 완료 (commit 단위로 분리 가능).
2. **재학습 (대기 중)** — 동일 config (large / B=20 / L=1024 / 100 ep / no contrastive). 셀 수 88.6% 로 줄어 epoch 당 ~12 분, 100 ep 약 24 시간 예상.
3. **재학습 후 평가:**
   - val tissue loss divergence (epoch 4 이후 단조 증가) 가 완화되는지
   - MLM val accuracy 가 0.106 baseline 을 넘기는지
   - UMAP 으로 study confounding 정량화
4. **추가 검토 필요 (이번 cleanup 에 미포함):**
   - Pseudo-bulking 전략 (random k-cell pooling, augmentation 형태) 으로 dropout 노이즈 완화 — MLM 학습이 plateau 인 이유와 직접 관련
   - Study (`source_file`) 를 conditioning token 으로 추가하거나 adversarial 제거
   - Organ-level (Root / Shoot axis / Leaf 3개) 보조 head 로 multi-task 학습
