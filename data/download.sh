#!/bin/bash
urls=(
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP267870.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP235541.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP171040.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP182008.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP166333.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP285817.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP273996.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP253497.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP292306.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/ERP132245.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP247828_1.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP247828_2.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP247828_3.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/CRA002977_1.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/CRA002977_2.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP307169.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP330542.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP173393.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP169576.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP148288.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP332285.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP320285.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP374045.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP279055.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP280069.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP398011.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP338044.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP285040.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/DRP009643.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP394711.h5ad"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP065494.csv.gz"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP293943.csv.gz"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP279357.csv.gz"
  "https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP311577.csv.gz"
)

for url in "${urls[@]}"; do
  filename=$(basename "$url")
  if [ -f "$filename" ]; then
    echo "Skipping $filename (already exists)"
  else
    echo "Downloading $filename..."
    wget -c "$url" -O "$filename" 2>&1
  fi
done
echo "All downloads completed!"
