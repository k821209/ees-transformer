"""Can the training pipeline read what the reference tokenizer wrote?

Format compatibility is the only thing left between "tokens were produced" and
"the model can be applied", and it is cheap to check without a GPU: build the
same dataset object training uses, from the tokenizer's three output files.
"""
import json, os, sys
sys.path.insert(0, "/data/k821209/ees-rnaseq/scrnaseq-llm")
os.chdir("/data/k821209/ees-rnaseq/scrnaseq-llm")
from src.data.ees_dataset_tissue import EESDatasetWithTissue, EESTokenizerWithTissue

pre = sys.argv[1]
tok = EESTokenizerWithTissue("data/ees_vocab.txt", "data/celltype_vocab_clean.txt")
ds = EESDatasetWithTissue(
    sentences_file=f"{pre}_sentences.txt",
    sample_ids_file=f"{pre}_cell_ids.txt",
    tissue_file=f"{pre}_metadata.csv",
    tokenizer=tok, max_length=2048, mask_ratio=0.0,
    mask_prob=1.0, random_prob=0.0)
print(f"\ndataset built: {len(ds)} samples")
item = ds[0]
print("item keys:", sorted(item.keys()))
print("input_ids", tuple(item["input_ids"].shape),
      " attention_mask sum", int(item["attention_mask"].sum()),
      " tissue_label", int(item["tissue_label"]))
bad = sum(1 for i in range(len(ds)) if int(ds[i]["tissue_label"]) < 0)
print(f"samples whose label does not resolve to a class id: {bad}")
cov = json.load(open(f"{pre}_coverage.json"))
print("coverage:", json.dumps(cov, indent=2))
sys.exit(1 if bad else 0)
