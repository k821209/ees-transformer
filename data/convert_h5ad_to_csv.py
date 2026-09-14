#!/usr/bin/env python
import anndata as ad
import pandas as pd
import gzip
import os
import sys
from pathlib import Path

def convert_h5ad_to_csv_gz(h5ad_path, output_dir=None):
    """Convert h5ad file to csv.gz (expression matrix with genes as columns)"""
    filename = Path(h5ad_path).stem
    if output_dir is None:
        output_dir = Path(h5ad_path).parent
    
    output_path = Path(output_dir) / f"{filename}.csv.gz"
    
    if output_path.exists():
        print(f"Skipping {filename} (already exists)")
        return
    
    print(f"Processing {filename}...")
    
    try:
        # Read h5ad file
        adata = ad.read_h5ad(h5ad_path)
        print(f"  Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
        
        # Get expression matrix as DataFrame
        # Use .X which contains the expression data
        if hasattr(adata.X, 'toarray'):
            # Sparse matrix
            df = pd.DataFrame(
                adata.X.toarray(),
                index=adata.obs_names,
                columns=adata.var_names
            )
        else:
            # Dense matrix
            df = pd.DataFrame(
                adata.X,
                index=adata.obs_names,
                columns=adata.var_names
            )
        
        # Save to csv.gz
        df.to_csv(output_path, compression='gzip')
        print(f"  Saved to {output_path}")
        
        # Print file size
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  Size: {size_mb:.1f} MB")
        
    except Exception as e:
        print(f"  Error: {e}")

if __name__ == "__main__":
    import glob
    
    data_dir = "/data2/lab/scrnaseq_llm/data"
    h5ad_files = sorted(glob.glob(f"{data_dir}/*.h5ad"))
    
    print(f"Found {len(h5ad_files)} h5ad files to convert\n")
    
    for h5ad_file in h5ad_files:
        convert_h5ad_to_csv_gz(h5ad_file)
        print()
