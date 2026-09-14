#!/usr/bin/env python3
"""
Annotate tissue-specific genes with KEGG pathway and gene description information.

Takes the output from analyze_tissue_informative_genes.py and adds:
- Gene name/description from KEGG
- KEGG pathway IDs and names
- Creates enriched tables with biological context

Usage:
    python scripts/annotate_tissue_genes_kegg.py \
        --frequency_csv output/tissue_gene_analysis/tissue_specific_genes_frequency.csv \
        --attention_csv output/tissue_gene_analysis/tissue_specific_genes_attention.csv \
        --gene_mapping data/gene_id_mapping.tsv \
        --output_dir output/tissue_gene_analysis
"""

import argparse
import os
import pandas as pd
from collections import defaultdict

# KEGG pathway names for Arabidopsis thaliana (ath prefix)
# Source: https://www.kegg.jp/kegg-bin/show_organism?menu_type=pathway_maps&org=ath
KEGG_PATHWAY_NAMES = {
    # Global and overview maps
    'ath01100': 'Metabolic pathways',
    'ath01110': 'Biosynthesis of secondary metabolites',
    'ath01200': 'Carbon metabolism',
    'ath01210': '2-Oxocarboxylic acid metabolism',
    'ath01212': 'Fatty acid metabolism',
    'ath01230': 'Biosynthesis of amino acids',
    'ath01232': 'Nucleotide metabolism',
    'ath01250': 'Biosynthesis of nucleotide sugars',
    'ath01240': 'Biosynthesis of cofactors',

    # Carbohydrate metabolism
    'ath00010': 'Glycolysis / Gluconeogenesis',
    'ath00020': 'Citrate cycle (TCA cycle)',
    'ath00030': 'Pentose phosphate pathway',
    'ath00040': 'Pentose and glucuronate interconversions',
    'ath00051': 'Fructose and mannose metabolism',
    'ath00052': 'Galactose metabolism',
    'ath00053': 'Ascorbate and aldarate metabolism',
    'ath00500': 'Starch and sucrose metabolism',
    'ath00620': 'Pyruvate metabolism',
    'ath00630': 'Glyoxylate and dicarboxylate metabolism',
    'ath00640': 'Propanoate metabolism',
    'ath00650': 'Butanoate metabolism',
    'ath00660': 'C5-Branched dibasic acid metabolism',
    'ath00562': 'Inositol phosphate metabolism',

    # Energy metabolism
    'ath00190': 'Oxidative phosphorylation',
    'ath00195': 'Photosynthesis',
    'ath00196': 'Photosynthesis - antenna proteins',
    'ath00710': 'Carbon fixation by Calvin cycle',
    'ath00910': 'Nitrogen metabolism',
    'ath00920': 'Sulfur metabolism',

    # Lipid metabolism
    'ath00061': 'Fatty acid biosynthesis',
    'ath00062': 'Fatty acid elongation',
    'ath00071': 'Fatty acid degradation',
    'ath00073': 'Cutin, suberine and wax biosynthesis',
    'ath00100': 'Steroid biosynthesis',
    'ath00561': 'Glycerolipid metabolism',
    'ath00564': 'Glycerophospholipid metabolism',
    'ath00565': 'Ether lipid metabolism',
    'ath00600': 'Sphingolipid metabolism',
    'ath00590': 'Arachidonic acid metabolism',
    'ath00591': 'Linoleic acid metabolism',
    'ath00592': 'alpha-Linolenic acid metabolism',
    'ath01040': 'Biosynthesis of unsaturated fatty acids',

    # Nucleotide metabolism
    'ath00230': 'Purine metabolism',
    'ath00240': 'Pyrimidine metabolism',

    # Amino acid metabolism
    'ath00250': 'Alanine, aspartate and glutamate metabolism',
    'ath00260': 'Glycine, serine and threonine metabolism',
    'ath00270': 'Cysteine and methionine metabolism',
    'ath00280': 'Valine, leucine and isoleucine degradation',
    'ath00290': 'Valine, leucine and isoleucine biosynthesis',
    'ath00300': 'Lysine biosynthesis',
    'ath00310': 'Lysine degradation',
    'ath00220': 'Arginine biosynthesis',
    'ath00330': 'Arginine and proline metabolism',
    'ath00340': 'Histidine metabolism',
    'ath00350': 'Tyrosine metabolism',
    'ath00360': 'Phenylalanine metabolism',
    'ath00380': 'Tryptophan metabolism',
    'ath00400': 'Phenylalanine, tyrosine and tryptophan biosynthesis',

    # Metabolism of other amino acids
    'ath00410': 'beta-Alanine metabolism',
    'ath00430': 'Taurine and hypotaurine metabolism',
    'ath00440': 'Phosphonate and phosphinate metabolism',
    'ath00450': 'Selenocompound metabolism',
    'ath00460': 'Cyanoamino acid metabolism',
    'ath00470': 'D-Amino acid metabolism',
    'ath00480': 'Glutathione metabolism',

    # Glycan biosynthesis and metabolism
    'ath00520': 'Amino sugar and nucleotide sugar metabolism',
    'ath00510': 'N-Glycan biosynthesis',
    'ath00513': 'Various types of N-glycan biosynthesis',
    'ath00514': 'Other types of O-glycan biosynthesis',
    'ath00531': 'Glycosaminoglycan degradation',
    'ath00563': 'Glycosylphosphatidylinositol (GPI)-anchor biosynthesis',
    'ath00601': 'Glycosphingolipid biosynthesis - lacto and neolacto series',
    'ath00603': 'Glycosphingolipid biosynthesis - globo and isoglobo series',
    'ath00604': 'Glycosphingolipid biosynthesis - ganglio series',
    'ath00511': 'Other glycan degradation',

    # Metabolism of cofactors and vitamins
    'ath00730': 'Thiamine metabolism',
    'ath00740': 'Riboflavin metabolism',
    'ath00750': 'Vitamin B6 metabolism',
    'ath00760': 'Nicotinate and nicotinamide metabolism',
    'ath00770': 'Pantothenate and CoA biosynthesis',
    'ath00780': 'Biotin metabolism',
    'ath00785': 'Lipoic acid metabolism',
    'ath00790': 'Folate biosynthesis',
    'ath00670': 'One carbon pool by folate',
    'ath00860': 'Porphyrin metabolism',
    'ath00130': 'Ubiquinone and other terpenoid-quinone biosynthesis',

    # Metabolism of terpenoids and polyketides
    'ath00900': 'Terpenoid backbone biosynthesis',
    'ath00902': 'Monoterpenoid biosynthesis',
    'ath00909': 'Sesquiterpenoid and triterpenoid biosynthesis',
    'ath00904': 'Diterpenoid biosynthesis',
    'ath00906': 'Carotenoid biosynthesis',
    'ath00905': 'Brassinosteroid biosynthesis',
    'ath00908': 'Zeatin biosynthesis',

    # Biosynthesis of other secondary metabolites
    'ath00940': 'Phenylpropanoid biosynthesis',
    'ath00945': 'Stilbenoid, diarylheptanoid and gingerol biosynthesis',
    'ath00941': 'Flavonoid biosynthesis',
    'ath00944': 'Flavone and flavonol biosynthesis',
    'ath00942': 'Anthocyanin biosynthesis',
    'ath00901': 'Indole alkaloid biosynthesis',
    'ath00950': 'Isoquinoline alkaloid biosynthesis',
    'ath00960': 'Tropane, piperidine and pyridine alkaloid biosynthesis',
    'ath00232': 'Caffeine metabolism',
    'ath00965': 'Betalain biosynthesis',
    'ath00966': 'Glucosinolate biosynthesis',
    'ath00261': 'Monobactam biosynthesis',
    'ath00999': 'Biosynthesis of various plant secondary metabolites',

    # Transcription
    'ath03020': 'RNA polymerase',
    'ath03022': 'Basal transcription factors',
    'ath03040': 'Spliceosome',

    # Translation
    'ath03010': 'Ribosome',
    'ath00970': 'Aminoacyl-tRNA biosynthesis',
    'ath03013': 'Nucleocytoplasmic transport',
    'ath03015': 'mRNA surveillance pathway',
    'ath03008': 'Ribosome biogenesis in eukaryotes',

    # Folding, sorting and degradation
    'ath03060': 'Protein export',
    'ath04141': 'Protein processing in endoplasmic reticulum',
    'ath04130': 'SNARE interactions in vesicular transport',
    'ath04120': 'Ubiquitin mediated proteolysis',
    'ath04122': 'Sulfur relay system',
    'ath03050': 'Proteasome',
    'ath03018': 'RNA degradation',

    # Replication and repair
    'ath03030': 'DNA replication',
    'ath03410': 'Base excision repair',
    'ath03420': 'Nucleotide excision repair',
    'ath03430': 'Mismatch repair',
    'ath03440': 'Homologous recombination',
    'ath03450': 'Non-homologous end-joining',
    'ath03460': 'Fanconi anemia pathway',

    # Chromosome
    'ath03082': 'ATP-dependent chromatin remodeling',
    'ath03083': 'Polycomb repressive complex',

    # Membrane transport
    'ath02010': 'ABC transporters',

    # Signal transduction
    'ath04016': 'MAPK signaling pathway - plant',
    'ath04070': 'Phosphatidylinositol signaling system',
    'ath04075': 'Plant hormone signal transduction',

    # Transport and catabolism
    'ath04144': 'Endocytosis',
    'ath04145': 'Phagosome',
    'ath04142': 'Lysosome',
    'ath04146': 'Peroxisome',
    'ath04136': 'Autophagy - other',
    'ath04148': 'Efferocytosis',

    # Environmental adaptation
    'ath04712': 'Circadian rhythm - plant',
    'ath04626': 'Plant-pathogen interaction',
}


def load_gene_mapping(mapping_file):
    """Load gene ID mapping from TSV file."""
    df = pd.read_csv(mapping_file, sep='\t')

    # Create mapping dictionaries
    transcript_to_info = {}
    for _, row in df.iterrows():
        transcript_id = row['transcript_id']
        transcript_to_info[transcript_id] = {
            'locus_id': row.get('locus_id', ''),
            'kegg_id': row.get('kegg_id', ''),
            'gene_type': row.get('gene_type', ''),
            'gene_name': row.get('gene_name', ''),
            'pathways': str(row.get('pathways', '')).split(',') if pd.notna(row.get('pathways', '')) else []
        }

    return transcript_to_info


def get_pathway_names(pathway_ids):
    """Convert pathway IDs to names."""
    names = []
    for pid in pathway_ids:
        pid = pid.strip()
        if pid:
            name = KEGG_PATHWAY_NAMES.get(pid, pid)
            names.append(name)
    return names


def annotate_genes(input_csv, gene_mapping, is_attention=False):
    """Annotate genes with KEGG information."""
    df = pd.read_csv(input_csv)

    # Add new columns
    annotations = []

    for _, row in df.iterrows():
        gene_token = row['gene']

        # Extract transcript ID (remove _UP or _DOWN suffix)
        if '_UP' in gene_token:
            transcript_id = gene_token.replace('_UP', '')
            direction = 'UP'
        elif '_DOWN' in gene_token:
            transcript_id = gene_token.replace('_DOWN', '')
            direction = 'DOWN'
        else:
            transcript_id = gene_token
            direction = ''

        # Get gene info
        info = gene_mapping.get(transcript_id, {})
        gene_name = info.get('gene_name', '')
        pathways = info.get('pathways', [])
        pathway_names = get_pathway_names(pathways)

        annotation = {
            'tissue': row['tissue'],
            'rank': row['rank'],
            'gene_token': gene_token,
            'transcript_id': transcript_id,
            'direction': direction,
            'gene_name': gene_name if gene_name else 'Unknown',
            'pathways': '; '.join(pathway_names) if pathway_names else 'No pathway annotation',
        }

        # Add score columns based on type
        if is_attention:
            annotation['mean_attention'] = row.get('mean_attention', 0)
            annotation['count'] = row.get('count', 0)
        else:
            annotation['count'] = row.get('count', 0)
            annotation['frequency'] = row.get('frequency', 0)
            annotation['enrichment'] = row.get('enrichment', 0)

        annotations.append(annotation)

    return pd.DataFrame(annotations)


def summarize_pathways_by_tissue(annotated_df, top_n=10):
    """Summarize top pathways for each tissue."""
    tissue_pathways = defaultdict(lambda: defaultdict(int))

    for _, row in annotated_df.iterrows():
        tissue = row['tissue']
        pathways = row['pathways']

        if pathways and pathways != 'No pathway annotation':
            for pathway in pathways.split('; '):
                tissue_pathways[tissue][pathway] += 1

    summary = []
    for tissue, pathways in tissue_pathways.items():
        sorted_pathways = sorted(pathways.items(), key=lambda x: x[1], reverse=True)[:top_n]
        for rank, (pathway, count) in enumerate(sorted_pathways, 1):
            summary.append({
                'tissue': tissue,
                'rank': rank,
                'pathway': pathway,
                'gene_count': count
            })

    return pd.DataFrame(summary)


def print_tissue_summary(annotated_df, method_name, tissues_to_show=5):
    """Print summary for each tissue."""
    print(f"\n{'='*80}")
    print(f"TISSUE-SPECIFIC GENES WITH BIOLOGICAL CONTEXT ({method_name})")
    print('='*80)

    all_tissues = annotated_df['tissue'].unique()
    tissues = [t for t in all_tissues if pd.notna(t) and isinstance(t, str)][:tissues_to_show]

    for tissue in tissues:
        tissue_df = annotated_df[annotated_df['tissue'] == tissue].head(10)

        print(f"\n### {tissue.upper()} ###")
        print("-" * 70)

        for _, row in tissue_df.iterrows():
            direction = '↑' if row['direction'] == 'UP' else '↓'
            gene_name = str(row['gene_name']) if pd.notna(row['gene_name']) else 'Unknown'
            gene_name = gene_name[:40] if len(gene_name) > 40 else gene_name
            pathways = str(row['pathways']) if pd.notna(row['pathways']) else 'No pathway annotation'
            pathways = pathways[:50] if len(pathways) > 50 else pathways

            print(f"  {row['rank']:2d}. {row['transcript_id']} {direction}")
            print(f"      Gene: {gene_name}")
            print(f"      Pathways: {pathways}")
            print()


def main():
    parser = argparse.ArgumentParser(description='Annotate tissue-specific genes with KEGG info')
    parser.add_argument('--frequency_csv', type=str, help='Frequency-based results CSV')
    parser.add_argument('--attention_csv', type=str, help='Attention-based results CSV')
    parser.add_argument('--gene_mapping', type=str, required=True,
                        help='Gene ID mapping TSV file')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Output directory')

    args = parser.parse_args()

    # Load gene mapping
    print("Loading gene mapping...")
    gene_mapping = load_gene_mapping(args.gene_mapping)
    print(f"Loaded mapping for {len(gene_mapping)} transcripts")

    os.makedirs(args.output_dir, exist_ok=True)

    # Process frequency-based results
    if args.frequency_csv and os.path.exists(args.frequency_csv):
        print("\nAnnotating frequency-based genes...")
        freq_annotated = annotate_genes(args.frequency_csv, gene_mapping, is_attention=False)

        # Save annotated results
        output_file = os.path.join(args.output_dir, 'tissue_genes_frequency_annotated.csv')
        freq_annotated.to_csv(output_file, index=False)
        print(f"Saved to {output_file}")

        # Pathway summary
        freq_pathway_summary = summarize_pathways_by_tissue(freq_annotated)
        freq_pathway_summary.to_csv(
            os.path.join(args.output_dir, 'tissue_pathways_frequency.csv'), index=False
        )

        # Print summary
        print_tissue_summary(freq_annotated, "Frequency-based")

    # Process attention-based results
    if args.attention_csv and os.path.exists(args.attention_csv):
        print("\nAnnotating attention-based genes...")
        attn_annotated = annotate_genes(args.attention_csv, gene_mapping, is_attention=True)

        # Save annotated results
        output_file = os.path.join(args.output_dir, 'tissue_genes_attention_annotated.csv')
        attn_annotated.to_csv(output_file, index=False)
        print(f"Saved to {output_file}")

        # Pathway summary
        attn_pathway_summary = summarize_pathways_by_tissue(attn_annotated)
        attn_pathway_summary.to_csv(
            os.path.join(args.output_dir, 'tissue_pathways_attention.csv'), index=False
        )

        # Print summary
        print_tissue_summary(attn_annotated, "Attention-based")

    print("\n" + "="*80)
    print("ANNOTATION COMPLETE")
    print("="*80)


if __name__ == '__main__':
    main()
