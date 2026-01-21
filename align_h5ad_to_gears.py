#!/usr/bin/env python3
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from GEARS import PertData


def load_gears_gene_list(dataset_name: str) -> list[str]:
    pert_data = PertData("data/")
    pert_data.load(data_name=dataset_name)
    return pert_data.gene_names.to_list()


def build_aligned_matrix(
    adata: ad.AnnData,
    target_genes: list[str],
    gene_source: pd.Series,
) -> sparse.csc_matrix:
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_source)}
    n_obs = adata.n_obs

    if sparse.issparse(adata.X):
        matrix = adata.X.tocsc()
    else:
        matrix = sparse.csc_matrix(adata.X)

    columns = []
    missing_genes = []
    for gene in target_genes:
        idx = gene_to_idx.get(gene)
        if idx is None:
            columns.append(sparse.csc_matrix((n_obs, 1), dtype=matrix.dtype))
            missing_genes.append(gene)
        else:
            columns.append(matrix[:, idx])

    aligned = sparse.hstack(columns, format="csc")
    return aligned, missing_genes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align a custom h5ad gene order to a GEARS dataset gene list."
    )
    parser.add_argument("--input", required=True, help="Path to input h5ad file.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["norman", "adamson"],
        help="GEARS dataset name to pull gene list from.",
    )
    parser.add_argument("--output", required=True, help="Path to output h5ad file.")
    parser.add_argument(
        "--gene-name-col",
        default=None,
        help="Column in adata.var to use as gene names (defaults to adata.var_names).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    adata = sc.read_h5ad(input_path)
    target_genes = load_gears_gene_list(args.dataset)

    if args.gene_name_col:
        if args.gene_name_col not in adata.var.columns:
            raise ValueError(
                f"Column '{args.gene_name_col}' not found in adata.var."
            )
        gene_source = adata.var[args.gene_name_col].astype(str)
    else:
        gene_source = pd.Series(adata.var_names.astype(str), index=adata.var_names)

    aligned_matrix, missing_genes = build_aligned_matrix(
        adata, target_genes, gene_source
    )

    aligned_adata = ad.AnnData(
        X=aligned_matrix,
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=pd.Index(target_genes, name="gene_name")),
        uns=adata.uns.copy(),
    )

    aligned_adata.write_h5ad(output_path)

    print(f"Saved aligned h5ad to: {output_path}")
    if missing_genes:
        print(
            f"Filled {len(missing_genes)} missing genes with zeros. "
            "First 10 missing genes: "
            + ", ".join(missing_genes[:10])
        )
    else:
        print("All target genes were present in the input file.")


if __name__ == "__main__":
    main()
