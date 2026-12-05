# Bioscience Adaptation Profile #0118: CHAN-0118

## Target Classification
- **Profile Code**: `CHAN-0118`
- **Structural Family**: Ion Channel
- **Pathway Context**: Membrane Potential Regulation
- **Model Organism**: *Saccharomyces cerevisiae*
- **Estimated Length**: `486 aa`
- **Canonical Ligand Class**: Pore blocker

## AlphaFold DB & pLDDT Confidence Assessment
- **Mean pLDDT Score**: `86.6`
- **Confidence Band**: Confident (70-90, #65CBF3)
- **Recommended Coordinate Format**: mmCIF (`.cif`) or BinaryCIF (`.bcif`) fetched dynamically via `https://alphafold.ebi.ac.uk/api/prediction/{accession}`.

## LoRA Protein Language Model Fine-Tuning Guidance
1. Freeze base ESM-2 / AlphaFold trunk weights and inject low-rank adapters (`r=16`, `alpha=32`) into attention projections.
2. Mask residues with `pLDDT < 50` (intrinsically disordered regions) during contact-map loss computation.
3. Cross-validate ligand binding predictions with PubChem PUG REST and Europe PMC citations via `src/science.ts`.
