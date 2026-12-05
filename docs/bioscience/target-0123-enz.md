# Bioscience Adaptation Profile #0123: ENZ-0123

## Target Classification
- **Profile Code**: `ENZ-0123`
- **Structural Family**: Metabolic Enzyme
- **Pathway Context**: Oxidative Phosphorylation
- **Model Organism**: *Saccharomyces cerevisiae*
- **Estimated Length**: `571 aa`
- **Canonical Ligand Class**: Transition-state analog

## AlphaFold DB & pLDDT Confidence Assessment
- **Mean pLDDT Score**: `91.4`
- **Confidence Band**: Very High (>90, #0053D6)
- **Recommended Coordinate Format**: mmCIF (`.cif`) or BinaryCIF (`.bcif`) fetched dynamically via `https://alphafold.ebi.ac.uk/api/prediction/{accession}`.

## LoRA Protein Language Model Fine-Tuning Guidance
1. Freeze base ESM-2 / AlphaFold trunk weights and inject low-rank adapters (`r=16`, `alpha=32`) into attention projections.
2. Mask residues with `pLDDT < 50` (intrinsically disordered regions) during contact-map loss computation.
3. Cross-validate ligand binding predictions with PubChem PUG REST and Europe PMC citations via `src/science.ts`.
