# Bioscience Adaptation Profile #0193: GPCR-0193

## Target Classification
- **Profile Code**: `GPCR-0193`
- **Structural Family**: G-Protein Coupled Receptor
- **Pathway Context**: cAMP / Calcium Signaling
- **Model Organism**: *Saccharomyces cerevisiae*
- **Estimated Length**: `911 aa`
- **Canonical Ligand Class**: Allosteric modulator

## AlphaFold DB & pLDDT Confidence Assessment
- **Mean pLDDT Score**: `83.4`
- **Confidence Band**: Confident (70-90, #65CBF3)
- **Recommended Coordinate Format**: mmCIF (`.cif`) or BinaryCIF (`.bcif`) fetched dynamically via `https://alphafold.ebi.ac.uk/api/prediction/{accession}`.

## LoRA Protein Language Model Fine-Tuning Guidance
1. Freeze base ESM-2 / AlphaFold trunk weights and inject low-rank adapters (`r=16`, `alpha=32`) into attention projections.
2. Mask residues with `pLDDT < 50` (intrinsically disordered regions) during contact-map loss computation.
3. Cross-validate ligand binding predictions with PubChem PUG REST and Europe PMC citations via `src/science.ts`.
