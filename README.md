# LoRAFlow Spatial MLOps & Bioscience Suite

**Last Updated:** 2026-12-22

Enterprise LoRA (Low-Rank Adaptation) training workbench, 3D spatial tensor rank visualizer (`Three.js` + `xrblocks`), WebXR control room, bioscience target explorer, Google Workspace MLOps exporter, and Local Training Studio (`server/` worker-isolated corpus curator, MinHash LSH deduplicator, 13-model binary GiB VRAM sizer, and multi-framework recipe generator).

---

## Verified Stack

- **Runtime & Backend:** Node.js, `express` (`^5.3.0`), `tsx` (`^4.23.15`), `ws` (`^8.22.0`), `unpdf` (`^3.1.0`), `jszip` (`^3.10.2`)
- **Frontend & Spatial 3D/XR:** `vite` (`^8.3.0`), `typescript` (`^7.0.2`), `tailwindcss` (`^4.3.3`), `three` (`~0.186.0`), `xrblocks` (`~0.24.0`), `lit` (`^3.3.1`), `@pmndrs/uikit` (`^1.0.64`)
- **AI & Persistence:** `@google/genai` (`^2.7.0`), `firebase` (`^13.1.0`, Firestore + Auth + `firestore.rules`)

---

## Architecture Map

```text
.
├── server.ts                  # Express API + Vite dev middleware + Gemini Live WS + /api/training/*
├── server/
│   ├── corpusService.ts       # Canonical real-path confinement, worker pool, ZIP corpus archiver
│   └── corpusWorker.ts        # Worker-thread text/PDF extractor, MinHash LSH dedup, 90/10 splitter
├── src/
│   ├── index.ts               # Main spatial XR app shell, dock tabs, Workspace & Gemini wiring
│   ├── localTrainingStudio.ts # Local Training Studio UI (corpus audit, VRAM sizer, scripts, ZIP exports)
│   ├── trainingMath.ts        # 13-model geometry + binary GiB VRAM/KV/activation/DoRA calculator
│   ├── recipeGenerator.ts     # Unsloth, HF PEFT/TRL v0.20+, Axolotl, Apple MLX, Ollama GGUF & AI-BOM
│   ├── spatialScene.ts        # 3D Tensor Reactor rank/alpha visualization
│   ├── firebase.ts            # Firebase Auth & Firestore telemetry/manifest persistence
│   ├── workspace.ts           # Google Drive resumable upload, Sheets, Gmail, Docs, Calendar, Keep, Meet
│   └── science.ts             # PubChem, RCSB PDB, arXiv, and NCBI connectors
├── firestore.rules            # Owner-scoped security rules & MapDiff provenance immutability
├── firebase-blueprint.json    # Firestore collection schema blueprint
├── security_spec.md           # Corpus security & Firestore rule specifications
├── public/assets/aistudio/    # 85 sanitized local training assets (gitignored; exportable as ZIP)
└── docs/                      # 332 Markdown training docs (gitignored; exportable as ZIP)
```

---

## Setup & Commands

```bash
npm install
npm run lint     # TypeScript strict check (tsc --noEmit)
npm run build    # Production Vite client bundle -> dist/
npm run dev      # Full-stack Express + Vite dev server on http://0.0.0.0:3000
npm run start    # Production Express server serving dist/
```

---

## Training Corpus Policy & ZIP Export

All **417 sanitized corpus documents** (`85` files in `public/assets/aistudio/` + `332` Markdown files in `docs/`) remain live on disk for the Local Training Studio worker in this workspace, while `.gitignore` excludes both folders (along with `.aistudio/`, `outputs/`, `renders/`, `*.gguf`, and `*.safetensors`) from GitHub commits so AI Studio pushes stay fast and well below commit payload limits.

### Exporting & Restoring the 417-File Corpus
1. Open the **`0 · Local Training Studio`** tab in the bottom dock and click **`Download Corpus Archive (.zip)`** (or call `GET /api/training/export-corpus-zip`).
2. Extract the archive into any fresh clone of this repository to populate `public/assets/aistudio/` and `docs/` alongside `corpus-manifest.json` and `CORPUS_RESTORE.md`:
   ```bash
   unzip loraflow-training-corpus-*.zip -d .
   ```
3. If you also want to archive the raw 417-file corpus in GitHub separately from your lean `main` branch, push it to a dedicated branch locally:
   ```bash
   git checkout -b corpus-archive
   git add -f public/assets/aistudio docs
   git commit -m "Archive 417-file sanitized training corpus"
   git push -u origin corpus-archive
   ```

---

## GitHub Sync & Troubleshooting

If pushing from AI Studio's GitHub panel still reports **`Request contains an invalid argument`** or an authorization/branch error:

1. **Re-authorize the Google AI Studio GitHub App:**
   - Open **GitHub Settings → Applications → Installed GitHub Apps / Authorized OAuth Apps**.
   - Revoke/uninstall **Google AI Studio**, open an incognito/private browser window, reconnect your GitHub account inside AI Studio, and verify the target repository and default branch (`main`).
2. **Verify Default Branch Exists:**
   - Ensure the target repository already has at least one commit on its default branch (if empty, create an initial `README.md` on GitHub first).
3. **Manual Git CLI Fallback:**
   - Download the project ZIP from AI Studio, extract it locally, and push directly:
     ```bash
     git init
     git add .
     git commit -m "Update LoRAFlow application"
     git branch -M main
     git remote add origin https://github.com/<owner>/<repo>.git
     git push -u origin main
     ```

---

## Environment Variables

| Variable | Required | Description | Example / Format |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes (server) | Server-side Gemini SDK key for chat, Q&A enrichment, and OCR | Managed by host environment |
| `GEMINI_ENRICH_MODEL` | No | Override Gemini model ID for synthetic Q&A / PDF OCR | `gemini-helium` |
| `NCBI_API_KEY` | No | Optional higher rate limit for NCBI science lookups | See `.env.example` |
| `FDA_API_KEY` | No | Optional key for openFDA lookups | See `.env.example` |
| `OPENALEX_API_KEY` | No | Optional key for OpenAlex research queries | See `.env.example` |
| `USER_EMAIL` | No | Optional contact header for scientific APIs | `scientist@loraflow.ai` |
