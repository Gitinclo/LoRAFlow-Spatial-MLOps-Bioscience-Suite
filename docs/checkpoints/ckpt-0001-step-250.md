# SafeTensors Checkpoint Card #0001 (Step 250)

## Artifact Metadata
- **Checkpoint ID**: `ckpt_0001`
- **Parent Model**: `ESM-2-15B` (Rank `r=8`)
- **Training Step**: `250`
- **Format**: `adapter_model.safetensors` + `adapter_config.json`
- **SHA-256 Digest**: `6c6f7261666c6f772d636b70742d303030312d323530aaaaaaaaaaaaaaaaaaaa`

## Quantitative Evaluation
| Metric | Score | Status |
| --- | --- | --- |
| Train Loss | `0.1942` | Converging |
| Validation Loss | `0.2014` | Within tolerance |
| Grad Norm (L2) | `0.50` | Stable |
| Parameter Footprint | `11.6 MB` | Compact LoRA |

## Verification Checklist
- [x] Verify SHA-256 digest matches Firestore `checkpoints/{checkpointId}` record.
- [x] Inspect real-time generated sample outputs using `/api/gemini/image` and `/api/gemini/analyze-media`.
- [x] Archive JSON manifest to Google Drive via `exportCheckpointToDrive`.
- [x] Record immutable audit trail entry in `audit_logs/{logId}`.
