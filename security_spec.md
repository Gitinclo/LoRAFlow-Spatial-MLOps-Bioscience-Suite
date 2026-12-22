# Security Specification — LoRAFlow Spatial MLOps

## 1. Data Invariants
1. Every document in `training_runs`, `dataset_manifests`, `checkpoints`, `audit_logs`, and `keep_notes` MUST be owned by the authenticated user (`ownerId == request.auth.uid`) with `email_verified == true`.
2. `ownerId`, `createdAt`, `datasetManifestId`, and `datasetSha256` are immortal (immutable) after creation; `createdAt` and `updatedAt` must equal `request.time`.
3. Terminal state locking: Once a `TrainingRun` reaches `status == 'completed'` or `status == 'failed'`, no non-admin updates are permitted.
4. `dataset_manifests` (`sha256.size() == 64`), `audit_logs`, and `training_runs/{runId}/metric_chunks/{chunkId}` (Master-Gated via parent `training_runs/$(runId)`, arrays capped at `<= 50`) are immutable append-only records (`allow update, delete: if false`).

## 2. The "Dirty Dozen" Payloads
1. **Identity Spoofing**: Creating a `training_runs` or `dataset_manifests` document where `ownerId` is another user's UID.
2. **Unverified Email Write**: Creating a `training_runs` or `dataset_manifests` document when `request.auth.token.email_verified == false`.
3. **Shadow Field Injection**: Updating a `training_runs` document with an undeclared key `isAdmin: true`.
4. **Timestamp Forgery**: Creating a `checkpoints`, `dataset_manifests`, or `metric_chunks` document with a past or future client timestamp (`createdAt != request.time`).
5. **Terminal State Bypass**: Updating `loss` on a `training_runs` document whose `existing().status == 'completed'`.
6. **Owner & Lineage Mutation**: Updating `ownerId`, `datasetManifestId`, or `datasetSha256` on an existing `training_runs` document.
7. **Oversized Array / String Denial-of-Wallet**: Creating an `audit_logs` entry with `details` > 500 chars or a `metric_chunks` batch with `steps.size() > 50`.
8. **Invalid Enum State**: Creating a `training_runs` document with `status: 'hacked'` or `dataset_manifests` with unsupported `outputFormat`.
9. **Blanket List Scraping**: Listing `training_runs` or `dataset_manifests` without filtering `resource.data.ownerId == request.auth.uid`.
10. **Orphaned Subcollection Write**: Creating a `checkpoints` or `metric_chunks` document referencing a non-existent or unowned parent `runId`.
11. **Manifest / Audit Log Tampering**: Attempting to `update` or `delete` an immutable `audit_logs`, `dataset_manifests`, or `metric_chunks` entry.
12. **Poisoned Document ID**: Creating a document with a 500-char or special-char document ID failing `isValidId()`.

