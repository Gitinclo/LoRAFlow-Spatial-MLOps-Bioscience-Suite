# API Reference #024: `GET /api/science/arxiv` (Error Handling & Retry Spec)

## Endpoint Specification
- **Method & Route**: `GET /api/science/arxiv`
- **Backed By**: `arXiv Atom Proxy`
- **Server Implementation**: `server.ts`
- **Document Focus**: Error Handling & Retry Spec

## Summary
CORS-safe proxy for biomedical and ML preprint queries.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
