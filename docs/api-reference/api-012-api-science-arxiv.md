# API Reference #012: `GET /api/science/arxiv` (Primary Contract)

## Endpoint Specification
- **Method & Route**: `GET /api/science/arxiv`
- **Backed By**: `arXiv Atom Proxy`
- **Server Implementation**: `server.ts`
- **Document Focus**: Primary Contract

## Summary
CORS-safe proxy for biomedical and ML preprint queries.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
