# API Reference #027: `POST /api/gemini/search` (Latency & Payload Benchmark)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/search`
- **Backed By**: `gemini-3.8-flash (googleSearch)`
- **Server Implementation**: `server.ts`
- **Document Focus**: Latency & Payload Benchmark

## Summary
Real-time search-grounded literature and benchmark retrieval.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
