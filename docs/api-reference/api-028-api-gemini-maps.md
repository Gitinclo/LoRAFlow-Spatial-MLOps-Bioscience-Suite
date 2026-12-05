# API Reference #028: `POST /api/gemini/maps` (Latency & Payload Benchmark)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/maps`
- **Backed By**: `gemini-3.8-flash (googleMaps)`
- **Server Implementation**: `server.ts`
- **Document Focus**: Latency & Payload Benchmark

## Summary
Maps-grounded GPU cloud region and research hub discovery.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
