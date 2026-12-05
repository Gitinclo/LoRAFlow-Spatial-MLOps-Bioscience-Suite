# API Reference #029: `POST /api/gemini/image` (Latency & Payload Benchmark)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/image`
- **Backed By**: `gemini-nano-banana-2.1 / gemini-3-pro-image`
- **Server Implementation**: `server.ts`
- **Document Focus**: Latency & Payload Benchmark

## Summary
Checkpoint sample image generation and editing (1K/2K/4K, multi-aspect).

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
