# API Reference #002: `POST /api/gemini/fast-diagnose` (Primary Contract)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/fast-diagnose`
- **Backed By**: `gemini-3.1-flash-lite`
- **Server Implementation**: `server.ts`
- **Document Focus**: Primary Contract

## Summary
Low-latency telemetry diagnostics with ThinkingLevel.MINIMAL.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
