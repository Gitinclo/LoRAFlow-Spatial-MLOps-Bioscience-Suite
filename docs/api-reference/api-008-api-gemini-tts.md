# API Reference #008: `POST /api/gemini/tts` (Primary Contract)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/tts`
- **Backed By**: `gemini-3.8-flash-tts`
- **Server Implementation**: `server.ts`
- **Document Focus**: Primary Contract

## Summary
Multi-speaker WAV telemetry announcement synthesis.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
