# API Reference #007: `POST /api/gemini/transcribe` (Primary Contract)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/transcribe`
- **Backed By**: `gemini-3.5-transcribe`
- **Server Implementation**: `server.ts`
- **Document Focus**: Primary Contract

## Summary
Microphone voice note transcription.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
