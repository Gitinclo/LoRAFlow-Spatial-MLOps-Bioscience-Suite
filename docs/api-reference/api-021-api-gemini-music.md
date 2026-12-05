# API Reference #021: `POST /api/gemini/music` (Error Handling & Retry Spec)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/music`
- **Backed By**: `lyria-3-clip-preview / lyria-3-pro-preview`
- **Server Implementation**: `server.ts`
- **Document Focus**: Error Handling & Retry Spec

## Summary
Streaming ambient soundtrack synthesis for monitoring sessions.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
