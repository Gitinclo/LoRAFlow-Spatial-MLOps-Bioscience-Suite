# API Reference #023: `WS /api/live` (Error Handling & Retry Spec)

## Endpoint Specification
- **Method & Route**: `WS /api/live`
- **Backed By**: `gemini-3.8-live`
- **Server Implementation**: `server.ts`
- **Document Focus**: Error Handling & Retry Spec

## Summary
Bidirectional 16kHz/24kHz PCM real-time voice operations WebSocket.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
