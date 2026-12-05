# API Reference #022: `POST /api/gemini/video` (Error Handling & Retry Spec)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/video`
- **Backed By**: `gemini-omni-1.1-flash`
- **Server Implementation**: `server.ts`
- **Document Focus**: Error Handling & Retry Spec

## Summary
Text-to-video and image-to-video generation via Interactions API.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
