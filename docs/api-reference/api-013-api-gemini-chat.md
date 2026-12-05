# API Reference #013: `POST /api/gemini/chat` (Error Handling & Retry Spec)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/chat`
- **Backed By**: `gemini-4-argon / gemini-3.8-flash`
- **Server Implementation**: `server.ts`
- **Document Focus**: Error Handling & Retry Spec

## Summary
Multi-turn MLOps architect conversation with ThinkingLevel.HIGH support.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
