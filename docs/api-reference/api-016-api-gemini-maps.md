# API Reference #016: `POST /api/gemini/maps` (Error Handling & Retry Spec)

## Endpoint Specification
- **Method & Route**: `POST /api/gemini/maps`
- **Backed By**: `gemini-3.8-flash (googleMaps)`
- **Server Implementation**: `server.ts`
- **Document Focus**: Error Handling & Retry Spec

## Summary
Maps-grounded GPU cloud region and research hub discovery.

## Operational Notes
- Requests are served from the Express + Vite server bound to `0.0.0.0:3000`.
- Upstream errors are normalized to JSON `{ error: string }` with HTTP `500` so the client HUD displays actionable feedback without crashing the XR render loop.
