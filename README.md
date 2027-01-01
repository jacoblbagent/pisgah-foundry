# Pisgah Foundry

Landing page for Pisgah Foundry, a company that designs AI solutions for companies. The hero is a full-screen procedural lidar point cloud of Appalachian ridges, flown by a slow drone.

**Live:** https://jacoblbagent.github.io/pisgah-foundry/

## Quick start

```bash
cd ~/Code/pisgah-foundry
npm install
npm run dev        # http://127.0.0.1:5186
npm run build      # emits docs/ (GitHub Pages output)
```

Local permanent serve (registered as "Pisgah Foundry" in the Hermes web UI Projects tab): `bash ~/Code/hermes-web-ui/scripts/project-start-scripts/start-pisgah-foundry.sh` on `:5186`, serving the built `docs/`.

## Stack

- Vite 6 + Three.js r170, plain JavaScript modules, no framework.
- Fonts bundled locally: Instrument Sans (UI), JetBrains Mono (telemetry). No CDN.
- Procedural everything: seeded 2D simplex noise (`src/noise.js`), ridged multifractal heightfield with domain warp and per-octave rotation (`src/terrain.js`), ~585k jittered grid points rendered as a custom-shaded `THREE.Points` cloud (`src/main.js`).

## Layout

```
index.html            markup: brand, contact icon buttons, hero statement, telemetry
src/main.js           renderer, lidar shader, drone flight, loop seam, pointer parallax
src/terrain.js        height function + point cloud generation
src/noise.js          seeded 2D simplex noise
src/style.css         layout, veil, grain, typography, responsive rules
src/assets/fonts/     Instrument Sans + JetBrains Mono woff2
docs/                 built site, served by GitHub Pages and the local start script
```

## Behaviour

- The drone cruises toward -Z at 6.2 units/s, altitude-following the heightfield with a raised look-ahead so it clears the next ridge, plus a slow bob and slow yaw/pitch/roll drift.
- Camera view is tilted: the deck leans to the right (roll +3.5 deg) and the nose is pushed down (pitch -0.29 rad) so the surface rises toward the viewer.
- A warm lidar sweep band with a bright leading edge runs ahead of the drone; points are colored by elevation (deep pine hollows to pale lichen crests) and point size follows elevation and distance.
- The strip is 2,520 units long. At the far seam the page fades to ink, snaps back to the trailhead, and fades in (about 8 minutes per pass).
- Top-right call and email buttons are placeholders (`href="#"`, click prevented). Replace the hrefs and remove `data-placeholder` when real contacts exist.
- `prefers-reduced-motion` freezes the flight; pointer parallax still applies.
- Debug API: `window.__pf.counts()` and `window.__pf.telemetry()`.

## Deploy

GitHub Pages from `main` at `/docs`. Rebuild with `npm run build` and commit `docs/` after any source change.
