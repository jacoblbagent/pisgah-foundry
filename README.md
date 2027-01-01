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
- Fonts bundled locally: Instrument Sans (UI). No CDN.
- Procedural everything: seeded 2D simplex noise (`src/noise.js`), ridged multifractal heightfield with domain warp, smoothed crests and per-octave rotation (`src/terrain.js`), streamed as jittered grid point-cloud chunks rendered with a custom-shaded `THREE.Points` material (`src/main.js`).

## Layout

```
index.html            markup: brand, contact icon buttons, hero statement
src/main.js           renderer, lidar shader, drone flight, loop seam
src/terrain.js        seeded height function + point cloud chunk builder
src/noise.js          seeded 2D simplex noise
src/style.css         layout, veil, grain, typography, responsive rules
src/assets/fonts/     Instrument Sans + JetBrains Mono woff2
docs/                 built site, served by GitHub Pages and the local start script
```

## Behaviour

- The drone cruises toward -Z at 6.2 units/s, altitude-following the heightfield with a raised look-ahead so it clears the next ridge, plus a slow bob and slow yaw/pitch/roll drift.
- Camera view is tilted: the deck leans to the right (roll +3.5 deg) and the nose is pushed down (pitch -0.29 rad) so the surface rises toward the viewer.
- A warm lidar sweep band with a bright leading edge runs ahead of the drone; points are colored by elevation (deep pine hollows to pale lichen crests) and point size follows elevation and distance.
- Endless procedural terrain: the heightfield is sampled in 420-unit chunks generated ahead of the drone and dropped behind it (5 to 7 chunks resident, ~520-740k points), so the flight never loops or re-sees a ridge. A fresh seed is chosen on every load; `?seed=<n>` pins a reproducible run. The seed drives the whole heightfield, so each visit gets new mountains with the same character.
- The bottom-right surfaces menu groups the views into mesh (solid terrain, wireframe, faceted), lidar (lidar dots, lidar canopy, lidar echo) and topology (contour lines, elevation bands, slope shading); the pick persists in `localStorage`.
- Top-right call and email buttons are placeholders (`href="#"`, click prevented). Replace the hrefs and remove `data-placeholder` when real contacts exist.
- `prefers-reduced-motion` freezes the flight; the mouse does not affect the camera.
- Debug API: `window.__pf.counts()` and `window.__pf.telemetry()` (camera pose; no on-screen readout).

## Deploy

GitHub Pages from `main` at `/docs`. Rebuild with `npm run build` and commit `docs/` after any source change.
