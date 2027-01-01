# Pisgah Foundry

Landing page for Pisgah Foundry, a company that designs AI solutions for companies. The hero is a full-screen lidar point cloud of the Mount Pisgah ridge in Haywood and Buncombe counties, North Carolina, flown by a slow drone.

**Live:** https://jacoblbagent.github.io/pisgah-foundry/

## Quick start

```bash
cd ~/Code/pisgah-foundry
npm install
npm run dev        # http://127.0.0.1:5186
npm run typecheck  # tsc --noEmit, strict
npm run build      # typecheck + emits docs/ (GitHub Pages output)
```

Local permanent serve (registered as "Pisgah Foundry" in the Hermes web UI Projects tab): `bash ~/Code/hermes-web-ui/scripts/project-start-scripts/start-pisgah-foundry.sh` on `:5186`, serving the built `docs/`.

## Stack

- Vite 6 + Three.js r170, TypeScript (strict) modules, no framework. `npm run build` runs `tsc --noEmit` before bundling.
- Fonts bundled locally: Instrument Sans (UI). No CDN.
- Real terrain: heights, canopy depth and local relief are baked from USGS lidar (`tools/lidar-bake.py`) into two PNGs under `public/data/`, streamed as jittered grid point-cloud chunks rendered with a custom-shaded `THREE.Points` material (`src/main.ts`).

## Lidar sources

The two OpenTopography datasets the terrain comes from gate their downloads behind an academic login, so the bake pulls the same surveys from the public USGS copies:

- **2017 NC Phase 5 lidar** (OpenTopography `NC_Phase5_Buncombe_2017`, USGS 3DEP) sets the ground. The bake reads the 3DEP bare-earth DEM of project `NC_Phase5_2018_A18` through the 3DEPElevation image service at 5.2 m/px. The strip is 8.35 km wide and 20.9 km long, lon -82.80 to -82.712, lat 35.325 to 35.505: Mount Pisgah (1742 m) sits inside it.
- **2005 NC Floodplain Mapping Program Phase 3** (OpenTopography NOAA 5011) comes down as the 30 `NC_PHASE3_2005` LAZ tiles over the strip, 70.8 M returns at 0.23 pts/m^2. All returns give the canopy top (max return minus ground, mean 16.9 m); the ground class is a cross-check on the 2017 surface (rms 0.9 m, bias +0.06 m).

Bake outputs (10.43 m/px, 800 x 2000):

```
public/data/pisgah-lidar.png    R,G = 16-bit ground elevation, 600..1800 m
                                B   = local-relief tone, 0 valley floor to 255 crest
public/data/pisgah-canopy.png   8-bit canopy depth, 0..25.5 m
```

Re-run `python3 tools/lidar-bake.py` (needs numpy, pillow, tifffile, laspy, lazrs, pyproj). The DEM and tiles cache in `lidar-src/`, which is git-ignored. The download is roughly 430 MB and the USGS tile host rate-limits after a burst; the script retries and skips tiles it cannot fetch.

## Layout

```
index.html            markup: brand, contact icon buttons, surfaces menu
vite.config.ts        base, dev/preview port 5186, build to docs/
tsconfig.json         strict TypeScript config (noEmit; Vite does the emit)
src/main.ts           renderer, lidar shaders, drone flight, loop fade
src/terrain.ts        baked lidar field loader + point cloud chunk builder, typed interfaces
src/style.css         layout, veil, grain, typography, responsive rules
src/assets/fonts/     Instrument Sans + JetBrains Mono woff2
src/assets/veil.png   hero veil overlay baked by tools/veil_bake.py
src/assets/veil-portrait.png  portrait veil (compressed fades) for tall viewports
tools/lidar-bake.py   fetch USGS lidar, bake the height/tone/canopy PNGs
tools/veil_bake.py    bake the veil overlay (white-noise dither, no CSS-gradient dither)
public/data/          baked lidar PNGs (copied to docs/data on build)
docs/                 built site, served by GitHub Pages and the local start script
```

## Behaviour

- The drone cruises toward -Z at 6.2 units/s, altitude-following the ridge with a raised look-ahead so it clears the next crest, plus a slow bob and slow yaw/pitch/roll drift. One world unit is one native 5.22 m DEM pixel.
- Camera view is tilted: the deck leans to the right (roll +3.5 deg) and the nose is pushed down (pitch -0.29 rad) so the surface rises toward the viewer.
- A warm lidar sweep band with a bright leading edge runs ahead of the drone; points are colored by local relief (deep pine hollows to pale lichen crests) and point size follows relief and distance. Part of the cloud (42% of points where the 2005 canopy is deeper than 0.8 m) rides a tree top above the ground, which is what the "lidar canopy" view colors.
- The flight covers z -800 to -2900 of the strip, the Mount Pisgah massif rising from 900 m to the 1742 m summit; at the south end the hero dips to ink, jumps back to the north end and fades in. Terrain streams in 140-unit chunks (12 built ahead, 2 kept behind, ~13 to 16 resident, ~470 to 575k points); each new chunk fades up over 2.2s (a per-vertex `aBirth` attribute read against the shared `uNow` clock) instead of popping in, so the cloud appears gradually. Do not implement the fade as a per-chunk uniform set in `onBeforeRender`: all chunks share one material, and three.js uploads material uniforms only when the material or program changes, so the first-drawn chunk's value would apply to every chunk (the whole cloud faded together on each chunk spawn).
- `?seed=<n>` only changes the point-lattice jitter; the mountains are the real ones either way.
- The bottom-right dock holds three temporary panels. `camera` (left of depth) sets the flight's base pose and motion: `yaw` (0.19), `pitch` (-0.34), `roll` (0.062) as base values the small wobble is added to, `fov` (52, the landscape lens; portrait aspect still adds 8 or 18), `altitude` (94 above the ridge), `speed` (6.2 units/s), `wander` (26, lateral sway amplitude), `bob` (1, multiplier on the vertical bob), `whoosh` (14, peak speed multiplier of the scroll surge; 0 turns the surge off) and `whoosh ramp` (1.7, how fast the surge eases in per second; higher ramps in faster); values are not persisted, so a reload returns to the defaults, and `reset` restores them too; `undo` steps back through the last 50 changes (one snapshot per slider drag, keypress or button press). `depth` (between camera and surfaces) has sliders for the point shader's distance fades and dot size: `near start` / `near end` (uniform `uNearFade`, default 93..429), `far start` / `far end` (`uFarFade`, default 2460..4170), `dot size` (`uSizeGain`, default 980), `min size` / `max size` (px clamp `uSizeMin`/`uSizeMax`, default 2.5..10.5 before pixel ratio) and `close distance` (distance the perspective size ramps to, `uSizeNear`, default 237); each fade pair stays ordered and min stays below max, values persist in `localStorage` (`pf-depth`). On phone-sized viewports the final dot size is multiplied by `uSizeScale` (0.7 at a short side of 480px or less, ramping linearly to 1 at 768px), so phones get finer dots while laptops and desktops keep the tuned sizes; `resize()` sets it from the viewport, not the user agent, and it multiplies the sliders' values rather than replacing them. `randomize` sets all eight sliders. `undo` next to `randomize` steps back through the last 50 changes (one snapshot per slider drag, keypress or button press). A `randomize` button at the foot of the card sets all five sliders to random values within bands that still read as a mountain scene. `surfaces` groups the views into mesh (solid terrain, wireframe, faceted), lidar (lidar dots, lidar canopy, lidar echo) and topology (contour lines, elevation bands, slope shading); the pick persists in `localStorage` (`pf-surface`), and the default is lidar echo. Each panel's open/closed state persists too (`pf-camera-open`, `pf-depth-open`, `pf-surfaces-open`).
- Top-right call and email buttons open popovers with placeholder contact values (`(828) 555-0142`, `info@pisgahfoundry.com`) and a copy button. Replace the `.popover-value` text, `data-copy` and `aria-label` attributes with real contacts.
- Scrolling down drives a second act. The page scrolls through one transparent viewport over the fixed stage to a full-screen `.contact-panel` (`mailto:info@pisgahfoundry.com`). Each scroll progress step feeds a smoothly eased camera whoosh (`RUSH` in `src/main.ts`): flight speed swells up to 15x the cruise (the impulse eases toward its target at 1.7/s while the target decays at 0.9/s, so the surge ramps in over about half a second and fades back out) and the lens widens up to 8 degrees at full impulse. The scroll also suns the ridge, locked to scroll progress (`uSun`, 0..1, on the point and surface shaders): base colors gain saturation and exposure and shift toward a real-ridge palette keyed on local-relief tone (`aTone`, the baked lidar B channel via `heightAt.toneAt`) and elevation (`aElev`) — cool blue in the hollows, pine green on the flanks, sunlit meadow lime on the benches, golden amber on the crests and alpenglow rose on the highest summits — with the same palette mixed into the mesh surface views; a baked sun-glow overlay (`.sun-glow`, `src/assets/sunglow.png` from `tools/veil_bake.py`) fades in from the top right and the backdrop warms from `#0b1310` to `#1a1509`. The contact panel fades in over the second half. Scrolling back to the top restores the hero.
- `prefers-reduced-motion` freezes the flight and skips the rush impulse (the sun cast and contact panel still follow the scroll); the mouse does not affect the camera.
- Debug API: `window.__pf.counts()`, `window.__pf.telemetry()` (camera pose; no on-screen readout), `window.__pf.scrollProgress`, `window.__pf.rush`, `window.__pf.sun`.

## Deploy

GitHub Pages from `main` at `/docs`. Rebuild with `npm run build` and commit `docs/` after any source change.
