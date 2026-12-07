# Three.js (local browser dependencies)

Version: 0.180.0. License: MIT (see LICENSE).

- `three.module.js` and `three.core.js`: npm package `three/build/`.
- `RoundedBoxGeometry.js`: `three/examples/jsm/geometries/RoundedBoxGeometry.js`; its import points to the local `three.module.js`.

Used by `website/intro-scene.js`. No CDN or external model assets are required.
