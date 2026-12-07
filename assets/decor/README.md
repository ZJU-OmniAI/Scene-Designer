# Decorative hero assets

Original procedural illustrations authored in `models.js`, rendered to transparent PNGs with the local Three.js dependency. The homepage animates the PNGs with CSS and does not continuously render WebGL.

`robotdog` and `humanoid` are stylized interpretations inspired by the Unitree Go2 and G1 silhouettes, not official CAD models or product renders:
- https://www.unitree.com/go2/
- https://www.unitree.com/g1/

All other furniture and robots are original decorative designs. These assets illustrate the homepage background and are not research outputs.

## Product-render pass

The source now includes deterministic wood grain, woven fabric and stone textures, physical clearcoat and metal materials, studio environment reflections, self-shadowing, upholstery seams, appliance controls, fasteners, and concave sanitaryware profiles. Source renders are 768 × 768 transparent PNGs. The page uses WebP exports to keep transfers small.

To regenerate PNGs, install Playwright in your tool environment and run `render.cjs` against the local preview server. Export those PNGs to WebP (quality 88, alpha preserved) before updating the page assets.
