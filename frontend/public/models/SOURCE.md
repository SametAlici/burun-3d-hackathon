# Landing page sculpture

`david-head.glb` is derived from SMK Open's 3D scan of a plaster cast of the Head of David, after Michelangelo Buonarroti (KAS2232).

- Museum catalogue: https://open.smk.dk/artwork/image/KAS2232
- Source metadata: https://api.smk.dk/api/v1/art/?object_number=KAS2232
- Download: https://api.smk.dk/api/v1/download-3d/nz806401j_KAS2232_small.stl
- Rights: Public Domain Mark 1.0, https://creativecommons.org/publicdomain/mark/1.0/
- Source metadata reports `public_domain: true`.

Changes: reduced from 400,008 triangles into a 100,000-triangle surface and an 18,000-triangle wire mesh with quadric decimation; the surface uses three Taubin smoothing passes, converted from STL to GLB with smooth vertex normals, and rotated from Z-up to Y-up. The runtime centers/scales the geometry, aligns the face and adds ivory material and a clipped green wireframe. This is an illustrative sculpture, not a patient reconstruction. The museum does not endorse this application.

## Previous landing model

`lee-perry-smith.glb` remains available from the prior design. Source: https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf/LeePerrySmith
Original scan: Lee Perry-Smith / Infinite-Realities. License: Creative Commons Attribution 3.0 Unported, see `LeePerrySmith_License.txt`.
