# Landing page sculpture

`david-head.glb` is derived from SMK Open's 3D scan of a plaster cast of the Head of David, after Michelangelo Buonarroti (KAS2232).

- Museum catalogue: https://open.smk.dk/artwork/image/KAS2232
- Source metadata: https://api.smk.dk/api/v1/art/?object_number=KAS2232
- Download: https://api.smk.dk/api/v1/download-3d/ht24wq097_smk55-kas2232-head-of-david.stl
- Rights: Public Domain Mark 1.0, https://creativecommons.org/publicdomain/mark/1.0/
- Source metadata reports `public_domain: true`.

Changes: the high-resolution 1,083,370-triangle scan is cropped above the pedestal, decimated to 119,999 triangles, softened with eight Taubin passes and exported to GLB with smooth vertex normals in Y-up orientation. The runtime raises the pose, centers/scales the geometry and uses an ivory material. A barycentric shader derives a thin green wireframe directly from the same geometry, with antialiasing, camera-facing opacity and a gradual right-half blend. This is an illustrative sculpture, not a patient reconstruction. The museum does not endorse this application.

## Previous landing model

`lee-perry-smith.glb` remains available from the prior design. Source: https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf/LeePerrySmith
Original scan: Lee Perry-Smith / Infinite-Realities. License: Creative Commons Attribution 3.0 Unported, see `LeePerrySmith_License.txt`.

## Editable studio demo

The demo loads this same GLB, aligns it to the editor frame (+Y up, +Z face forward), normalizes head height to 0.24 m and supplies an asset-specific nose mask for the existing 12 deformation tools. Geometry, source material color and roughness are shared with the landing sculpture. The normalized scale is illustrative, not a measured patient head. No external model generation service is used.
