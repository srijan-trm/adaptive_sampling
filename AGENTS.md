# Project: Adaptive Sampling Path Tracer (I am Person A, the renderer)

Goal: a small path tracer that another person's sampler can call. 
Follow the structure of "Ray Tracing in One Weekend".

Language: C++ (or Python + Numba; pick one and stay with it)

Rules
- Colours are linear (no gamma) in all stored numbers. Gamma only when saving a PNG.
- Floats: float32 in saved files, float64 in running sums.
- Same seed must give an identical image. Each thread has its own RNG.
- Minimum hit distance ~0.001 to avoid dark dots.
- Do not change the interface below without asking me.

Interface (the contract with Person B)
render_pixel_batch(scene, x, y, n, seed)
  -> returns (sum_of_colours, sum_of_squared_colours) for n new rays through pixel (x, y)

Files
- out/<scene>_<method>_<budget>.npy  (float32 image)
- out/<scene>_<method>_<budget>_samples.npy  (rays used per pixel)

Layout
renderer/  scenes/  reference/  out/  config.json
I only edit renderer/ and scenes/.

Scenes: S1 soft shadows, S2 glossy reflections, S3 depth of field, S4 control (evenly lit, diffuse). Image size 400x300.


"Do not add features I did not ask for."
"Do not rewrite files you did not need to touch."
"Do not change the function signature of render_pixel_batch."
"If something is unclear, ask me before guessing."