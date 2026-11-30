# Adaptive Sampling Path Tracer (Renderer)

A small Monte Carlo path tracer in Python + Numba following *Ray Tracing in One Weekend*, designed to be driven by an external adaptive sampler via `render_pixel_batch`.

## Layout

- `renderer/` — core math, ray/sphere intersection, thin-lens camera, Numba parallel tracer (`tracer.py`), and step verification scripts (`step1_test.py`–`step7_test.py`)
- `scenes/` — four 400×300 test scenes (`s1.py`–`s4.py`), each exposing `build_scene()`, `APERTURE`, and `FOCUS_DIST`
- `out/` — rendered PNGs (gamma 2.2) and linear `float32` per-pixel standard error `.npy` files
- `config.json` — runtime settings (`NUM_THREADS`)

## Scenes

| Scene | File | Description |
| :--- | :--- | :--- |
| **S1** | `scenes/s1.py` | Soft shadows — diffuse spheres of varied sizes with a large side area light (`APERTURE = 0.0`) |
| **S2** | `scenes/s2.py` | Glossy reflections — three metal spheres (`fuzz = 0.0, 0.2, 0.6`) with an overhead area light (`APERTURE = 0.0`) |
| **S3** | `scenes/s3.py` | Depth of field — near, middle (focused), and far spheres (`APERTURE = 0.3`, `FOCUS_DIST = 2.4`) |
| **S4** | `scenes/s4.py` | Control — evenly lit diffuse spheres under a large soft overhead light (`APERTURE = 0.0`) |

## Interface

`renderer/tracer.py` provides the sampler contract:

```python
from renderer.tracer import render_pixel_batch

sum_of_colours, sum_of_squared_colours = render_pixel_batch(scene, x, y, n, seed)
```

- Returns `(sum_of_colours, sum_of_squared_colours)` as `(3,)` `float64` arrays in linear RGB space for `n` rays through pixel `(x, y)`.
- Deterministic for a given `seed` and independent of `NUM_THREADS`.

## Configuration

Edit `config.json` to set the thread count used by Numba `prange`:

```json
{
  "NUM_THREADS": 22
}
```

## Running

Using the project virtual environment (`.venv` with `numpy`, `pillow`, and `numba`):

```bash
.venv/bin/python renderer/step7_test.py
```
