# Simulation and rendering demos

[中文](showcase.zh.md) · [Back to the README](../../README.md)

[Install the matched 0.7.3 candidate frontend and Runtime](install_release.en.md#candidate), then run `python -m pip install Pillow`. Run each script from the repository root. The examples live in the source tree.

The commands below run checks and save a single PNG without opening a window. The default styles match the README. Use [the recording commands](#record) for the full animations. The figures below come from a Windows run on an RTX 5090. Each script disables automatic backend fallback.

<a id="two-views"></a>

## Two Views

![One sculpture of gold and red wires spells TAICHI and FORGE from two angles](media/two-views.webp)

[two_views.py](../../examples/showcase/two_views.py) · CUDA · `urushi`

```bash
python examples/showcase/two_views.py --check
```

Only the camera moves. Each of the 251 wires connects a horizontal stroke in TAICHI to a stroke in FORGE. A quarter turn changes which projection you see.

The two ends and one middle point stay fixed. Forge evaluates [turning vectors and their gradients](geometry_integration.md#discrete-curves). A Gauss–Newton solve rounds the bends and reduces total bending energy from 18.93035 to 3.43320. The check covers a straight segment, a directional finite difference, the pins and both projections.

Try `--phase 0.25` for an oblique view or `--phase 0.5` for FORGE. Use `--arch cpu` for a CPU render.

<a id="taichi-splash"></a>

## Taichi Splash

![A black and white yin-yang disk splashes over a sphere, stretching the ink boundary](media/taichi-splash.webp)

[taichi_splash.py](../../examples/showcase/taichi_splash.py) · CUDA · `ink`

```bash
python examples/showcase/taichi_splash.py --check
```

Follow the black and white boundary as the sheet curls back over the basin. This adaptation of [Taichi’s 3D MPM example](../../python/taichi_forge/examples/simulation/mpm3d.py) advances 679,898 material points on an 88³ grid. The animation stretches 0.702 seconds of simulation into six seconds.

One weakly compressible fluid carries a passive dye. Particles contribute to a mass-weighted concentration at each node and gather concentration differences with the same weights. The renderer smooths the pigment field once and the density field three times, preserving the ink boundary while smoothing surface normals.

Compare `--exchange 0` for fixed labels, the default `0.00012` for slow mixing and `--exchange 0.0035` for faster mixing. These are per-step exchange fractions. The model omits surface tension between immiscible phases. Checks cover particle bounds, positive volume ratios, dye mass, concentration bounds and variance.

<a id="paper-tide"></a>

## Paper Tide

![Three red and gold folding fans open in turn above a reflective surface](media/paper-tide.webp)

[paper_tide.py](../../examples/showcase/paper_tide.py) · Vulkan · `urushi`

```bash
python examples/showcase/paper_tide.py --check
```

The painted sun folds with the paper. Each fan uses a bounded Newton iteration with [signed hinge angles and directional derivatives](geometry_integration.md#local-geometry) to set its opening. The motion is kinematic.

Each frame refits a [hardware ray query scene](native_ray_programs.en.md) for visibility, shadows and reflections. The check measures angle, edge and stretch errors and compares 311 primary rays with independent triangle intersections. Use a device that supports ray queries.

To separate folding from lighting, run `python examples/showcase/paper_tide.py --shadow-study --style celadon --sequence --output fan-light`. The fan opens under a fixed light, pauses as the light moves, then closes.

<a id="vortex-dye"></a>

## Vortex Dye

![Five dyes form winding ribbons in an alternating shear flow](media/vortex-dye.webp)

[vortex_dye.py](../../examples/showcase/vortex_dye.py) · Vulkan · `celadon`

```bash
python examples/showcase/vortex_dye.py --check
```

Alternating sine shears stretch the five dyes into filaments. The velocity field is prescribed. The pigments convert cyclically at different rates, and a fixed color map reveals changes in concentration.

Each periodic finite-volume cell contributes five unknowns. The [5×5 block sparse pattern and GMRES plan](physics_sparse_solver_selection.en.md) stay fixed as face fluxes and inverse diagonal blocks change. The check compares both flow directions to a small float64 direct solve. All 3,168 steps of the 576² capture converged, with sampled relative mass drift below 10⁻⁶.

Add `--passive` to disable conversion with the same flow and block pattern. For a small CPU run use `--arch cpu --grid 32 --steps 12`.

<a id="frost-atlas"></a>

## Frost Atlas

![Four ice crystals branch across a blue and violet background](media/frost-atlas.webp)

[frost_atlas.py](../../examples/showcase/frost_atlas.py) · Vulkan · `aurora`

```bash
python examples/showcase/frost_atlas.py --check
```

Four ice crystals nucleate at different times. Vapor diffuses through six neighbors and deposits near ice. The shader uses the mass and age of each frozen site. This visual growth model omits heat transfer.

[Vulkan pointer SNodes](sparse_snode_on_vulkan.en.md) hold 16×16 tiles. Add `--overlay` to see the tiles visited by the sparse loop. Gold marks the two-tile diffusion halo and teal marks tiles containing ice. From step 134 to 960, the count grew from 60 to 999. The static pool still reserves space for all 2,304 tiles. The check compares 24 steps against a dense implementation.

<a id="record"></a>

## Recreate the README animations

Use a separate empty folder for each sequence of 180 PNGs. The [encoder](../../examples/showcase/make_webp.py) samples every other frame at a source rate of 30 fps. The resulting WebPs run for six seconds at 15 fps. The commands write them to the current directory.

The five available styles are `original`, `ink`, `urushi`, `celadon` and `aurora`. Styles can also affect motion and sampling. Keep the style fixed when comparing a single parameter.

```bash
python examples/showcase/two_views.py --style urushi --sequence --frames 180 --width 1440 --output wires
python examples/showcase/taichi_splash.py --style ink --exchange 0.00012 --sequence --frames 180 --width 1080 --output splash
python examples/showcase/paper_tide.py --style urushi --samples 28 --sequence --frames 180 --width 768 --output paper
python examples/showcase/vortex_dye.py --style celadon --grid 576 --sequence --frames 180 --width 576 --output dye
python examples/showcase/frost_atlas.py --style aurora --sequence --frames 180 --width 720 --output frost
```

```bash
python examples/showcase/make_webp.py wires two-views.webp --fps 30 --stride 2 --width 860 --quality 63
python examples/showcase/make_webp.py splash taichi-splash.webp --fps 30 --stride 2 --width 288 --quality 68
python examples/showcase/make_webp.py paper paper-tide.webp --fps 30 --stride 2 --width 288 --quality 68
python examples/showcase/make_webp.py dye vortex-dye.webp --fps 30 --stride 2 --width 288 --quality 68
python examples/showcase/make_webp.py frost frost-atlas.webp --fps 30 --stride 2 --width 288 --quality 68
```
