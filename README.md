# echo 1 on a budget

<p align="center">
  <a href="https://www.pramit.gg/post/remaking-echo-1-stealth-physics"><img src="https://raw.githubusercontent.com/pmazumder3927/rcs-visualizations/master/docs/img/scene_5.gif" width="700" alt="animation: radar hitting a smooth sphere next to the same body cut into flat facets"></a>
</p>
<p align="center"><sub>a smooth body vs the same thing cut into facets. animation from the companion repo, <a href="https://github.com/pmazumder3927/rcs-visualizations">rcs-visualizations</a></sub></p>

a radar cross-section simulator and shape optimizer, for poking at why the f-117 looks like that.

- **physical optics RCS in JAX**: facet currents summed with phase, `jit` + `vmap` over look angles, on the GPU if JAX finds one and the CPU if not
- **shape optimization**: the mesh is deformed through RBF control points and searched with batched differential evolution, finite-difference gradient descent or NLopt, with a volume penalty to discourage it from just shrinking the thing
- **echo 1 vs now**: one demo picks nose/sweep/tail angles by hand at 200 MHz the way the 1970s did, another lets the optimizer loose on the same aircraft one component at a time

**[the write-up is on my blog →](https://www.pramit.gg/post/remaking-echo-1-stealth-physics)**

## quickstart

```bash
git clone https://github.com/pmazumder3927/nighthawk_rcs.git && cd nighthawk_rcs
./scripts/setup.sh                   # makes ./venv, installs deps, picks GPU or CPU JAX
source venv/bin/activate
cd examples                          # the demos write to ../visualizations
python rcs_3d_optimization_demo.py
```

needs python 3.8+. `pygmsh` wants gmsh installed on the system. `setup.sh` also installs `imageio`, which `requirements.txt` is missing.

## demos

all in `examples/`, run from inside that folder:

| script | what it does |
|---|---|
| `rcs_3d_optimization_demo.py` | differential evolution on a sphere, plus an F-117-ish faceted shape for comparison. writes plotly HTML and RCS cut plots |
| `echo1_manual_optimization.py` | four hand-picked nose/sweep/tail settings at 200 MHz, ECHO-1 style |
| `modern_automated_optimization.py` | the same parametric aircraft, optimized one component at a time |
| `mesh_refinement_demo.py` | how much the answer moves with mesh resolution |
| `visualization_demo.py` | the `VisualizationManager` on its own |

`tests/test_sphere_rcs_validation.py` compares the calculator against the analytical PO solution for a conducting sphere.

what comes out the other end looks like this (RCS vs azimuth for the deformed sphere, from `rcs_3d_optimization_demo.py`):

<p align="center">
  <img src="docs/img/rcs_azimuth_cut.webp" width="560" alt="RCS vs azimuth at θ=90° for the sphere the optimizer has deformed">
</p>

## from python

run from the repo root:

```python
from src.geometry_3d import create_simple_shape_3d
from src.rcs_calc_3d import RCS3DCalculator
from src.optimization_3d import TopologyOptimizer3D

sphere = create_simple_shape_3d('sphere', size=5.0, subdivisions=3)
rcs_calc = RCS3DCalculator(frequency=10e9)                    # X-band
print(rcs_calc.calculate_rcs(sphere.mesh, theta=90, phi=0))   # m^2

optimizer = TopologyOptimizer3D(rcs_calc, max_displacement=2, smoothness=0.5)
optimized = optimizer.differential_evolution_3d(sphere, n_generations=50, population_size=20)
```

## layout

- `src/rcs_calc_3d.py`: the PO calculator (single angle, batched angles, whole populations of meshes)
- `src/geometry_3d.py`: trimesh wrapper, RBF deformation, mesh refinement, the built-in shapes
- `src/optimization_3d.py`: gradient descent, differential evolution, NLopt
- `src/visualization_3d.py`, `src/visualization_manager.py`: plotly/matplotlib output

## physics caveats

this is physical optics only: a facet counts as lit if it faces the radar, and the code has no edge diffraction or multi-bounce terms. it suits electrically large objects and rough design studies. the calculator warns when an electrically large mesh is coarser than 10 edges per wavelength, which at 10 GHz means 3 mm edges.

## license

MIT
