# echo 1 on a budget

<p align="center">
  <a href="https://www.pramit.gg/post/remaking-echo-1-stealth-physics"><img src="https://raw.githubusercontent.com/pmazumder3927/rcs-visualizations/master/docs/img/scene_5.gif" width="700" alt="animation: radar hitting a smooth sphere next to the same body cut into flat facets"></a>
</p>
<p align="center"><sub>animation from <a href="https://github.com/pmazumder3927/rcs-visualizations">rcs-visualizations</a></sub></p>

radar cross section simulator and shape optimizer, for poking at why the f-117 looks like that. the write-up is [on my blog](https://www.pramit.gg/post/remaking-echo-1-stealth-physics).

the RCS part is physical optics in JAX: currents on every lit facet summed with phase, vmapped over look angles, GPU if JAX finds one. the optimizer deforms the mesh through RBF control points and searches with differential evolution, finite-difference gradient descent or NLopt. there's a volume penalty so it can't just shrink the shape.

## running it

```bash
./scripts/setup.sh         # makes ./venv, installs GPU or CPU JAX
source venv/bin/activate
cd examples                # demos write to ../visualizations
python rcs_3d_optimization_demo.py
```

pygmsh needs gmsh installed on the system. `requirements.txt` is missing `imageio`, `setup.sh` installs it.

`rcs_3d_optimization_demo.py` runs differential evolution on a sphere and also looks at an f-117-ish faceted shape. the other demos in `examples/`:

- `echo1_manual_optimization.py`: four hand-picked nose/sweep/tail settings at 200 MHz, the way echo 1 did it
- `modern_automated_optimization.py`: the same aircraft, optimized one component at a time
- `mesh_refinement_demo.py`: how much the answer moves with mesh resolution
- `visualization_demo.py`: just the plotting

<p align="center">
  <img src="docs/img/rcs_azimuth_cut.webp" width="560" alt="RCS vs azimuth at θ=90° for the sphere the optimizer has deformed">
</p>
<p align="center"><sub>RCS vs azimuth for the deformed sphere, from rcs_3d_optimization_demo.py</sub></p>

## from python

from the repo root:

```python
from src.geometry_3d import create_simple_shape_3d
from src.rcs_calc_3d import RCS3DCalculator
from src.optimization_3d import TopologyOptimizer3D

sphere = create_simple_shape_3d('sphere', size=5.0, subdivisions=3)
rcs_calc = RCS3DCalculator(frequency=10e9)
print(rcs_calc.calculate_rcs(sphere.mesh, theta=90, phi=0))   # m^2

optimizer = TopologyOptimizer3D(rcs_calc, max_displacement=2, smoothness=0.5)
optimized = optimizer.differential_evolution_3d(sphere, n_generations=50, population_size=20)
```

## caveats

physical optics only. a facet counts as lit if it faces the radar, and there's no edge diffraction or multi-bounce. good enough for electrically large shapes and rough design studies, not much else. the calculator warns when an electrically large mesh has fewer than 10 edges per wavelength (3 mm edges at 10 GHz).

`tests/test_sphere_rcs_validation.py` compares the calculator to the analytical PO result for a conducting sphere.

MIT
