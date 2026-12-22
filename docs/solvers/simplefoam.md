# simpleFoam

Steady-state incompressible solver (SIMPLE / SIMPLEC). This is the solver brae ships today, a faithful GPU port of
OpenFOAM v2412's `simpleFoam`, fully device-resident and validated cell-by-cell against OpenFOAM. If your case uses
only what is listed here, it should run and match OpenFOAM to under 1%.

[<- back to all solvers](../../README.md#solvers)

## At a glance

| | |
|---|---|
| **Algorithm** | steady incompressible SIMPLE / SIMPLEC |
| **Turbulence (RAS)** | laminar, k-epsilon, k-omega SST, Spalart-Allmaras, realizable k-epsilon, k-omega SST-LM (transition) |
| **Physics** | MRF, cyclic / cyclicAMI, porosity, rotor-disk & fvOptions, wall functions, force/moment coefficients |
| **Schemes** | U: Gauss upwind / linearUpwind / linearUpwindV / LUST / linear / limitedLinearV; turbulence: upwind / limitedLinear / linearUpwind; bounded div, corrected (non-orthogonal) laplacian |
| **BCs** | the standard incompressible set (fixedValue, zeroGradient, inletOutlet, freestream, slip, symmetry, wall functions, ...) |
| **I/O** | standard OpenFOAM case in, standard time directories out; ASCII & binary mesh |

Legend: ✓ supported & validated · ✗ not yet.

## Solver & algorithm

| feature | status |
|---|---|
| SIMPLE / SIMPLEC pressure-velocity coupling | ✓ |
| Momentum: `div(phi,U) − laplacian(nuEff,U) − div(devReff)` (full incompressible stress) | ✓ |
| Pressure reference handling (closed domains, all-Neumann, `fixedFluxPressure`) | ✓ |
| Under-relaxation, `residualControl` convergence | ✓ |
| Non-orthogonal correction in the Laplacian (`corrected`) | ✓ |
| `nNonOrthogonalCorrectors > 0` (extra pressure correctors) | ✓ (with a `corrected` laplacian scheme) |

## Turbulence (RAS), 5 models, all validated vs OpenFOAM v2412

| model | notes |
|---|---|
| laminar | machine-precision vs OF |
| **k-epsilon** | channel / pitzDaily / backward-facing-step, sub-1% |
| **realizable k-epsilon** | coefficients read from dict |
| **k-omega SST** | pitzDaily settled U 0.10% / p 0.18% / k 0.09% |
| **Spalart-Allmaras** | NACA0012 airfoil; lift within ~1% of OF |
| **k-omega SST-LM** (Langtry-Menter transition) | transitional airfoil; transition captured |
| RNG k-epsilon | coefficients and R term (unit test against OpenFOAM's formulas); pitzDaily from cold with linearUpwind, tight solves, within 1e-9 of OpenFOAM at every 25th iteration to 125 (`tests/simple_scalar_linearupwind_vs_openfoam.py`) |
| plain k-omega, LaunderSharma, RSM, LES | ✗ refused by name at start-up |

Model coefficients are read from `turbulenceProperties` (defaults match OpenFOAM exactly). Wall functions:
`nutkWallFunction`, `nutUSpaldingWallFunction`, and the standard k/epsilon/omega wall functions.

## Boundary conditions

The standard incompressible set: `fixedValue`, `zeroGradient`, `noSlip`, `slip`, `symmetry` / `symmetryPlane`,
`inletOutlet`, `outletInlet`, `pressureInletOutletVelocity`, `freestream` / `freestreamPressure`,
`fixedFluxPressure`, `uniformFixedValue`, `surfaceNormalFixedValue` (its time `ramp` included), the
`atmBoundaryLayerInlet*` inlets with `atmNutkWallFunction`, and the wall-function BCs. `cyclic`, `cyclicAMI`,
`cyclicACMI` and `cyclicPeriodicAMI` run as coupled interfaces. Unsupported BCs are rejected by name at start-up.

OpenFOAM v2412 offers simpleFoam 148 boundary-condition types; 119 are in the approved scope. 117 of them are
validated against OpenFOAM v2412 on this driver's default path, among them the 28 conditions the stock tutorials
use (the coupled `cyclic` that pipeCyclic uses is one of the two partial rows).
Two are partial: `cyclic` and `cyclicAMI` pass their own rows, but a U `smoothSolver` across a non-conforming
cyclicAMI has no passing comparison yet. The other 29 are outside the scope.
[boundary-conditions.md](../boundary-conditions.md) lists each one with its status, its tests and its supported
variants.

## Discretization schemes (`fvSchemes`)

| category | supported |
|---|---|
| `div(phi,U)` | Gauss upwind, linearUpwind, linearUpwindV, LUST, linear, limitedLinearV, `bounded` |
| `div(phi,k\|epsilon\|omega\|nuTilda)` | upwind, limitedLinear, linearUpwind on the gradient its entry names (Gauss linear, `cellLimited Gauss linear <k>`, or leastSquares as below), `bounded` |
| `div(phi,ReThetat\|gammaInt)` (kOmegaSSTLM) | one scheme for the two: upwind, limitedLinear 1, or linearUpwind on an unlimited Gauss linear gradient, `bounded`; anything else refused by name |
| gradient | Gauss linear, `cellLimited Gauss linear <k>` (not on grad(p)); leastSquares, optionally cellLimited, on a mesh with no coupled interface |
| laplacian / snGrad | Gauss linear `corrected` (non-orthogonal), `limited` |
| interpolation | linear |

Any other convection scheme on U (the scalar `limitedLinear`, `vanLeer`, `MUSCL`, ...) is refused by name, and so is any
other gradient on grad(p) or grad(U), or on the gradient a `linearUpwind`/`LUST` entry names, on U or on a turbulence
field: another Gauss interpolation (`Gauss pointLinear`), `cellMDLimited`, `faceLimited`, `faceMDLimited`, a limiter on
grad(p). The opt-in `BRAE_SIMPLEFOAM_V2=1` path has its own scheme set.

The turbulence scalars' gradients come from each field's own `grad(k)`, `grad(epsilon|omega)` entry, falling back to
`default` as OpenFOAM's lookup does: kOmegaSST's CDkOmega, the corrected laplacian's non-orthogonal correction and
limitedLinear's limiter take them, and each `linearUpwind` takes the gradient its own div entry names. A two-equation
case whose `grad(k)` or `grad(epsilon|omega)` resolves to anything but Gauss linear, optionally `cellLimited` (minmod),
is refused. CDkOmega's two gradients include the coupled faces of a cyclic or AMI patch, as the transport equations' do
(gated on pimpleFoam/RAS/rotatingFanInRoom, `tests/pimple_ami_coupling_vs_openfoam.sh`).

## Physics & function objects

| feature | status |
|---|---|
| MRF (multiple reference frames) | ✓ validated (laminar + turbulent) |
| cyclic / cyclicAMI interfaces (incl. turbulence transport across) | ✓ |
| Porosity (Darcy-Forchheimer) | ✓ |
| `fvOptions` (rotorDiskSource, meanVelocityForce, velocityDamping, ...) | ✓ (subset) |
| `forces` / `forceCoeffs` (Cd, Cl, Cm) | ✓ validated (airfoil Cl within ~1% of OF) |
| `wallShearStress` | ✓ |
| yPlus, Q, vorticity, mag(U) and other function objects | not run, with a NOTICE [ignored] naming each |
| general `fvOptions` framework, arbitrary function objects | ✗ (subset only) |

## Mesh & I/O

- Reads OpenFOAM `polyMesh`, **ASCII or binary**, gzipped (`*.gz`) or plain.
- Reads stock dictionaries and `$macro` expansions.
- Writes standard time directories, post-process with `paraFoam` / `postProcess` exactly as usual.
- True 3D and 2D (empty-patch) meshes; validated on structured, graded, and snappyHexMesh meshes.

---

If you hit an unsupported model, BC, or scheme, brae stops with a clear message naming it. Where it runs a setting
differently from OpenFOAM it says so in a NOTICE: the pressure solve (its AMG-preconditioned PCG for any p entry), U and
turbulence solves other than smoothSolver (PBiCGStab to the entry's criteria), and function objects it does not run.
See [roadmap.md](../roadmap.md) for what is on the roadmap.
