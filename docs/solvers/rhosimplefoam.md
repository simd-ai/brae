# rhoSimpleFoam

Steady-state **compressible** solver (SIMPLE / SIMPLEC), subsonic and transonic. A faithful GPU port of OpenFOAM
v2412's `rhoSimpleFoam`, fully device-resident. All six tutorials OpenFOAM ships run **as shipped**.

[<- back to all solvers](../../README.md#solvers)

## At a glance

| | |
|---|---|
| **Algorithm** | steady compressible SIMPLE / SIMPLEC, subsonic and transonic |
| **Thermo** | hePsiThermo, heRhoThermo · perfectGas · hConst · sutherland, const · liquid (NSRDS correlations) |
| **Energy** | sensibleEnthalpy, sensibleInternalEnergy |
| **Turbulence** | laminar, kEpsilon, realizableKE, kOmegaSST, Spalart-Allmaras, generalizedNewtonian |
| **fvOptions** | explicitPorositySource, limitTemperature, fixedTemperatureConstraint, scalarFixedValueConstraint |
| **I/O** | standard OpenFOAM case in, standard time directories out |

## Validation

Against real OpenFOAM, iteration by iteration, from the same start. Worst field, worst of iterations 1-3, relative:

| tutorial | cells | host arm | CUDA arm |
|---|---:|---:|---:|
| aerofoilNACA0012 | 16,000 | 2.8e-12 | 2.8e-12 |
| angledDuctExplicitFixedCoeff | 28,000 | 1.6e-10 | 1.2e-10 |
| squareBend (transonic, Mach 0.999) | 112,000 | 5.5e-10 | 6.6e-11 |
| squareBendLiq | 112,000 | 1.9e-12 | 1.9e-12 |
| squareBendLiqNoNewtonian | 112,000 | 5.8e-13 | 5.5e-13 |
| injectorPipe | 74,650 | run and gated | run and gated |

aerofoilNACA0012 and angledDuctExplicitFixedCoeff are non-orthogonal meshes (checkMesh: 30.2° and 44.5° at most), run
with their own `corrected` schemes.

Those are **operator-level**: both codes given the identical state, advanced one iteration. Run both to convergence
and small differences compound through the nonlinear iteration — squareBend reads ~8e-03 on p at iteration 100.

## Two arms, both shipped

The port carries a host reference and a CUDA implementation of every component, and both are runnable:

```bash
BRAE_RHOSIMPLEFOAM_MIRROR=cuda brae -case yourCase   # device modules
BRAE_RHOSIMPLEFOAM_MIRROR=cpu  brae -case yourCase   # host reference
```

The host arm exists because it is the oracle the CUDA arm is validated against — a readable transcription of the
OpenFOAM text it quotes, gated against OpenFOAM's own intermediate fields rather than against the other arm.

Without `BRAE_RHOSIMPLEFOAM_MIRROR`, `brae -case` runs the earlier driver, which the figures above do not cover.

## Known limitation

The default driver is not held to OpenFOAM on a turbulent case. Run as shipped to a tight convergence
(linear-solver tolerances 1e-12, 40,000 iterations), angledDuctExplicitFixedCoeff settles 2.3e-02 from OpenFOAM's
nut, 6.2e-03 from its epsilon and 2.5e-04 from its U; the CUDA arm is within 1e-11 on every field. The cause is not
localised.
On aerofoilNACA0012 both drivers sit about 1e-05 (U) from OpenFOAM, which does not converge further itself.

## Linear solvers

- **The pressure** runs brae's AMG-preconditioned conjugate gradient, whatever solver the case names, with the
  case's own `tolerance` and `relTol`. On a transonic case (`transonic yes`) the pressure matrix is not
  symmetric, and the default driver runs BiCGStab with a diagonal preconditioner instead. A notice in the log
  says which.
- **A `GAMG` entry on U, the energy, k, epsilon or omega** runs as PBiCGStab with a diagonal preconditioner,
  with a notice. On squareBend, the only stock rhoSimpleFoam tutorial that names one, the run converges to
  OpenFOAM's answer (`transonic_vs_openfoam`).
- **With radiation (P1), such an entry is refused at start-up.** Measured on squareBend with P1 and qr-coupled
  walls, at the case's own tolerances:
  - OpenFOAM's GAMG converges;
  - the substitution diverges in brae;
  - OpenFOAM itself, run with the substitution, stops at iteration 17.
  Name PBiCGStab or smoothSolver for those fields.

## Performance

One GH200 against all 64 Grace cores, 100 SIMPLE iterations, solver wall only:

| case | cells | brae | OpenFOAM 64c | ratio |
|---|---:|---:|---:|---:|
| aerofoilNACA0012 | 10,000,000 | 108.2 s | 916.7 s | **8.47×** |
| aerofoilNACA0012 | 1,024,000 | 11.1 s | 44.5 s | 4.00× |
| squareBendLiq | 896,000 | 6.8 s | 8.4 s | 1.24× |
| squareBend | 112,000 | 1.6 s | 1.8 s | 1.14× |
| squareBendLiq | 112,000 | 1.7 s | 1.6 s | 0.92× |

Below ~10<sup>5</sup> cells a GH200 is not the right tool. Full method: [performance](../performance.md).

## Schemes

| block | supported |
|---|---|
| `divSchemes` U | upwind, linearUpwind, linearUpwindV, LUST, linear, limitedLinearV; limitedLinear on the OF-mirror arms (`BRAE_RHOSIMPLEFOAM_MIRROR`), refused by name on the default driver |
| `divSchemes` h/e, K/Ekp | `Gauss upwind`, `Gauss linearUpwind <grad>`, `Gauss limitedLinear <k>` |
| `divSchemes` k/epsilon/omega | upwind, linearUpwind, limitedLinear |
| `laplacianSchemes` | `orthogonal`, `corrected`, `limited <psi>` |
| `snGradSchemes` | read separately from `laplacianSchemes` — they govern different operators |
| `gradSchemes` | Gauss linear, `cellLimited <k>`; leastSquares and a limited grad(p) on the OF-mirror arms, refused by name on the default driver |

`laplacianSchemes` and `snGradSchemes` are two blocks for two operators: an `fvm::laplacian` entry carries its own
snGrad scheme, while `fvc::snGrad` takes the `snGradSchemes` block, which is optional and defaults to `corrected`.
brae honours both independently.

## Boundary conditions

OpenFOAM v2412 offers rhoSimpleFoam 157 boundary-condition types; 139 are in the approved scope. 138 of them are
validated against OpenFOAM v2412 on the default driver, the 19 the six tutorials use among them. One is
partial: `cyclicAMI` passes its own rows, but a U `smoothSolver` across a non-conforming cyclicAMI has no passing
comparison yet. Outside the scope, the P1 radiation conditions `MarshakRadiation`,
`MarshakRadiationFixedTemperature` and `fixedIncidentRadiation` are validated. `inletOutlet`,
`pressureInletOutletVelocity`, the turbulent inlets and `compressible::alphatWallFunction` are held iteration by
iteration at OpenFOAM's update points, and so is an `expression` `uniformFixedValue` on T; `nutUWallFunction` is held
converged. [boundary-conditions.md](../boundary-conditions.md) lists each condition with its status, its tests and its
supported variants. The default driver writes `alphat` as OpenFOAM does, rho*nut/Prt in the cells and
each patch's own condition on its faces, and the boundary-condition rows compare it with OpenFOAM's.

## Not supported yet

Each of these **stops at start-up, named** rather than running something else:

- turbulence models outside the list above, and `RAS { turbulence off; }` on anything but kEpsilon
- `nutkRoughWallFunction` on the default driver
- `kOmegaSSTLM` on the compressible path
- fvOptions outside the four listed
- tilted symmetry planes (the segregated model cannot carry them)
- coupled patches on the mirror `createFields`
- radiation together with a `GAMG` entry on U, the energy, k, epsilon or omega (see Linear solvers)
- `limited 0` laplacians — a third regime that is neither `orthogonal` nor `corrected`
- multi-GPU / distributed
