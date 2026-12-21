# interFoam

Transient two-phase solver for two incompressible, immiscible fluids (volume of fluid). A port of OpenFOAM
v2412's `interFoam`: the PIMPLE loop, the MULES / CMULES alpha transport, the momentum predictor, the `p_rgh`
pressure correctors and the turbulence transport run on the GPU. Boundary conditions on some patches, mesh
refinement and file output run on the host.

[<- back to all solvers](../../README.md#solvers)

You do not run it by name: a case whose `controlDict` says `application interFoam` is handed to it by `brae`.

```bash
cd yourTwoPhaseCase && brae
```

## At a glance

| | |
|---|---|
| **Algorithm** | PIMPLE with MULES / CMULES interface compression, alpha sub-cycling, `momentumPredictor`, `p_rgh` form |
| **Time** | `Euler`, `CrankNicolson`, `localEuler`; `adjustTimeStep` with `maxCo` / `maxAlphaCo`; restart from a written time |
| **Turbulence** | laminar; RAS k-epsilon and k-omega SST; LES kEqn |
| **Interface** | surface tension, `constantAlphaContactAngle`, curvature smoothing (CPU loop only) |
| **Meshes** | static; rigid-body and 6-DoF motion; deforming (displacement Laplacian wave makers); `dynamicRefineFvMesh` |
| **Coupled patches** | `cyclic`, `cyclicAMI`, `cyclicACMI`, porous baffles |
| **Waves** | OpenFOAM's `waveModels` generation and absorption conditions |
| **Sources** | `explicitPorositySource` (Darcy-Forchheimer), MRF |
| **I/O** | standard OpenFOAM case in, standard time directories out, ASCII or binary |
| **Not yet** | function objects (their `adjustableRunTime` write times do trim the time step, as in OpenFOAM), multi-GPU |

A setting this solver does not carry stops the run at start-up and names itself; it is never replaced by a
default.

OpenFOAM v2412 offers interFoam 163 boundary-condition types; 151 are in the approved scope. Five point-motion
conditions are excluded: OpenFOAM v2412 stops on four of them under an fv motion solver, and the fifth,
`lumpedPointDisplacement`, needs the lumpedPointMovement model, which is not ported. The other 146 are validated against
OpenFOAM v2412, the 29 the tutorials use among them; eleven of them are compared with the case's own pressure
solver rather than on the default path. Outside the scope, `sixDoFRigidBodyDisplacement` and
`uncoupledSixDoFRigidBodyDisplacement` are compared with OpenFOAM only under the case's own linear solvers and a
body-load switch that is not the default, so they are not counted. See
[boundary-conditions.md](../boundary-conditions.md). One pairing is refused: `turbulentIntensityKineticEnergyInlet`
on k under k-omega SST, which no tutorial uses and which sat 6.3e-05 off OpenFOAM in k at a wall/inlet corner; the
inlet runs under k-epsilon. `electrostaticDeposition` is deferred.

## How it is checked

- All 42 `interFoam` tutorials shipped with OpenFOAM v2412 start and run. None has yet been run to its end time
  and compared with OpenFOAM there: the tutorial census (`tools/interfoam_tutorial_sweep.sh`) runs two steps and
  compares nothing, and the gates compare windows of 2 to 520 steps. An earlier version of this page said every
  tutorial ran to its end time; no run backed that.
- The solver's steps are held to serial OpenFOAM on staged tutorial rows, field by field, in the test suite
  (856 tests on a GB10).
- The pressure equation is the one deliberate difference: whatever linear solver the case names for `p_rgh`,
  brae runs its own AMG-preconditioned conjugate gradient on the GPU and says so in a notice.

## The pressure solver

**Default.** `p_rgh` and `pcorr` are solved with brae's AMG-preconditioned conjugate gradient on the GPU,
whether the case names `GAMG`, `PCG` with `DIC` or `PCG` with a `GAMG` preconditioner. The solve stops on the
case's own `tolerance`, `relTol` and `maxIter`; brae never tightens them. The log says which entry was
replaced.

**The case's own solver.** `BRAE_PRESSURE_CASE_SOLVER=1` runs the entry the case names, as ported, in place
of the default. It is a supported setting, not a test switch. Every exact gate against serial OpenFOAM in the
test suite runs this way.

**What has been established, and what has not** (19 tutorials, OpenFOAM v2412 serial as the reference,
2026-12-18):

- **At the tutorials' own pressure tolerances, equivalence with OpenFOAM is NOT established.** On all 19,
  the default leaves OpenFOAM's own run-to-run envelope (one ulp of a start value, OpenFOAM against itself)
  within the first writes. The case's own solver stays inside it on all 19.
- **The reason is a loosely converged pressure solve, not a defect.** A different Krylov method stops at a
  different point. With the pressure tolerance tightened to 1e-10 in both codes, the default is still outside
  the envelope on 13 cases (damBreak, damBreakFine, weirOverflow, sloshingCylinder, cnoidal,
  mangroveInteraction, stokesI, stokesII, stokesV, streamFunction, waveMakerMultiPaddlePiston,
  waveMakerPiston, waveMakerSolitary). On the other 6 (mixerVessel2D, oscillatingBox, solitary,
  solitaryGrimshaw, solitaryMcCowan, waveMakerFlap) it is inside. At that tolerance, OpenFOAM's own answer is
  as far from a converged OpenFOAM run as brae's default is: on stokesII at t = 0.033, U is 1.4e-02 for
  OpenFOAM against 3.9e-03 for brae's default.
- **Converged, the default agrees.** With the pressure solved to 1e-13 in both codes, the default is as close
  to the converged OpenFOAM answer as OpenFOAM's own switch from GAMG to PCG is, on all 12 cases measured.
- No case showed unsupported solver semantics, and no case showed a fault in the default path.

So: when OpenFOAM's exact trajectory at the case's own tolerance matters, run with
`BRAE_PRESSURE_CASE_SOLVER=1`. With the default, the answer is that of the case's pressure tolerance; tighten
that tolerance in the case if the difference matters. A run of the case's own solver passing is not a
validation of the default; the default has its own gates (`tests/interfoam_write/amg_pcg/`).

## Speed

Per time step against OpenFOAM on all 20 cores of the same NVIDIA GB10, as shipped, 30 steps (2026-10-07):

| mesh | brae against 20 cores |
|---|---|
| tutorial size, 42 cases | ahead on 30; behind on 12, all but four of them under 10,000 cells |
| each case at the largest size run (up to 3.6 million cells) | ahead on all 42, 1.1x to 4.9x |

A GPU step on a mesh of a few thousand cells is bound by the number of device calls, not by the work in
them; from roughly 30,000 cells upward brae is ahead and the margin grows with the mesh.
