# pimpleFoam

Transient incompressible solver (PIMPLE). A GPU port of OpenFOAM v2412's `pimpleFoam`, fully device-resident: the
time loop, the momentum predictor, the pressure correctors and the turbulence transport all stay on the GPU, and
nothing is copied back between time steps. It shares its three phases with [`simpleFoam`](simplefoam.md) — the same
validated momentum, pressure and turbulence code, with an implicit `fvm::ddt` folded in.

[<- back to all solvers](../../README.md#solvers)

You do not run it by name: a case whose `controlDict` says `application pimpleFoam` is handed to it by `brae`.

```bash
cd yourTransientCase && brae
```

## At a glance

| | |
|---|---|
| **Algorithm** | transient incompressible PIMPLE (outer correctors + PISO inner correctors) |
| **Time schemes** | `Euler`, `backward`, `CrankNicolson` (with off-centring coefficient) |
| **Turbulence** | laminar; URANS: k-epsilon, realizable k-epsilon, k-omega SST, k-omega SST-LM, Spalart-Allmaras; hybrid/LES: SA-DDES, SA-IDDES, k-omega SST-DDES, k-omega SST-IDDES, Smagorinsky |
| **Restart** | seamless — writes and re-reads `phi` and the `ddt0(...)` state, so a restart continues the same trajectory |
| **I/O** | standard OpenFOAM case in, standard time directories out (U, p, phi, turbulence); ASCII & binary mesh |
| **Not yet** | MRF, `fvOptions` beyond the subset below, function objects beyond `forces`, `forceCoeffs`, `wallShearStress` and `scalarTransport`, multi-GPU |

Legend: ✓ supported · ✗ not yet.

## Time integration

| feature | status |
|---|---|
| `Euler` (first order) | ✓ |
| `backward` (second order) | ✓ |
| `CrankNicolson` incl. off-centring coefficient `ocCoeff` | ✓ |
| Implicit `fvm::ddt(U)` in the momentum predictor | ✓ |
| Implicit `fvm::ddt` on **turbulence transport** (k, epsilon, omega, nuTilda) | ✓ true URANS, not quasi-steady |
| `ddt0(...)` state written and re-read on restart (`backward`, `CrankNicolson`) | ✓ |
| Fixed `deltaT` | ✓ |
| `adjustTimeStep` / `maxCo` / `maxDeltaT` (Courant-limited dt) | ✓ OpenFOAM's clock: `setInitialDeltaT`, `setDeltaT` before every step, `Time::adjustDeltaT` onto the write times, `uniform/time` written (issue #53) |

`writeControl timeStep` and `runTime`/`adjustableRunTime`, `writeInterval` and `purgeWrite` behave as in
`Foam::Time`.

Under `adjustTimeStep yes` brae runs OpenFOAM's clock, as `pimpleFoam.C` does: the Courant number and
`setInitialDeltaT` before the loop (on a run from its first time only), then before every step the Courant number on
the flux the last step left, `setDeltaT` and `++runTime`, with `Time::adjustDeltaT` shortening steps so that they land
on each write time under `writeControl adjustable`. Each write carries `uniform/time` (value, index, deltaT, deltaT0) as
OpenFOAM's does, so a `latestTime` restart in either code takes up the step where the other left it.
`tests/pimple_adjusttimestep_vs_openfoam.sh` replays brae's log through OpenFOAM's rules and holds the step sequence,
the write times and the restarts against OpenFOAM. The Courant numbers are each code's own flux's, so the steps agree
with OpenFOAM's as closely as the fields do. Function objects (`forces`, `forceCoeffs`, `wallShearStress`,
`scalarTransport`) take each step's own time, deltaT and index from that clock, as `Time::run()` hands them to
OpenFOAM's.

## PIMPLE controls (`fvSolution`)

| entry | status |
|---|---|
| `nOuterCorrectors` | ✓ |
| `nCorrectors` (PISO inner) | ✓ |
| `nNonOrthogonalCorrectors` | ✓ |
| `relaxationFactors` (`equations`, `fields`) | ✓ — default 1.0 (no relaxation), as OF does for transient |
| `residualControl` on outer correctors | ✓ — OpenFOAM's rule: the initial residuals of each solved field's first and last solve in the step, `tolerance` tested from the second outer corrector and `relTol` from the third, never at the first or the final one; with `momentumPredictor no` a `U` entry is never tested. Read once at start-up: an edit of `fvSolution` during a run (`runTimeModifiable`) is not re-read, where OpenFOAM re-reads it |
| `pFinal`, `UFinal` | ✓ — p's last PISO corrector of every outer corrector (`p.select(pimple.finalInnerIter())`) and U's final outer corrector solve on them; a key the entry omits takes lduMatrix's default (`tolerance` 1e-6, `relTol` 0, `maxIter` 1000, `minIter` 0), not the base entry's. A missing entry stops by name at the solve that needs it, as OpenFOAM stops; `UFinal` is not needed under `momentumPredictor no`. A missing turbulence `Final` entry still falls back to the base one (see the roadmap) |

## Moving meshes

`dynamicMotionSolverFvMesh` with a `velocityComponentLaplacian` motion or a `solidBody` motion, gated against OpenFOAM
v2412 on `pimpleFoam/laminar/movingCone` (the piston) and `mixerVesselAMI2D` (the rotor):

| motion | `Euler` | `backward` | `CrankNicolson` |
|---|---|---|---|
| `velocityComponentLaplacian` | ✓ | ✓ | ✓ |
| `solidBody` | ✓ | ✓ | ✓ |

On a moving mesh with a `cyclic` pair, translational or rotational, Euler, backward and CrankNicolson run. Each move
recomputes the pair's areas, weights, deltas and transform, the transform by OpenFOAM's own formula about the boundary
file's `rotationCentre` and `rotationAxis`, which do not move; on a rotational pair `Uf` takes the neighbour's velocity
turned. CrankNicolson's `ddtCorr` carries the pair's own values of `ddtCorrDdt0(Uf)`; a write carries them and a restart
reads them, and a restart from a write without them is refused by name. Gated against OpenFOAM on a channel moved along
its axis and a sector rotated about its axis and moved across it: every entry of U, p, phi, Uf and meshPhi within 7e-10
over six steps under Euler and backward, and within 3e-9 under CrankNicolson 0.9 and 1, `ddtCorrDdt0(Uf)` and
`meshPhiCN_0` included, restarts included. A
`velocityComponentLaplacian` motion on a mesh with a cyclic is refused by name (the cyclic's point patch). With a
`cyclicAMI` (a rotor inside an AMI, say) CrankNicolson runs: OpenFOAM zeroes the correction on every cyclicAMI patch,
moving or not. Of the solid-body motion functions `pimpleFoam` takes `oscillatingLinearMotion` and `rotatingMotion`;
any other is refused by name.

- **Update controls.** `updateControl` and `updateInterval` decide which steps move the mesh, as `timeControl` does
  (`always`, `timeStep`, `runTime`, `adjustableRunTime`, `writeTime`, `none`, `onEnd`), continuous and restarted;
  `clockTime` and `cpuTime` are refused by name.
- **The motion solve's `Final` entry.** On PIMPLE's last outer corrector OpenFOAM solves the mesh motion on the field's
  `Final` entry: `fvMatrix::solverDict()` appends `Final` to the field's name when the mesh's data says the iteration is
  final (`fvMatrix.C:1536-1541`), and `solution::solverDict` reads that entry with `subDict`, which stops the run when
  it is absent (`solution.C:474-478`). `velocityComponentLaplacian` solves `cellMotionU<c>`, `cellMotionUx` for
  component x, so a case whose last corrector moves the mesh needs `cellMotionUxFinal`, or a pattern that matches it.
  The last corrector moves the mesh under `nOuterCorrectors 1`, where the first corrector is the last, and under
  `moveMeshOuterCorrectors`. brae solves on the same entry and stops by name when it is absent. movingCone as shipped
  runs two outer correctors and moves the mesh on the first only, so it needs no `Final` entry.
- **`correctPhi`'s entries.** After a move `CorrectPhi` projects the flux by solving `pcorr`: its last non-orthogonal
  pass, the only one under `nNonOrthogonalCorrectors 0`, on the `pcorrFinal` entry, the passes before it on `pcorr`
  (`CorrectPhi.C:108-110`), and a missing entry stops OpenFOAM at the pass that looks it up. brae solves each pass to
  the same entry's `tolerance`, `relTol`, `maxIter` and `minIter`, and stops by name when it is absent. movingCone's
  `"pcorr.*"` matches both; rotatingFanInRoom's `(p|pcorr)` and `(p|pcorr)Final` differ (relTol 0.1 and 0).
- **Restarts.** A write carries what OpenFOAM's does: `meshPhi`, `Uf`, and the old cell volumes `V0` once the run
  holds old-old volumes (backward and CrankNicolson, and Euler continuing from a write that held `V0`); under backward
  `Uf_0`, and under CrankNicolson `Uf_0`, `meshPhiCN_0` and `ddtCorrDdt0(Uf)`. A restart reads them, and one whose
  start lacks the levels its scheme needs is refused by name. A solid body restarts the same way: its motion keeps no
  state of its own, so the mesh moves from the written points to `points0` (`constant/polyMesh`'s points) transformed
  at the new time.

## Turbulence

Every model the steady solver has, plus the hybrid RANS/LES set — with the transport equations marched in time:

| model | |
|---|---|
| laminar | ✓ |
| k-epsilon, realizable k-epsilon | ✓ |
| k-omega SST, k-omega SST-LM (transition) | ✓ |
| Spalart-Allmaras | ✓ |
| SA-DDES, SA-IDDES | ✓ |
| k-omega SST-DDES, k-omega SST-IDDES | ✓ |
| Smagorinsky (LES) | ✓ algebraic sub-grid `nut` |
| WALE, dynamic-k LES, RSM | ✗ |

Wall functions, model coefficients and the `turbulenceProperties` parse are shared with the steady solver, so they
behave identically.

## Boundary conditions, schemes, mesh

Shared with [`simpleFoam`](simplefoam.md): the same BC set (including `codedFixedValue` / `codedMixed`, compiled on
the device at run time), the same `fvSchemes` div / laplacian / grad parse, the same ASCII-or-binary `polyMesh`
reader and OpenFOAM writer. Anything unsupported is named at start-up.

OpenFOAM v2412 offers pimpleFoam 150 boundary-condition types; 127 are in the approved scope. Two of them, the point
conditions `exprValue` and `value`, are excluded: OpenFOAM v2412 stops on them under an fv motion solver. Of the other
125, 123 are validated against OpenFOAM v2412, `fixedMean`, `outletInlet` on p, `fixedGradient` and
`cyclicPeriodicAMI` with a translational period included. Two are partial: `cyclic` and `cyclicAMI` pass their own
rows, but a U `smoothSolver` across a non-conforming cyclicAMI has no passing comparison yet. Outside the scope,
`sixDoFRigidBodyDisplacement` and `uncoupledSixDoFRigidBodyDisplacement` are validated, and eight point-displacement
conditions run through the displacementLaplacian motion solver with no OpenFOAM comparison yet. The conditions of the
finite-area and film tutorials (`freeSurfacePressure`, `freeSurfaceVelocity`, `velocityFilmShell`) are outside the
scope. [boundary-conditions.md](../boundary-conditions.md) lists each condition with its status, its tests and its
supported variants.

## Validation

- **pitzDaily, k-omega SST, transient to steady:** velocity within **0.07%** of OpenFOAM v2412 `pimpleFoam` on the
  same case at t = 0.3 s.
- `pimple_run` / `pimple_dispatch` ctests march a kEpsilon URANS pitzDaily end to end, then restart it from
  `latestTime` and check the run resumes from the written `phi` rather than recomputing it.
- `gpu_pimple` checks the transient step reduces to the steady step in the steady limit.

A transient run is only converged when the *flow* stops changing. A small linear-solver residual early in a
slow-developing transient does not mean the solution has settled — compare successive time directories, not
residuals.

## Performance

1× H100 80GB HBM3. pitzDaily developed to a stable field, then advanced at a fixed `deltaT`. Both solvers run
the same case at the same solver tolerance, and both are fully converged:

| cells | brae | SPUMA (OpenFOAM-GPU, best config) | speedup |
|---|---|---|---|
| 4.9M | 56 s | 255 s | **4.5×** |
| 15M  | 179 s | did not finish in 40 min | — |

brae stays fully device-resident — 0 bytes moved CPU↔GPU per time step — while SPUMA's unified-memory port pays
migration on every iteration. SPUMA is shown at its fastest config for this GPU class (PCG + `aDIC` async
preconditioner; ~30% faster than its `twoStageGaussSeidel` path here). brae is on its fast path (device AMG-PCG +
FP32 V-cycle); FP64 is only ~3.5% slower, so the speedup holds either way.

The comparison is a fixed-step transient sample from the *developed* field — the honest, apples-to-apples setup.
An impulsive start at fixed `deltaT` diverges for **both** solvers (Courant blow-up) and is not a valid benchmark.

## Not supported yet

These stop the run with a message rather than producing a quietly wrong answer:

- `constant/MRFProperties` with an active zone.
- an `fvOptions` source other than vectorSemiImplicitSource, explicitPorositySource, meanVelocityForce, limitVelocity,
  actuationDiskSource, rotorDisk(Source), velocityDampingConstraint, limitTemperature, fixedTemperatureConstraint and
  scalarFixedValueConstraint, or one with a time window brae cannot honour.
- A `transportModel` other than `Newtonian`: the driver carries one constant nu.
- A `cyclicPeriodicAMI` patch: its coupling weights would not be OpenFOAM's.

Function objects other than `forces`, `forceCoeffs`, `wallShearStress` and `scalarTransport` (probes, fieldAverage,
...) are not run, and the log names each in a NOTICE [ignored]. Multi-GPU transient runs are not in this repository.

---

See [roadmap.md](../roadmap.md) for what comes next.
