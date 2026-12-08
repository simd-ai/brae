# Roadmap

## Shipping today

- [`simpleFoam`](solvers/simplefoam.md) — steady incompressible
- [`pimpleFoam`](solvers/pimplefoam.md) — transient incompressible, URANS / DES / LES
- [`rhoSimpleFoam`](solvers/rhosimplefoam.md) — steady compressible, subsonic and transonic
- [`interFoam`](solvers/interfoam.md) — two-phase VoF
- [`rhoCentralFoam`](../src/applications/solvers/rhoCentralFoam/RELEASE.md) — transient compressible, density-based
  (**experimental**)

Single GPU, single region. All six rhoSimpleFoam tutorials OpenFOAM v2412 ships run **as shipped**.

Boundary conditions: every condition the stock OpenFOAM v2412 tutorials use with these five solvers, 116 of 116 with
five deferred, is compared against OpenFOAM on each solver's default path; see
[boundary-conditions.md](boundary-conditions.md).

## Next

Ordered by value against cost, not by ambition.

1. **`pisoFoam`** — transient incompressible. `pimpleFoam` already runs the harder superset; PISO is PIMPLE with
   `nOuterCorrectors 1`.
2. **`rhoPimpleFoam`** — transient compressible. Reuses `rhoSimpleFoam`'s thermo, energy equation and turbulence
   closure on `pimpleFoam`'s time loop. No new numerics.
3. ~~**`interFoam`** — two-phase VoF.~~ Shipped in 0.4.1: see [the solver page](solvers/interfoam.md).
4. ~~**Adaptive time stepping**~~ — shipped: `pimpleFoam`, `interFoam` and `rhoCentralFoam` take `adjustTimeStep` /
   `maxCo`, restarts included.
5. **MRF in the transient solver** — `pimpleFoam` refuses an active MRF zone by name; `interFoam` runs it, and
   `simpleFoam` in part. `pimpleFoam`'s `fvOptions` are done for `actuationDiskSource`, `explicitPorositySource`,
   `limitVelocity`, `meanVelocityForce`, `rotorDisk`, `scalarFixedValueConstraint`, `vectorSemiImplicitSource` and
   `velocityDampingConstraint`; any other source is refused by name.
6. **A general functionObject framework** — in `simpleFoam` and `pimpleFoam`, `forces`, `forceCoeffs` and
   `scalarTransport` run; every other function object (probes, `fieldAverage`, sampling, surfaces, ...) is not run,
   and a start-up notice names each one. `interFoam`'s set is on its solver page.

## Open defects

- **`alphat` on `rhoSimpleFoam`'s default driver** — not written. `compressible::alphatWallFunction` is held to
  OpenFOAM through T, which its wall heat flux sets.
- **`rhoSimpleFoam`'s default driver.** A plain `brae -case` runs the earlier driver, not the OF-mirror arms the
  tutorial gate holds (`BRAE_RHOSIMPLEFOAM_MIRROR=cuda|cpu`). On angledDuctExplicitFixedCoeff (kEpsilon), converged
  tightly, it settles on another steady state: nut 2.3e-02, epsilon 6.2e-03, U 2.6e-04 from OpenFOAM, where the CUDA
  arm is within 7.4e-07. The same at every release since 2026-11-14. On aerofoilNACA0012 both drivers sit equally
  close (OpenFOAM itself stalls near 1e-05), and on the laminar rhoBox they agree. Not localised.
- **`CrankNicolson` with a coupled pair, what remains** — refused by name: a `cyclicACMI`. A static or moving mesh
  with a cyclic, rotational or translational, or with a cyclicAMI, runs (resolved below).
- **cyclicAMI patch values in the written fields** — `pimpleFoam` writes each cyclicAMI patch's evaluated value, a
  `scalarTransport` tracer's included, as OpenFOAM does; the default `simpleFoam` driver, and a `cyclicACMI` or `cyclicPeriodicAMI` patch, still write the
  input file's value there. Under CrankNicolson `ddt0(U)` and `ddtCorrDdt0(U)` are written with no value on a
  cyclicAMI patch, where OpenFOAM writes the old levels' arithmetic. Neither code reads those entries into a result.
- **A moving mesh's restart, what remains** — refused by name: a restart from a write without the scheme's levels:
  under backward, `meshPhi` and `V0`, and `U_0` and `Uf_0` together or neither; under CrankNicolson, `meshPhi`, `V0`,
  `U_0`, `meshPhiCN_0`, `ddtCorrDdt0(U)` and `ddtCorrDdt0(Uf)`. Of the solid-body motion functions `pimpleFoam` takes
  `oscillatingLinearMotion` and `rotatingMotion`; any other is refused by name.
- **`rhoCentralFoam` on a moving mesh, tight solves** — `rho_central_moving_vs_openfoam` stays in the known-red set. Its
  iteration counts part from OpenFOAM serial's at the first mesh-motion solve (`cellMotionUx`, PCG to 1e-14). Two
  operation orders are localised: the laplacian coefficient's product order, and the form of the patch `deltaCoeffs`.
  Fixing the second moves a solve in `rho_central_3d_vs_openfoam` that already sits on OpenFOAM's own one-ulp
  knife-edge, so the fix is held.
- **`pcorr`'s reference cell without a coupled pair** — `pRefCell`, where OpenFOAM's `CorrectPhi` uses cell 0. It moves
  only the level of `pcorr`, so the corrected flux differs at the solver's tolerance.
- **A turbulence field's missing `Final` entry in `pimpleFoam`** — the models solve k, epsilon, omega and nuTilda
  through `fvMatrix::solverDict()`, on the `Final` entry in PIMPLE's final iteration (`fvMatrix.C:1536-1541`), which
  under the default `turbOnFinalIterOnly` is every solve. A case without that entry stops OpenFOAM at
  `solution::solverDict`'s mandatory lookup (`solution.C:474-478`); `pimpleFoam` solves on the base entry. A key the
  entry omits already takes lduMatrix's default, as OpenFOAM's does.

### Resolved

- **`pFinal` and `UFinal` in `pimpleFoam`** — lduMatrix reads `tolerance`, `relTol`, `maxIter` and `minIter` from the
  entry it solves on, with its own defaults where the entry is silent (`lduMatrixSolver.C:193-207`), and
  `solution::solverDict` stops OpenFOAM when the entry is absent (`solution.C:474-478`). `pimpleFoam` took every key
  `pFinal` or `UFinal` omits from `p` or `U`, and solved on the base entry where OpenFOAM stops. On movingCone with `p`
  capped at `maxIter 1` and `pFinal` tight without a `maxIter`, brae was 1.9e+1 from OpenFOAM (5.2e-3 for `U`); it is
  within 2.7e-9, and refuses a missing entry by name at the solve that needs it
  (`pimple_final_entry_defaults_vs_openfoam`).
- **`pcorr`'s `Final` entry in `pimpleFoam`** — OpenFOAM's `CorrectPhi` solves its last non-orthogonal pass, the only
  one under `nNonOrthogonalCorrectors 0`, on `pcorrFinal` and the passes before it on `pcorr`
  (`CorrectPhi.C:108-110`), and stops at the pass whose entry is missing. `pimpleFoam` solved every pass on `pcorr`'s
  settings and ran on lduMatrix's defaults where OpenFOAM stops; rotatingFanInRoom as shipped solves its only pass at
  `(p|pcorr)`'s relTol 0.1 where OpenFOAM takes `(p|pcorr)Final`'s 0. On movingCone with `pcorr` at relTol 0.1 and
  `pcorrFinal` tight, brae was 3.0e-5 from OpenFOAM; it is within 1.9e-9 and refuses a missing entry by name
  (`pimple_pcorr_final_vs_openfoam`).
- **A restart file without a coupled patch's values** — `pimpleFoam` read the pair's values of `phi_0`, `Uf`, `Uf_0`,
  `meshPhi`, `meshPhiCN_0` and CrankNicolson's `ddtCorrDdt0(phi)` and `ddtCorrDdt0(Uf)` as zero when the file lacked
  them, where OpenFOAM stops: a coupled fvsPatchField reads its `value` MUST_READ (`coupledFvsPatchField.H:89`). It
  refuses such a file by name. On a static channel with a cyclic under CrankNicolson 0.9, restarted from brae's own
  write with the pair's values taken out, the zeros moved the run from OpenFOAM's restart by 2.2e-1 (`ddtCorrDdt0(phi)`)
  and 12.9 (`phi_0`); `pimple_cn_coupled_ddtcorr_vs_openfoam` holds both refusals. brae's own writes carry them. `phi`
  itself keeps its rebuild from U where its file lacks them.
- **CrankNicolson on a moving mesh with a cyclic pair** — it was refused by name; it runs as OpenFOAM's does. Its
  `ddtCorr` (`CrankNicolsonDdtScheme::fvcDdtUfCorr`) reads the face velocity's own DDt0Field, `ddtCorrDdt0(Uf)` =
  rDtCoef0*(Uf_0 - Uf_0_0) - offCentre(itself), the pair's patch values among it, dotted with the current areas. brae
  carries them on the internal faces' clock, writes them and reads them back at a restart. Each alone, against OpenFOAM
  over six steps: the pair's `ddtCorrDdt0(Uf)` held zero, p 1.8e-1 (a channel moved along its axis) and 7.6e-1 (a
  sector rotated about its axis); the pair's term omitted, 7.1e-2; read as zero at a restart, 1.8. Now within 2.5e-10
  under CrankNicolson 0.9 and 1, on those and on the sector moved across its axis, restarts included.
- **A scalar's gradient across a rotational cyclicAMI, and a tracer's write** — the non-orthogonal correction took a
  scalar's neighbour gradient unturned across a rotational cyclicAMI, as it did across a rotational cyclic (below),
  where OpenFOAM interpolates it from the other side and then turns it (`cyclicAMIFvPatchField::patchNeighbourField`).
  A `scalarTransport` tracer was written at 12 digits, where OpenFOAM writes at the case's `writePrecision`, and with
  no value on a cyclicAMI patch, where OpenFOAM writes the evaluated one. On a 30° sector graded around its axis, six
  steps, each alone: p 2.1e-1 from OpenFOAM with every scalar gradient unturned, the tracer 1.4e-4 with its own
  unturned, and its file at 12 digits against 17 with nothing on the sides. Now every entry of U, p, phi and the
  tracer is within 9.4e-13, on that sector and on its cyclic twin. `rhoSimpleFoam`'s OF-mirror arms still write
  their tracer at 12 digits.
- **A moving mesh with a cyclic pair** — Euler and backward run across a translational or rotational cyclic on a
  moving mesh, as OpenFOAM does; backward there was refused by name. Four things differed on a pair: a move kept the
  pair's starting areas, weights, deltas and transform, where `cyclicPolyPatch::movePoints` recomputes them (the
  transform about the fixed `rotationCentre`, so a rotational pair moved across its axis takes another one); `Uf`
  interpolated a rotational pair's velocity component by component, where OpenFOAM turns the neighbour's; `pEqn`
  adjusted the absolute flux where OpenFOAM adjusts the relative one (`pEqn.H`), which stopped a sector moved across
  its axis by name; and the non-orthogonal correction took a scalar's neighbour gradient unturned across a rotational
  pair, wherever the pair's correction vectors are not zero, a static mesh's included. Each alone, on a sector rotated
  about its axis or moved across it: p 9.7 from OpenFOAM after two steps (`Uf` unturned), 3.5e-2 (the start's
  geometry), 1.9e-4 (the gradient unturned), and the stop. Now every entry of U, p, phi, Uf and meshPhi is within
  6.5e-11 over six steps, restarts included. CrankNicolson there: the entry above.
- **Non-orthogonal meshes, compressible** — the entry no longer held. `rhoSimpleFoam` is held to OpenFOAM on
  non-orthogonal meshes by its tutorial gate, both arms, iterations 1 to 3: aerofoilNACA0012 (30.2° at most) within
  1e-11 and angledDuctExplicitFixedCoeff (44.5°) within 1e-9, each with `corrected` schemes. On a box sheared 16°
  with `corrected` schemes U, p, T and rho are within 3e-11 of OpenFOAM over three iterations, where OpenFOAM's own
  `orthogonal` and `corrected` runs part by 1.7e-4.
- **`DEShybrid` on a mesh whose cells change shape** — the momentum equation reads the width the last turbulence
  correction computed, as OpenFOAM's does, for every width: `cubeRootVol` with deltaCoeff 1 on a 3-D mesh, which brae
  takes from the volumes, and IDDES's `hmax` and `delta` were read as moved. On a 3-D movingCone U, p, phi and nut were
  3.7e-5 to 3.8e-4 from OpenFOAM after six steps; now within 2.4e-9.
- **`DEShybrid`'s blend, and linearUpwind across a cyclicAMI** — `DEShybrid` puts its linear share in the matrix and
  its factor times linearUpwind's correction in the source, across coupled pairs too, as OpenFOAM assembles it; brae
  assembled an upwind matrix and carried the whole blend explicitly. linearUpwind's correction across a non-matching
  cyclicAMI takes the neighbour's interpolated delta against its interpolated gradient, where brae interpolated their
  products. On movingCone and on a cyclic and a cyclicAMI channel U, p, phi and nut were 7.3e-3 to 4.4e-1 from OpenFOAM
  after six steps; now within 1.9e-9. On movingCone moving, with a width held as a field, 1.7e-9: the momentum
  equation reads the last turbulence correction's width, as OpenFOAM's.
- **Velocity wall functions where a wall moves** — `nutUSpaldingWallFunction`, `nutUWallFunction` and
  `nutUBlendedWallFunction` take the wall cell's velocity less the wall's (the blended one its tangential part), and on
  a moving mesh the moved mesh's wall distance, as OpenFOAM does; `pimpleFoam` makes nut's patch values before the time
  loop, as `turbulence->validate()` does. A moving lid was seen as a wall at rest, and the blended law took the normal
  part too: on the cavity nut was up to 26 from OpenFOAM after six steps, and on movingCone's moving wall 11.5; now
  within 9.3e-9.
- **The LES width and vanDriest's wall distance on a moving mesh** — `pimpleFoam` recomputes vanDriest's wall
  distance, nearest wall and geometric width at every motion, and an LES width it holds as a field (`cubeRootVol` with a
  deltaCoeff other than 1 or on a 2-D mesh, `maxDeltaxyz`) at the next turbulence correction, as OpenFOAM does. They were
  computed once: on movingCone nut was 1.0e-2 (vanDriest) and 8.5e-3 (`cubeRootVol`) from OpenFOAM after six steps;
  now within 2.1e-9.
- **A solid body's restart** — `pimpleFoam` restarts a solid body's motion under Euler, backward and CrankNicolson,
  from the same writes as a `velocityComponentLaplacian` mesh. The motion keeps no state of its own: the mesh moves from
  the written points to `constant/polyMesh`'s, transformed at the new time, as OpenFOAM's `solidBodyMotionSolver` does.
  It was refused by name under every scheme. On movingCone moved whole, restarts both ways are within 1.3e-9 of
  OpenFOAM's own restart; on mixerVesselAMI2D's rotor, under Euler and backward, within 2.3e-5, as its continuous run is.
- **`ddtCorr` across a rotational cyclic** — under Euler and backward `pimpleFoam` builds the pair's flux of the old
  velocity with the neighbour's vector turned by the pair's rotation, as OpenFOAM interpolates it. It took the vector
  unturned: on a 30° sector with a swirl, U, p and phi were 37 (Euler) and 56 (backward) from OpenFOAM after six
  steps, and continuity was lost across the pair; now within 7.0e-13. Under CrankNicolson, which was refused by name
  there, the flux of `ddtCorrDdt0(U)` takes the same turn: at off-centring 0.9 and 1, continuous and restarted both
  ways, within 8.6e-13 of OpenFOAM (8.3 with that vector unturned).
- **Mesh update controls** — every `updateControl` OpenFOAM executes moves a `pimpleFoam` mesh as OpenFOAM's
  `timeControl` does, continuous and restarted: `always`, `timeStep` (also when the control is absent), `runTime`,
  `adjustableRunTime`, `writeTime`/`outputTime`, `none` and `onEnd` (#164, #167). Under `moveMeshOuterCorrectors`, a
  later corrector of a step that moved keeps that step's mesh flux and runs `correctPhi` again. `clockTime` and
  `cpuTime` are refused by name.
- **`ddtCorr` on a moving mesh** — it reads U's old stored patch values, and a wedge starts from the rotated cell, as
  in OpenFOAM (#166). On movingCone every moving-mesh arm is within 2.2e-9 of OpenFOAM.
- **backward's old-old patch values** — `ddtCorr` reads both old levels' stored patch values, and a restart takes `U_0`'s
  wedge, symmetry and zeroGradient values as OpenFOAM's constructors leave them (#170). On a static wedge mesh every arm,
  restarts both ways and an adjustable time step included, is within 1.6e-9 of OpenFOAM, where #166 had left it 1.0e+1
  off.
- **`backward` on a moving mesh** — on a `velocityComponentLaplacian` mesh `pimpleFoam` runs backward's moving-mesh
  forms (#174): the old-old volumes, the scheme's own mesh flux, a later outer corrector's move, and the restart levels
  (`meshPhi`, `V0`, `Uf_0`). Continuous runs, motion at intervals, an adjustable time step and restarts both ways, from
  the first write and later ones, are within 2e-8 of OpenFOAM (2.6e-2 before). Under backward `U_0` and the turbulence
  fields' `_0` are written from the run's second step, as OpenFOAM writes them; written from the first, they made
  OpenFOAM's restart from that write take two old levels where its own takes one. Two defects that Euler shared are
  fixed with it: after a later outer corrector's move `ddtCorr` read the first move's face areas, and the motion solve
  ignored the case's `Final` entry on PIMPLE's last corrector.
- **`CrankNicolson` on a moving mesh** — on a `velocityComponentLaplacian` mesh `pimpleFoam` runs CrankNicolson's
  moving-mesh forms (#175): its `ddt0` weighted by the old and old-old volumes, the scheme's own mesh flux
  (`meshPhiCN_0`), `ddtCorr` on the face velocity (`ddtCorrDdt0(Uf)`), and the restart levels. A step that does not
  move the mesh starts the mesh flux's old level as OpenFOAM does. At off-centring 0.9 and 1, continuous runs, motion
  at intervals, later outer correctors' moves and restarts both ways, from the first write and later ones, are within
  1.4e-9 of OpenFOAM (8.8 before); an adjustable time step within 6.2e-9 at 0.9 and 3.1e-8 at 1 (the pressure alone,
  which OpenFOAM's own run moves by 1.7e-8 with another pressure solver).
- **`CrankNicolson` on a static wedge mesh** — `ddtCorr` reads both old levels' stored patch values, and a restart
  evaluates `ddtCorrDdt0(U)`'s wedge and symmetry values as OpenFOAM's constructors do (#175). On a static movingCone
  every arm is within 1.3e-8 of OpenFOAM, restarts against OpenFOAM's own restart (4.3e-4 before). Under CrankNicolson
  `U_0` and the turbulence fields' `_0` are written from the first step, as OpenFOAM writes them.
- **`CrankNicolson` across coupled pairs** — `pimpleFoam` applies CrankNicolson's `ddtCorr` on every face of a static
  mesh with a cyclic or cyclicAMI pair, but a plain cyclicAMI's, where OpenFOAM zeroes the coefficient
  (`ddtScheme.C:174-185`). It used to omit the correction on every face of such a mesh, under a notice. The pair's
  values of `ddtCorrDdt0(phi)` and `phi_0` are written and read as OpenFOAM writes them. On built 2-D channels,
  continuous at off-centring 0.9 and 1, under an adjustable time step and restarted both ways, every entry is within
  2.2e-10 of OpenFOAM (15.9 before).
- **`backward` and `CrankNicolson` under a solid body's motion** — `pimpleFoam` runs them, with the moving-mesh forms
  gated on a laplacian-moved mesh; they were refused by name until a gate held them. movingCone moved whole under
  `oscillatingLinearMotion`, continuous and under an adjustable time step, is within 7.2e-10 of OpenFOAM under
  backward and 3.3e-9 under CrankNicolson 0.9 and 1. mixerVesselAMI2D's rotor under backward is within 2.3e-5, as
  under Euler (the cyclicAMI's weights). Under CrankNicolson the rotor runs too: OpenFOAM zeroes the correction on
  every cyclicAMI patch, moving or not, and brae refused it by name. At off-centring 0.9 and 1 it is within 2.5e-5 of
  OpenFOAM, as under Euler; with the cyclicAMI's term applied it would be 1.8 to 2.5 off.
- **Euler restart from a write that holds `V0`** — once a run holds old-old volumes (a restart from a backward or
  CrankNicolson write), OpenFOAM writes `V0` at every write under Euler too, and a step that does not move the mesh reads
  it. brae wrote `V0` under backward and CrankNicolson only, so a restart from its Euler write took the current volumes:
  on movingCone with motion at intervals, 8.4e-3 from OpenFOAM's restart. Every arm, restarts both ways and an
  adjustable time step included, is now within 5.1e-10 of OpenFOAM.
- **`mean_velocity_force`** — resolved through PR #124, a test-only change: its checks were rebuilt for the pressure
  relaxation the PIMPLE corrector now applies. It passes in the release gate.
- **`uniform_function1`** — a `uniformValue` given as an `expression` is evaluated; a Function1 brae cannot
  evaluate (`table`, for one) is refused by name instead of being frozen at a stale `value`.
- **`pimple_loop_contract`** — `residualControl` ends the outer loop as OpenFOAM's does: the INITIAL residuals of
  each field's first and last solve of the step, every p solve recorded (each corrector, each non-orthogonal pass),
  `tolerance` from the second outer corrector and `relTol` from the third, a `U` entry untested under
  `momentumPredictor no` (`pimpleControl.C:61-126`). brae tested final residuals: on pitzDaily over 20 steps it ended
  11 steps on another outer count than OpenFOAM's with `relTol` alone, 20 with `momentumPredictor no`, 10 with two
  correctors and a non-orthogonal pass, and refused a pattern entry; now OpenFOAM's count in every step of every arm
  (`pimple_residual_control_vs_openfoam`). Turbulence entries are never tested, as in OpenFOAM under
  `turbOnFinalIterOnly`; another field, a turbulence entry with `turbOnFinalIterOnly off`, and a pattern or `pcorr`
  on a moving mesh are refused by name. An `fvSolution` edited during a run is not re-read.
- **`eval_scoped`** — `${/name}` and other single-level scoped references are expanded; a deeper scope
  (`${../x}`, `${a/b/c}`) is still refused.
- **`phi_0` on a moving mesh** — pimpleFoam never asks for `phi`'s old level there (`ddtCorr` takes the face-velocity
  form), so OpenFOAM writes `phi_0` only when its start held one, and then at every write as the flux the previous step
  left. brae wrote it under backward from the face velocity (3.8e-1 off) and under Euler not at all. On movingCone under
  Euler, backward and CrankNicolson it now writes what OpenFOAM writes, within 3.4e-10. It moves no field.
- **`linear_solver_setup`** — the reader takes every control from the algorithm's own dictionary (`SIMPLE` or
  `PIMPLE`), asserted with a negative control.

## Not scheduled

- **Multi-GPU.** The distributed solvers moved to `legacy/` and are out of scope (`legacy/README.md`).
  `brae ... -parallel` refuses at start-up. Single-device residency is what removes the domain-decomposition
  approximation OpenFOAM pays in parallel.
- **Overset** (`overRhoSimpleFoam`, `overPimpleDyMFoam`, `overInterDyMFoam`). Belongs on its own branch — it is not
  a boundary condition, it changes the matrix itself:
  - `cellCellStencil` — donor/acceptor search across disconnected meshes, in four flavours. Geometric search across
    mesh regions is the hard part on a GPU.
  - `fvMeshPrimitiveLduAddressing` — an acceptor's equation is *replaced* by an interpolation from its donors, so the
    sparsity pattern changes. brae's device matrix has fixed LDU addressing built from the mesh.
  - `oversetAdjustPhi` / `oversetPatchPhiErr` — global flux conservation across the overlap.
  - Hole cutting and cell classification.

  Scale is comparable to or larger than a whole solver port, and its value is in *moving* bodies, which is transient.
  Refused by name since the `overset_refused` gate: `overset` was briefly treated as a constraint patch type, so brae
  synthesised a default entry and an overset case **ran, converging to a wrong answer**.

## Accuracy

- **Operator level** — same state, one iteration: **1e-10 to 1e-13** against OpenFOAM on the rhoSimpleFoam
  tutorials. See the [solver pages](solvers/) for the per-case table.
- **End to end** — both codes running their own iteration from the same start: under 1% on the fields, ~8e-03 on p
  at iteration 100 for squareBend. Differences compound through the nonlinear iteration; this is two nearby
  trajectories to the same fixed point, not a discretisation error.
- **Run to run** — `rhoSimpleFoam` is byte-identical (deterministic reductions, gated by `rho_run_to_run_identity`).
  A `pimpleFoam` case that needs a pressure reference is not: with the pressure preconditioner's default
  single-precision hierarchy two runs differ by up to 1.4e-08 in U (6e-15 with it in double, `BRAE_AMG_FP32=0`).
- **Near-wall (low y+)** — near-wall turbulence quantities can differ ~10–15% on flat plates; bulk fields and forces
  still track OpenFOAM.
- **Extreme aspect ratio (AR ≳ 1000)** — the steady solve can settle differently on sliver cells; use the same
  under-relaxation as OpenFOAM.
- On hard steady cases (bluff-body aero), brae plateaus its residual exactly as OpenFOAM does.
- **A limiter's tie on a uniform start** — a field that starts uniform under `limitedLinear` (nuTilda, k or omega
  from rest) gives the limiter a tie that rounding decides, and the first steps can part from OpenFOAM's in that field
  and grow: on movingCone under SpalartAllmaras nuTilda was 4.0e-3 from OpenFOAM after six steps, 2.9e-12 under
  `upwind` and 3.4e-12 from a start that is not uniform.
- **A tie for the nearest wall** — a cell equidistant to the last bit from two wall faces takes vanDriest's `ystar`
  from either, as the rounding of the mesh's points falls. On mixerVesselAMI2D's rotor, whose rotated points are
  within one ulp of OpenFOAM's, that is one cell a step, with nut up to 60 % off there; every other cell agrees.

**Brae never guesses.** If a model, boundary condition or scheme is not supported it stops at start-up naming
exactly what it found, so you never get a silently wrong result. The exceptions are deliberate and announced in a
notice at start-up: the pressure equation's linear solver (brae's AMG-preconditioned PCG in place of the case's
GAMG or PCG), Gauss-Seidel smoothers swept in colour order where the solver pages say so, `CrankNicolson`'s
`ddtCorr` across coupled pairs (above), and function objects that are not run.
