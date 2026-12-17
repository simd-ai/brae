"""The jump conditions of unit U03 (Phase 2): the cyclic baffles whose pressure (or velocity) jumps across them, and the
baffles that open. rows.py reads TYPES here (unit_types); uniformJump and porousBafflePressure are rows_baffles.py's.

THE BAFFLE. As rows_baffles.py cuts it: createBaffles -overwrite with a searchableSurface plate at x = 1.001, so the 16
faces at x = 1 become the cyclic pair `baffle_master` / `baffle_slave` (master the owner, the lower patch index). The
condition is the patch field of its field there (patchFields), every other field the plain cyclic createBaffles gives it.
The AMI jumps sit on the cyclicAMI cut of rows_coupled.py instead (the channel cut at x = 1 into blocks of 16 and 12
cells across, `ami_a` the owner): the AMI weights carry the neighbour, and the jump is added after them
(jumpCyclicAMIFvPatchField.C:96-133).

A jump patch's `value` is the fixture's own pressure level: OpenFOAM reads it (readValueEntry) and builds the thermo on
it, so `value uniform 0` on a pressure in Pa made rho zero on the baffle at the start, and porousBafflePressure's
Un = phi/(magSf rho) infinite (rhoSimpleFoam's jump reached -1e300 by step 20, measured).

THE WRONG FORM of every jump is the same baffle with no jump on that field (a plain cyclic, or cyclicAMI), the form a
port that ignored the condition would run (the user's decision D5, 2026-12-14). The opening baffles' wrong form is the
wall left a plain wall (noSlip), the areas never rescaled.
"""
import fixtures
import rows
import rows_coupled


def p_level(fx, base):
    """the pressure field's internal value, the level a jump patch's `value` starts at"""
    return base[rows.pressure(fx)]['internal']


def t_jump(base):
    """rhoCentralFoam's jump, on T: 5 % of the fixture's temperature. rhoCentralFoam builds p from rho/psi
    (rhoCentralFoam.C:117-118) and never interpolates it, so a jump on p cannot reach its fluxes (OpenFOAM's right and wrong
    forms were identical, premise 0). A jump on T does: heBoundaryTypes gives e an energyJump on a fixedJump T patch
    (basicThermo.C:222-224, uniformJump included, being a fixedJump), and e is interpolated across the pair
    (rhoCentralFoam.C:111-112)"""
    return 0.05 * float(base['T']['internal'].split()[-1])


def t_fan(fx, base):
    """rhoCentralFoam's fan, on T (t_jump says why): its curve of the face's normal velocity, max(phi_p, 0) divided by
    rho's patch value under the mass flux and by magSf (fanFvPatchFields.C:52-90), a drop of twice t_jump at rest and
    of t_jump at the inlet's speed, so its slope acts on every face the walls slow. The jump is zero until the first
    update (fanFvPatchField.C:74-127 reads no `jump`) and is formed again at each energyJump update (energyJumpFvPatch
    ScalarField.C:95-130: Tbp.evaluate())

    Measured on local OpenFOAM v2412 at step 200: the right and wrong forms 2.979e-02 apart (p internal), the jump
    -24.6 K on the faces at the walls and -14.6 K mid-channel. OpenFOAM against itself: the inlet U moved by 1e-12
    1.291e-12, by 1e-15 2.005e-13; the internal T moved by 1e-12 5.103e-13; the curve's slope moved by 1e-12 4.684e-14.
    Nearby settings: the slope moved by 1 % 4.639e-04, the curve flat at its inlet-speed value (-15 K, what a jump
    frozen at its first update reads) 9.461e-03. OpenFOAM restarted at step 100 against its continuous run 2.768e-04:
    e's energyJump starts at zero again at construction (the fixedJump (p, iF) constructor)"""
    tj = t_jump(base)
    return 'type fan; patchType cyclic; jumpTable polynomial 2((%r 0) (%r 1)); value %s;' % (
        -2 * tj, tj / rows.u_speed(fx), base['T']['internal'])


def t_fan_modes(fx, base):
    """rhoCentralFoam's fan in its other two modes (fanFvPatchFields.C:93-116), each an arm whose wrong form is the
    default mode velocity on the same curve (t_fan's): uniformVelocity, the curve at the patch's area-weighted mean of
    the face velocities, the same jump on every face; volumeFlowRate, the curve at the patch's flow rate gSum(max(phi_p,
    0)/rho_p) in m3/s (about 15 at the inlet's speed on the 0.025 m2 baffle, so a near-flat -1.97 t_jump). The fourth,
    nonDimensional (rpm, dm), is t_fan_nondim's arms (unit VFUT)

    Measured on local OpenFOAM v2412 at step 200, each mode against the default on the same curve: uniformVelocity
    8.437e-03, volumeFlowRate 4.630e-02 (T at baffle_slave). OpenFOAM against itself with the inlet U moved by 1e-12:
    1.293e-12 and 1.284e-12. Nearby, the curve's slope moved by 1 %: 2.653e-04 and 6.813e-06 (the flow-rate curve is
    near flat at the patch's 15 m3/s)"""
    fan = t_fan(fx, base)
    return [baffle_arm(fx, 'T', fan.replace('type fan;', 'type fan; mode %s;' % m), fan, name='T_baffle_' + m)
            for m in ('uniformVelocity', 'volumeFlowRate')] + t_fan_nondim(fx, base)


def t_fan_nondim(fx, base):
    """rhoCentralFoam's fan in mode nonDimensional (fanFvPatchFields.C:119-147), as rows_vtp.b_fan_nondim's arms on the
    other solvers: the curve read at 120 sum(Q)/(pi^3 dm^3 rpm) and its value made pdNonDim pi^4 (dm rpm)^2/1800, the
    curve t_fan's line in the patch's flow rate (-2 t_jump + Q t_jump/(u H D), -15 K at the inlet's 15 m3/s) given in
    rows_vtp's units (ND_RATE, ND_RISE). Arms _nonDimensional (`mode nonDimensional`) and _nonDimensional_compat (the
    older switch `nonDimensional yes`, fanFvPatchField.C:93-100): wrong, the same curve under mode volumeFlowRate, read
    unscaled. Arm _nonDimensional_rpmTable: rpm a table of time, ND_RPM at the start and 1.1 ND_RPM at the end, which
    rpm_->value(timeOutputValue()) reads at every update (:125-126), so the restart and the step's time are witnessed;
    wrong, rpm constant at ND_RPM. Arm _both_switches: `nonDimensional yes; uniformJump yes`, which the constructor ends
    in uniformVelocity (:93-106); and arm _uniformJump: `mode velocity; uniformJump yes`, the same (the writer once
    wrote it back as mode velocity); wrong, each t_fan's line under mode velocity

    MEASURED at step 200, premise on local CPU OpenFOAM v2412 (Arrhenius' the same), gate and restart on one GH200 (job
    6838864): _nonDimensional and _compat 5.246e-02 (T baffle) / 8.2e-14 / 8.3e-14; _both_switches and _uniformJump
    8.437e-03 / 8.6e-14 / 8.6e-14; _rpmTable 1.570e-02 / 9.4e-14 / 9.4e-14 (job 6840068; in 6838864 brae had stopped on
    the coefficient form createBaffles writes the table in, `rpm table; rpmCoeffs { values ...; }`, Table.C:103-124,
    which foam_field_reader.cuh now reads). OpenFOAM against itself with rpm moved by 1e-12: 1.6e-13 (_nonDimensional)
    and 4.1e-14 (_rpmTable). A nearby setting, _nonDimensional with dm 1 % larger: 5.496e-02. Fail-proofs:
    BRAE_CONTROL_FAN_NONDIMENSIONAL_UNSCALED=1 (job 6840070) GATE red 5.246e-02 on _nonDimensional and _compat and
    6.834e-02 on _rpmTable, RESTART red too; BRAE_CONTROL_FAN_MODE_VELOCITY=1 (job 6838872) GATE red 8.437e-03 on
    _both_switches and _uniformJump"""
    import rows_vtp
    tj = t_jump(base)
    area = fixtures.H * fixtures.D
    c0 = -2 * tj
    c1 = tj / rows.u_speed(fx) / area
    nd_table = 'jumpTable polynomial 2((%r 0) (%r 1));' % (c0 / rows_vtp.ND_RISE,
                                                           c1 / (rows_vtp.ND_RATE * rows_vtp.ND_RISE))
    level = base['T']['internal']
    nd = 'type fan; patchType cyclic; mode nonDimensional; %s%s value %s;' % (rows_vtp.ND_KEYS, nd_table, level)
    compat = 'type fan; patchType cyclic; nonDimensional yes; %s%s value %s;' % (rows_vtp.ND_KEYS, nd_table, level)
    rate = 'type fan; patchType cyclic; mode volumeFlowRate; %s value %s;' % (nd_table, level)
    rpm_table = 'rpm table ((0 %r) (%r %r)); dm %r; ' % (rows_vtp.ND_RPM, t_end(fx), 1.1 * rows_vtp.ND_RPM,
                                                        rows_vtp.ND_DM)
    timed = 'type fan; patchType cyclic; mode nonDimensional; %s%s value %s;' % (rpm_table, nd_table, level)
    fan = t_fan(fx, base)
    both = fan.replace('type fan;', 'type fan; nonDimensional yes; uniformJump yes; ' + rows_vtp.ND_KEYS.strip())
    uniform = fan.replace('type fan;', 'type fan; mode velocity; uniformJump yes;')
    return [baffle_arm(fx, 'T', nd, rate, 'T_baffle_nonDimensional'),
            baffle_arm(fx, 'T', compat, rate, 'T_baffle_nonDimensional_compat'),
            baffle_arm(fx, 'T', timed, nd, 'T_baffle_nonDimensional_rpmTable'),
            baffle_arm(fx, 'T', both, fan, 'T_baffle_both_switches'),
            baffle_arm(fx, 'T', uniform, fan, 'T_baffle_uniformJump')]


def head(fx):
    """the inlet's dynamic head in the units of the fixture's pressure field: kinematic in the incompressible solvers,
    Pa in the others (water's density in interFoam's p_rgh)"""
    u = rows.u_speed(fx)
    rho = {'incompressible': 1.0, 'twoPhase': 1000.0}.get(fx['fluid'], 1.16)
    return 0.5 * rho * u * u


def baffles_dict(entries):
    """createBaffles' dictionary (rows_baffles.baffles_dict) with several fields' patchFields: entries {field: text}"""
    body = '\n'.join('                %s { %s }' % (f, e) for f, e in sorted(entries.items()))
    return fixtures.header('dictionary', 'createBafflesDict') + """
internalFacesOnly true;

baffles
{
    baffle
    {
        type        searchableSurface;
        surface     plate;
        origin      (1.001 -1 -1);
        span        (0 3 3);

        patchPairs
        {
            type            cyclic;

            patchFields
            {
%s
            }
        }
    }
}
""" % body


def baffle_arm(fx, field, right, wrong, name=None):
    """the arm: `right` (the condition's entry) on `field` across the baffle, `wrong` in its place in the wrong form"""
    a = rows.arm(name or (field + '_baffle'), field, 'baffle_master', [], [])
    a['system'] = {'createBafflesDict': baffles_dict({field: right})}
    a['wrong_system'] = {'createBafflesDict': baffles_dict({field: wrong})}
    return a


BAFFLES = {'mesh_utils': ['createBaffles -overwrite']}


def b_fixed_jump(fx, base):
    """a fixed pressure jump across the baffle, read once on the owner side (fixedJumpFvPatchField.C:67-100: `jump`
    MUST_READ) and held: 20 % of the inlet's dynamic head, a drop in the flow's direction. Wrong: the baffle with no
    jump"""
    if fx['app'] == 'rhoCentralFoam':
        jump = 'type fixedJump; patchType cyclic; jump uniform %r; value %s;' % (-t_jump(base), base['T']['internal'])
        return [baffle_arm(fx, 'T', jump, 'type cyclic;')], dict(BAFFLES)
    pf = rows.pressure(fx)
    jump = 'type fixedJump; patchType cyclic; jump uniform %r; value %s;' % (-0.2 * head(fx), p_level(fx, base))
    return [baffle_arm(fx, pf, jump, 'type cyclic;')], dict(BAFFLES)


def b_fan(fx, base):
    """a fan across the baffle: its pressure rise read off the curve of the face's normal velocity at every pressure
    assembly (fanFvPatchFields.C:45-161, mode velocity; a mass flux divided by the patch's rho), from zero until the
    first (fanFvPatchField.C:74-127 reads no `jump`). The curve falls with the flow, 40 % of the dynamic head at rest and
    20 % at the inlet's speed, so its slope acts. Wrong: the baffle with no jump

    interFoam's slope is a tenth of that: its baffle passes air, whose face velocity answers a jump a thousand times
    faster than the water the head is reckoned in, and the jump is lagged a corrector, so the full slope fed back
    unstably. Measured on OpenFOAM alone, PCG against GAMG at the same 1e-12: U moved 2.6e-04 by step 20 at the full
    slope (brae was 1.4e-04 from OpenFOAM), 5.4e-10 at a tenth"""
    if fx['app'] == 'rhoCentralFoam':
        return [baffle_arm(fx, 'T', t_fan(fx, base), 'type cyclic;')] + t_fan_modes(fx, base), dict(BAFFLES)
    pf = rows.pressure(fx)
    dp = 0.2 * head(fx)
    u = rows.u_speed(fx)
    slope = -dp / u
    if fx['fluid'] == 'twoPhase':
        slope = 0.1 * slope
    jump = 'type fan; patchType cyclic; jumpTable polynomial 2((%r 0) (%r 1)); value %s;' % (
        2 * dp, slope, p_level(fx, base))
    return [baffle_arm(fx, pf, jump, 'type cyclic;')], dict(BAFFLES)


def ami_arm(fx, base, right, field=None):
    """the cyclicAMI cut of rows_coupled.py, every field cyclicAMI on it but the pressure, which takes `right` on the
    owner `ami_a` (with its jump) and on `ami_b`; the wrong form a plain cyclicAMI there too"""
    # `field`: the jump's field where it is not the pressure (rhoCentralFoam's T, t_jump says why)
    pf = field or rows.pressure(fx)
    e = rows_coupled.values(base, 'ami_a', 'cyclicAMI') + rows_coupled.values(base, 'ami_b', 'cyclicAMI')
    e = [x for x in e if x[0] != pf]
    level = base[pf]['internal']
    owner, other = right
    e += [(pf, 'ami_a', owner + ' value %s;' % level), (pf, 'ami_b', other + ' value %s;' % level)]
    if fx['fluid'] == 'twoPhase':
        # interFoam's outlet U a zeroGradient, not the fixture's inletOutlet: on this cut an outlet face carries a
        # round-off zero flux at the first step (-5.4e-20 in OpenFOAM, 0 in brae) and inletOutlet switches on its sign,
        # so OpenFOAM against itself with the jump moved by 1e-12 read 1.067e-02 (phi outlet) at 0.1 and 5.308e-03 at
        # 0.2; with the outlet a zeroGradient 1.018e-12 and 9.108e-13, its right and wrong forms 1.280e+00 and
        # 1.227e+00 apart
        e += [('U', 'outlet', 'type zeroGradient;')]
    w = [(pf, side, 'type cyclicAMI; value %s;' % level) for side in ('ami_a', 'ami_b')]
    a = rows.arm(pf + '_ami', pf, 'ami_a', e, w)
    if fx['fluid'] == 'twoPhase':
        # ...and the fluid at rest at the start, as interFoam/cyclicAMI's arm (rows_coupled.py). Moving at the inlet's
        # (0.2 0 0) with that outlet, the start's flux is already divergence-free, so CorrectPhi leaves the top's flux a
        # round-off zero, and the top's inletOutlet alpha and pressureInletOutletVelocity switch on its sign: OpenFOAM
        # against itself with the inlet velocity moved by 1e-12 read 7.617e-01 (U internal) after the FIRST step, the
        # plain cyclicAMI form as well, and brae against OpenFOAM the same 7.6e-01 on both forms. At rest the excess
        # inflow leaves through the top at the start: OpenFOAM against itself 6.9e-13 with the inlet velocity moved by
        # 1e-12, 8.1e-13 with the jump moved by 1e-12 (fixedJumpAMI, step 20), the right and wrong forms 7.958e-01
        # apart (8.210e-01 uniformJumpAMI)
        a['internal'] = {'U': 'uniform (0 0 0)'}
    a['system'] = {'blockMeshDict': rows_coupled.ami_cut_mesh(True)}
    a['wrong_system'] = {'blockMeshDict': rows_coupled.ami_cut_mesh(True)}
    return a


def b_fixed_jump_ami(fx, base):
    """a fixed pressure jump across the cyclicAMI cut, 20 % of the dynamic head: the owner's `jump` read
    (fixedJumpAMIFvPatchField.C:57-78), the neighbour's the owner's interpolated (:106-134), subtracted after the AMI's
    interpolation (jumpCyclicAMIFvPatchField.C:96-133). Wrong: the cut a plain cyclicAMI"""
    if fx['app'] == 'rhoCentralFoam':
        # on T, as b_fixed_jump's arm: a jump on p never reaches rhoCentralFoam's fluxes (t_jump); heBoundaryTypes gives e
        # an energyJumpAMI on a fixedJumpAMI T patch (basicThermo.C:226-229)
        j = -t_jump(base)
        right = ('type fixedJumpAMI; patchType cyclicAMI; jump uniform %r;' % j,
                 'type fixedJumpAMI; patchType cyclicAMI;')
        return [ami_arm(fx, base, right, 'T')]
    j = -0.2 * head(fx)
    right = ('type fixedJumpAMI; patchType cyclicAMI; jump uniform %r;' % j, 'type fixedJumpAMI; patchType cyclicAMI;')
    return [ami_arm(fx, base, right)]


def t_end(fx):
    """the fixture's end time: 20 steps (200 supersonic) of its deltaT, or of 1 in a steady solver"""
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    return steps * (fixtures.time_step(fx) if fx['transient'] else 1)


def b_uniform_jump_ami(fx, base):
    """the AMI cut's jump as a Function1 of time (uniformJumpAMIFvPatchField.C:107-121), zero until the first update
    (its constructor starts fixedJumpAMI's jump at zero, :59-79): a ramp from 0 at the start to 40 % of the dynamic
    head at the end, so the restart reads the time. Wrong: the cut a plain cyclicAMI"""
    if fx['app'] == 'rhoCentralFoam':
        # on T, the same ramp to twice the fixed jump at the end, as rows_baffles.b_uniform_jump's arm
        j = -2 * t_jump(base)
        right = ('type uniformJumpAMI; patchType cyclicAMI; jumpTable table ((0 0) (%r %r));' % (t_end(fx), j),
                 'type uniformJumpAMI; patchType cyclicAMI;')
        return [ami_arm(fx, base, right, 'T')]
    j = -0.4 * head(fx)
    right = ('type uniformJumpAMI; patchType cyclicAMI; jumpTable table ((0 0) (%r %r));' % (t_end(fx), j),
             'type uniformJumpAMI; patchType cyclicAMI;')
    return [ami_arm(fx, base, right)]


def b_swirl_fan(fx, base):
    """a fan's swirl on the velocity across the baffle: the tangential velocity |p_owner - p_slave|/(fanEff rEff omega)
    about the baffle's mean normal (swirlFanVelocityFvPatchField.C:37-119), a jump of U, from the pressure jump of a fan
    on p across the same baffle (a constant curve, 20 % of the dynamic head). Wrong: U a plain cyclic, the fan on p
    kept. rhoSimpleFoam under SIMPLEC with p unrelaxed"""
    if fx['app'] == 'rhoCentralFoam':
        return swirl_fan_rcf()
    pf = rows.pressure(fx)
    fan = 'type fan; patchType cyclic; jumpTable constant %r; value %s;' % (0.2 * head(fx), p_level(fx, base))
    # the swirl's speed: deltaP/(rEff omega) with deltaP the fan's (in Pa divided by rho under a mass flux), a fifth of
    # the inlet's speed at rEff 0.1 m
    rpm = 0.2 * head(fx) / (0.2 * rows.u_speed(fx) * 0.1) * 60 / (2 * 3.141592653589793)
    if fx['fluid'] in ('compressible', 'supersonic'):
        rpm /= 1.16
    # the swirl reads the pressure named by `p` (swirlFanVelocityFvPatchField.C:45, :51), "p" by default; interFoam's
    # fan is on p_rgh, and its p crosses the baffle as a plain cyclic, so a default `p` reads a deltaP of zero there
    swirl = ('type swirlFanVelocity; patchType cyclic; jump uniform (0 0 0); rpm constant %r; rEff 0.1; p %s; '
             'value uniform %s;' % (rpm, pf, fixtures.vec(rows.u_speed(fx))))
    a = rows.arm('U_baffle', 'U', 'baffle_master', [], [])
    a['system'] = {'createBafflesDict': baffles_dict({pf: fan, 'U': swirl})}
    a['wrong_system'] = {'createBafflesDict': baffles_dict({pf: fan, 'U': 'type cyclic;'})}
    out = dict(BAFFLES)
    if fx['app'] == 'rhoSimpleFoam':
        # rhoSimpleFoam under SIMPLEC (consistent yes) with no field relaxation on p, the equations at 0.9. The swirl
        # reads p's two sides of the pair at pEqn.H's U.correctBoundaryConditions(), after p.relax(), whose blend is
        # field arithmetic: its result re-evaluates the coupled patches from the cells (GeometricField.C:1094,
        # GeometricFieldFunctions.C:99, coupledFvPatchField.H:198-204), so the fixture's own SIMPLE (consistent no, p
        # relaxed 0.3) leaves both sides the plain cyclic's interpolation and the swirl a deltaP of zero or one ulp: a
        # written jump of 1.3e-12 and a premise of 2.596e-13 (Arrhenius 6800861), as `fields { p 1; }` gives 2.0e-12
        # under SIMPLEC (relax() runs for any named factor, solution.C:337-376). Without the entry p.relax() is not run
        # and the swirl reads the fan's jump. The swirl lies along z, the empty direction (the default origin is the
        # baffle's centre), so it reaches the flow as simpleFoam's arm does, through grad(U) in the turbulence model and
        # U's patch values. Premise (against U a plain cyclic) 1.281e-01 on alphat at iteration 20; OpenFOAM against
        # itself 2.1e-12 with U moved by 1e-12 (relative) and 2.6e-12 with p moved by 1e-15; with the equations at 0.8,
        # 1.281e-01 and 7.6e-13. Under SIMPLE (consistent no) with p unrelaxed OpenFOAM's run stops at iteration 16 on a
        # negative temperature (local OpenFOAM v2412, 2026-12-16)
        sol = fixtures.solution(fx, None)
        relax = 'relaxationFactors { fields { p 0.3; rho 1; } equations { U 0.7; e 0.7; ".*" 0.7; } }'
        if 'consistent no;' not in sol or relax not in sol:
            raise SystemExit('row error: the rhoSimpleFoam fixture\'s SIMPLE or relaxationFactors entry changed')
        sol = sol.replace('consistent no;', 'consistent yes;')
        sol = sol.replace(relax, 'relaxationFactors { fields { rho 1; } equations { U 0.9; e 0.9; ".*" 0.9; } }')
        out['system'] = {'fvSolution': sol}
    return [a], out


# rhoCentralFoam's swirl arm: the laminar channel (fixture rcf) made 3-D, SWIRL_NZ cells across a depth of SWIRL_DEPTH
# between two symmetry planes (one `symmetry` patch: a symmetryPlane must be a single plane, symmetryPlanePolyPatch.C:
# 78), so that the swirl's z component is solved. On the 2-D channel the swirl points along z, the empty direction, and
# the premise was 1.862e-14. Measured with OpenFOAM v2412 on this arm (200 steps): the swirl against U a plain cyclic
# 2.731e-03 (p at baffle_master; U's cells 1.165e-03, T's 3.532e-04); OpenFOAM against itself with the inlet U moved by
# 1e-12 1.252e-12, by 1e-15 8.571e-14; rEff 0.1 -> 0.101 1.037e-03. rhoCentralFoam's swirl reaches the flow in the
# viscous terms only: grad(U) and snGrad(U) (rhoCentralFoam.C:221, :251) and the U solve's coupled boundary source
# (:238, fvMatrixSolve.C:155-213; without that source brae's gate read 1.706e-03, job 6830910), hence a viscous fixture
SWIRL_NZ = 4
SWIRL_DEPTH = 0.1


def swirl_mesh_3d():
    """the channel's blockMeshDict (fixtures.block_mesh) with frontAndBack a symmetry patch, SWIRL_NZ cells deep over
    SWIRL_DEPTH"""
    text = fixtures.block_mesh({'frontAndBack': 'symmetry'})
    cells = '(%d %d 1)' % (fixtures.NX, fixtures.NY)
    if text.count(cells) != 1:
        raise SystemExit('row error: the channel\'s blockMeshDict changed')
    text = text.replace(cells, '(%d %d %d)' % (fixtures.NX, fixtures.NY, SWIRL_NZ))
    deep = ' %r)\n' % fixtures.D
    if text.count(deep) != 4:
        raise SystemExit('row error: the channel\'s blockMeshDict changed')
    return text.replace(deep, ' %r)\n' % SWIRL_DEPTH)


def swirl_fan_rcf():
    """rhoCentralFoam's arm of b_swirl_fan: the same fan on p and swirl on U, on the laminar channel made 3-D"""
    fx = fixtures.FIXTURES['rcf']
    base = fixtures.base_fields(fx)
    fan = 'type fan; patchType cyclic; jumpTable constant %r; value %s;' % (0.2 * head(fx), p_level(fx, base))
    rpm = 0.2 * head(fx) / (0.2 * rows.u_speed(fx) * 0.1) * 60 / (2 * 3.141592653589793) / 1.16
    swirl = ('type swirlFanVelocity; patchType cyclic; jump uniform (0 0 0); rpm constant %r; rEff 0.1; p p; '
             'value uniform %s;' % (rpm, fixtures.vec(rows.u_speed(fx))))
    sides = [(f, 'frontAndBack', 'type symmetry;') for f in sorted(base)]
    a = rows.arm('U_baffle', 'U', 'baffle_master', sides, [])
    mesh = swirl_mesh_3d()
    a['system'] = {'createBafflesDict': baffles_dict({'p': fan, 'U': swirl}), 'blockMeshDict': mesh}
    a['wrong_system'] = {'createBafflesDict': baffles_dict({'p': fan, 'U': 'type cyclic;'}), 'blockMeshDict': mesh}
    # useRealRadius (swirlFanVelocityFvPatchField.C:74-92): each face's own radius |Cf - origin| between rInner and
    # rOuter, zero swirl elsewhere. Wrong: the default, rEff for every face. The face radii about the default origin,
    # the patch's centre, run from 0.020 to 0.237; rInner 0.07 and rOuter 0.19 sit in gaps between them (0.060-0.079,
    # 0.176-0.204), so no face lies near either cut, and leave the middle and the corners without swirl. Measured on local
    # OpenFOAM v2412 at step 200: against rEff 7.767e-02 (U at baffle_slave); against itself with the inlet U moved by
    # 1e-12 1.262e-12; nearby, the origin moved by 1 mm along y 5.790e-04 (rInner 0.08, with a face at 0.079: rInner
    # moved by 1 % 0, the origin by 1 mm 2.246e-02, a face crossing the cut)
    real = swirl.replace('rEff 0.1;', 'rEff 0.1; useRealRadius true; rInner 0.07; rOuter 0.19;')
    b = rows.arm('U_baffle_realRadius', 'U', 'baffle_master', sides, [])
    b['system'] = {'createBafflesDict': baffles_dict({'p': fan, 'U': real}), 'blockMeshDict': mesh}
    b['wrong_system'] = {'createBafflesDict': baffles_dict({'p': fan, 'U': swirl}), 'blockMeshDict': mesh}
    return [a, b], dict(BAFFLES, fixture='rcf', restart=100)


def plain_baffle():
    """the baffle a plain cyclic on every field (createBaffles' own, no patchFields)"""
    return fixtures.header('dictionary', 'createBafflesDict') + """
internalFacesOnly true;

baffles
{
    baffle
    {
        type        searchableSurface;
        surface     plate;
        origin      (1.001 -1 -1);
        span        (0 3 3);

        patchPairs
        {
            type            cyclic;
        }
    }
}
"""


def change_dict(field, patch, entry):
    """changeDictionary's dictionary: `entry` merged into the field's patch"""
    return fixtures.header('dictionary', 'changeDictionaryDict') + """
%s
{
    boundaryField
    {
        %s
        {
            %s
        }
    }
}
""" % (field, patch, entry)


BAFFLE_WALL = 'baffleWall'


def coincident_baffles(fx, base):
    """createBaffles' dictionary cutting the 16 faces at x = 1 TWICE, as OpenFOAM's own use of the opening baffles has
    them: PDRMesh's coupledFaces put each face into a wall patch from both sides and into a cyclic pair
    (PDRMesh.C:395-535), and flamePropagationWithObstacles' changeDictionaryDict puts the condition on that wall,
    baffleWall, naming the pair's owner, baffleCyclic_half0. createBaffles does the same with a duplicate baffle set
    (createBaffles.C:240-260: newMasterPatches/newSlavePatches longer than one): the cyclic pair `baffle_master` /
    `baffle_slave` and the wall `baffleWall` taking both sides' faces (master2 and slave2 the same patch, which
    createBaffles adds once, :684-705). Each cell beside the baffle then has a wall face and a cyclic face on the same
    points, and the condition splits the face's area between them, 1 - openFraction to the wall and openFraction to
    the pair (activeBaffleVelocityFvPatchVectorField.C:266-283), so the cell stays closed. On the wall every field
    takes the fixture's wall entry (the floor under interFoam's water); U noSlip until changeDictionary puts the
    condition on it"""
    wall = rows.wall(fx)
    cyc = '\n'.join('                    %s { type cyclic; }' % f for f in sorted(base))
    wl = '\n'.join('                    %s { %s }' % (f, 'type noSlip;' if f == 'U' else base[f]['patches'][wall])
                   for f in sorted(base))
    return fixtures.header('dictionary', 'createBafflesDict') + """
internalFacesOnly true;

baffles
{
    baffle
    {
        type        searchableSurface;
        surface     plate;
        origin      (1.001 -1 -1);
        span        (0 3 3);

        patches
        {
            master
            {
                name            baffle_master;
                type            cyclic;
                neighbourPatch  baffle_slave;
                patchFields
                {
%s
                }
            }
            slave
            {
                name            baffle_slave;
                type            cyclic;
                neighbourPatch  baffle_master;
                patchFields
                {
%s
                }
            }
            master2
            {
                name            %s;
                type            wall;
                patchFields
                {
%s
                }
            }
            slave2
            {
                name            %s;
                type            wall;
                patchFields
                {
%s
                }
            }
        }
    }
}
""" % (cyc, cyc, BAFFLE_WALL, wl, BAFFLE_WALL, wl)


def pressure_drop_start(fx, base):
    """the pressure's cells at the start falling linearly along the channel, by the inlet's dynamic head from the inlet
    to the outlet's level (interFoam's p_rgh, from which createFields makes p = p_rgh + rho gh): so the force across the
    baffle has a sign at the first step. Over the fixture's uniform start the two sides' sums cancel to round-off, and
    sign() of round-off is OpenFOAM's first step: rhoSimpleFoam's 1e5 Pa times the pair's two area sums, which differ in
    their last bits, read negative and closed the baffle to 0.48 (local premise, OpenFOAM v2412), where a correct port
    summing the same areas in another order could read it positive. The cells in blockMesh's order, x fastest"""
    pf = rows.pressure(fx)
    level = float(base[pf]['internal'].split()[-1])
    drop = head(fx)
    dx = fixtures.L / fixtures.NX
    values = []
    for j in range(fixtures.NY):
        for i in range(fixtures.NX):
            x = (i + 0.5) * dx
            values.append(level + drop * (1 - x / fixtures.L))
    return {pf: fixtures.nonuniform(values)}


def opening_arm(fx, base, entry, wrong):
    """the baffle's wall's velocity the opening condition, naming the baffle's cyclic pair, which every field crosses
    plainly; the wrong form the same condition with its open fraction frozen. The condition's constructor looks its
    cyclic patch up (activeBaffleVelocityFvPatchVectorField.C:93-106), which exists only once createBaffles has cut it,
    so U's entry is put on the wall after it, by changeDictionary"""
    a = rows.arm('U_' + BAFFLE_WALL, 'U', BAFFLE_WALL, [], [])
    a['internal'] = pressure_drop_start(fx, base)
    a['system'] = {'createBafflesDict': coincident_baffles(fx, base),
                   'changeDictionaryDict': change_dict('U', BAFFLE_WALL, entry)}
    a['wrong_system'] = {'changeDictionaryDict': change_dict('U', BAFFLE_WALL, wrong)}
    return a


OPENING = {'mesh_utils': ['createBaffles -overwrite', 'changeDictionary']}


def b_active_baffle(fx, base):
    """a baffle that opens on the net pressure force across its cyclic pair: the open fraction moves by
    min(deltaT/openingTime, maxOpenFractionDelta) sign(F) once per time step, and the WALL's face areas are rescaled by
    1 - openFraction and the pair's by openFraction (activeBaffleVelocityFvPatchVectorField.C:214-286). Wrong: the open
    fraction frozen at its start (maxOpenFractionDelta 0), the areas split once and never moved again

    The start's pressure drop gives the force its sign at every step: OpenFOAM's open fraction went 0.52 to 0.90 in
    steps of 0.02 on all four solvers, and an inlet velocity moved by 1e-12 relative moved OpenFOAM's fields by
    1.1e-12 to 1.9e-12, both conditions (local premise, OpenFOAM v2412)"""
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    entry = ('type activeBaffleVelocity; cyclicPatch baffle_master; orientation 1; openFraction 0.5; openingTime %r; '
             'maxOpenFractionDelta %r; value uniform (0 0 0);')
    return [opening_arm(fx, base, entry % (20 * dt, 0.02), entry % (20 * dt, 0.0))], dict(OPENING)


def b_active_pressure_force_baffle(fx, base):
    """a baffle that opens once the pressure difference across its cyclic pair passes a threshold
    (activePressureForceBaffleVelocityFvPatchVectorField.C:242-354, forceBased false, opening true), rescaling the
    WALL's and the pair's face areas as activeBaffleVelocity does. Wrong: the open fraction frozen at its start
    (maxOpenFractionDelta 0)

    The threshold is a tenth of the inlet's dynamic head, so the open fraction stays at its start at the first step
    and moves from the second: the area-averaged difference is the start's 0.025 head at step 1 in all four solvers
    (1.25, 1.25, 5.8 and 0.5 Pa), then 10.7 (simpleFoam, threshold 5), 147 (pimpleFoam, 5), 186 (rhoSimpleFoam, 23.2)
    and 21.3 Pa (interFoam, 2) at step 2, and no step after it below 10.7, 12.0, 94.6 and 4.47 Pa (local premise,
    OpenFOAM v2412). baffleActivated is not written (.C:370-383), so a restart tests the threshold again, and passes
    it at once"""
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    entry = ('type activePressureForceBaffleVelocity; cyclicPatch baffle_master; openFraction 0.5; '
             'openingTime %r; maxOpenFractionDelta %r; minThresholdValue %r; forceBased false; opening true; '
             'value uniform (0 0 0);')
    threshold = 0.1 * head(fx)
    arms = [opening_arm(fx, base, entry % (20 * dt, 0.02, threshold), entry % (20 * dt, 0.0, threshold))]
    # the variants (phase2_bc_variants.csv), each key set in the arm and its other value in the wrong form.
    # forceBased (.C:109): the threshold compared (:299) with the pair's summed p*|Sf| instead of its area average
    # (:278-281). The arm's threshold is the base arm's times the pair's area (the 16 faces at x = 1, H*D), so the
    # force crosses it at the step the base arm's average does; the wrong form, the same number against the average,
    # crosses at the first step (the start's 0.025 head against 0.0025 head). MEASURED on simpleFoam (local OpenFOAM
    # v2412): the force 0.031 then 0.268 against 0.125, the wrong form's average 1.25 against 0.125 at step 1; premise
    # 1.329e-01 (p internal); OpenFOAM against itself with the inlet's U moved by 1e-12 (relative) 1.9e-12, with the
    # threshold moved by 1e-12 or 10 % 0 (no step's force lies between)
    force = ('type activePressureForceBaffleVelocity; cyclicPatch baffle_master; openFraction 0.5; '
             'openingTime %r; maxOpenFractionDelta 0.02; minThresholdValue %r; forceBased %s; opening true; '
             'value uniform (0 0 0);')
    area = fixtures.H * fixtures.D
    a = opening_arm(fx, base, force % (20 * dt, threshold * area, 'true'), force % (20 * dt, threshold * area, 'false'))
    a['name'] = 'U_' + BAFFLE_WALL + '_forceBased'
    arms.append(a)
    # opening false (.C:111): the pair's areas take 1 - openFraction and the wall's openFraction (:320-342), the
    # baffle closing as the fraction grows; the wrong form opens. MEASURED on simpleFoam: premise 9.854e-01 (p
    # internal); OpenFOAM against itself with the inlet's U moved by 1e-12 2.0e-12, with the threshold moved by 1e-12
    # or 10 % 0
    close = ('type activePressureForceBaffleVelocity; cyclicPatch baffle_master; openFraction 0.5; '
             'openingTime %r; maxOpenFractionDelta 0.02; minThresholdValue %r; forceBased false; opening %s; '
             'value uniform (0 0 0);')
    a = opening_arm(fx, base, close % (20 * dt, threshold, 'false'), close % (20 * dt, threshold, 'true'))
    a['name'] = 'U_' + BAFFLE_WALL + '_closing'
    arms.append(a)
    return arms, dict(OPENING)


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'fixedJump': ('any', b_fixed_jump, ALL, True),
    'fan': ('any', b_fan, ALL, True),
    'fixedJumpAMI': ('any', b_fixed_jump_ami, ALL, True),
    'uniformJumpAMI': ('any', b_uniform_jump_ami, ALL, True),
    'swirlFanVelocity': ('ras', b_swirl_fan, ALL, False),
    'activeBaffleVelocity': ('any', b_active_baffle, ALL, True),
    'activePressureForceBaffleVelocity': ('any', b_active_pressure_force_baffle, ALL, True),
}
