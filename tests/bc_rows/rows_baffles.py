"""The jump cyclics of WP1 (Phase 2, batch 3): a baffle cut across the channel at x = 1 by OpenFOAM's createBaffles, a
cyclic pair whose pressure jumps across it. rows.py reads TYPES here (unit_types).

createBaffles -overwrite, as TJunctionFan's Allrun runs it, with a searchableSurface plate as its createBafflesDict
gives one: the plate at x = 1.001 crosses every cell-centre segment through the 20th face plane, so the 16 faces at
x = 1 become the pair `baffle_master` / `baffle_slave`. The jump is p's patch field (patchFields), every other field a
plain cyclic there. The wrong form is that plain cyclic on p too: the same baffle with no jump, which is what the
condition adds (the user's decision D5, 2026-12-14).
"""
import fixtures
import rows


def baffles_dict(p_entry):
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
""" % p_entry


def jump_arm(fx, jump, field=None):
    """the arm: p's jump (or `field`'s) on the baffle, every other field the cyclic createBaffles gives it"""
    pf = field or rows.pressure(fx)
    right = '%s { %s }' % (pf, jump)
    wrong = '%s { type cyclic; }' % pf
    a = rows.arm(pf + '_baffle', pf, 'baffle_master', [], [])
    a['system'] = {'createBafflesDict': baffles_dict(right)}
    a['wrong_system'] = {'createBafflesDict': baffles_dict(wrong)}
    return a


def b_uniform_jump(fx, base):
    """a pressure jump across the baffle, a Function1 of time (uniformJumpFvPatchField.C:111-125, its jumpTable), zero
    until the first update (its constructor reads no `jump`, :59-83): a ramp to 40 % of the inlet's dynamic head at the
    end. Wrong: the baffle with no jump"""
    u = rows.u_speed(fx)
    rho = 1.0 if fx['fluid'] == 'incompressible' else (1000.0 if fx['fluid'] == 'twoPhase' else 1.16)
    dp = 0.2 * 0.5 * rho * u * u
    # a ramp in time from no jump at the start to twice the 20 % at the end, so the restart reads the time; the patch's
    # `value` the fixture's own pressure level (a jump patch's value read as 0 Pa made rhoSimpleFoam's rho zero on the
    # baffle at the start, rows_jump.py)
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    t_end = steps * (fixtures.time_step(fx) if fx['transient'] else 1)
    if fx['app'] == 'rhoCentralFoam':
        # on T, as rows_jump.t_jump says why: the same ramp, to twice the fixed jump at the end
        import rows_jump
        a = jump_arm(fx, 'type uniformJump; patchType cyclic; jumpTable table ((0 0) (%r %r)); value %s;'
                     % (t_end, -2 * rows_jump.t_jump(base), base['T']['internal']), 'T')
        return [a], {'mesh_utils': ['createBaffles -overwrite']}
    a = jump_arm(fx, 'type uniformJump; patchType cyclic; jumpTable table ((0 0) (%r %r)); value %s;'
                 % (t_end, -2 * dp, base[rows.pressure(fx)]['internal']))
    return [a], {'mesh_utils': ['createBaffles -overwrite']}


def b_porous_baffle(fx, base):
    """a Darcy-Forchheimer jump, -(D*nu + I*0.5*|Un|)*|Un|*length (porousBafflePressureFvPatchField.C, updateCoeffs),
    times rho on a pressure in Pa: I*length = 0.2 makes the inertial part 20 % of the dynamic head, D = 1e5 adds a viscous
    part of about 2 % (D 2, I 100 made it ten dynamic heads and pimpleFoam diverged, measured). Wrong: the baffle with no
    jump"""
    if fx['app'] == 'rhoCentralFoam':
        # on T, as rows_jump.t_jump says why. T is not a pressure, so the jump is not multiplied by rho (:174-180):
        # -(D*nu + I*0.5*|Un|)*|Un|*length, Un the mass flux over magSf and rho's patch value (:137-144), nu the laminar
        # mu/rho_b (CompressibleTurbulenceModel.H:127-131). At the inlet's 600 m/s, rho 1.16 and mu 0.5 (nu 0.43):
        # D 0.2 gives 5.2 K and I 5e-4 9 K, a drop of about t_jump with both parts acting. Measured on local OpenFOAM
        # v2412 at step 200: the right and wrong forms 2.664e-02 apart (p internal), the jump -3.1 K at the walls and
        # -14.4 K mid-channel. OpenFOAM against itself: the inlet U moved by 1e-12 1.280e-12, by 1e-15 2.349e-13; the
        # internal T moved by 1e-12 4.994e-13; D moved by 1e-12 1.674e-14. Nearby settings: D moved by 1 % 1.631e-04, I
        # by 1 % 2.791e-04, D 0 (the viscous part dropped) 1.620e-02. OpenFOAM restarted at step 100 against its
        # continuous run 2.539e-04 (e's energyJump starts at zero again at construction)
        jump = ('type porousBafflePressure; patchType cyclic; D 0.2; I 0.0005; length 0.1; jump uniform 0; value %s;'
                % base['T']['internal'])
        # uniformJump (porousBafflePressureFvPatchField.C:146-149): Un the patch's gAverage on every face, so one jump
        # across the channel. Wrong: the default, face by face. Measured on local OpenFOAM v2412 at step 200: against
        # the default 1.055e-02 (T at baffle_slave); against itself with the inlet U moved by 1e-12 1.287e-12; nearby,
        # D moved by 1 % 9.275e-05
        uni = rows.arm('T_baffle_uniformJump', 'T', 'baffle_master', [], [])
        uni['system'] = {'createBafflesDict': baffles_dict('T { %s }' % jump.replace('length 0.1;',
                                                                                    'length 0.1; uniformJump true;'))}
        uni['wrong_system'] = {'createBafflesDict': baffles_dict('T { %s }' % jump)}
        return [jump_arm(fx, jump, 'T'), uni], {'mesh_utils': ['createBaffles -overwrite']}
    jump = ('type porousBafflePressure; patchType cyclic; D 1e5; I 2; length 0.1; jump uniform 0; value %s;'
            % base[rows.pressure(fx)]['internal'])
    return [jump_arm(fx, jump)], {'mesh_utils': ['createBaffles -overwrite']}


def b_fan(fx, base):
    """a fan's pressure rise across the baffle from its curve of the face flux (fanFvPatchField.C, jumpTable of the
    mean normal velocity). Wrong: the baffle with no jump"""
    u = rows.u_speed(fx)
    jump = 'type fan; patchType cyclic; jumpTable polynomial 1((%r 0)); jump uniform 0; value uniform 0;' % (
        0.2 * 0.5 * u * u)
    return [jump_arm(fx, jump)], {'mesh_utils': ['createBaffles -overwrite']}


TYPES = {
    'uniformJump': ('any', b_uniform_jump, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'porousBafflePressure': ('any', b_porous_baffle, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                             True),
}
