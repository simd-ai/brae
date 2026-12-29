"""An fvOptions source's time window on a steady solver (unit FVWINDOW). cellSetOption::isActive asks inTimeLimits of the
time's value each time a source is requested (cellSetOption.C:385, cellSetOptionI.H:43-52): the source acts while
timeStart <= t <= timeStart + duration. A steady run's time is its iteration's, simpleControl::loop's runTime++ before
the equations (deltaT 1 here: iteration k at t = k). brae's steady drivers applied every source at every iteration.

  fvOptions-steadyWindow    vectorSemiImplicitSource's U on every cell, its window starting mid-run (timeStart 10,
                            on from iteration 10) and ending mid-run (timeStart 0 duration 8, off from iteration 9).
                            Wrong: the source at every iteration. A window over the whole run (timeStart 0 duration
                            100). Wrong: no source
  fvOptions-diskWindow      actuationDiskSource (Froude, diskDir (1 0 0)) on the cell set `disk`, its window starting
                            and ending mid-run as above. Wrong: the disk at every iteration. Also run under
                            BRAE_SIMPLEFOAM_V2, whose loop switches the disk by its window
  fvOptions-mvfWindow       meanVelocityForce on the cell set `lower`, the channel's lower half, Ubar 1.2 times the
                            inlet's (on every cell the mean is the inlet's, and the gradient grows without bound), its
                            window starting and ending mid-run as above; an inactive option is neither corrected nor constrained
                            (fvOptionListTemplates.C:371-389), so its gradient holds and its Properties file is not
                            written (meanVelocityForce.C:55, :186). Wrong: the force at every iteration

The control: BRAE_CONTROL_FVOPTIONS_STEADY_WINDOW_IGNORED=1 applies every source at every iteration, as before (the
mid-run arms go red).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictorder
import rows_fvsource

MID = (('startsMid', 'timeStart 10; duration 100;'), ('endsMid', 'timeStart 0; duration 8;'))


def b_steady_window(fx, base):
    """a momentum source on for part of a steady run, by its time window. Wrong: on throughout; for the window over
    the whole run, no source"""
    su, sp = rows_fvsource.rates(fx)
    semi = ('momentum { type vectorSemiImplicitSource; selectionMode all; volumeMode specific; %s '
            'sources { U ((%r 0 0) %r); } }')
    at = lambda window: rows_fvsource.options(semi % (window, su, sp))
    on = at('')
    arms = []
    for name, window, wrong in (('startsMid', 'timeStart 10; duration 100;', on),
                                ('endsMid', 'timeStart 0; duration 8;', on),
                                ('wholeRun', 'timeStart 0; duration 100;', rows_fvsource.NONE)):
        a = rows.arm(name, 'U', None, [], [])
        a['system'] = at(window)
        a['wrong_system'] = wrong
        arms.append(a)
    return arms


def windowed(at):
    """the two mid-run arms of a source `at(window)`. Wrong: the source at every iteration"""
    arms = []
    for name, window in MID:
        a = rows.arm(name, 'U', None, [], [])
        a['system'] = at(window)
        a['wrong_system'] = at('')
        arms.append(a)
    return arms


def b_disk_window(fx, base):
    """an actuation disk on for part of a steady run, by its time window. Wrong: on throughout"""
    L, H, D = fixtures.L, fixtures.H, fixtures.D
    disk = ('turbine { type actuationDiskSource; variant Froude; selectionMode cellSet; cellSet disk; %s diskArea %r; '
            'diskDir (1 0 0); Cp 0.386; Ct 0.58; monitorMethod points; monitorCoeffs { points ((%r %r %r)); } }')
    at = lambda window: rows_fvsource.options(disk % (window, H * D, L / 4 + 0.01, H / 2 + 0.01, D / 2))
    return windowed(at), {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': rows_dictorder.disk_topo_set()}}


def lower_topo_set():
    """a cell set `lower` over the channel's lower half, across its length"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name lower; type cellSet; action new; source boxToCell; box (-1 -1 -1) (%r %r 1); }
);
""" % (fixtures.L + 1, fixtures.H / 2)


def b_mvf_window(fx, base):
    """meanVelocityForce on for part of a steady run, by its time window. Wrong: on throughout"""
    ubar = 1.2 * rows.u_speed(fx)
    force = 'drive { type meanVelocityForce; selectionMode cellSet; cellSet lower; %s fields (U); Ubar (%r 0 0); }'
    return (windowed(lambda window: rows_fvsource.options(force % (window, ubar))),
            {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': lower_topo_set()}})


TYPES = {
    'fvOptions-steadyWindow': ('any', b_steady_window, 'simpleFoam rhoSimpleFoam', False),
    'fvOptions-diskWindow': ('any', b_disk_window, 'simpleFoam', False),
    'fvOptions-mvfWindow': ('any', b_mvf_window, 'simpleFoam', False),
}

UNDER = {
    'simpleFoam/fvOptions-diskWindow': ('BRAE_SIMPLEFOAM_V2', 'simpleFoamV2 switches its actuation disks by their '
                                        'time windows in its own loop'),
}
