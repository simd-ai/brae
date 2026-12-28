"""An fvOptions source's time window on a steady solver (unit FVWINDOW). cellSetOption::isActive asks inTimeLimits of the
time's value each time a source is requested (cellSetOption.C:385, cellSetOptionI.H:43-52): the source acts while
timeStart <= t <= timeStart + duration. A steady run's time is its iteration's, simpleControl::loop's runTime++ before
the equations (deltaT 1 here: iteration k at t = k). brae's steady drivers applied every source at every iteration.

  fvOptions-steadyWindow    vectorSemiImplicitSource's U on every cell, its window starting mid-run (timeStart 10,
                            on from iteration 10) and ending mid-run (timeStart 0 duration 8, off from iteration 9).
                            Wrong: the source at every iteration. A window over the whole run (timeStart 0 duration
                            100). Wrong: no source

The control: BRAE_CONTROL_FVOPTIONS_STEADY_WINDOW_IGNORED=1 applies every source at every iteration, as before (the
two mid-run arms go red).
rows.py reads TYPES here (unit_types).
"""
import rows
import rows_fvsource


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


TYPES = {
    'fvOptions-steadyWindow': ('any', b_steady_window, 'simpleFoam rhoSimpleFoam', False),
}
