"""A semi-implicit source's rates and an actuation disk's direction, read as OpenFOAM reads them (unit FVSOURCE).
SemiImplicitSource::read takes volumeMode from coeffs_ with no default, then coeffs_'s own injectionRateSuSp block with
the keys Su and Sp, else its sources block with explicit and implicit, each found literally (SemiImplicitSource.C:
534-563), and each entry's keyword as its field's name (:86-88). actuationDiskSource stops on a zero diskDir
(actuationDiskSource.C:235-250). brae read injectionRateSuSp's dictionaries with explicit/implicit, defaulted
volumeMode to specific, found the blocks and U through patterns and beside the Coeffs, and ran a zero diskDir as
(1 0 0).

  fvOptions-injectionRateSuSpDict  U as `{ Su ..; Sp ..; }` in injectionRateSuSp, specific and absolute, Sp negative.
                                 Wrong: no source
  fvOptions-volumeMode           volumeMode absent, a word that is not a mode, and written beside the Coeffs: OpenFOAM
                                 stops (Enum.C:156-175, dictionaryTemplates.C:325-330), and brae must stop with its
                                 message
  fvOptions-sourcesLiteral       U's rates under a pattern keyword, as a tuple and as a dictionary: OpenFOAM applies
                                 them to a field named by the pattern, not to U (wrong: the source on U); sources
                                 under a pattern keyword and beside the Coeffs: OpenFOAM stops (dictionary.C:455-460)
  fvOptions-diskDirZero          actuationDiskSource's diskDir (0 0 0), as a value and as a Function1 block: OpenFOAM
                                 stops, and brae must stop with its message
  fvOptions-semiSelection        the source's cells a cellSet, and a cellZones list. Wrong: no source

The controls: BRAE_CONTROL_FVOPTIONS_SUSP_AS_SOURCES=1 reads injectionRateSuSp's dictionaries with explicit/implicit
(stops); BRAE_CONTROL_FVOPTIONS_VOLUME_MODE_DEFAULT=1 defaults volumeMode to specific (runs);
BRAE_CONTROL_FVOPTIONS_SOURCES_PATTERNS=1 lets patterns and the option dictionary answer (applies the source, or runs);
BRAE_CONTROL_FVOPTIONS_DISKDIR_ZERO_RUNS=1 runs a zero diskDir as (1 0 0); BRAE_CONTROL_FVOPTIONS_CELLSET_SKIPPED=1
skips a source on a cellSet or cellZones (no source).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictorder

L = fixtures.L
H = fixtures.H
D = fixtures.D

options = rows_dictorder.options


def rates(fx):
    u = rows.u_speed(fx)
    return 0.5 * u * u / L, -0.1 * u / L


def arm_of(name, system, wrong=None, stop=None):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = system
    if wrong is not None:
        a['wrong_system'] = wrong
    if stop is not None:
        a['stop'] = stop
    return a


SEMI = 'momentum { type vectorSemiImplicitSource; selectionMode all; %s }'
NONE = options(SEMI % 'volumeMode specific; sources { U ((0 0 0) 0); }')


def b_susp_dict(fx, base):
    """U as `{ Su ..; Sp ..; }` in injectionRateSuSp (SemiImplicitSource.C:541-553), Sp negative and so explicit
    (fvmSup.C:268-270), in volumeMode specific and absolute. Wrong: no source"""
    su, sp = rates(fx)
    vol = L * H * D
    arms = []
    for name, mode, s, p in (('suSpSpecific', 'specific', su, sp), ('suSpAbsolute', 'absolute', su * vol, sp * vol)):
        body = 'volumeMode %s; injectionRateSuSp { U { Su (%r 0 0); Sp %r; } }' % (mode, s, p)
        arms.append(arm_of(name, options(SEMI % body), NONE))
    return arms


def b_volume_mode(fx, base):
    """volumeMode absent, not a mode, and beside the Coeffs it is read from: OpenFOAM stops"""
    su, sp = rates(fx)
    src = 'sources { U ((%r 0 0) %r); }' % (su, sp)
    coeffs = ('momentum { type vectorSemiImplicitSource; volumeMode specific; vectorSemiImplicitSourceCoeffs { '
              'selectionMode all; %s } }' % src)
    missing = (r"Entry 'volumeMode' not found in dictionary", 'volumeMode is required (SemiImplicitSource.C:534, '
               'dictionaryTemplates.C:325-330)')
    return [arm_of('absent', options(SEMI % src), stop=missing),
            arm_of('notAMode', options(SEMI % ('volumeMode bogus; ' + src)),
                   stop=(r'Lookup:volumeMode enumeration bogus is not in enumeration',
                         'volumeMode is one of absolute, specific (Enum.C:156-175)')),
            arm_of('besideCoeffs', options(coeffs), stop=missing)]


def b_sources_literal(fx, base):
    """U's rates under the pattern `"U.*"`, a tuple and a dictionary: OpenFOAM takes the keyword as a field's name
    (SemiImplicitSource.C:86-88), and no field U.* is solved. Wrong: the source on U. `sources` under a pattern and
    beside the Coeffs: OpenFOAM's literal subDict stops (SemiImplicitSource.C:556-563, dictionary.C:455-460)"""
    su, sp = rates(fx)
    tup = '((%r 0 0) %r);' % (su, sp)
    blk = '{ explicit (%r 0 0); implicit %r; }' % (su, sp)
    at = lambda entries: options(SEMI % ('volumeMode specific; sources { %s }' % entries))
    stop = (r"Entry 'sources' not found in dictionary", 'sources is found literally in coeffs_ '
            '(SemiImplicitSource.C:556-563)')
    beside = ('momentum { type vectorSemiImplicitSource; sources { U %s } vectorSemiImplicitSourceCoeffs { '
              'selectionMode all; volumeMode specific; } }' % tup)
    return [arm_of('patternTuple', at('"U.*" ' + tup), at('U ' + tup)),
            arm_of('patternDict', at('"U.*" ' + blk), at('U ' + blk)),
            arm_of('patternSources', options(SEMI % ('volumeMode specific; "sour.*" { U %s }' % tup)), stop=stop),
            arm_of('besideCoeffs', options(beside), stop=stop)]


def b_disk_dir_zero(fx, base):
    """actuationDiskSource's diskDir (0 0 0), a value and a Function1 block: OpenFOAM stops where it first computes the
    force (actuationDiskSource.C:235-250)"""
    disk = ('turbine { type actuationDiskSource; variant Froude; selectionMode cellSet; cellSet disk; diskArea %r; '
            'diskDir %s; Cp 0.386; Ct 0.58; monitorMethod points; monitorCoeffs { points ((%r %r %r)); } }')
    at = lambda d: options(disk % (H * D, d, L / 4 + 0.01, H / 2 + 0.01, D / 2))
    stop = (r'Actuator disk surface-normal vector is zero', 'a zero diskDir stops OpenFOAM (actuationDiskSource.C:'
            '235-250)')
    arms = [arm_of('zeroValue', at('(0 0 0)'), stop=stop),
            arm_of('zeroBlock', at('{ type constant; value (0 0 0); }'), stop=stop)]
    return arms, {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': rows_dictorder.disk_topo_set()}}


def half_topo_set():
    """a cell set `half` over the channel's first half, and a zone `halfZone` of it"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name half; type cellSet; action new; source boxToCell; box (-1e3 -1e3 -1e3) (%r 1e3 1e3); }
    { name halfZone; type cellZoneSet; action new; source setToCellZone; set half; }
);
""" % (L / 2)


def b_semi_selection(fx, base):
    """the source's cells a cellSet, and cellZones, which cellSetOption reads before cellZone (cellSetOption.C:109-126,
    :269-300). Wrong: no source"""
    su, sp = rates(fx)
    src = 'volumeMode specific; sources { U ((%r 0 0) %r); }' % (su, sp)
    at = lambda sel: options('momentum { type vectorSemiImplicitSource; %s %s }' % (sel, src))
    arms = [arm_of('cellSet', at('selectionMode cellSet; cellSet half;'), NONE),
            arm_of('cellZones', at('selectionMode cellZone; cellZones (halfZone);'), NONE)]
    return arms, {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': half_topo_set()}}


TYPES = {
    'fvOptions-semiSelection': ('any', b_semi_selection, 'simpleFoam pimpleFoam', False),
    'fvOptions-injectionRateSuSpDict': ('any', b_susp_dict, 'simpleFoam pimpleFoam', False),
    'fvOptions-volumeMode': ('any', b_volume_mode, 'simpleFoam pimpleFoam', False),
    'fvOptions-sourcesLiteral': ('any', b_sources_literal, 'simpleFoam pimpleFoam', False),
    'fvOptions-diskDirZero': ('any', b_disk_dir_zero, 'simpleFoam', False),
}
