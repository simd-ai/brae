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
  fvOptions-cellSetFile          the cellSet read from its file (cellSetOption.C:269-277): a set beside a same-named zone
                                 of other cells (wrong: the source on the zone), a set of no cells, on which OpenFOAM
                                 warns "No cells selected!" and runs (wrong: the source on every cell), and no set file,
                                 where OpenFOAM stops and brae must stop with its message
  fvOptions-selectionModeRequired  selectionMode absent, beside the Coeffs it is read from, not a mode, and absent from
                                 a limitVelocity: OpenFOAM stops (cellSetOption.C:362, Enum.C:156-175), and brae must
                                 stop with its message
  fvOptions-cellZonesMatch       cellZones a wordRes, cellZone a wordRe (cellSetOption.C:115-126, :284-311): a name that
                                 matches no zone beside one that does, a pattern in cellZones and in cellZone (wrong: no
                                 source); a bare `half.*`, a name; a single word where the list is read, and names
                                 matching no zone: OpenFOAM stops, and brae must stop with its message

The controls: BRAE_CONTROL_FVOPTIONS_SUSP_AS_SOURCES=1 reads injectionRateSuSp's dictionaries with explicit/implicit
(stops); BRAE_CONTROL_FVOPTIONS_VOLUME_MODE_DEFAULT=1 defaults volumeMode to specific (runs);
BRAE_CONTROL_FVOPTIONS_SOURCES_PATTERNS=1 lets patterns and the option dictionary answer (applies the source, or runs);
BRAE_CONTROL_FVOPTIONS_DISKDIR_ZERO_RUNS=1 runs a zero diskDir as (1 0 0); BRAE_CONTROL_FVOPTIONS_CELLSET_SKIPPED=1
skips a source on a cellSet or cellZones (no source); BRAE_CONTROL_FVOPTIONS_CELLSET_AS_ZONE=1 takes a cellSet from a
same-named cellZone and refuses an empty set; BRAE_CONTROL_FVOPTIONS_SELECTION_MODE_DEFAULT=1 defaults selectionMode to
all (runs); BRAE_CONTROL_FVOPTIONS_CELLZONES_EXACT=1 matches cellZones by exact names, each required, and reads a word
as a list.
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


def semi_at(fx, sel):
    su, sp = rates(fx)
    return options('momentum { type vectorSemiImplicitSource; %s volumeMode specific; sources { U ((%r 0 0) %r); } }'
                   % (sel, su, sp))


def set_topo_set():
    """a cell set `src` over the channel's first quarter, a zone `src` made from an earlier set `src` over its first half,
    and a set `emp` of no cell"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name src; type cellSet; action new; source boxToCell; box (-1e3 -1e3 -1e3) (%r 1e3 1e3); }
    { name src; type cellZoneSet; action new; source setToCellZone; set src; }
    { name src; type cellSet; action new; source boxToCell; box (-1e3 -1e3 -1e3) (%r 1e3 1e3); }
    { name emp; type cellSet; action new; source boxToCell; box (1e3 -1e3 -1e3) (2e3 1e3 1e3); }
);
""" % (L / 2, L / 4)


def b_cell_set_file(fx, base):
    """the source's cellSet read from its own file, cellSet(mesh_, zoneName()) (cellSetOption.C:269-277): `src` over the
    first quarter beside a zone `src` over the first half (wrong: the source on the zone); `emp`, no cell, on which
    OpenFOAM warns "No cells selected!" and runs (wrong: the source on every cell); `nosuch`, no file: OpenFOAM stops"""
    return [arm_of('setNotZone', semi_at(fx, 'selectionMode cellSet; cellSet src;'),
                   semi_at(fx, 'selectionMode cellZone; cellZone src;')),
            arm_of('setEmpty', semi_at(fx, 'selectionMode cellSet; cellSet emp;'), semi_at(fx, 'selectionMode all;')),
            arm_of('setMissing', semi_at(fx, 'selectionMode cellSet; cellSet nosuch;'),
                   stop=(r'cannot find file', 'the set is read from constant/polyMesh/sets (cellSetOption.C:275)'))], \
        {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': set_topo_set()}}


def b_selection_mode(fx, base):
    """selectionMode read from coeffs_ with Enum::get, literally and with no default (cellSetOption.C:362, Enum.C:156-175):
    absent, beside the Coeffs, not a mode, and absent from a limitVelocity: OpenFOAM stops"""
    su, sp = rates(fx)
    src = 'volumeMode specific; sources { U ((%r 0 0) %r); }' % (su, sp)
    missing = (r"Entry 'selectionMode' not found in dictionary", 'selectionMode is required (cellSetOption.C:362)')
    return [arm_of('absent', options('momentum { type vectorSemiImplicitSource; %s }' % src), stop=missing),
            arm_of('besideCoeffs', options('momentum { type vectorSemiImplicitSource; selectionMode all; '
                                           'vectorSemiImplicitSourceCoeffs { %s } }' % src), stop=missing),
            arm_of('notAMode', options('momentum { type vectorSemiImplicitSource; selectionMode bogus; %s }' % src),
                   stop=(r'Lookup:selectionMode enumeration bogus is not in enumeration',
                         'selectionMode is one of seven modes (cellSetOption.C:46-59)')),
            arm_of('limitVelocity', options('limitU { type limitVelocity; max 100; }'), stop=missing)]


def b_cell_zones_match(fx, base):
    """cellZones a wordRes, read when present and not empty, else cellZone, a wordRe; the zones any name matches taken
    (cellSetOption.C:115-126, :284-311, ZoneMesh.C:530-640): `(halfZone noSuchZone)`, `("half.*")` and `cellZone
    "half.*"` select halfZone (wrong: no source). `(half.*)`, a bare word and so a name, `cellZones halfZone;`, a word
    where the list is read, and `(nothing "no.*")`, matching no zone: OpenFOAM stops"""
    at = lambda sel: semi_at(fx, 'selectionMode cellZone; ' + sel)
    return [arm_of('nameMissing', at('cellZones (halfZone noSuchZone);'), NONE),
            arm_of('pattern', at('cellZones ("half.*");'), NONE),
            arm_of('zonePattern', at('cellZone "half.*";'), NONE),
            arm_of('bareDots', at('cellZones (half.*);'),
                   stop=(r'No matching cellZones', 'a bare word is a name, not a pattern (wordRe.H)')),
            arm_of('word', at('cellZones halfZone;'),
                   stop=(r"incorrect first token, expected <int> or '\(', found", 'cellZones is a list (ListIO.C)')),
            arm_of('noneMatch', at('cellZones (nothing "no.*");'),
                   stop=(r'No matching cellZones', 'no name matches a zone (cellSetOption.C:289-300)'))], \
        {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': half_topo_set()}}


TYPES = {
    'fvOptions-cellSetFile': ('any', b_cell_set_file, 'simpleFoam pimpleFoam', False),
    'fvOptions-selectionModeRequired': ('any', b_selection_mode, 'simpleFoam pimpleFoam', False),
    'fvOptions-cellZonesMatch': ('any', b_cell_zones_match, 'simpleFoam pimpleFoam', False),
    'fvOptions-semiSelection': ('any', b_semi_selection, 'simpleFoam pimpleFoam', False),
    'fvOptions-injectionRateSuSpDict': ('any', b_susp_dict, 'simpleFoam pimpleFoam', False),
    'fvOptions-volumeMode': ('any', b_volume_mode, 'simpleFoam pimpleFoam', False),
    'fvOptions-sourcesLiteral': ('any', b_sources_literal, 'simpleFoam pimpleFoam', False),
    'fvOptions-diskDirZero': ('any', b_disk_dir_zero, 'simpleFoam', False),
}
