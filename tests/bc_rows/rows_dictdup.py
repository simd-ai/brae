"""Repeated keywords, #inputMode and #include in system/fvSchemes and system/fvSolution (unit DICTDUP). OpenFOAM v2412 reads
each file as one dictionary and resolves a keyword read twice as it reads: under the default mode (merge, entry.C:42) a
repeated sub-dictionary merges into the first, entry by entry and recursively (entryIO.C:345-372, dictionary.C:806-848),
and any other repeat replaces the first where it stood (dictionary.C:641-670). `#inputMode overwrite` replaces a
sub-dictionary whole, `protect` keeps the first, `warn` keeps the first and reads no further, `error` stops OpenFOAM with
`duplicate entry: <keyword>` (entryIO.C:317-344); #default, #merge, #overwrite, #warn and #error do the same for the one
entry after them (inputMode.C); #remove drops an entry (removeEntry.C); an #include is read where it stands, and an
#inputMode it sets holds after it. foamDictionary -expand of each form is in tests/test_dict_entries.cu.

  fvSchemes-repeatedBlock   a second divSchemes at the end of the file, div(phi,U) (interFoam div(rhoPhi,U)) upwind where
                            the first says linearUpwind; pimpleFoam also a second ddtSchemes, backward; rhoCentralFoam a
                            second interpolationSchemes, its three reconstruct entries upwind. Wrong: the first block alone
  fvSchemes-repeatedKeyword div(phi,U) (div(rhoPhi,U)) written again at the end of divSchemes, upwind. Wrong: the first alone
  fvSchemes-inputMode       overwrite: a second divSchemes without div(phi,U), its `default` upwind, under `#inputMode
                            overwrite` (and the one-entry #overwrite), so div(phi,U) takes the default; remove: the same
                            after `#remove divSchemes`. Wrong: the second merged into the first (linearUpwind). protect: the
                            first block's div(phi,U) upwind, a second linearUpwind under `#inputMode protect` (and the
                            one-entry #default, and `#inputMode warn`). Wrong: the second merged. error: `#inputMode error`
                            before the second block, where OpenFOAM stops. warnBlock: `#inputMode warn` inside divSchemes
                            and its div(phi,U) written again, upwind: OpenFOAM's read of divSchemes ends at the repeat and
                            its `}` stops OpenFOAM with "Unexpected '}' while reading dictionary entry" (entryIO.C:152-158)
  fvSchemes-include         the repeatedBlock arms' second block in system/fvSchemesExtra, #included at the end of the
                            file. Wrong: the first alone. inputMode: `#inputMode protect` in the included file, the
                            protect arm's second block after the #include. Wrong: the included file empty. sincludeEtc:
                            `#sincludeEtc` of a file the etc tree lacks, skipped (includeEtcEntry.C:66-80), before the
                            second block. Wrong: the first alone
  fvSolution-repeatedBlock  a second relaxationFactors { equations { U 0.5; } } (pimpleFoam U 0.9, its first `".*" 0.8`),
                            merged into the first's equations: k and omega (rhoSimpleFoam e) keep ".*". Wrong: the second
                            alone. dimensioned: the same, and gasMixing/injectorPipe's `rhoMin rhoMin [1 -3 0 0 0 0 0] 0.5;`
                            in SIMPLE (pimpleFoam at the top level: its PIMPLE takes no unread entry), whose `0]` is a
                            number and a bracket (ISstream.C:711-790)
  fvSolution-inputMode      overwrite: the same second block under `#inputMode overwrite`. Wrong: merged. protect: under
                            `#inputMode protect`, the first kept. Wrong: merged. error: OpenFOAM stops. warnComment: under
                            `#inputMode warn` after a commented `// #include`, which is no directive: the first kept and
                            the read ended. Wrong: merged
  fvSolution-directiveRefused  `#ifeq 1 1 ... #endif` around a second relaxationFactors in fvSolution, and `#if 1 ... #endif`
                            around a second divSchemes in fvSchemes: directives OpenFOAM runs while it reads, which brae
                            does not, refused by name. OpenFOAM's foamDictionary -expand reads each as its true branch.
                            Refused under BRAE_SIMPLEFOAM_V2 too. bareInclude: `#include fvSchemesExtra` unquoted, which
                            OpenFOAM reads as the file name (includeEntry.C:146), refused by name
  fvSolution-unfollowedRefused  forms brae's reading of the file does not follow, refused by name. scopedRemove: a
                            second relaxationFactors { fields { p 0.3; } } and `#remove relaxationFactors/fields`, where
                            OpenFOAM's word ends at the `/` (wordI.H:66): it removes relaxationFactors and stops at the `/`
                            with "Found / but expected EOF, or perhaps a '}' char" (entryIO.C:174-186). reference: solvers'
                            p written twice and `pFinal { $p; }` after, which OpenFOAM substitutes as merged where it reads
                            it. forward: `pFinal { $p; }` before p, which OpenFOAM has not read yet. instance: p in a second
                            solvers block and `pFinal { $p; }` in a third, which OpenFOAM reads as a new dictionary
                            (entryIO.C:364-370). unscoped: `U $uRelax;` in relaxationFactors and uRelax in SIMPLE: in no
                            open dictionary nor the environment, where OpenFOAM stops (primitiveEntry.C:139-167).
                            unexpanded: `relaxationFactors { ${_${solverName}}; }` beside `solverName simpleFoam;` and a
                            `_simpleFoam` block, which OpenFOAM expands from the dictionary and merges in (entryIO.C:220-
                            236). removed: `$_defaults` after `#remove _defaults`, which OpenFOAM drops as a keyword it
                            cannot find (removeEntry.C:54-87, entryIO.C:274). carried: `$_defaults` holding `#remove
                            equations`, which OpenFOAM ran inside the block, after relaxationFactors' own equations, which
                            the copy would drop. overwrite: `$_defaults` holding equations, after relaxationFactors' own,
                            under #inputMode overwrite, where OpenFOAM merges the two (entryIO.C:265-274). warnInclude:
                            `#inputMode warn` and a second relaxationFactors in an #included file, where OpenFOAM's stop
                            ends the included file's read only (includeEntry.C:166). patternTwice: `"(k|epsilon)"` written
                            twice in one solvers and `"(k|epsilon)Final" { $k; }`, which OpenFOAM substitutes as merged.
                            patternInstance: `"(k|epsilon)"` in a second solvers and `$k` in a third, which OpenFOAM reads
                            as a new dictionary and drops. warnSubstitution: under `#inputMode warn`, a top-level `$_d;`
                            whose solvers the file holds, before relaxationFactors; warnSubstitutionBlock: the same inside
                            a second relaxationFactors, its equations; errorSubstitution: under `#inputMode error`, its
                            relaxationFactors: OpenFOAM adds a substitution's entries without merging there, keeps the
                            first with "Attempt to add entry ... which already exists" and reads on (entryIO.C:265-274,
                            dictionary.C:701-707), where brae's read of the copy stops. oneEntrySubstitution: `#default
                            $_d;` after equations, `_d` holding fields and equations: OpenFOAM keeps the equations there
                            (inputMode.C:139-146), where brae's copy is read under #default for its first entry only.
                            definedProtect: `_d` writing equations twice under `#inputMode protect`, `$_d` after
                            `#inputMode merge`: OpenFOAM substitutes the first equations, as it read `_d`
  fvSolution-executableBlock  lumpedPointMotion's `relaxationFactors { ${_${FOAM_EXECUTABLE}}; }` and `#remove`, read with
                            the solver's name (argList.C:895-896, entryIO.C:222-236). own: a `_<solver>` block of this
                            solver's name, `".*" 0.8`, merged. Wrong: the first alone. other: a block of the other solver's
                            name, which OpenFOAM drops, as its transient run drops `_simpleFoam`. Wrong: merged.
                            afterRemove: a top-level `${_${FOAM_EXECUTABLE}};` on the line after `#remove _unused`,
                            afterInputMode: one after `#inputMode merge` inside a second relaxationFactors, each `_<solver>`
                            `".*" 0.8` merged: the directive reads one word (inputMode.C:119, removeEntry.C:60). Wrong: the
                            first alone. partition (simpleFoam): own, with `brae -partition` run on the case first, which
                            reads fvSolution with the solver's name too
  fvSchemes-executableBlock own: the top-level `${_${FOAM_EXECUTABLE}};` and a `_<solver>` block holding divSchemes, the
                            momentum entry upwind, merged. Wrong: the first alone
  fvSolution-rootReference  slash: `${/relaxU}`, colon: `$:relaxU`, in a second relaxationFactors that writes its own relaxU
                            0.7: the top level's 0.5 (dictionarySearch.C:185-193, 335-347). Wrong: the nearer 0.7
  fvSolution-directiveScope inputMode: `#inputMode merge`, remove: `#remove _unused`, on the line before a `_defaults` block
                            that `relaxationFactors { $_defaults; }` names: the directive reads one word (inputMode.C:119,
                            removeEntry.C:60). Wrong: the block not found and the reference dropped
  fvSolution-substitutedEntry top: `$_common;` at the top level, `_common` holding `kRelax 0.5`, then `".*" $kRelax` in
                            relaxationFactors; block: `$_common;` inside relaxationFactors: OpenFOAM finds kRelax where the
                            substitution put it (dictionary.C:428-436, primitiveEntry.C:127-139). Wrong: 0.7
  fvSolution-oneEntryDropped  #default, #warn, #error or #overwrite before `$_missing;` (default, defaultBraced
                            `${_missing}`, warn, error, overwrite), before an empty `$_d;` (emptyBlock) or a
                            `${_${FOAM_EXECUTABLE}}` the file has no block for (executable), then a second
                            relaxationFactors: the mode is spent on the reference (inputMode.C:139-187) and the second
                            block merges in. Wrong: the mode on it (the
                            first alone; overwrite: the second alone). mergeProtect: `#merge $_missing;` under `#inputMode
                            protect`, the second kept out. Wrong: merged. schemes: `#default $_missing;` before the
                            repeatedBlock arm's second divSchemes. Wrong: the first alone
  fvSolution-substitutedRead  a substitution's entries as OpenFOAM read them where the block is written (primitiveEntry.C:
                            127-139, entryIO.C:265-274, dictionary.C:690-697). patternLeaf: `$_s;` in solvers adding a
                            "(T|e)" block holding pRelTol 0.5, then p's `relTol $pRelTol` takes the top level's 0;
                            patternTop: the same from a top-level `$_d;`. Wrong: relTol 0.5. patternShadow: a loose
                            "(k|epsilon|xx|yy)" in solvers, then `$_s;` adding a tight "(k|epsilon|yy)", and `U { $yy; }`
                            finds the latter. Wrong: U loose. patternOnly: `U { relTol 0.5; $yy; }` after `$_s;` alone.
                            Wrong: U loose. valueShadow: `_base`'s `relTol $rt` beside a top-level rt 0, copied into a p
                            that writes rt 0.5: relTol 0. Wrong: 0.5. valueParent: `_r { p $uR; }` beside a top-level uR
                            0.6, copied into fields under a relaxationFactors writing uR 0.9: p 0.6. Wrong: 0.9.
                            copiedReference: `_d { $xx; }`, which OpenFOAM drops there, copied into U beside a loose
                            "(xx|yy)". Wrong: U loose. evalValue: `kRelax #eval{ 0.25*2 }` substituted whole (a guard:
                            develop reads it so). Wrong: 0.7. twice: `$_a; $_b;` both writing uR, the second kept 0.4;
                            leafTwice: `uR 0.6; uR 0.4;`; afterSubstitution: `$_b;` (uR 0.4) then `uR 0.6;`, the later.
                            Wrong: the other
  fvSolution-substitutedRefused  patternLeaf: p's `$pRelTol` with no top-level pRelTol, only a substituted pattern's, and
                            bodyRemove: `$kRelax` after `$_d;` whose `#remove kRelax` dropped it, where OpenFOAM stops
                            (primitiveEntry.C:139-167); indirectProtect: `_e { $_d; }` and `$_e` under another mode than
                            `_d`'s two equations were resolved in; nestedDefault: `#default $_d;` whose equations, from
                            `$_e` inside it, the block holds; parentPath: `${../_e}`, which brae does not expand, in a
                            file that repeats nothing; leafTwiceProtect: uR written twice under `#inputMode protect`,
                            where OpenFOAM keeps the first: refused by name
  fvSolution-verbatimValue  `_r #eval #{ 0.25*2 #};` and `".*" $_r` in a second relaxationFactors (top), `$/_r` (root),
                            `$:_r` (colon), or `_r` and `$_r` inside it (inBlock): OpenFOAM reads `#{ ... #}` as one
                            verbatim token (ISstream.C:181-215) and substitutes it whole, then evaluates it: 0.5. Wrong: 0.7.
                            shadow: `_a 0.25; _r #eval #{ $_a*2 #};`, the file's only relaxationFactors writing `_a 0.35`
                            and `".*" $_r`; shadowBrace: the same with `#eval{ $_a*2 }`: OpenFOAM expands `$_a` where it
                            reads `_r` (evalEntry.C:105): 0.5. Wrong: 0.7
  fvSolution-oneEntryDirective  a directive after #default or #merge runs under the mode in force, the one-entry mode
                            unspent on it (entryIO.C:193-212). include: `#default #include "fvSolutionExtra"`, the file a
                            second relaxationFactors, merged. Wrong: the first alone. inputMode: `#default #inputMode
                            protect` and `_u 1;` before the second block, kept out. Wrong: merged. remove: `#default
                            #remove U` after the second block's U, the first's kept. merge: `#merge #remove k` after a
                            k 0.5 there, k the first's ".*". Wrong: the entry kept. A repeated block is read as a new
                            dictionary, then merged (entryIO.C:364-370), so its #remove drops its own entries only.
                            schemes: `#default #include "fvSchemesExtra"`, the repeatedBlock arm's second divSchemes,
                            merged. Wrong: the first alone. chain: `#default #merge #include "fvSolutionExtra"`, each mode
                            spent on the next word, the included block merged. includeEnds: an included file holding only
                            `#default`, which reads nothing there (entryIO.C:162-170), before the second block, merged.
                            Wrong: the first alone
  fvSolution-discardedMode  an #inputMode inside a block that #inputMode protect or #default discards as a repeat is not
                            run (entryIO.C:317-336). default: `#default _b { #inputMode protect }`, then `_x 0.6; _x
                            0.5;` and `".*" $_x` in a second relaxationFactors: merged, 0.5. Wrong: 0.6. Refused by
                            name: protect, `_b { #inputMode merge }` repeated under protect, where OpenFOAM keeps the
                            first _x; doubtful, a `$_d;` before the repeat, `_d` holding a `$`, that could write _b;
                            emptySubstitution, the same `$_d;` of an empty `_d`, which writes nothing: the second
                            relaxationFactors kept out. Wrong: merged; braceOnLine, `_b {
                            #inputMode merge }` on one line, where OpenFOAM reads the directive to the line's end, its
                            `}` too (functionEntry.C:56-62), and stops at the file's end. Each `{`, directive and `}` of
                            the other arms on its own line. A discarded block is read with no `$` substitution
                            (entryIO.C:322-335): valueKeyword, `$_v;` (_v a value) in a relaxationFactors protect discards,
                            then k 0.4 in a third. Wrong: k as before. patternRemove: `#remove "_c.*"`, which drops no
                            `_b`, before `_b { #inputMode merge }` under protect: the second relaxationFactors kept out.
                            Wrong: merged. Refused by name: bracedKeyword, `${_v};` there, a string key OpenFOAM
                            compiles as a regular expression and fails on (entryIO.C:63-67)
  fvSolution-scopedNameRefused  names OpenFOAM looks up by scope (dictionarySearch.C:71-260), refused by name: slashValue
                            `$/_v/u`, slashKeyword `$/_lib/strong;`, relativeKeyword `$_lib/strong;`, dotKeyword
                            `$_alt.strong;` where `_alt` is a block, dotdotValue `$..r`, schemesSlash `$/_s/conv` in
                            divSchemes. OpenFOAM's foamDictionary -expand reads each as the scoped entry
  fvSolution-keywordRefused  a `$` keyword OpenFOAM cannot use. value (stop): `_y { $_x; }`, _x a value, patternLeaf
                            (stop): `$_r;` beside a ".*" leaf in _y that matches it first: "Attempt to return primitive
                            entry ... as a sub-dictionary" (primitiveEntry.C:292-298). namesDictionary (stop): `$_n {`
                            naming a block: "Attempt to return stream of primitives from a dictionary entry"
                            (dictionaryEntry.C:70-75). namesExisting: `$_n {` naming equations in a relaxationFactors
                            that holds it, where OpenFOAM warns "Attempt to add entry", ends the block's read and stops
                            at its `}`: refused by name
  fvSolution-namedBlock     `_n _base;` and `relaxationFactors { $_n { equations { k 0.5; } } $_base; }`: `$_n {` writes
                            the block _base (entryIO.C:239-256), which `$_base;` then merges in (dictionary.C:428-436):
                            k 0.5. Wrong: k as before
  fvSolution-inlineExpressionRefused  `".*" ${{ $_r/2 }}` (ratio), `${{ $_r*0.5 }}` (product) and `${{ 0.35*2 }}`
                            (constant), inline expressions OpenFOAM evaluates where it reads them (primitiveEntryIO.C:
                            58-76): refused by name
  fvSolution-scopedKeyword  a quoted keyword holding a `/`, the entry at that path (entryIO.C:286-430):
                            `"divSchemes/div(phi,U)"` upwind, `"relaxationFactors/equations/U" 0.5` (relax), `"SIMPLE/
                            consistent" no` (p and U relaxed by scoped keywords), `"relaxationFactors/fields/p" 0.3`
                            (newPath, its dictionary made), the path from inside relaxationFactors (inBlock) and from
                            SIMPLE by `..` (parent), a block at the path merged (blockValue); pimpleFoam `"PIMPLE/nCorrectors" 1`, and from inside a PIMPLE by `..`.
                            Wrong: the file without it. protect: the replacement under protect, wrong: taken.
                            overwriteBlock: `"relaxationFactors/equations" { U 0.5; }` under overwrite, wrong: merged.
                            madeExists: `"_a/../relaxationFactors/equations/U"`, whose search fails and whose made path
                            holds U, so the add fails and the read ends (dictionary.C:700-707); wrong: U and SIMPLE read
  fvSolution-scopedKeywordRefused  a `$` in a scoped keyword's entry (value), a `$` naming what a scoped keyword wrote
                            (later), a scoped keyword in a block a `$` substitutes (body): refused by name. nonDictionary
                            (stop): `"SIMPLE/consistent/x"`, "Cannot create sub-dictionary entry" (dictionarySearch.C:
                            540-552)
  controlDict-entryDirective  controlDict's deltaT 2 then `#remove deltaT` (and a list), `#inputMode overwrite`, then
                            deltaT 1; deltaT 1 then deltaT 2 under protect or #default; inline: `deltaT ${{ 2/2 }}`,
                            evaluated (evalEntry.C:88-105). Wrong: deltaT 2. protectSubstitution: a `$` keyword under
                            protect, refused by name
  fvSolution-blockTwice     `$_r` naming `_r { U 0.5; }` then `_r { U 0.4; }` (twice), a value then a block (valueFirst),
                            nested blocks merged (nested), the second under overwrite (overwrite), `$_n {` then a literal
                            block of that name (named): OpenFOAM's merged block. Wrong: the first alone. valueLast (stop): a
                            value after the block, "Attempt to return primitive entry"
  fvSolution-oneEntrySemicolon  `#default;` and `#overwrite ;`: the `;` skipped, the next entry read under the mode
                            (entryIO.C:40-54). Wrong: the mode spent on the `;`. brace (stop): `#default }`, "Unexpected '}'
                            while reading dictionary entry" (inputMode.C:139-145)
  fvSolution-caretReference  `U $^_u`, the top level's _u, beside a nearer _u (shadow), and `$^_d;` at a keyword
                            (dictionarySearch.C:315-350). Wrong: the fixture's U, the nearer _u, no k
  fvSolution-oneEntryInclude  `#default;` or `#overwrite ;` before an #include (fvSolution, and fvSchemes): the mode spent
                            on the #include, its file read under the file's mode (inputMode.C:139-145, includeEntry.C:
                            146-163). Wrong: the mode on the included file's first entry
  controlDict-oneEntryInclude  the same in controlDict, `#default;` and `#warn;` before an included `deltaT 1;` after
                            `deltaT 2;`, and plain `#default` (a guard). Wrong: deltaT 2
  controlDict-scopedKeyword  `"/deltaT" 1;` and `"./deltaT" 1;` after deltaT 2 with no directive beside them; before:
                            an unquoted `deltaT/x 2;` before deltaT (a guard). Wrong: deltaT 2. unquotedAfter: `deltaT/x
                            2;` after deltaT, reference: `$deltaT` after `"/deltaT" 1;`, refused by name
  controlDict-refusalNarrowed  a `$` after a #remove naming an entry still there (removeOther, removeLater), or naming
                            one written after a directive's word (removeSwallow, mergeSwallow), or inside a string
                            (string), and `${{ expr }}` read or unread (inline, inlineReference, inlineUnread): read as
                            OpenFOAM does. Wrong: deltaT 2. removed, removedPattern: `$_x` after a #remove naming it,
                            where OpenFOAM stops, refused by name
  controlDict-executableBlock  lumpedPointMotion's `${_${FOAM_EXECUTABLE}};` and `#remove` in controlDict, the `_<solver>`
                            block's deltaT 1, read on the dispatch's first read (argList.C:895-896). Wrong: deltaT 2
  fvSolution-slashKeyword   an unquoted `a/b` keyword, whose word ends at the `/` (wordI.H:59-71): `a` holding `/ b ...`
                            replaces an entry a (dictionary.C:640-660). replaced: a block after it replaces it in turn.
                            Wrong: the blocks merged. before: `SIMPLE/consistent no;` before SIMPLE. Wrong: consistent
                            no. after (SIMPLE, PIMPLE), schemes (divSchemes): left in the dictionary, refused by name
  fvSolution-commentInString  `"relaxationFactors//equations/U" 0.5;` and `"divSchemes//div(phi,U)"` upwind: a `//` in a
                            string is no comment (ISstream.C:909-990). Wrong: the file without them
  zeroU-entryRepeat         0/U's inlet written twice (patchTwice), `#remove bottom` in boundaryField (removePatch) and
                            `#default internalField` after internalField (defaultInternal), which OpenFOAM resolves as it
                            reads: refused by name. twiceSame (inlet twice alike) and helper (a top-level `#remove _h`):
                            read as written (guards). Wrong: inlet at 5 m/s
  fvSchemes-nestedBlock     a sub-dictionary named like a block (nested: `_alt { divSchemes { ... } }`, rhoCentralFoam
                            interpolationSchemes), a longer keyword holding its name (substring: `_divSchemes`), a
                            nested ddtSchemes (ddt: simpleFoam Euler, pimpleFoam backward) and the other solver's
                            `_<solver>` block before this one's
                            (executable): the file's top-level block read (dictionarySearch.C:270-300). Wrong: the
                            sub-dictionary's
  fvSolution-scopedPattern  `"relaxationFactors/equations/\\"(U|k)\\"" 0.5;`, a scoped keyword ending in a pattern
                            (entryIO.C:404-416): k 0.5. Wrong: the file without it
  controlDict-scopedValue   deltaT `$_t/dt`, `${_t/dt}`, `${/_t/dt}`, `$./_t/dt`, `$:_t.dt` and `$_t.dt`: the entry at
                            the path (primitiveEntry.C:127-139, dictionarySearch.C:89-350). Wrong: deltaT 2.
                            notDictionary `$_d/x` with _d a value and dotBraced `${./_t/dt}`, where OpenFOAM stops,
                            refused by name
  fvSolution-scopedValueRefused  `${/_v/u}`, `${../../_v/u}` and `$:_v.u` values in relaxationFactors, refused by name
  controlDict-scopedSubstitution  `${/_t/s};` and `$./_t;` keywords after deltaT 2 add the dictionary's deltaT 1
                            (dictionary.C:415-444). Wrong: deltaT 2. `${./_t};`, a path from the working directory to
                            OpenFOAM, refused by name
  fvSchemes-dictionaryEntry  a scheme entry written as a sub-dictionary, which OpenFOAM's lookup stops on with "Attempt
                            to return stream of primitives from a dictionary entry" (dictionaryEntry.C:70-79): divU
                            `div(phi,U) { type linearUpwind; }`, divDefault and ddtDefault a block's `default { ... }`
                            (simpleFoam also interpolationDefault), looked up as fvSchemes is read (schemesLookupDetail.C:
                            100-122), ddtU (pimpleFoam) `ddt(U) { a 1; }` beside `default Euler`. brae stops with it
  fvSchemes-listBlock       a block inside a list, `_x ( a { b 1; } ddtSchemes { ... } );` before the file's ddtSchemes
                            (ddt: simpleFoam Euler, pimpleFoam backward) and the same for divSchemes (divU, its momentum
                            entry upwind): a list's tokens hold no entry (primitiveEntryIO.C:110-145). Wrong: the list's
  controlDict-conditionalRefused  `#ifeq 1 1` and `#if 1` around writeInterval 20, 5 after `#else`, which OpenFOAM runs as
                            it reads (ifeqEntry.C:280-420, ifEntry.C:75-127), refused by name
  controlDict-forwardRefused  values naming an entry OpenFOAM has not read where they stand (primitiveEntry.C:127-167):
                            forward `deltaT $_b;` before `_b 1;`, forwardPath `_t { dt $_b; }` before it and `deltaT
                            $_t/dt;`, shadowed `_t { dt $_b; _b 1; }` after `_b 2;`, which OpenFOAM reads as 2: refused
                            by name, written after meshing
  controlDict-repeatedPath  deltaT `$_t/dt` after `_t { dt 2; }` and `_t { dt 1; }`, merged as OpenFOAM reads them
                            (entryIO.C:345-372): deltaT 1. Wrong: deltaT 2
  fvSchemes-unusedDictionary  a sub-dictionary named for a term on T, which simpleFoam never looks up, before the
                            statement of its block it holds again (skew mesh): OpenFOAM looks each term's name up and
                            ignores it (schemesLookupDetail.C:76-89). div `div(phi,T) { type upwind; div(phi,U) bounded
                            Gauss upwind; }`, wrong: the momentum entry upwind; laplacian `laplacian(DT,T) { a 1; default
                            Gauss linear uncorrected; }`, wrong: uncorrected; interpolate `interpolate(T)` and `default
                            cubic`, grad `grad(T)` and `default leastSquares`, snGrad `snGrad(T)` and `default
                            uncorrected`, wrong: the inner default. lapNuEff `laplacian(nuEff,U) { a 1; }`, gradP `grad(p) { a 1; }` and
                            fluxHbyA `flux(HbyA) { a 1; }`, looked up, where OpenFOAM stops with "Attempt to return stream
                            of primitives from a dictionary entry" (dictionaryEntry.C:70-79): brae stops with it.
                            pimpleFoam ddt `ddt(T) { a 1; default backward; }` before `default Euler`, wrong: backward;
                            dotInterp `dotInterpolate(S,U_0) { a 1; }`, which ddtCorr looks up (ddtScheme.C:322-332);
                            desFactor `interpolate(DEShybrid:Factor) { a 1; }` under kOmegaSSTDDES and DEShybrid
                            (DEShybrid.H:334). rhoSimpleFoam psiTransonic `interpolate(thermo:psi) { a 1; }` under
                            `transonic yes` (pEqn.H:14-19). Each stops OpenFOAM: brae stops with its message
  fvSchemes-v2Dictionaries  (simpleFoam, run under BRAE_SIMPLEFOAM_V2 as well) laplacian `laplacian(DT,T) { a 1; default
                            Gauss linear uncorrected; }`, which no term looks up (skew mesh; wrong: uncorrected);
                            lapNuEff `laplacian(nuEff,U) { a 1; }`, fluxRequired's and snGradSchemes' `default { a 1; }`,
                            where OpenFOAM stops (dictionaryEntry.C:70-79): brae stops with its message; lapNamed
                            `laplacian(nuEff,U) Gauss linear uncorrected;` beside a corrected default, which OpenFOAM runs
                            with the momentum laplacian alone uncorrected: both drivers hold one setting for every
                            laplacian, and refuse it by name
  fvSchemes-unusedLaplacian  `laplacian(DT,T) Gauss linear uncorrected;` beside a corrected default, on a case with no T
                            (skew mesh): no term looks it up, and OpenFOAM runs every laplacian corrected (wrong:
                            uncorrected); simpleFoam under BRAE_SIMPLEFOAM_V2 as well
  fvSchemes-otherFieldLaplacian  the same entry on rhoSimpleFoam, whose case holds T: no term looks it up, and OpenFOAM
                            runs every laplacian corrected (wrong: uncorrected)
  fvSchemes-defaultDictionary  a block's `default { a 1; }`, which OpenFOAM looks up and stops on as it reads fvSchemes
                            (schemesLookupDetail.C:100-122, schemesLookup.C:74-96): interFoam d2dt2Schemes and divSchemes
                            (written after setFields, which reads fvSchemes), rhoCentralFoam d2dt2Schemes and
                            snGradSchemes, simpleFoam fluxRequired. brae stops with it
  controlDict-inForce       a value naming an entry the file writes again elsewhere, which OpenFOAM takes as read where
                            the value stands (primitiveEntry.C:127-167): rewritten `_d 1; deltaT $_d; _d 2;`, elsewhere
                            `_d 1; deltaT $_d;` and a function object writing `_d 2`, include `_d 1;` from an #include
                            before them: deltaT 1. Wrong: deltaT 2. includeEtc: the mag function object's `writeControl
                            $executeControl;` after its #includeEtc and executeControl written after it (writeTime), whose
                            setting reaches no field. Wrong: deltaT 2

Fail-proof: BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1 hands every reader the two files as written, and each row of the
repeatedBlock, repeatedKeyword, inputMode and include types goes red; BRAE_CONTROL_DICT_MODES_AS_MERGE=1 reads every
#inputMode and one-entry mode as merge, and inputMode's protect, defaultEntry and warn arms and include's inputMode arm,
which read alike as written, go red; BRAE_CONTROL_DICT_BLOCK_TEXT_FIND=1 takes a block for the first text holding its
name, and nestedBlock goes red; BRAE_CONTROL_DICT_SCOPED_PATTERN_REFUSED=1 refuses a scoped keyword ending in a pattern,
and scopedPattern is refused; BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD=1 leaves path values as before,
and scopedValue and scopedValueRefused go red; BRAE_CONTROL_DICT_CONTROL_REPEATS_UNREAD=1 reads controlDict's `$` keywords naming a path by
the one-level merge, and scopedSubstitution goes red;
BRAE_CONTROL_DICT_DIRECTIVE_UNREFUSED=1 lets the directives through, and brae runs on; BRAE_CONTROL_DICT_UNFOLLOWED_
UNREFUSED=1 reads the unfollowed forms as before, and brae runs on; BRAE_CONTROL_DICT_NUMBER_GLUED=1 reads `0]` as one
word, and the dimensioned arm is refused; BRAE_CONTROL_V2_FVSCHEMES_UNREAD=1 under BRAE_SIMPLEFOAM_V2=1 lets the rebuilt
path's scheme helpers fall back past the #if refusal; BRAE_CONTROL_SCHEME_LAP_UNUSED_COUNTED=1 counts a laplacian entry
naming no field of the case as the flow's, and unusedLaplacian is refused; BRAE_CONTROL_SCHEME_LAP_OTHER_FIELD_COUNTED=1
counts one for a field no flow laplacian solves, and otherFieldLaplacian is refused; BRAE_CONTROL_V2_SCHEMES_AS_TEXT=1 under BRAE_SIMPLEFOAM_V2=1 leaves
fvSchemes' sub-dictionaries unrefused and searches laplacianSchemes as text, and v2Dictionaries goes red; BRAE_CONTROL_DICT_NESTED_UNEXPANDED=1 leaves `${_${FOAM_EXECUTABLE}}`
unexpanded, and the executableBlock rows are refused; BRAE_CONTROL_DICT_ROOT_REF_NEAREST=1 takes the nearer relaxU, and
rootReference goes red; BRAE_CONTROL_DICT_DIRECTIVE_SWALLOWS=1 reads a directive line with the entry after it, and
directiveScope and executableBlock's afterRemove and afterInputMode go red; BRAE_CONTROL_DICT_SUBSTITUTED_UNRECORDED=1
leaves a substitution's entries unfound, and substitutedEntry is refused; BRAE_CONTROL_PARTITION_EXECUTABLE_UNSET=1 runs
-partition without the solver's name, and executableBlock's partition arm is refused there;
BRAE_CONTROL_DICT_COMMENTED_INCLUDE=1 takes a commented #include for one, and inputMode's warnComment is refused;
BRAE_CONTROL_DICT_ONE_ENTRY_KEPT=1 keeps the one-entry mode for the entry after the reference, and oneEntryDropped goes
red; BRAE_CONTROL_DICT_SUBSTITUTED_AS_BEFORE=1 records a substitution's entries as before, and substitutedRead's pattern,
evalValue, twice and afterSubstitution arms go red and substitutedRefused's patternLeaf and bodyRemove read on;
BRAE_CONTROL_DICT_BODY_RAW=1 copies a block's text as written, and substitutedRead's value, copiedReference and
afterSubstitution arms go red and indirectProtect reads on; BRAE_CONTROL_DICT_REPEAT_REFUSED=1 refuses a value written
more than once, and substitutedRead's twice, leafTwice and afterSubstitution arms are refused; under
BRAE_CONTROL_DICT_UNFOLLOWED_UNREFUSED=1 every substitutedRefused, scopedNameRefused and keywordRefused arm and
discardedMode's protect, doubtful, braceOnLine and bracedKeyword arms read on; BRAE_CONTROL_DICT_VERBATIM_SPLIT=1
records `#{ ... #}` split at its braces and defers #eval names, and verbatimValue goes red;
BRAE_CONTROL_DICT_ONE_ENTRY_DIRECTIVE=1 reads the directive after a one-entry mode as an entry under it, and
oneEntryDirective goes red; BRAE_CONTROL_DICT_DISCARDED_MODE_READ=1 takes the mode from the discarded block's
#inputMode, and discardedMode's default arm is refused and its protect arm reads on; BRAE_CONTROL_DICT_EVAL_DEFERRED=1
expands an #eval value's `$` names where it is used, and verbatimValue's shadow arms go red;
BRAE_CONTROL_DICT_DISCARDED_SUBSTITUTED=1 substitutes and checks a `$` in a discarded block, and discardedMode's
valueKeyword arm is refused; BRAE_CONTROL_DICT_REPEAT_DOUBTFUL=1 takes any pattern #remove or `$` keyword before a
repeat for doubtful, and patternRemove and emptySubstitution are refused; BRAE_CONTROL_DICT_NAMED_BLOCK_UNRECORDED=1
records the name `$n {` gives as a value, and namedBlock is refused; under BRAE_CONTROL_DICT_UNFOLLOWED_UNREFUSED=1
inlineExpressionRefused reads on; BRAE_CONTROL_DICT_SCOPED_KEY_FLAT=1 reads a quoted `a/b` as a pattern key where it
stands, and scopedKeyword goes red and scopedKeywordRefused reads on; BRAE_CONTROL_DICT_CONTROL_DIRECTIVES_READ=1 reads
controlDict's directives as before, and entryDirective goes red; BRAE_CONTROL_DICT_BLOCK_TWICE_REFUSED=1 refuses a block
written twice for `$name`, and blockTwice is refused; BRAE_CONTROL_DICT_ONE_ENTRY_SEMICOLON=1 spends a one-entry mode on
its `;`, and oneEntrySemicolon goes red; BRAE_CONTROL_DICT_CARET_UNREAD=1 leaves `$^name` as written, and
caretReference goes red; BRAE_CONTROL_DICT_INCLUDE_SEMICOLON_SPENDS=1 spends a one-entry mode on a `;` before an
#include, and oneEntryInclude goes red; BRAE_CONTROL_DICT_CONTROL_SCOPED_UNREAD=1 leaves controlDict's `a/b` keywords
where they stand, and controlDict-scopedKeyword goes red; BRAE_CONTROL_DICT_INLINE_REFUSED=1 refuses controlDict's
`${{ }}` and BRAE_CONTROL_DICT_REMOVE_REF_BROAD=1 any `$` after a #remove there, and refusalNarrowed's arms (and
entryDirective's inline) are refused; BRAE_CONTROL_DISPATCH_EXECUTABLE_LATE=1 leaves FOAM_EXECUTABLE unset for the
dispatch's read, and controlDict-executableBlock is refused; BRAE_CONTROL_DICT_SLASH_KEY_FLAT=1 reads an unquoted `a/b`
as one word, and slashKeyword goes red; BRAE_CONTROL_DICT_COMMENT_IN_STRING=1 takes a `//` in a string for a comment,
and commentInString goes red; BRAE_CONTROL_FIELD_ENTRIES_UNREFUSED=1 reads a field file's repeats and directives as
they stand, and entryRepeat's refusals read on; BRAE_CONTROL_DICT_CONTROL_DIRECTIVE_SWALLOWS=1 reads a controlDict
directive's word and the entry after it as one for `$name`, and refusalNarrowed's swallow arms go red;
BRAE_CONTROL_SCHEME_DICT_ENTRY_DROPPED=1 leaves a block's sub-dictionaries out of its statements, and dictionaryEntry runs
on; BRAE_CONTROL_DICT_PARENS_UNTRACKED=1 reads a list's braces as the file's, and listBlock goes red;
BRAE_CONTROL_DICT_CONTROL_CONDITIONAL_UNREFUSED=1 reads controlDict's conditionals past, and conditionalRefused runs on;
BRAE_CONTROL_DICT_CONTROL_FORWARD_READ=1 takes the entry written last for a value, and forwardRefused runs on;
BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD=1 also turns repeatedPath red; BRAE_CONTROL_SCHEME_SUBDICT_ALL_REFUSED=1
refuses every sub-dictionary in those blocks, and unusedDictionary's run arms are refused; BRAE_CONTROL_SCHEME_INNER_
STATEMENTS_FILED=1 files a sub-dictionary's statements under its block, and its div arm goes red;
BRAE_CONTROL_SCHEME_DEFAULT_DICT_SIMPLE_ONLY=1 leaves interFoam's, rhoCentralFoam's and fluxRequired's defaults unchecked,
and defaultDictionary runs on; BRAE_CONTROL_DICT_CONTROL_IN_FORCE_REFUSED=1 refuses inForce's values, as before;
BRAE_CONTROL_SCHEME_FIELDS_INTERPOLATED_UNNAMED=1 leaves U_0, thermo:psi and DEShybrid:Factor out of the case's fields,
and unusedDictionary's dotInterp, desFactor and psiTransonic arms run on.
rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_schemekeys


def div_u(fx):
    """the momentum convection entry: its key, the fixture's scheme, and its upwind form"""
    if fx['fluid'] == 'twoPhase':
        return 'div(rhoPhi,U)', 'Gauss linearUpwind grad(U)', 'Gauss upwind'
    if fx['transient']:
        return 'div(phi,U)', 'Gauss linearUpwind grad(U)', 'Gauss upwind'
    return 'div(phi,U)', 'bounded Gauss linearUpwind grad(U)', 'bounded Gauss upwind'


def schemes(fx):
    return fixtures.schemes(fx, None)


def solution(fx):
    return fixtures.solution(fx, None)


def one(text, old, new):
    if text.count(old) != 1:
        raise SystemExit('rows_dictdup: the fixture has %d `%s`, not 1' % (text.count(old), old.strip()))
    return text.replace(old, new)


def div_entries(fx):
    """the fixture's divSchemes entries other than default and the momentum one, as written"""
    m = re.search(r'divSchemes\n\{\n(.*?)\n\}', schemes(fx), re.S)
    key = div_u(fx)[0]
    return [l.strip().rstrip(';') for l in m.group(1).splitlines()
            if l.strip() and not l.strip().startswith((key, 'default'))]


def upwind_first(fx):
    """the fixture's fvSchemes with its momentum entry upwind"""
    key, lu, up = div_u(fx)
    return one(schemes(fx), '    %s %s;\n' % (key, lu), '    %s %s;\n' % (key, up))


def second_block(fx):
    """the repeatedBlock arm's second block"""
    key, lu, up = div_u(fx)
    if fx['fluid'] == 'supersonic':
        return 'interpolationSchemes { reconstruct(rho) upwind; reconstruct(U) upwind; reconstruct(T) upwind; }\n'
    return 'divSchemes { %s %s; }\n' % (key, up)


def system_arm(name, field, right, wrong):
    a = rows.arm(name, field, None, [], [])
    a['system'] = right
    a['wrong_system'] = wrong
    return a


def b_repeated_block(fx, base):
    """a second block at the end of fvSchemes. Wrong: the first block alone"""
    s = schemes(fx)
    field = 'U'
    arms = [system_arm('reconstruct' if fx['fluid'] == 'supersonic' else 'divU', field,
                       {'fvSchemes': s + second_block(fx)}, {'fvSchemes': s})]
    if fx['app'] == 'pimpleFoam':
        arms.append(system_arm('ddt', field, {'fvSchemes': s + 'ddtSchemes { default backward; }\n'}, {'fvSchemes': s}))
    return arms


def b_repeated_keyword(fx, base):
    """the momentum entry written again in divSchemes, upwind. Wrong: the first alone"""
    key, lu, up = div_u(fx)
    s = schemes(fx)
    last = '    %s;\n' % div_entries(fx)[-1]
    return [system_arm('divU', 'U', {'fvSchemes': one(s, last, last + '    %s %s;\n' % (key, up))}, {'fvSchemes': s})]


def b_input_mode(fx, base):
    """#inputMode overwrite, protect, warn and error, #overwrite, #default and #remove on a second divSchemes"""
    key, lu, up = div_u(fx)
    s = schemes(fx)
    rest = ''.join(' %s;' % e for e in div_entries(fx))
    # the second block has no momentum entry: replaced, the momentum entry is its default; merged, the first's
    without = 'divSchemes { default %s;%s }\n' % (up, rest)
    arms = []
    for name, directive in (('overwrite', '#inputMode overwrite\n'), ('overwriteEntry', '#overwrite '),
                            ('remove', '#remove divSchemes\n')):
        arms.append(system_arm(name, 'U', {'fvSchemes': s + directive + without}, {'fvSchemes': s + without}))
    first = upwind_first(fx)
    again = 'divSchemes { %s %s; }\n' % (key, lu)
    for name, directive in (('protect', '#inputMode protect\n'), ('defaultEntry', '#default '),
                            ('warn', '#inputMode warn\n')):
        arms.append(system_arm(name, 'U', {'fvSchemes': first + directive + again}, {'fvSchemes': first + again}))
    a = rows.arm('error', 'U', None, [], [])
    a['system'] = {'fvSchemes': s + '#inputMode error\n' + second_block(fx)}
    a['stop'] = (r'duplicate entry: divSchemes', 'entry::New stops on the repeat under #inputMode error')
    arms.append(a)
    last = '    %s;\n' % div_entries(fx)[-1]
    w = rows.arm('warnBlock', 'U', None, [], [])
    w['system'] = {'fvSchemes': one(one(s, 'divSchemes\n{\n', 'divSchemes\n{\n    #inputMode warn\n'), last,
                                    last + '    %s %s;\n' % (key, up))}
    w['stop'] = (r"Unexpected '\}' while reading dictionary entry",
                 "divSchemes' read ends at the repeat under #inputMode warn, and its `}` reaches the top level")
    arms.append(w)
    return arms


def b_include(fx, base):
    """the second block in an #included file. Wrong: the first alone"""
    s = schemes(fx)
    inc = '#include "fvSchemesExtra"\n'
    arms = [system_arm('extra', 'U', {'fvSchemes': s + inc, 'fvSchemesExtra': second_block(fx)}, {'fvSchemes': s}),
            system_arm('sincludeEtc', 'U', {'fvSchemes': s + '#sincludeEtc "caseDicts/noSuchFile"\n' + second_block(fx)},
                       {'fvSchemes': s})]
    if fx['fluid'] != 'supersonic':
        key, lu, up = div_u(fx)
        first = upwind_first(fx) + inc + 'divSchemes { %s %s; }\n' % (key, lu)
        arms.append(system_arm('inputMode', 'U', {'fvSchemes': first, 'fvSchemesExtra': '#inputMode protect\n'},
                               {'fvSchemes': first, 'fvSchemesExtra': '\n'}))
    return arms


def relaxation(fx):
    """the fixture's fvSolution, its relaxation line, and the second block's equations"""
    v = solution(fx)
    line = [l for l in v.splitlines() if l.startswith('relaxationFactors')]
    if len(line) != 1:
        raise SystemExit('rows_dictdup: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % len(line))
    if fx['app'] == 'pimpleFoam':
        first = 'relaxationFactors { equations { ".*" 0.8; } }'
        return v.replace(line[0], first), first, 'U 0.9;'
    return v, line[0], 'U 0.5;'


def b_solution_block(fx, base):
    """a second relaxationFactors, merged into the first. Wrong: the second alone"""
    v, first, eq = relaxation(fx)
    second = 'relaxationFactors { equations { %s } }\n' % eq
    alone = re.sub(r'equations \{[^}]*\}', 'equations { %s }' % eq, first)
    field = 'k' if fx['fluid'] == 'incompressible' else 'e'
    dim = 'rhoMin rhoMin [1 -3 0 0 0 0 0] 0.5; '
    d = one(v, 'SIMPLE { ', 'SIMPLE { ' + dim) if not fx['transient'] else v + dim + '\n'
    return [system_arm('relaxation', field, {'fvSolution': v + second}, {'fvSolution': v.replace(first, alone)}),
            system_arm('dimensioned', field, {'fvSolution': d + second}, {'fvSolution': d.replace(first, alone)})]


def b_solution_mode(fx, base):
    """#inputMode overwrite, protect and error on a second relaxationFactors"""
    v, first, eq = relaxation(fx)
    second = 'relaxationFactors { equations { %s } }\n' % eq
    arms = [system_arm('overwrite', 'k', {'fvSolution': v + '#inputMode overwrite\n' + second}, {'fvSolution': v + second}),
            system_arm('protect', 'k', {'fvSolution': v + '#inputMode protect\n' + second}, {'fvSolution': v + second}),
            system_arm('warnComment', 'k', {'fvSolution': v + '// #include "fvSolutionExtra"\n#inputMode warn\n' + second},
                       {'fvSolution': v + second})]
    a = rows.arm('error', 'k', None, [], [])
    a['system'] = {'fvSolution': v + '#inputMode error\n' + second}
    a['stop'] = (r'duplicate entry: relaxationFactors', 'entry::New stops on the repeat under #inputMode error')
    arms.append(a)
    return arms


def b_directive_refused(fx, base):
    """#ifeq in fvSolution, #if and an unquoted #include in fvSchemes: refused by name"""
    key, lu, up = div_u(fx)
    a = rows.arm('ifeq', 'k', None, [], [])
    a['system'] = {'fvSolution': solution(fx) + '#ifeq 1 1\nrelaxationFactors { equations { U 0.5; } }\n#endif\n'}
    a['refused'] = r'`#ifeq` is a directive OpenFOAM runs while it reads'
    a['refused_under'] = ('BRAE_SIMPLEFOAM_V2', a['refused'])
    b = rows.arm('if', 'U', None, [], [])
    b['system'] = {'fvSchemes': schemes(fx) + '#if 1\ndivSchemes { %s %s; }\n#endif\n' % (key, up)}
    b['refused'] = r'`#if` is a directive OpenFOAM runs while it reads'
    b['refused_under'] = ('BRAE_SIMPLEFOAM_V2', b['refused'])
    c = rows.arm('bareInclude', 'U', None, [], [])
    c['system'] = {'fvSchemes': schemes(fx) + '#include fvSchemesExtra\n', 'fvSchemesExtra': second_block(fx)}
    c['refused'] = r'`#include fvSchemesExtra`: brae expands an #include whose file name is quoted only'
    return [a, b, c]


def refusal_arm(name, system, refused):
    a = rows.arm(name, 'k', None, [], [])
    a['system'] = system
    a['refused'] = refused
    return a


def late_refusal_arm(name, system, refused):
    """a refusal arm whose system files are written after meshing: ones blockMesh stops on, as the solver would"""
    a = refusal_arm(name, {}, refused)
    a['system_late'] = system
    return a


def b_unfollowed_refused(fx, base):
    """`#remove a/b`, a `$` reference OpenFOAM resolves otherwise (to an entry or a pattern written twice, written after
    it, in another instance of a repeated block, in no open dictionary, or dropped by #remove), a block substituted with
    a directive, under #inputMode overwrite, warn or error or #default where the copy repeats a key, or under another
    mode than it was written in, an unexpanded `${...}` and a warn stop in an #included file: refused by name"""
    v = solution(fx)
    p = 'p { solver GAMG; smoother GaussSeidel; %s }' % fixtures.PTIGHT
    ke = '"(k|epsilon)" { solver smoothSolver; smoother symGaussSeidel; nSweeps 1; %s }' % fixtures.TIGHT
    relax = [l for l in v.splitlines() if l.startswith('relaxationFactors')][0]
    return [refusal_arm('scopedRemove', {'fvSolution': v + 'relaxationFactors { fields { p 0.3; } }\n'
                                                          '#remove relaxationFactors/fields\n'},
                        r'`#remove relaxationFactors/fields`: OpenFOAM reads the word before the `/`'),
            refusal_arm('reference', {'fvSolution': v + 'solvers { %s }\nsolvers { p { relTol 0; } }\n'
                                                       'solvers { pFinal { $p; } }\n' % p},
                        r'`\$p` names solvers/p, which the file defines more than once'),
            refusal_arm('forward', {'fvSolution': v + 'solvers { pFinal { $p; } %s }\n' % p},
                        r'`\$p` names solvers/p, which the file defines only after the reference'),
            refusal_arm('instance', {'fvSolution': v + 'solvers { %s }\nsolvers { pFinal { $p; } }\n' % p},
                        r'`\$p` names solvers/p, which another instance of a block written more than once defines'),
            refusal_arm('unscoped', {'fvSolution': v + 'SIMPLE { uRelax 0.5; }\n'
                                                      'relaxationFactors { equations { U $uRelax; } }\n'},
                        r'`\$uRelax` names no entry of the dictionaries open where it is read'),
            refusal_arm('unexpanded', {'fvSolution': v + 'solverName simpleFoam;\n_simpleFoam { equations { U 0.5; } }\n'
                                                        'relaxationFactors { ${_${solverName}}; }\n#remove _simpleFoam\n'},
                        r'`\$\{_\$\{solverName\}\}`, a `\$` reference brae could not expand, is a form'),
            refusal_arm('removed', {'fvSolution': v + '_defaults { equations { U 0.5; } }\n#remove _defaults\n'
                                                     'relaxationFactors { $_defaults; }\n'},
                        r'`\$_defaults` names _defaults, which `#remove _defaults` drops before the reference'),
            refusal_arm('carried', {'fvSolution': v + '_defaults { equations { k 1; } #remove equations }\n'
                                                     'relaxationFactors { equations { ".*" 0.5; } $_defaults; }\n'},
                        r'`\$_defaults` substitutes a block whose body holds a directive, after entries'),
            refusal_arm('overwrite', {'fvSolution': v + '#inputMode overwrite\n_defaults { equations { ".*" 0.5; } }\n'
                                                       'relaxationFactors { equations { U 0.9; } $_defaults; }\n'},
                        r'`\$_defaults` substitutes a block whose dictionary equations the dictionary it is copied '
                        r'into also writes, under #inputMode overwrite'),
            refusal_arm('warnInclude', {'fvSolution': v + '#include "fvSolutionExtra"\n',
                                        'fvSolutionExtra': '#inputMode warn\nrelaxationFactors { equations { U 0.5; } }\n'},
                        r'#inputMode warn stops the read at the repeated `relaxationFactors` in a file that #includes'),
            refusal_arm('patternTwice', {'fvSolution': v + 'solvers { %s "(k|epsilon)" { nSweeps 2; } '
                                                          '"(k|epsilon)Final" { $k; relTol 0; } }\n' % ke},
                        r'`\$k` names solvers/"\(k\|epsilon\)", which the file defines more than once'),
            refusal_arm('patternInstance', {'fvSolution': v + 'solvers { %s }\nsolvers { "(k|epsilon)Final" { $k; } }\n'
                                                             % ke},
                        r'`\$k` names solvers/"\(k\|epsilon\)", which another instance of a block written more than '
                        r'once defines'),
            refusal_arm('warnSubstitution', {'fvSolution': v.replace(relax + '\n', '') + '#inputMode warn\n'
                                                              '_d { solvers { pFinal { solver PCG; preconditioner DIC; } } '
                                                              '}\n$_d;\n' + relax + '\n'},
                        r'`\$_d` substitutes a block whose solvers the dictionary it is copied into holds already, '
                        r'under #inputMode warn'),
            refusal_arm('warnSubstitutionBlock', {'fvSolution': v + '_d { equations { ".*" 0.5; } }\n'
                                                                   'relaxationFactors { #inputMode warn\n'
                                                                   'equations { U 0.9; } $_d; }\n'},
                        r'`\$_d` substitutes a block whose equations the dictionary it is copied into holds already, '
                        r'under #inputMode warn'),
            refusal_arm('errorSubstitution', {'fvSolution': v + '#inputMode error\n'
                                                               '_d { relaxationFactors { equations { ".*" 0.5; } } }\n'
                                                               '$_d;\n'},
                        r'`\$_d` substitutes a block whose relaxationFactors the dictionary it is copied into holds '
                        r'already, under #inputMode error'),
            refusal_arm('oneEntrySubstitution', {'fvSolution': v + '_d { fields { p 1; } equations { ".*" 0.5; } }\n'
                                                                  'relaxationFactors { equations { U 0.9; } '
                                                                  '#default $_d; }\n'},
                        r'`\$_d` substitutes a block whose equations the dictionary it is copied into holds already, '
                        r'under #default'),
            refusal_arm('definedProtect', {'fvSolution': v + '#inputMode protect\n'
                                                            '_d { equations { ".*" 0.5; } equations { ".*" 0.7; } }\n'
                                                            '#inputMode merge\nrelaxationFactors { $_d; }\n'},
                        r'`\$_d` substitutes a block that writes equations twice, resolved under #inputMode protect '
                        r'where the block is written')]


def other_app(fx):
    return 'pimpleFoam' if fx['app'] == 'simpleFoam' else 'simpleFoam'


def b_executable_solution(fx, base):
    """lumpedPointMotion's `relaxationFactors { ${_${FOAM_EXECUTABLE}}; }`: own, a `_<solver>` block of this solver's name,
    merged. Wrong: the first alone. other, a block of the other solver's name, which OpenFOAM drops. Wrong: merged"""
    v = solution(fx)
    first = [l for l in v.splitlines() if l.startswith('relaxationFactors')][0]
    merged = v.replace(first, re.sub(r'"\.\*" [0-9.]+;', '".*" 0.8;', first))
    if merged == v:
        raise SystemExit('rows_dictdup: the fixture\'s relaxation has no ".*" entry')
    def lumped(app):
        return v + ('_%s { equations { ".*" 0.8; } }\nrelaxationFactors { ${_${FOAM_EXECUTABLE}}; }\n#remove _%s\n'
                    % (app, app))
    after_remove = v + ('_%s { relaxationFactors { equations { ".*" 0.8; } } }\n_unused 1;\n#remove _unused\n'
                        '${_${FOAM_EXECUTABLE}};\n' % fx['app'])
    after_mode = v + ('_%s { equations { ".*" 0.8; } }\nrelaxationFactors\n{\n    #inputMode merge\n'
                      '    ${_${FOAM_EXECUTABLE}};\n}\n' % fx['app'])
    arms = [system_arm('own', 'k', {'fvSolution': lumped(fx['app'])}, {'fvSolution': v}),
            system_arm('other', 'k', {'fvSolution': lumped(other_app(fx))}, {'fvSolution': merged}),
            system_arm('afterRemove', 'k', {'fvSolution': after_remove}, {'fvSolution': v}),
            system_arm('afterInputMode', 'k', {'fvSolution': after_mode}, {'fvSolution': v})]
    if fx['app'] == 'simpleFoam':
        arms.append(system_arm('partition', 'k', {'fvSolution': lumped(fx['app'])}, {'fvSolution': v}))
        arms[-1]['brae_first'] = '-partition'
    return arms


def b_executable_schemes(fx, base):
    """lumpedPointMotion's top-level `${_${FOAM_EXECUTABLE}};` beside a `_<solver>` block of this solver's name holding
    divSchemes, the momentum entry upwind, merged. Wrong: the first alone"""
    key, lu, up = div_u(fx)
    s = schemes(fx)
    own = s + ('_%s { divSchemes { %s %s; } }\n${_${FOAM_EXECUTABLE}};\n#remove _%s\n' % (fx['app'], key, up, fx['app']))
    return [system_arm('own', 'U', {'fvSchemes': own}, {'fvSchemes': s})]


def b_root_reference(fx, base):
    """`${/relaxU}` (slash) and `$:relaxU` (colon) in a second relaxationFactors that writes its own relaxU: OpenFOAM takes
    the top level's 0.5 (dictionarySearch.C:185-193, 335-347). Wrong: the nearer 0.7"""
    v = one(solution(fx), 'solvers\n{', 'relaxU 0.5;\nsolvers\n{')
    arms = []
    for name, ref in (('slash', '${/relaxU}'), ('colon', '$:relaxU')):
        text = v + 'relaxationFactors { relaxU 0.7; equations { ".*" %s; } }\n'
        arms.append(system_arm(name, 'k', {'fvSolution': text % ref}, {'fvSolution': text % '0.7'}))
    return arms


def b_substituted_entry(fx, base):
    """`$kRelax` in relaxationFactors after `$_common;` brought `kRelax 0.5` into the top level (top) or into
    relaxationFactors (block): OpenFOAM finds it there (dictionary.C:428-436, primitiveEntry.C:127-139). Wrong: 0.7"""
    v = solution(fx)
    arms = []
    for name, text in (('top', '_common { kRelax 0.5; }\n$_common;\nrelaxationFactors { equations { ".*" %s; } }\n'),
                       ('block', '_common { kRelax 0.5; }\nrelaxationFactors { $_common; equations { ".*" %s; } }\n')):
        arms.append(system_arm(name, 'k', {'fvSolution': v + text % '$kRelax'}, {'fvSolution': v + text % '0.7'}))
    return arms


def b_directive_scope(fx, base):
    """`#inputMode merge` (inputMode) or `#remove` (remove) on the line before a `_defaults` block, and
    `relaxationFactors { $_defaults; }`: the directive reads one word, so `$_defaults` names that block. Wrong: dropped"""
    v = solution(fx)
    arms = []
    for name, line in (('inputMode', '#inputMode merge\n'), ('remove', '_unused 1;\n#remove _unused\n')):
        text = one(v, 'solvers\n{', line + '_defaults { equations { ".*" 0.5; } }\nsolvers\n{')
        arms.append(system_arm(name, 'k', {'fvSolution': text + 'relaxationFactors { $_defaults; }\n'},
                               {'fvSolution': text}))
    return arms


def b_one_entry_dropped(fx, base):
    """#default, #warn, #error, #overwrite and #merge before a `$name;` that adds nothing, then a second block: the mode is
    spent on the reference (inputMode.C:139-187, entryIO.C:265-274) and the second block merges in. Wrong: the mode on
    the second block"""
    v, first, eq = relaxation(fx)
    second = 'relaxationFactors { equations { %s } }\n' % eq
    alone = v.replace(first, re.sub(r'equations \{[^}]*\}', 'equations { %s }' % eq, first))
    arms = []
    for name, ref, wrong in (('default', '#default $_missing;\n', v), ('defaultBraced', '#default ${_missing};\n', v),
                             ('warn', '#warn $_missing;\n', v), ('error', '#error $_missing;\n', v),
                             ('overwrite', '#overwrite $_missing;\n', alone),
                             ('emptyBlock', '_d { }\n#default $_d;\n', v),
                             ('executable', '_%s { relaxationFactors { equations { %s } } }\n'
                              '#default ${_${FOAM_EXECUTABLE}};\n' % (other_app(fx), eq), v)):
        arms.append(system_arm(name, 'k' if name == 'overwrite' else 'U', {'fvSolution': v + ref + second},
                               {'fvSolution': wrong}))
    arms.append(system_arm('mergeProtect', 'U', {'fvSolution': v + '#inputMode protect\n#merge $_missing;\n' + second},
                           {'fvSolution': v + second}))
    s = schemes(fx)
    arms.append(system_arm('schemes', 'U', {'fvSchemes': s + '#default $_missing;\n' + second_block(fx)}, {'fvSchemes': s}))
    return arms


def b_substituted_read(fx, base):
    """a substituted block's entries as OpenFOAM read them where it is written (primitiveEntry.C:127-139, entryIO.C:265-
    274): a pattern's leaves under the pattern only, its references resolved there, a value written twice the last"""
    v = solution(fx)
    p = 'solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol %s; maxIter 5000;'
    ke = 'solver smoothSolver; smoother symGaussSeidel; nSweeps 1; %s'
    loose = ke % 'tolerance 1e-6; relTol 0.5;'
    arms = []
    # patternLeaf: `pRelTol 0.5` inside a substituted "(T|e)" is no solvers entry; patternTop: the same from the top level
    for name, text in (('patternLeaf', 'pRelTol 0;\n_s { "(T|e)" { pRelTol 0.5; } }\nsolvers { $_s; p { %s } }\n'),
                       ('patternTop', 'pRelTol 0;\n_d { solvers { "(T|e)" { pRelTol 0.5; } } }\n$_d;\n'
                                      'solvers { p { %s } }\n')):
        arms.append(system_arm(name, 'p', {'fvSolution': v + text % (p % '$pRelTol')},
                               {'fvSolution': v + text % (p % '0.5')}))
    # patternShadow: `$k` finds the pattern the substitution added last; patternOnly: one no other entry matches
    tight = '_s { "(k|epsilon|yy)" { %s } }\n' % (ke % fixtures.TIGHT)
    arms.append(system_arm('patternShadow', 'U',
                           {'fvSolution': v + tight + 'solvers { "(k|epsilon|xx|yy)" { %s } $_s; U { $yy; } }\n' % loose},
                           {'fvSolution': v + tight + 'solvers { "(k|epsilon|xx|yy)" { %s } $_s; U { $xx; } }\n' % loose}))
    arms.append(system_arm('patternOnly', 'U', {'fvSolution': v + tight + 'solvers { $_s; U { relTol 0.5; $yy; } }\n'},
                           {'fvSolution': v + 'solvers { U { %s } }\n' % loose}))
    # valueShadow: `relTol $rt` in _base resolved where _base is written, not in the p it is copied into
    vs = 'rt 0;\n%ssolvers { p { rt 0.5; %s } }\n'
    arms.append(system_arm('valueShadow', 'p', {'fvSolution': v + vs % ('_base { %s }\n' % (p % '$rt'), '$_base;')},
                           {'fvSolution': v + vs % ('', p % '0.5')}))
    # valueParent: `p $uR` in _r, copied into fields under a relaxationFactors writing uR (solvers takes no value)
    vp = 'uR 0.6;\n_r { p $uR; }\nrelaxationFactors { uR 0.9; fields { %s } }\n'
    arms.append(system_arm('valueParent', 'p', {'fvSolution': v + vp % '$_r;'}, {'fvSolution': v + vp % 'p 0.9;'}))
    # copiedReference: `$xx` in _d, which OpenFOAM drops where _d is written, not resolved where _d is copied
    cp = '_d { $xx; }\nsolvers { "(xx|yy)" { %s } U { %s %s } }\n'
    arms.append(system_arm('copiedReference', 'U', {'fvSolution': v + cp % (loose, ke % fixtures.TIGHT, '$_d;')},
                           {'fvSolution': v + cp % (loose, loose, '')}))
    # evalValue: `kRelax #eval{ 0.25*2 }` substituted whole (a guard: develop reads it so)
    ev = '_common { kRelax #eval{ 0.25*2 }; }\n$_common;\nrelaxationFactors { equations { ".*" %s; } }\n'
    arms.append(system_arm('evalValue', 'k', {'fvSolution': v + ev % '$kRelax'}, {'fvSolution': v + ev % '0.7'}))
    # twice: two substitutions write uR, the second replaces the first; leafTwice: written twice; afterSubstitution: a
    # substitution's uR then one written in the block (dictionary.C:632-708)
    for name, text, right in (('twice', '_a { uR 0.6; }\n_b { uR 0.4; }\n'
                                        'relaxationFactors { $_a; $_b; equations { U %s; } }\n', '0.4'),
                              ('leafTwice', 'relaxationFactors { uR 0.6; uR 0.4; equations { U %s; } }\n', '0.4'),
                              ('afterSubstitution', '_b { uR 0.4; }\n'
                                                    'relaxationFactors { $_b; uR 0.6; equations { U %s; } }\n', '0.6')):
        wrong = '0.4' if right == '0.6' else '0.6'
        arms.append(system_arm(name, 'U', {'fvSolution': v + text % '$uR'}, {'fvSolution': v + text % wrong}))
    return arms


def b_substituted_refused(fx, base):
    """substituted text brae would read otherwise than OpenFOAM, refused by name"""
    v = solution(fx)
    return [refusal_arm('patternLeaf', {'fvSolution': v + '_s { "(T|e)" { pRelTol 0.5; } }\n'
                                                         'solvers { $_s; p { relTol $pRelTol; } }\n'},
                        r'`\$pRelTol` names no entry of the dictionaries open where it is read'),
            refusal_arm('bodyRemove', {'fvSolution': v + '_d { kRelax 0.5; #remove kRelax }\n'
                                                        'relaxationFactors { $_d; equations { ".*" $kRelax; } }\n'},
                        r'`\$kRelax` names no entry of the dictionaries open where it is read'),
            refusal_arm('indirectProtect', {'fvSolution': v + '#inputMode protect\n'
                                                             '_d { equations { ".*" 0.5; } equations { ".*" 0.7; } }\n'
                                                             '_e { $_d; }\n#inputMode merge\nrelaxationFactors { $_e; }\n'},
                        r'`\$_e` substitutes a block that writes equations twice, resolved under #inputMode protect '
                        r'where the block is written'),
            refusal_arm('nestedDefault', {'fvSolution': v + '_e { fields { p 0.7; } }\n_d { $_e; equations { U 0.5; } }\n'
                                                           'relaxationFactors { equations { U 0.9; } fields { p 0.3; } '
                                                           '#default $_d; }\n'},
                        r'`\$_d` substitutes a block whose equations the dictionary it is copied into holds already, '
                        r'under #default'),
            refusal_arm('parentPath', {'fvSolution': v + '_e { relaxationFactors { equations { U 0.5; } } }\n'
                                                        '_d { ${../_e}; }\n$_d;\n'},
                        r'`\$\{\.\./_e\}`, a `\$` reference brae could not expand, would be read as written'),
            refusal_arm('leafTwiceProtect', {'fvSolution': v + 'relaxationFactors { #inputMode protect\n'
                                                              'uR 0.6; uR 0.4; equations { U $uR; } }\n'},
                        r'`\$uR` names relaxationFactors/uR, which the file defines more than once')]


def b_verbatim_value(fx, base):
    """`_r #eval #{ 0.25*2 #};` substituted whole, as one verbatim token (ISstream.C:181-215): 0.5. Wrong: 0.7"""
    v = solution(fx)
    top = '_r #eval #{ 0.25*2 #};\nrelaxationFactors { equations { ".*" %s; } }\n'
    arms = []
    for name, text, ref in (('top', top, '$_r'), ('root', top, '$/_r'), ('colon', top, '$:_r'),
                            ('inBlock', 'relaxationFactors { _r #eval #{ 0.25*2 #}; equations { ".*" %s; } }\n', '$_r')):
        arms.append(system_arm(name, 'k', {'fvSolution': v + text % ref}, {'fvSolution': v + text % '0.7'}))
    # shadow, shadowBrace: `$_a` in `_r`'s #eval expanded where `_r` is read (evalEntry.C:105), not where `$_r` is
    line = [l + '\n' for l in v.splitlines() if l.startswith('relaxationFactors')]
    for name, ev in (('shadow', '#eval #{ $_a*2 #}'), ('shadowBrace', '#eval{ $_a*2 }')):
        text = '_a 0.25;\n_r %s;\nrelaxationFactors { _a 0.35; equations { ".*" %%s; } }\n' % ev
        arms.append(system_arm(name, 'k', {'fvSolution': one(v, line[0], text % '$_r')},
                               {'fvSolution': one(v, line[0], text % '0.7')}))
    return arms


def b_one_entry_directive(fx, base):
    """a directive after #default or #merge runs under the mode in force (entryIO.C:193-212): #include, #inputMode and
    #remove as without the one-entry mode. Wrong: the one-entry mode on the entry after the directive"""
    v, first, eq = relaxation(fx)
    second = 'relaxationFactors { equations { %s } }\n' % eq
    k = 'relaxationFactors { equations { k 0.5; } }\n'
    s = schemes(fx)
    return [system_arm('include', 'U', {'fvSolution': v + '#default #include "fvSolutionExtra"\n',
                                        'fvSolutionExtra': second}, {'fvSolution': v}),
            system_arm('inputMode', 'U', {'fvSolution': v + '#default #inputMode protect\n_u 1;\n' + second},
                       {'fvSolution': v + '_u 1;\n' + second}),
            system_arm('remove', 'U', {'fvSolution': v + 'relaxationFactors { equations { %s #default #remove U } }\n' % eq},
                       {'fvSolution': v + second}),
            system_arm('merge', 'k', {'fvSolution': v + 'relaxationFactors { equations { k 0.5; #merge #remove k } }\n'},
                       {'fvSolution': v + k}),
            system_arm('schemes', 'U', {'fvSchemes': s + '#default #include "fvSchemesExtra"\n',
                                        'fvSchemesExtra': second_block(fx)}, {'fvSchemes': s}),
            system_arm('chain', 'U', {'fvSolution': v + '#default #merge #include "fvSolutionExtra"\n',
                                      'fvSolutionExtra': second}, {'fvSolution': v}),
            system_arm('includeEnds', 'U', {'fvSolution': v + '#include "fvSolutionExtra"\n' + second,
                                            'fvSolutionExtra': '#default\n'}, {'fvSolution': v})]


def b_discarded_mode(fx, base):
    """a block #default or protect discards runs no directive and no `$` (entryIO.C:317-336, functionEntry.C:56-62).
    Refused by name: the same under protect, after a substitution that could make the repeat, with a brace on its line"""
    v = solution(fx)
    twice = '_x 0.6;\n_x 0.5;\n'
    ref = 'relaxationFactors { equations { ".*" %s; } }\n'
    default = '_b { a 1; }\n#default _b\n{\n    #inputMode protect\n}\n' + twice
    protect = '_b { a 1; }\n#inputMode protect\n_b\n{\n    #inputMode merge\n}\n' + twice + '#inputMode merge\n'
    second = ref % '0.5'
    # valueKeyword: `$_v;` in the discarded block left as written; patternRemove: a pattern matching no `_b`
    kprot = '_v 0.5;\n#inputMode protect\nrelaxationFactors\n{\n    $_v;\n}\n#inputMode merge\n'
    first = 'relaxationFactors { equations { U 0.7; } }\n'
    later = 'relaxationFactors { equations { U 0.3; } }\n'
    mrem = '_b { a 1; }\n#remove "_c.*"\n#inputMode protect\n_b\n{\n    #inputMode merge\n}\n'
    return [system_arm('default', 'k', {'fvSolution': v + default + ref % '$_x'}, {'fvSolution': v + default + ref % '0.6'}),
            refusal_arm('protect', {'fvSolution': v + protect + ref % '$_x'},
                        r'`\$_x` names _x, which the file defines more than once'),
            refusal_arm('doubtful', {'fvSolution': v + '_e { }\n_d { $_e; }\n$_d;\n_b { a 1; }\n#inputMode protect\n'
                                                   '_b\n{\n    #inputMode merge\n}\n' + second},
                        r'`#inputMode merge` stands in a block that #inputMode protect or #default may discard'),
            system_arm('emptySubstitution', 'k', {'fvSolution': v + '_d { }\n$_d;\n_b { a 1; }\n#inputMode protect\n'
                                                                '_b\n{\n    #inputMode merge\n}\n' + second},
                       {'fvSolution': v + second}),
            refusal_arm('braceOnLine', {'fvSolution': v + '_b { a 1; }\n#inputMode protect\n_b { #inputMode merge }\n'
                                                      + second},
                        r'`#inputMode merge \}` stands in a block that #inputMode protect or #default discards'),
            system_arm('valueKeyword', 'k', {'fvSolution': v + kprot + 'relaxationFactors { equations { k 0.4; } }\n'},
                       {'fvSolution': v + kprot}),
            refusal_arm('bracedKeyword', {'fvSolution': v + kprot.replace('$_v;', '${_v};')
                                                        + 'relaxationFactors { equations { k 0.4; } }\n'},
                        r'`\$\{_v\}` as a keyword in a block #inputMode protect or #default discards'),
            system_arm('patternRemove', 'U', {'fvSolution': v + first + mrem + later}, {'fvSolution': v + first + later})]


def b_scoped_name_refused(fx, base):
    """`$a/b`, `$/a/b`, `$a.b` and `$..a`, which OpenFOAM looks up by scope (dictionarySearch.C:71-260): refused by name"""
    v = solution(fx)
    key, lu, up = div_u(fx)
    s = schemes(fx)
    path = r'names an entry by its path'
    dotted = r', a dotted name '
    return [refusal_arm('slashValue', {'fvSolution': v + '_v { u 0.5; }\n'
                                                      'relaxationFactors { equations { ".*" $/_v/u; } }\n'},
                        r'`\$/_v/u` ' + path),
            refusal_arm('slashKeyword', {'fvSolution': v + '_lib { strong { ".*" 0.5; } }\n'
                                                          'relaxationFactors { equations { $/_lib/strong; } }\n'},
                        r'`\$/_lib/strong` ' + path),
            refusal_arm('relativeKeyword', {'fvSolution': v + 'relaxationFactors { equations { '
                                                             '_lib { strong { ".*" 0.5; } } '
                                                             '$_lib/strong; } }\n'},
                        r'`\$_lib/strong` ' + path),
            refusal_arm('dotKeyword', {'fvSolution': v + 'relaxationFactors { equations { _alt { strong { ".*" 0.5; } } '
                                                        '$_alt.strong; } }\n'},
                        r'`\$_alt\.strong`' + dotted),
            refusal_arm('dotdotValue', {'fvSolution': v + 'relaxationFactors { r 0.5; equations { ".*" $..r; } }\n'},
                        r'`\$\.\.r`' + dotted),
            refusal_arm('schemesSlash', {'fvSchemes': s + '_s { conv %s; }\ndivSchemes { %s $/_s/conv; }\n' % (up, key)},
                        r'`\$/_s/conv` ' + path)]


def stop_arm(name, field, system, pattern, what):
    a = rows.arm(name, field, None, [], [])
    a['system'] = system
    a['stop'] = (pattern, what)
    return a


def b_keyword_refused(fx, base):
    """a `$` keyword naming a value or a pattern leaf, `$n {` naming a block, where OpenFOAM stops, and `$n {` naming an
    entry the dictionary holds, refused by name"""
    v = solution(fx)
    prim = r'Attempt to return primitive entry'
    return [stop_arm('value', 'k', {'fvSolution': v + '_x 0.5;\n_y { $_x; }\n'}, prim,
                     'a keyword substitution of a value takes it as a dictionary'),
            stop_arm('patternLeaf', 'k', {'fvSolution': v + '_r { k 0.5; }\n_y { ".*" 0.6; $_r; }\n'}, prim,
                     'the ".*" leaf matches `_r` first, and a keyword substitution takes it as a dictionary'),
            stop_arm('namesDictionary', 'k', {'fvSolution': v + '_n { a 1; }\nrelaxationFactors { $_n { ".*" 0.5; } }\n'},
                     r'Attempt to return stream of primitives from a dictionary entry',
                     '`$_n {` takes a block name from a dictionary'),
            refusal_arm('namesExisting', {'fvSolution': v + 'relaxationFactors { equations { U 0.5; } _n equations; '
                                                           '$_n { k 0.5; } }\n'},
                        r'`\$_n` before a block names equations, which the dictionary holds already')]


def b_named_block(fx, base):
    """`$_n {` writes a block named by _n's value (entryIO.C:239-256), whose entries `$_base;` merges in: k 0.5"""
    v = solution(fx)
    text = '_n _base;\nrelaxationFactors { $_n { equations { k 0.5; } } %s}\n'
    return [system_arm('merged', 'k', {'fvSolution': v + text % '$_base; '}, {'fvSolution': v + text % ''})]


def b_scoped_keyword(fx, base):
    """a quoted keyword holding a `/` writes the entry at that path (entryIO.C:286-430): replaced or merged where found,
    its dictionaries made where not. Wrong: the file without it (protect: the replacement taken; overwriteBlock: merged)"""
    v = solution(fx)
    s = schemes(fx)
    key, lu, up = div_u(fx)
    arms = [system_arm('div', 'U', {'fvSchemes': s + '"divSchemes/%s" %s;\n' % (key, up)}, {'fvSchemes': s})]
    if fx['transient']:
        arms.append(system_arm('pimple', 'U', {'fvSolution': v + '"PIMPLE/nCorrectors" 1;\n'}, {'fvSolution': v}))
        arms.append(system_arm('pimpleInBlock', 'U', {'fvSolution': v + 'PIMPLE { "../PIMPLE/nCorrectors" 1; }\n'},
                               {'fvSolution': v}))
        return arms
    half = '"relaxationFactors/equations/U" 0.5;\n'
    eq = 'relaxationFactors { equations { U 0.5; ".*" 0.9; } }\n'
    # SIMPLE's p unrelaxed under `consistent no` diverges in both codes (rows_smisc.py)
    stable = '"relaxationFactors/fields/p" 0.3;\n"relaxationFactors/equations/U" 0.7;\n'
    arms += [system_arm('relax', 'U', {'fvSolution': v + half}, {'fvSolution': v}),
             system_arm('simple', 'U', {'fvSolution': v + stable + '"SIMPLE/consistent" no;\n'},
                        {'fvSolution': v + stable}),
             system_arm('newPath', 'U', {'fvSolution': v + '"relaxationFactors/fields/p" 0.3;\n'}, {'fvSolution': v}),
             system_arm('inBlock', 'U', {'fvSolution': v + 'relaxationFactors { "equations/U" 0.5; }\n'},
                        {'fvSolution': v}),
             system_arm('parent', 'U', {'fvSolution': v + 'SIMPLE { "../relaxationFactors/equations/U" 0.5; }\n'},
                        {'fvSolution': v}),
             system_arm('blockValue', 'U', {'fvSolution': v + '"relaxationFactors/equations" { U 0.5; }\n'},
                        {'fvSolution': v}),
             system_arm('protect', 'U', {'fvSolution': v + '#inputMode protect\n' + half + '#inputMode merge\n'},
                        {'fvSolution': v + eq}),
             system_arm('overwriteBlock', 'U', {'fvSolution': v + '#inputMode overwrite\n'
                                                              '"relaxationFactors/equations" { U 0.5; }\n'},
                        {'fvSolution': v + '"relaxationFactors/equations" { U 0.5; }\n'}),
             system_arm('madeExists', 'U', {'fvSolution': v + '"_a/../relaxationFactors/equations/U" 0.5;\n'
                                                          '"SIMPLE/consistent" no;\n'},
                        {'fvSolution': v + half + '"SIMPLE/consistent" no;\n'})]
    return arms


def b_scoped_keyword_refused(fx, base):
    """a `$` in or after a scoped keyword's entry, and a scoped keyword in a substituted block, which OpenFOAM reads in
    the dictionary the path names: refused by name. nonDictionary: a path through a value, where OpenFOAM stops"""
    v = solution(fx)
    said = r'stands in an entry a scoped keyword writes'
    return [refusal_arm('value', {'fvSolution': v + '_u 0.5;\n"relaxationFactors/equations/U" $_u;\n'}, said),
            refusal_arm('later', {'fvSolution': v + '_u 0.9;\n"/_u" 0.5;\nrelaxationFactors { equations { U $_u; } }\n'},
                        r'`\$_u` names _u, which a scoped keyword writing _u changes before the reference'),
            refusal_arm('body', {'fvSolution': v + '_d { "equations/U" 0.5; }\nrelaxationFactors { $_d; }\n'},
                        r'`\$_d` names _d, which a scoped keyword writing _d/equations/U changes before the reference'),
            stop_arm('nonDictionary', 'U', {'fvSolution': v + '"SIMPLE/consistent/x" 1;\n'},
                     r"Cannot create sub-dictionary entry 'consistent'",
                     'the path runs through the value consistent')]


def control_base(fx):
    """the fixture's controlDict written at run times, and the same with deltaT 2"""
    c = fixtures.control_dict(fx, 20, [20], 1).replace('writeControl timeStep;', 'writeControl runTime;')
    return c, one(c, 'deltaT 1;\n', 'deltaT 2;\n')


def b_control_directive(fx, base):
    """controlDict's #remove, #inputMode and one-entry modes, run as OpenFOAM reads (entryIO.C:193-212): deltaT 1, and
    inline: `${{ 2/2 }}` evaluated (evalEntry.C:88-105). Wrong: deltaT 2. Refused by name: a `$` substitution under
    protect"""
    c, wrong = control_base(fx)
    arms = []
    for name, text in (('remove', 'deltaT 2;\n#remove deltaT\ndeltaT 1;\n'),
                       ('removeList', 'deltaT 2;\n#remove (startTime deltaT)\nstartTime 0;\ndeltaT 1;\n'),
                       ('overwrite', 'deltaT 2;\n#inputMode overwrite\ndeltaT 1;\n'),
                       ('protect', 'deltaT 1;\n#inputMode protect\ndeltaT 2;\n#inputMode merge\n'),
                       ('default', 'deltaT 1;\n#default deltaT 2;\n')):
        arms.append(system_arm(name, 'U', {'controlDict': one(c, 'deltaT 1;\n', text)}, {'controlDict': wrong}))
    arms.append(system_arm('inline', 'U', {'controlDict': one(c, 'deltaT 1;\n', 'deltaT ${{ 2/2 }};\n')},
                           {'controlDict': wrong}))
    arms.append(refusal_arm('protectSubstitution', {'controlDict': c + '_d { deltaT 2; }\n#inputMode protect\n$_d;\n'},
                            r'holds a `\$` substitution and an input mode other than merge'))
    return arms


def b_block_twice(fx, base):
    """`$name` naming a block written twice: the second merged into the first, recursively (entryIO.C:364-370,
    dictionary.C:806-848), a value before it replaced (dictionary.C:641-670), under overwrite the first cleared. The
    fixture's relaxationFactors is replaced, so no ".*" there matches the name (dictionary.C:430)"""
    v, line, _ = relaxation(fx)
    v = one(v, line + '\n', '')
    ref = 'relaxationFactors { equations { $_r; "(k|omega)" 0.9; } }\n'
    lone = 'relaxationFactors { equations { %s "(k|omega)" 0.9; } }\n'
    return [system_arm('twice', 'U', {'fvSolution': v + '_r { U 0.5; }\n_r { U 0.4; }\n' + ref},
                       {'fvSolution': v + lone % 'U 0.5;'}),
            system_arm('valueFirst', 'U', {'fvSolution': v + '_r 0.5;\n_r { U 0.4; }\n' + ref}, {'fvSolution': v + lone % ''}),
            system_arm('nested', 'k', {'fvSolution': v + '_r { equations { U 0.5; } }\n_r { equations { k 0.4; } }\n'
                                                       'relaxationFactors { $_r; }\n'},
                       {'fvSolution': v + 'relaxationFactors { equations { k 0.4; } }\n'}),
            system_arm('overwrite', 'k', {'fvSolution': v + '_r { U 0.4; k 0.3; }\n#inputMode overwrite\n_r { U 0.4; }\n'
                                                          '#inputMode merge\nrelaxationFactors { equations { $_r; } }\n'},
                       {'fvSolution': v + 'relaxationFactors { equations { U 0.4; k 0.3; } }\n'}),
            system_arm('named', 'U', {'fvSolution': v + line + '\n_n _us;\n$_n { solver smoothSolver; '
                                                      'smoother symGaussSeidel; tolerance 1e-13; }\n_us { relTol 0.5; }\n'
                                                      'solvers { U { $_us; } }\n'},
                       {'fvSolution': v + line + '\nsolvers { U { solver smoothSolver; smoother symGaussSeidel; '
                                          'tolerance 1e-13; relTol 0; } }\n'}),
            stop_arm('valueLast', 'U', {'fvSolution': v + '_r { U 0.5; }\n_r 0.4;\n' + ref},
                     r'Attempt to return primitive entry', 'the value written last replaced the block')]


def b_one_entry_semicolon(fx, base):
    """#default, #overwrite: the entry after the `;` (entryIO.C:40-54). Wrong: the mode spent on the `;`. brace: `#default`
    before its dictionary's `}`, where OpenFOAM stops"""
    v = solution(fx)
    second = 'relaxationFactors { equations { U 0.5; } }\n'
    return [system_arm('inBlock', 'U', {'fvSolution': one(v, 'equations { U 0.9;', 'equations { U 0.9; #default; U 0.5;')},
                       {'fvSolution': one(v, 'equations { U 0.9;', 'equations { U 0.5;')}),
            system_arm('top', 'U', {'fvSolution': v + '#default;\n' + second}, {'fvSolution': v + second}),
            system_arm('overwrite', 'k', {'fvSolution': v + '#overwrite ;\n' + second}, {'fvSolution': v + second}),
            stop_arm('brace', 'U', {'fvSolution': one(v, '".*" 0.9; } }', '".*" 0.9; #default } }')},
                     r"Unexpected '\}' while reading dictionary entry", '`#default` finds the `}` of equations')]


def b_caret_reference(fx, base):
    """`$^name`, the top level's entry (dictionarySearch.C:315-350), U's relaxation from it. Wrong: the fixture's U, the
    nearer _u, no k"""
    v = solution(fx)
    top = lambda t, entry: one(t, 'solvers\n{\n', entry + 'solvers\n{\n')
    t = top(v, '_u 0.5;\n')
    eq = 'relaxationFactors { equations { U 0.9;'
    near = 'relaxationFactors { _u 0.7; equations { U %s;'
    return [system_arm('value', 'U', {'fvSolution': one(t, eq, eq.replace('0.9', '$^_u'))}, {'fvSolution': v}),
            system_arm('shadow', 'U', {'fvSolution': one(t, eq, near % '$^_u')}, {'fvSolution': one(t, eq, near % '$_u')}),
            system_arm('keyword', 'k', {'fvSolution': one(top(v, '_d { k 0.5; }\n'), 'equations { U 0.9;',
                                                          'equations { U 0.9; $^_d;')},
                       {'fvSolution': v})]


def b_inline_expression_refused(fx, base):
    """`${{ expr }}`, which OpenFOAM evaluates where it reads the entry (primitiveEntryIO.C:58-76): refused by name"""
    v = solution(fx)
    text = '_r 1.4;\nrelaxationFactors { equations { ".*" %s; } }\n'
    said = r'`\$\{\{ %s \}\}` is an inline expression'
    return [refusal_arm(name, {'fvSolution': v + text % ('${{ %s }}' % expr)}, said % re.escape(expr))
            for name, expr in (('ratio', '$_r/2'), ('product', '$_r*0.5'), ('constant', '0.35*2'))]


def b_one_entry_include(fx, base):
    """`#default;` or `#overwrite ;` before an #include: the keyword read past the `;` (entryIO.C:40-54) is the
    #include, which spends the mode and reads its file under the file's own (inputMode.C:139-145, includeEntry.C:
    146-163). Wrong: the mode on the included file's first entry"""
    v = solution(fx)
    s = schemes(fx)
    second = 'relaxationFactors { equations { U 0.5; } }\n'
    alone = one(v, 'relaxationFactors { equations { U 0.9; ".*" 0.9; } }', second.strip())
    return [system_arm('default', 'U', {'fvSolution': v + '#default;\n#include "fvSolutionExtra"\n',
                                        'fvSolutionExtra': second}, {'fvSolution': v}),
            system_arm('overwrite', 'k', {'fvSolution': v + '#overwrite ;\n#include "fvSolutionExtra"\n',
                                          'fvSolutionExtra': second}, {'fvSolution': alone}),
            system_arm('schemes', 'U', {'fvSchemes': s + '#default;\n#include "fvSchemesExtra"\n',
                                        'fvSchemesExtra': second_block(fx)}, {'fvSchemes': s})]


def b_control_one_entry_include(fx, base):
    """controlDict's `deltaT 2;`, then `#default;` or `#warn;` and an #include holding `deltaT 1;`: the mode is spent on
    the #include and the included deltaT merges in (entryIO.C:40-54, inputMode.C:139-185): deltaT 1. plain: `#default`
    without the `;` (a guard). Wrong: deltaT 2"""
    c, wrong = control_base(fx)
    extra = {'controlDictExtra': 'deltaT 1;\n'}
    return [system_arm(name, 'U', dict(extra, controlDict=wrong + text + '#include "controlDictExtra"\n'),
                       {'controlDict': wrong})
            for name, text in (('default', '#default;\n'), ('warn', '#warn;\n'), ('plain', '#default '))]


def b_control_scoped(fx, base):
    """controlDict's keywords holding a `/` with no directive beside them. top: `"/deltaT" 1;` and relative:
    `"./deltaT" 1;` after `deltaT 2;` replace it (entryIO.C:286-379, dictionarySearch.C:179-260). before: an unquoted
    `deltaT/x 2;` before `deltaT 1;`, whose word ends at the `/` (wordI.H:59-71) and which deltaT replaces (a guard).
    Wrong: deltaT 2. Refused by name: unquotedAfter, an unquoted `deltaT/x 2;` after deltaT, which leaves OpenFOAM's
    deltaT `/ x 2`, where blockMesh stops ("Wrong token type - expected scalar value, ... punctuation '/'"), so the file
    is written after meshing; reference, a `$deltaT` after `"/deltaT" 1;`, which brae substitutes before it reads the
    keyword"""
    c, wrong = control_base(fx)
    at = lambda text: {'controlDict': one(c, 'deltaT 1;\n', text)}
    return [system_arm('top', 'U', at('deltaT 2;\n"/deltaT" 1;\n'), {'controlDict': wrong}),
            system_arm('relative', 'U', at('deltaT 2;\n"./deltaT" 1;\n'), {'controlDict': wrong}),
            system_arm('before', 'U', at('deltaT/x 2;\ndeltaT 1;\n'), {'controlDict': wrong}),
            late_refusal_arm('unquotedAfter', at('deltaT 1;\ndeltaT/x 2;\n'),
                             r"the keyword `deltaT/x`: OpenFOAM's word ends at the `/`"),
            refusal_arm('reference', at('deltaT 2;\n"/deltaT" 1;\n_w $deltaT;\n'),
                        r'a `\$` reference `\$deltaT` to what the keyword `"/deltaT"` writes')]


def b_control_narrowed(fx, base):
    """controlDict forms read as OpenFOAM reads them: removeOther, a `$` after a #remove naming an entry still there;
    removeLater, a `$_x` after `#remove _a` and before `#remove _x`, read before _x is taken; removeSwallow,
    mergeSwallow: `_d 1;` after `#remove _x` or `#inputMode merge`, an entry of its own (removeEntry.C:60, inputMode.C:
    119) that replaces `_d 2;` before `$_d` reads it; string, one inside a string; inline, inlineReference: `${{ expr }}` evaluated where its entry is read (evalEntry.C:
    88-105), and inlineUnread, in an entry no solver reads. Wrong: deltaT 2. Refused by name: removed, removedPattern, a
    `$` naming an entry a #remove before it took away, where OpenFOAM stops (removeEntry.C:54-87, primitiveEntry.C:
    139-167; blockMesh: "Illegal dictionary entry or environment variable name _x"), written after meshing"""
    c, wrong = control_base(fx)
    at = lambda text: {'controlDict': one(c, 'deltaT 1;\n', text)}
    return [system_arm('removeOther', 'U', at('_d 1;\n_x 1;\n#remove _x;\ndeltaT $_d;\n'), {'controlDict': wrong}),
            system_arm('removeLater', 'U', at('_a 1;\n#remove _a\n_x 1;\ndeltaT $_x;\n#remove _x\n'),
                       {'controlDict': wrong}),
            system_arm('removeSwallow', 'U', at('_d 2;\n_x 1;\n#remove _x\n_d 1;\ndeltaT $_d;\n'),
                       {'controlDict': wrong}),
            system_arm('mergeSwallow', 'U', at('_d 2;\n#inputMode merge\n_d 1;\ndeltaT $_d;\n'), {'controlDict': wrong}),
            system_arm('string', 'U', at('_x 1;\n#remove _x\ndeltaT 1;\n_s "$_x/a";\n'), {'controlDict': wrong}),
            system_arm('inline', 'U', at('deltaT ${{ 3 - 2 }};\n'), {'controlDict': wrong}),
            system_arm('inlineReference', 'U', at('_d 0.5;\ndeltaT ${{ 2*$_d }};\n'), {'controlDict': wrong}),
            system_arm('inlineUnread', 'U', {'controlDict': c + '_n ${{ 2*5 }};\n'}, {'controlDict': wrong}),
            late_refusal_arm('removed', at('_x 1;\n#remove _x\ndeltaT $_x;\n'),
                             r'a `\$` reference `\$_x` after `#remove _x`, which names it'),
            late_refusal_arm('removedPattern', at('_x 1;\n#remove "_.*"\ndeltaT ${_x};\n'),
                             r'a `\$` reference `\$\{_x\}` after `#remove "_\.\*"`, which names it')]


def b_control_executable(fx, base):
    """lumpedPointMotion's `${_${FOAM_EXECUTABLE}};` and `#remove` in controlDict, read with the solver's name on the
    first read (argList.C:895-896, entryIO.C:222-236): the `_<solver>` block's deltaT 1 over deltaT 2. Wrong: deltaT 2"""
    c, wrong = control_base(fx)
    own = '_%s { deltaT 1; }\n${_${FOAM_EXECUTABLE}};\n#remove _%s\n' % (fx['app'], fx['app'])
    return [system_arm('own', 'U', {'controlDict': wrong + own}, {'controlDict': wrong})]


def b_slash_keyword(fx, base):
    """an unquoted keyword holding a `/`: OpenFOAM's word ends at the `/` (wordI.H:59-71), and the word before it is a
    primitive entry holding `/ ...` (ISstream.C:590), which replaces an entry of that name (dictionary.C:640-660).
    replaced: a block written after it replaces it in turn, so the block before is gone. Wrong: the two blocks merged.
    before (simpleFoam): `SIMPLE/consistent no;` before SIMPLE, which replaces it. Wrong: consistent no. Refused by name:
    one no later entry replaces, OpenFOAM's entry a `/ ...` where a block belongs (simpleFoam SIMPLE and divSchemes,
    pimpleFoam PIMPLE)"""
    v = solution(fx)
    said = r"the keyword `%s`: OpenFOAM's word ends at the `/`"
    if fx['transient']:
        later = 'PIMPLE { nOuterCorrectors 1; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }\n'
        return [system_arm('replaced', 'U', {'fvSolution': v + 'PIMPLE/x 1;\n' + later}, {'fvSolution': v + later}),
                refusal_arm('after', {'fvSolution': v + 'PIMPLE/nCorrectors 1;\n'}, said % 'PIMPLE/nCorrectors')]
    line = 'relaxationFactors { equations { U 0.9; ".*" 0.9; } }'
    first = one(v, line, 'relaxationFactors { fields { p 0.9; } equations { U 0.9; ".*" 0.9; } }')
    stable = one(v, line, 'relaxationFactors { fields { p 0.3; } equations { U 0.7; ".*" 0.9; } }')
    return [system_arm('replaced', 'U', {'fvSolution': first + 'relaxationFactors/x 1;\n' + line + '\n'},
                       {'fvSolution': first + line + '\n'}),
            system_arm('before', 'U', {'fvSolution': one(stable, 'SIMPLE {', 'SIMPLE/consistent no;\nSIMPLE {')},
                       {'fvSolution': one(stable, 'consistent yes;', 'consistent no;')}),
            refusal_arm('after', {'fvSolution': stable + 'SIMPLE/consistent no;\n'}, said % 'SIMPLE/consistent'),
            refusal_arm('schemes', {'fvSchemes': schemes(fx) + 'divSchemes/x none;\n'}, said % 'divSchemes/x')]


def b_comment_in_string(fx, base):
    """a `//` inside a quoted keyword is no comment (ISstream.C:909-990): `"relaxationFactors//equations/U" 0.5;` and
    `"divSchemes//div(phi,U)"` upwind write the entries at those paths (dictionarySearch.C:179-260). Wrong: the file
    without them"""
    v = solution(fx)
    s = schemes(fx)
    key, lu, up = div_u(fx)
    return [system_arm('relax', 'U', {'fvSolution': v + '"relaxationFactors//equations/U" 0.5;\n'}, {'fvSolution': v}),
            system_arm('div', 'U', {'fvSchemes': s + '"divSchemes//%s" %s;\n' % (key, up)}, {'fvSchemes': s})]


def b_field_entries(fx, base):
    """0/U's repeats and entry directives, which OpenFOAM resolves as it reads and brae's field reader does not, refused
    by name: patchTwice, inlet written twice, the second at 5 m/s, which OpenFOAM merges in (dictionary.C:806-848);
    removePatch, `#remove bottom` in boundaryField and bottom written again; defaultInternal, `#default internalField`
    after internalField, which OpenFOAM keeps out (inputMode.C:139-145). Read as written (guards: develop reads both so):
    twiceSame, inlet written twice alike; helper, a top-level `#remove` of an entry no reader takes. Wrong: inlet at
    5 m/s"""
    u = base['U']
    inlet = u['patches']['inlet']
    half = inlet.replace('(10.0 0 0)', '(5.0 0 0)')
    if half == inlet:
        raise SystemExit('rows_dictdup: the fixture\'s inlet has no (10.0 0 0)')
    slow = [('U', 'inlet', half)]
    twice = rows.arm('patchTwice', 'U', 'inlet', [('U', 'inlet', inlet + ' }\n    inlet\n    { ' + half)], slow)
    twice['refused'] = r'boundaryField/inlet written twice'
    removed = rows.arm('removePatch', 'U', 'bottom',
                       [('U', 'bottom', 'type slip;'),
                        ('U', 'frontAndBack', 'type empty; }\n    #remove bottom\n    bottom\n    { type noSlip;')], slow)
    removed['refused'] = r'`#remove` in boundaryField'
    dflt = rows.arm('defaultInternal', 'U', None, [], slow)
    dflt['internal'] = {'U': u['internal'] + ';\n#default internalField uniform (5.0 0 0)'}
    dflt['refused'] = r'`#default` and `internalField` written twice'
    same = rows.arm('twiceSame', 'U', 'inlet', [('U', 'inlet', inlet + ' }\n    inlet\n    { ' + inlet)], slow)
    helper = rows.arm('helper', 'U', None, [], slow)
    helper['internal'] = {'U': u['internal'] + ';\n_h 1;\n#remove _h'}
    return [twice, removed, dflt, same, helper]


def b_nested_block(fx, base):
    """a block of fvSchemes is the file's top-level entry of that name (dictionarySearch.C:270-300): a sub-dictionary
    named like it, or a longer keyword holding its name, is another entry. nested: `_alt { divSchemes { ... } }` before
    the file's blocks, its momentum entry upwind (rhoCentralFoam: interpolationSchemes, the reconstruct entries upwind);
    substring: `_divSchemes { ... }` the same; ddt: `_alt { ddtSchemes { default Euler; } }` (simpleFoam, the turbulence
    equations' ddt; pimpleFoam backward); executable:
    `_simpleFoam { ddtSchemes { default backward; } }` before `_pimpleFoam`'s Euler and `${_${FOAM_EXECUTABLE}};`
    (entryIO.C:222-236). Wrong: the sub-dictionary's"""
    s = schemes(fx)
    key, lu, up = div_u(fx)
    if fx['fluid'] == 'supersonic':
        inner, wrong = second_block(fx), s + second_block(fx)
    else:
        inner, wrong = 'divSchemes { %s %s; }\n' % (key, up), upwind_first(fx)
    before = lambda text: one(s, 'ddtSchemes {', text + 'ddtSchemes {')
    arms = [system_arm('nested', 'U', {'fvSchemes': before('_alt { %s}\n' % inner)}, {'fvSchemes': wrong}),
            system_arm('substring', 'U', {'fvSchemes': before('_' + inner)}, {'fvSchemes': wrong})]
    if fx['app'] == 'simpleFoam':
        moved = {'fvSchemes': one(s, 'ddtSchemes { default steadyState; }', 'ddtSchemes { default Euler; }')}
        arms.append(system_arm('ddt', 'k', {'fvSchemes': before('_alt { ddtSchemes { default Euler; } }\n')}, moved))
    if fx['app'] == 'pimpleFoam':
        moved = {'fvSchemes': one(s, 'ddtSchemes { default Euler; }', 'ddtSchemes { default backward; }')}
        arms.append(system_arm('ddt', 'U', {'fvSchemes': before('_alt { ddtSchemes { default backward; } }\n')}, moved))
        arms.append(system_arm('executable', 'U', {'fvSchemes': before(
            '_simpleFoam { ddtSchemes { default backward; } }\n_pimpleFoam { ddtSchemes { default Euler; } }\n')
            + '${_${FOAM_EXECUTABLE}};\n'}, moved))
    return arms


def b_scoped_pattern(fx, base):
    """a scoped keyword whose last word is quoted writes a pattern there (entryIO.C:404-416): `"relaxationFactors/
    equations/\\"(U|k)\\"" 0.5;` adds the pattern (U|k), searched before the earlier ".*", so k takes 0.5 (dictionary.C:
    659-663). Wrong: the file without it"""
    v = solution(fx)
    return [system_arm('pattern', 'k', {'fvSolution': v + '"relaxationFactors/equations/\\"(U|k)\\"" 0.5;\n'},
                       {'fvSolution': v})]


def b_control_scoped_value(fx, base):
    """controlDict's deltaT a value naming an entry by its path (primitiveEntry.C:127-139, dictionarySearch.C:89-350):
    unbraced `$_t/dt`, braced `${_t/dt}`, root `${/_t/dt}`, dot `$./_t/dt`, colon `$:_t.dt`, dotted `$_t.dt`, `_t { dt 1; }`
    before it. Wrong: deltaT 2. Refused by name, written after meshing: notDictionary, `$_d/x` where _d is a value, and
    dotBraced, `${./_t/dt}`, whose `./` OpenFOAM expands to the working directory (stringOps.C:185-205), where OpenFOAM
    stops (primitiveEntry.C:156-162)"""
    c, wrong = control_base(fx)
    at = lambda text: {'controlDict': one(c, 'deltaT 1;\n', '_t { dt 1; }\n' + text)}
    return [system_arm(name, 'U', at('deltaT %s;\n' % ref), {'controlDict': wrong})
            for name, ref in (('unbraced', '$_t/dt'), ('braced', '${_t/dt}'), ('root', '${/_t/dt}'),
                              ('dot', '$./_t/dt'), ('colon', '$:_t.dt'), ('dotted', '$_t.dt'))] \
        + [late_refusal_arm('notDictionary', at('_d 1;\ndeltaT $_d/x;\n'), r'`\$_d/x` names an entry by its path'),
           late_refusal_arm('dotBraced', at('deltaT ${./_t/dt};\n'), r'`\$\{\./_t/dt\}` names an entry by its path')]


def b_scoped_value_refused(fx, base):
    """fvSolution values naming an entry by its path, which OpenFOAM follows (dictionarySearch.C:165-350): `${/_v/u}`
    (root), `${../../_v/u}` (parent) and `$:_v.u` (colon) in relaxationFactors, refused by name"""
    v = solution(fx) + '_v { u 0.5; }\n'
    path = r'names an entry by its path'
    return [refusal_arm(name, {'fvSolution': v + 'relaxationFactors { equations { ".*" %s; } }\n' % ref},
                        re.escape('`%s` ' % ref) + path)
            for name, ref in (('root', '${/_v/u}'), ('parent', '${../../_v/u}'), ('colon', '$:_v.u'))]


def b_control_scoped_substitution(fx, base):
    """a `$` keyword in controlDict naming a dictionary by its path adds that dictionary's entries (entryIO.C:220-274,
    dictionary.C:415-444): `${/_t/s};` (path) and `$./_t;` (dot) after deltaT 2, holding deltaT 1. Wrong: deltaT 2. Refused
    by name: `${./_t};`, whose `./` OpenFOAM expands to the working directory and then finds nothing to add (entryIO.C:
    224-236, stringOps.C:185-205)"""
    c, wrong = control_base(fx)
    at = lambda text: {'controlDict': one(c, 'deltaT 1;\n', 'deltaT 2;\n' + text)}
    return [system_arm('path', 'U', at('_t { s { deltaT 1; } }\n${/_t/s};\n'), {'controlDict': wrong}),
            system_arm('dot', 'U', at('_t { deltaT 1; }\n$./_t;\n'), {'controlDict': wrong}),
            refusal_arm('dotBraced', at('_t { deltaT 1; }\n${./_t};\n'),
                        r'`\$\{\./_t\}`, a `\$` reference brae could not expand')]


DICT_STOP = r'Attempt to return stream of primitives from a dictionary entry: \S+'


def dict_stop_arm(name, schemes_text, what):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSchemes': schemes_text}
    a['stop'] = (DICT_STOP, what)
    return a


def b_dictionary_entry(fx, base):
    """a scheme entry written as a sub-dictionary: OpenFOAM asks the entry it looks up for its tokens, and a dictionary
    entry stops it (dictionaryEntry.C:70-79). divU: `div(phi,U) { type linearUpwind; }`, looked up as the momentum
    equation is assembled; divDefault, ddtDefault (simpleFoam also interpolationDefault): the block's `default { ... }`,
    looked up as fvSchemes is read (schemesLookupDetail.C:100-122); ddtU (pimpleFoam): `ddt(U) { a 1; }` beside `default
    Euler`, looked up as fvm::ddt(U) is assembled"""
    s = schemes(fx)
    key, lu, up = div_u(fx)
    ddt = 'Euler' if fx['transient'] else 'steadyState'
    arms = [dict_stop_arm('divU', one(s, '    %s %s;\n' % (key, lu), '    %s { type linearUpwind; }\n' % key),
                          'the momentum convection entry is a dictionary'),
            dict_stop_arm('divDefault', one(s, '    default none;\n', '    default { type upwind; }\n'),
                          "divSchemes' default is a dictionary"),
            dict_stop_arm('ddtDefault', one(s, 'ddtSchemes { default %s; }' % ddt, 'ddtSchemes { default { type %s; } }' % ddt),
                          "ddtSchemes' default is a dictionary")]
    if fx['app'] == 'simpleFoam':
        arms.append(dict_stop_arm('interpolationDefault', one(s, 'interpolationSchemes\n{\n    default linear;\n}',
                                                              'interpolationSchemes\n{\n    default { type linear; }\n}'),
                                  "interpolationSchemes' default is a dictionary"))
    if fx['app'] == 'pimpleFoam':
        arms.append(dict_stop_arm('ddtU', one(s, 'ddtSchemes { default Euler; }', 'ddtSchemes { default Euler; ddt(U) { a 1; } }'),
                                  'ddt(U) is a dictionary'))
    return arms


def b_list_block(fx, base):
    """a block written inside a list, `_x ( a { b 1; } ddtSchemes { ... } );`, before the file's ddtSchemes (simpleFoam
    Euler, pimpleFoam backward), and divU the same for divSchemes, its momentum entry upwind: a list's tokens hold no entry
    (primitiveEntryIO.C:110-145), so the file's own block is read. Wrong: the list's"""
    s = schemes(fx)
    key, lu, up = div_u(fx)
    before = lambda text: one(s, 'ddtSchemes {', text + 'ddtSchemes {')
    if fx['app'] == 'simpleFoam':
        field, here, there = 'k', 'steadyState', 'Euler'
    else:
        field, here, there = 'U', 'Euler', 'backward'
    moved = {'fvSchemes': one(s, 'ddtSchemes { default %s; }' % here, 'ddtSchemes { default %s; }' % there)}
    return [system_arm('ddt', field, {'fvSchemes': before('_x ( a { b 1; } ddtSchemes { default %s; } );\n' % there)},
                       moved),
            system_arm('divU', 'U', {'fvSchemes': before('_y ( a { b 1; } divSchemes { %s %s; } );\n' % (key, up))},
                       {'fvSchemes': upwind_first(fx)})]


def b_control_conditional(fx, base):
    """controlDict's `#ifeq 1 1` (ifeq) and `#if 1` (if) around writeInterval 20, and 5 after `#else`: OpenFOAM keeps the
    first branch as it reads (ifeqEntry.C:280-420, ifEntry.C:75-127; foamDictionary -entry writeInterval 20), where
    brae's read of controlDict kept neither. Refused by name"""
    c, wrong = control_base(fx)
    arms = []
    for name, directive in (('ifeq', '#ifeq 1 1'), ('if', '#if 1')):
        text = '%s\nwriteInterval 20;\n#else\nwriteInterval 5;\n#endif\n' % directive
        arms.append(refusal_arm(name, {'controlDict': one(c, 'writeInterval 20;\n', text)},
                                re.escape('`%s` is a conditional OpenFOAM runs' % directive.split()[0])))
    return arms


def b_control_forward(fx, base):
    """controlDict values whose entry OpenFOAM has not read where the value stands, so that it takes the entry from a
    dictionary above, else the environment, else stops (primitiveEntry.C:127-167): forward, `deltaT $_b;` before `_b 1;`;
    forwardPath, `_t { dt $_b; }` before `_b 1;` and `deltaT $_t/dt;` after it; shadowed, `_t { dt $_b; _b 1; }` after
    `_b 2;`, which OpenFOAM reads as 2. Refused by name, written after meshing"""
    c, wrong = control_base(fx)
    at = lambda text: {'controlDict': one(c, 'deltaT 1;\n', text)}
    unread = r'`\$_b` names _b, which no dictionary open there holds before it'
    return [late_refusal_arm('forward', at('deltaT $_b;\n_b 1;\n'), unread),
            late_refusal_arm('forwardPath', at('_t { dt $_b; }\n_b 1;\ndeltaT $_t/dt;\n'), unread),
            late_refusal_arm('shadowed', at('_b 2;\n_t { dt $_b; _b 1; }\ndeltaT $_t/dt;\n'),
                             r'`\$_b` names _b, which OpenFOAM finds as _b where brae takes _t/_b')]


def b_control_repeated_path(fx, base):
    """deltaT `$_t/dt` after `_t { dt 2; }` and `_t { dt 1; }`: OpenFOAM merges the second block into the first as it
    reads, its dt replacing the first's (entryIO.C:345-372, dictionary.C:632-708; foamDictionary -entry deltaT 1).
    Wrong: deltaT 2"""
    c, wrong = control_base(fx)
    return [system_arm('twice', 'U', {'controlDict': one(c, 'deltaT 1;\n', '_t { dt 2; }\n_t { dt 1; }\ndeltaT $_t/dt;\n')},
                       {'controlDict': wrong})]


def des_factor_arm(s, interp):
    """kOmegaSSTDDES under DEShybrid with `interpolate(DEShybrid:Factor) { a 1; }`, the factor's lookup (DEShybrid.H:334)"""
    a = dict_stop_arm('desFactor', one(one(s, interp, '    interpolate(DEShybrid:Factor) { a 1; }\n' + interp),
                                       'div(phi,U) Gauss linearUpwind grad(U);', rows_schemekeys.DES_U),
                      "interpolate(DEShybrid:Factor), DEShybrid's blending factor, is a dictionary")
    a['constant'] = {'turbulenceProperties': rows_schemekeys.DDES}
    return a


def b_unused_dictionary(fx, base):
    """a sub-dictionary named for a term on T, which simpleFoam never looks up, before the statement it repeats inside:
    OpenFOAM looks each term's name up and ignores an entry none names (schemesLookupDetail.C:76-89). Wrong: the inner
    statement taken (skew mesh). Named for a term simpleFoam looks up, where OpenFOAM stops (dictionaryEntry.C:70-79): brae
    stops with OpenFOAM's message. pimpleFoam: ddt `ddt(T) { a 1; default backward; }` before `default Euler`. Wrong:
    backward. pimpleFoam dotInterp `dotInterpolate(S,U_0) { a 1; }`, which ddtCorr looks up (ddtScheme.C:322-332),
    desFactor `interpolate(DEShybrid:Factor) { a 1; }` under kOmegaSSTDDES and DEShybrid (DEShybrid.H:334), and
    rhoSimpleFoam psiTransonic `interpolate(thermo:psi) { a 1; }` under `transonic yes` (pEqn.H:14-19): brae stops with
    OpenFOAM's message"""
    s = schemes(fx)
    interp = '    default linear;\n'
    if fx['app'] == 'rhoSimpleFoam':
        a = dict_stop_arm('psiTransonic', one(s, interp, '    interpolate(thermo:psi) { a 1; }\n' + interp),
                          'interpolate(thermo:psi), the transonic phid\'s, is a dictionary')
        a['system']['fvSolution'] = one(solution(fx), 'transonic no;', 'transonic yes;')
        return [a]
    if fx['app'] == 'pimpleFoam':
        ddt = 'ddtSchemes { default Euler; }'
        return [system_arm('ddt', 'U', {'fvSchemes': one(s, ddt, 'ddtSchemes { ddt(T) { a 1; default backward; } '
                                                                 'default Euler; }')},
                           {'fvSchemes': one(s, ddt, 'ddtSchemes { default backward; }')}),
                dict_stop_arm('dotInterp', one(s, interp, '    dotInterpolate(S,U_0) { a 1; }\n' + interp),
                              'dotInterpolate(S,U_0), ddtCorr\'s, is a dictionary'), des_factor_arm(s, interp)], \
            {'libs': ['turbulenceModelSchemes']}
    key, lu, up = div_u(fx)
    lap = 'laplacianSchemes { default Gauss linear corrected; }'
    grad = 'gradSchemes { default Gauss linear; }'
    sn = 'snGradSchemes { default corrected; }'
    head = lambda block, inner: block.replace('{ ', '{ %s ' % inner, 1)
    arms = [system_arm('div', 'U', {'fvSchemes': one(s, '    default none;\n', '    default none;\n    div(phi,T) { type '
                                                    'upwind; %s %s; }\n' % (key, up))}, {'fvSchemes': upwind_first(fx)}),
            system_arm('laplacian', 'U',
                       {'fvSchemes': one(s, lap, head(lap, 'laplacian(DT,T) { a 1; default Gauss linear uncorrected; }'))},
                       {'fvSchemes': one(s, lap, 'laplacianSchemes { default Gauss linear uncorrected; }')}),
            system_arm('interpolate', 'U',
                       {'fvSchemes': one(s, interp, '    interpolate(T) { a 1; default cubic; }\n' + interp)},
                       {'fvSchemes': one(s, interp, '    default cubic;\n')}),
            system_arm('grad', 'U', {'fvSchemes': one(s, grad, head(grad, 'grad(T) { a 1; default leastSquares; }'))},
                       {'fvSchemes': one(s, grad, 'gradSchemes { default leastSquares; }')}),
            system_arm('snGrad', 'p', {'fvSchemes': one(s, sn, head(sn, 'snGrad(T) { a 1; default uncorrected; }'))},
                       {'fvSchemes': one(s, sn, 'snGradSchemes { default uncorrected; }')}),
            dict_stop_arm('lapNuEff', one(s, lap, head(lap, 'laplacian(nuEff,U) { a 1; }')),
                          'laplacian(nuEff,U), the momentum diffusion, is a dictionary'),
            dict_stop_arm('gradP', one(s, grad, head(grad, 'grad(p) { a 1; }')), 'grad(p) is a dictionary'),
            dict_stop_arm('fluxHbyA', one(s, interp, '    flux(HbyA) { a 1; }\n' + interp), 'flux(HbyA) is a dictionary')]
    return arms, {'geometry': 'skew'}


def b_v2_dictionaries(fx, base):
    """(simpleFoam) the sub-dictionaries the opt-in driver read as text (skew mesh): laplacian, unused, wrong uncorrected;
    lapNuEff, fluxRequired and snGradDefault, where OpenFOAM stops; lapNamed, a momentum laplacian named apart from its
    default, refused by name"""
    s = schemes(fx)
    lap = 'laplacianSchemes { default Gauss linear corrected; }'
    sn = 'snGradSchemes { default corrected; }'
    head = lambda block, inner: block.replace('{ ', '{ %s ' % inner, 1)
    named = rows.arm('lapNamed', 'U', None, [], [])
    named['system'] = {'fvSchemes': one(s, lap, head(lap, 'laplacian(nuEff,U) Gauss linear uncorrected;'))}
    named['refused'] = (r'laplacianSchemes.*(one snGrad scheme for every laplacian|runs every laplacian with one '
                        r'non-orthogonal setting)')
    return [system_arm('laplacian', 'U',
                       {'fvSchemes': one(s, lap, head(lap, 'laplacian(DT,T) { a 1; default Gauss linear uncorrected; }'))},
                       {'fvSchemes': one(s, lap, 'laplacianSchemes { default Gauss linear uncorrected; }')}),
            dict_stop_arm('lapNuEff', one(s, lap, head(lap, 'laplacian(nuEff,U) { a 1; }')),
                          'laplacian(nuEff,U), the momentum diffusion, is a dictionary'),
            dict_stop_arm('fluxRequired', s + 'fluxRequired { default { a 1; } }\n', "fluxRequired's default is a dictionary"),
            dict_stop_arm('snGradDefault', one(s, sn, 'snGradSchemes { default { a 1; } }'),
                          "snGradSchemes' default is a dictionary"),
            named], {'geometry': 'skew'}


def b_unused_laplacian(fx, base):
    """`laplacian(DT,T) Gauss linear uncorrected;` beside a corrected default on a case with no T (skew mesh): no term
    looks it up (schemesLookupDetail.C:76-89). Wrong: every laplacian uncorrected"""
    s = schemes(fx)
    lap = 'laplacianSchemes { default Gauss linear corrected; }'
    return [system_arm('named', 'U',
                       {'fvSchemes': one(s, lap, 'laplacianSchemes { default Gauss linear corrected; '
                                                 'laplacian(DT,T) Gauss linear uncorrected; }')},
                       {'fvSchemes': one(s, lap, 'laplacianSchemes { default Gauss linear uncorrected; }')})], \
        {'geometry': 'skew'}


def b_default_dictionary(fx, base):
    """a block's `default { a 1; }`, which OpenFOAM looks up as it reads fvSchemes and stops on (schemesLookupDetail.C:
    100-122, schemesLookup.C:74-96): d2dt2 (interFoam, rhoCentralFoam) and divDefault (interFoam) d2dt2Schemes and
    divSchemes, snGradDefault (rhoCentralFoam) snGradSchemes, fluxRequired (simpleFoam). brae stops with its message"""
    s = schemes(fx)
    arms = []
    if fx['app'] in ('interFoam', 'rhoCentralFoam'):
        arms.append(dict_stop_arm('d2dt2', s + 'd2dt2Schemes { default { a 1; } }\n', "d2dt2Schemes' default is a dictionary"))
    if fx['app'] == 'interFoam':
        arms.append(dict_stop_arm('divDefault', one(s, '    default none;\n', '    default { a 1; }\n'),
                                  "divSchemes' default is a dictionary"))
        # setFields reads fvSchemes as it builds the mesh: written after it
        for a in arms:
            a['system_late'] = a.pop('system')
    if fx['app'] == 'rhoCentralFoam':
        arms.append(dict_stop_arm('snGradDefault', one(s, 'snGradSchemes { default corrected; }',
                                                       'snGradSchemes { default { a 1; } }'),
                                  "snGradSchemes' default is a dictionary"))
    if fx['app'] == 'simpleFoam':
        arms.append(dict_stop_arm('fluxRequired', s + 'fluxRequired { default { a 1; } }\n',
                                  "fluxRequired's default is a dictionary"))
    return arms


def b_control_in_force(fx, base):
    """a value naming an entry the file writes again elsewhere: OpenFOAM takes the entry as read where the value stands
    (primitiveEntry.C:127-167; foamDictionary -entry deltaT 1). rewritten `_d 1; deltaT $_d; _d 2;`; elsewhere `_d 1;
    deltaT $_d;` and a function object writing `_d 2`; include `_d 1;` from an #include before them. Wrong: deltaT 2.
    includeEtc: the mag function object's `writeControl $executeControl;` between its #includeEtc and `executeControl
    timeStep;`, which no field shows. Wrong: deltaT 2"""
    c, wrong = control_base(fx)
    at = lambda text: one(c, 'deltaT 1;\n', text)
    fo = ('functions\n{\n    magU\n    {\n        #includeEtc "caseDicts/postProcessing/fields/mag"\n        field U;\n'
          '        writeControl $executeControl;\n        executeControl timeStep;\n    }\n}\n')
    return [system_arm('rewritten', 'U', {'controlDict': at('_d 1;\ndeltaT $_d;\n_d 2;\n')}, {'controlDict': wrong}),
            system_arm('elsewhere', 'U', {'controlDict': at('_d 1;\ndeltaT $_d;\nfunctions { fo { type none; enabled '
                                                             'false; _d 2; } }\n')}, {'controlDict': wrong}),
            system_arm('include', 'U', {'controlDict': at('#include "controlDictExtra"\ndeltaT $_d;\n_d 2;\n'),
                                        'controlDictExtra': '_d 1;\n'}, {'controlDict': wrong}),
            system_arm('includeEtc', 'U', {'controlDict': c + fo}, {'controlDict': wrong + fo})]


TYPES = {
    'fvSchemes-repeatedBlock': ('any', b_repeated_block, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                False),
    'fvSchemes-repeatedKeyword': ('any', b_repeated_keyword, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'fvSchemes-inputMode': ('any', b_input_mode, 'simpleFoam pimpleFoam', False),
    'fvSchemes-include': ('any', b_include, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fvSolution-repeatedBlock': ('any', b_solution_block, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvSolution-inputMode': ('any', b_solution_mode, 'simpleFoam', False),
    'fvSolution-directiveRefused': ('any', b_directive_refused, 'simpleFoam', False),
    'fvSolution-unfollowedRefused': ('any', b_unfollowed_refused, 'simpleFoam', False),
    'fvSolution-executableBlock': ('any', b_executable_solution, 'simpleFoam pimpleFoam', False),
    'fvSchemes-executableBlock': ('any', b_executable_schemes, 'simpleFoam pimpleFoam', False),
    'fvSolution-rootReference': ('any', b_root_reference, 'simpleFoam pimpleFoam', False),
    'fvSolution-directiveScope': ('any', b_directive_scope, 'simpleFoam pimpleFoam', False),
    'fvSolution-substitutedEntry': ('any', b_substituted_entry, 'simpleFoam', False),
    'fvSolution-oneEntryDropped': ('any', b_one_entry_dropped, 'simpleFoam', False),
    'fvSolution-substitutedRead': ('any', b_substituted_read, 'simpleFoam', False),
    'fvSolution-substitutedRefused': ('any', b_substituted_refused, 'simpleFoam', False),
    'fvSolution-verbatimValue': ('any', b_verbatim_value, 'simpleFoam', False),
    'fvSolution-oneEntryDirective': ('any', b_one_entry_directive, 'simpleFoam', False),
    'fvSolution-discardedMode': ('any', b_discarded_mode, 'simpleFoam', False),
    'fvSolution-scopedNameRefused': ('any', b_scoped_name_refused, 'simpleFoam', False),
    'fvSolution-keywordRefused': ('any', b_keyword_refused, 'simpleFoam', False),
    'fvSolution-namedBlock': ('any', b_named_block, 'simpleFoam', False),
    'fvSolution-inlineExpressionRefused': ('any', b_inline_expression_refused, 'simpleFoam', False),
    'fvSolution-scopedKeyword': ('any', b_scoped_keyword, 'simpleFoam pimpleFoam', False),
    'fvSolution-scopedKeywordRefused': ('any', b_scoped_keyword_refused, 'simpleFoam', False),
    'controlDict-entryDirective': ('any', b_control_directive, 'simpleFoam', False),
    'fvSolution-blockTwice': ('any', b_block_twice, 'simpleFoam', False),
    'fvSolution-oneEntrySemicolon': ('any', b_one_entry_semicolon, 'simpleFoam', False),
    'fvSolution-caretReference': ('any', b_caret_reference, 'simpleFoam', False),
    'fvSolution-oneEntryInclude': ('any', b_one_entry_include, 'simpleFoam', False),
    'controlDict-oneEntryInclude': ('any', b_control_one_entry_include, 'simpleFoam', False),
    'controlDict-scopedKeyword': ('any', b_control_scoped, 'simpleFoam', False),
    'controlDict-refusalNarrowed': ('any', b_control_narrowed, 'simpleFoam', False),
    'controlDict-executableBlock': ('any', b_control_executable, 'simpleFoam', False),
    'fvSolution-slashKeyword': ('any', b_slash_keyword, 'simpleFoam pimpleFoam', False),
    'fvSolution-commentInString': ('any', b_comment_in_string, 'simpleFoam', False),
    'zeroU-entryRepeat': ('any', b_field_entries, 'simpleFoam', False),
    'fvSchemes-nestedBlock': ('any', b_nested_block, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fvSolution-scopedPattern': ('any', b_scoped_pattern, 'simpleFoam', False),
    'controlDict-scopedValue': ('any', b_control_scoped_value, 'simpleFoam', False),
    'fvSolution-scopedValueRefused': ('any', b_scoped_value_refused, 'simpleFoam', False),
    'controlDict-scopedSubstitution': ('any', b_control_scoped_substitution, 'simpleFoam', False),
    'fvSchemes-dictionaryEntry': ('any', b_dictionary_entry, 'simpleFoam pimpleFoam', False),
    'fvSchemes-listBlock': ('any', b_list_block, 'simpleFoam pimpleFoam', False),
    'controlDict-conditionalRefused': ('any', b_control_conditional, 'simpleFoam', False),
    'controlDict-forwardRefused': ('any', b_control_forward, 'simpleFoam', False),
    'controlDict-repeatedPath': ('any', b_control_repeated_path, 'simpleFoam', False),
    'fvSchemes-unusedDictionary': ('any', b_unused_dictionary, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvSchemes-defaultDictionary': ('any', b_default_dictionary, 'simpleFoam interFoam rhoCentralFoam', False),
    'fvSchemes-v2Dictionaries': ('any', b_v2_dictionaries, 'simpleFoam', False),
    'fvSchemes-unusedLaplacian': ('any', b_unused_laplacian, 'simpleFoam pimpleFoam', False),
    'fvSchemes-otherFieldLaplacian': ('any', b_unused_laplacian, 'rhoSimpleFoam', False),
    'controlDict-inForce': ('any', b_control_in_force, 'simpleFoam', False),
}


UNDER = {
    'simpleFoam/fvSchemes-v2Dictionaries': ('BRAE_SIMPLEFOAM_V2', 'simpleFoamV2.cu reads fvSchemes in its own envelope'),
    'simpleFoam/fvSchemes-unusedLaplacian': ('BRAE_SIMPLEFOAM_V2', 'simpleFoamV2.cu resolves its laplacian names itself'),
}
