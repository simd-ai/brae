/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2017 OpenFOAM Foundation
    Copyright (C) 2019 OpenCFD Ltd.
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Application
    pimpleFoam.C

Group
    grpIncompressibleSolvers

Description
    Transient solver for incompressible, turbulent flow of Newtonian fluids
    on a moving mesh.

    \heading Solver details
    The solver uses the PIMPLE (merged PISO-SIMPLE) algorithm to solve the
    continuity equation:

        \f[
            \div \vec{U} = 0
        \f]

    and momentum equation:

        \f[
            \ddt{\vec{U}} + \div \left( \vec{U} \vec{U} \right) - \div \gvec{R}
          = - \grad p + \vec{S}_U
        \f]

    Where:
    \vartable
        \vec{U} | Velocity
        p       | Pressure
        \vec{R} | Stress tensor
        \vec{S}_U | Momentum source
    \endvartable

    Sub-models include:
    - turbulence modelling, i.e. laminar, RAS or LES
    - run-time selectable MRF and finite volume options, e.g. explicit porosity

    \heading Required fields
    \plaintable
        U       | Velocity [m/s]
        p       | Kinematic pressure, p/rho [m2/s2]
        \<turbulence fields\> | As required by user selection
    \endplaintable

Note
   The motion frequency of this solver can be influenced by the presence
   of "updateControl" and "updateInterval" in the dynamicMeshDict.

\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "dynamicFvMesh.H"
#include "singlePhaseTransportModel.H"
#include "turbulentTransportModel.H"
#include "pimpleControl.H"
#include "CorrectPhi.H"
#include "fvOptions.H"
#include "localEulerDdtScheme.H"
#include "fvcSmooth.H"
#include "wallDist.H"
// dumpPimpleFoam: OpenFOAM v2412's pimpleFoam with writes added, for brae's stage dumps to be compared against. The equations,
// their order and every coefficient are pimpleFoam's own; only writes are added. At the time index BRAE_DUMP_ITER (default 1),
// first outer corrector, first pressure corrector, each quantity goes to <case>/of_stage/<name> as brae's stage dumps do:
// "n <count> <components>" then one value per line, 17 digits.
#include <cstdlib>
#include <fstream>
namespace dumpPimple
{
    inline bool active(const Foam::Time& t)
    {
        const char* e = std::getenv("BRAE_DUMP_ITER");
        const long want = e ? std::atol(e) : 1;
        return t.timeIndex() == want;
    }
    inline void scalars(const Foam::Time& t, const std::string& name, const Foam::scalarField& f)
    {
        const std::string dir = t.path() + "/of_stage";
        Foam::mkDir(dir);
        std::ofstream o(dir + "/" + name);
        o.precision(17);
        o << "n " << f.size() << " 1\n";
        for (const Foam::scalar v : f)
        {
            o << v << "\n";
        }
    }
    inline void vectors(const Foam::Time& t, const std::string& name, const Foam::vectorField& f)
    {
        const std::string dir = t.path() + "/of_stage";
        Foam::mkDir(dir);
        std::ofstream o(dir + "/" + name);
        o.precision(17);
        o << "n " << f.size() << " 3\n";
        for (const Foam::vector& v : f)
        {
            o << v.x() << " " << v.y() << " " << v.z() << "\n";
        }
    }
    // a field's patch values, every patch in order (an empty patch holds none), as brae's boundary arrays lay them
    inline void bscalars(const Foam::Time& t, const std::string& name, const Foam::surfaceScalarField& f)
    {
        Foam::scalarField all;
        forAll(f.boundaryField(), pi)
        {
            all.append(f.boundaryField()[pi]);
        }
        scalars(t, name, all);
    }
    inline void bvectors(const Foam::Time& t, const std::string& name, const Foam::volVectorField& f)
    {
        Foam::vectorField all;
        forAll(f.boundaryField(), pi)
        {
            all.append(f.boundaryField()[pi]);
        }
        vectors(t, name, all);
    }
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    argList::addNote
    (
        "Transient solver for incompressible, turbulent flow"
        " of Newtonian fluids on a moving mesh."
    );

    #include "postProcess.H"

    #include "addCheckCaseOptions.H"
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createDynamicFvMesh.H"
    #include "initContinuityErrs.H"
    #include "createDyMControls.H"
    #include "createFields.H"
    #include "createUfIfPresent.H"
    #include "CourantNo.H"
    #include "setInitialDeltaT.H"

    turbulence->validate();

    if (!LTS)
    {
        #include "CourantNo.H"
        #include "setInitialDeltaT.H"
    }

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

    Info<< "\nStarting time loop\n" << endl;

    while (runTime.run())
    {
        #include "readDyMControls.H"

        if (LTS)
        {
            #include "setRDeltaT.H"
        }
        else
        {
            #include "CourantNo.H"
            #include "setDeltaT.H"
        }

        ++runTime;

        Info<< "Time = " << runTime.timeName() << nl << endl;

        // --- Pressure-velocity PIMPLE corrector loop
        while (pimple.loop())
        {
            if (pimple.firstIter() || moveMeshOuterCorrectors)
            {
                // Do any mesh changes
                mesh.controlledUpdate();

                if (mesh.changing())
                {
                    MRF.update();

                    if (correctPhi)
                    {
                        // the moved geometry and the flux at each point of the projection, for brae's stage_cp_* dumps
                        const bool mvDump = pimple.firstIter() && dumpPimple::active(runTime);
                        if (mvDump)
                        {
                            dumpPimple::scalars(runTime, "of_phiPre", phi.primitiveField());
                            dumpPimple::bscalars(runTime, "of_phiPreB", phi);
                            dumpPimple::vectors(runTime, "of_UfPre", Uf().primitiveField());
                            dumpPimple::vectors(runTime, "of_Sf", mesh.Sf().primitiveField());
                            dumpPimple::vectors(runTime, "of_Cf", mesh.Cf().primitiveField());
                            dumpPimple::vectors(runTime, "of_C", mesh.C().primitiveField());
                            dumpPimple::scalars(runTime, "of_nonOrthDeltaCoeffs", mesh.nonOrthDeltaCoeffs().primitiveField());
                            dumpPimple::vectors(runTime, "of_nonOrthCorrVec", mesh.nonOrthCorrectionVectors().primitiveField());
                            dumpPimple::scalars(runTime, "of_weights", mesh.weights().primitiveField());
                            dumpPimple::bvectors(runTime, "of_UbPre", U);
                        }
                        // Calculate absolute flux
                        // from the mapped surface velocity
                        phi = mesh.Sf() & Uf();
                        if (mvDump)
                        {
                            dumpPimple::scalars(runTime, "of_phiSfUf", phi.primitiveField());
                            dumpPimple::bscalars(runTime, "of_phiSfUfB", phi);
                        }

                        #include "correctPhi.H"
                        if (mvDump)
                        {
                            dumpPimple::scalars(runTime, "of_phiAbs", phi.primitiveField());
                            dumpPimple::bscalars(runTime, "of_phiAbsB", phi);
                            dumpPimple::bvectors(runTime, "of_UbPost", U);
                        }

                        // Make the flux relative to the mesh motion
                        fvc::makeRelative(phi, U);
                    }

                    if (checkMeshCourantNo)
                    {
                        #include "meshCourantNo.H"
                    }
                }
            }

            if (pimple.firstIter() && dumpPimple::active(runTime))
            {
                dumpPimple::scalars(runTime, "of_phiIn", phi.primitiveField());
                dumpPimple::bscalars(runTime, "of_phiInB", phi);
                dumpPimple::vectors(runTime, "of_U0", U.oldTime().primitiveField());
                dumpPimple::scalars(runTime, "of_nut", turbulence->nut()().primitiveField());
                dumpPimple::scalars(runTime, "of_y", wallDist::New(mesh).y().primitiveField());
                dumpPimple::scalars(runTime, "of_V", mesh.V().field());
                if (mesh.moving())
                {
                    dumpPimple::scalars(runTime, "of_meshPhi", mesh.phi().primitiveField());
                    dumpPimple::scalars(runTime, "of_V0", mesh.V0().field());
                }
            }

            #include "UEqn.H"

            // --- Pressure corrector loop
            while (pimple.correct())
            {
                #include "pEqn.H"
            }

            if (pimple.turbCorr())
            {
                laminarTransport.correct();
                turbulence->correct();
            }
        }

        runTime.write();

        runTime.printExecutionTime(Info);
    }

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
