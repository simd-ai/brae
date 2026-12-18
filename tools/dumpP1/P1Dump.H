/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2017 OpenFOAM Foundation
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

Class
    Foam::radiation::P1Dump

Group
    grpRadiationModels

Description
    brae instrument: OpenFOAM v2412's P1 (radiationModels/P1/P1.{H,C}) and
    radiationModel::Sh (radiationModel.C:247-262), copied and renamed, with
    WRITES ONLY added -- no equation, coefficient or order is changed. A case
    selects it with `radiationModel P1Dump;` and `libs ("libdumpP1.so");`.
    The iterations dumped are BRAE_DUMP_STAGE_ITER (a comma-separated list of
    time indices, default 1); the files go to <case>/dumpP1/<timeIndex>/.

    OpenFOAM's own description of P1:
    Works well for combustion applications where optical thickness, tau is
    large, i.e. tau = a*L > 3 (L = distance between objects)

    Assumes
     - all surfaces are diffuse
     - tends to over predict radiative fluxes from sources/sinks
       *** SOURCES NOT CURRENTLY INCLUDED ***

SourceFiles
    P1Dump.C

\*---------------------------------------------------------------------------*/

#ifndef radiation_P1Dump_H
#define radiation_P1Dump_H

#include "radiationModel.H"
#include "volFields.H"
#include "fvMatrices.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace radiation
{

/*---------------------------------------------------------------------------*\
                           Class P1Dump Declaration
\*---------------------------------------------------------------------------*/

class P1Dump
:
    public radiationModel
{
    // Private data

        //- Incident radiation / [W/m2]
        volScalarField G_;

        //- Total radiative heat flux [W/m2]
        volScalarField qr_;

        //- Absorption coefficient
        volScalarField a_;

        //- Emission coefficient
        volScalarField e_;

        //- Emission contribution
        volScalarField E_;


    // Private Member Functions

        //- No copy construct
        P1Dump(const P1Dump&) = delete;

        //- No copy assignment
        void operator=(const P1Dump&) = delete;


public:

    //- Runtime type information
    TypeName("P1Dump");


    // Constructors

        //- Construct from components
        P1Dump(const volScalarField& T);

        //- Construct from components
        P1Dump(const dictionary& dict, const volScalarField& T);


    //- Destructor
    virtual ~P1Dump() = default;


    // Member functions

        // Edit

            //- Solve radiation equation(s)
            void calculate();

            //- Read radiation properties dictionary
            bool read();


        // Access

            //- Source term component (for power of T^4)
            virtual tmp<volScalarField> Rp() const;

            //- Source term component (constant)
            virtual tmp<volScalarField::Internal> Ru() const;

            //- Number of bands
            label nBands() const;

            //- radiationModel::Sh (radiationModel.C:247-262) verbatim, with
            //  writes added: the energy source the radiation fvOption adds
            virtual tmp<fvScalarMatrix> Sh
            (
                const basicThermo& thermo,
                const volScalarField& he
            ) const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace radiation
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
