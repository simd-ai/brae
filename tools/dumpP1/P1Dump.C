/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2017 OpenFOAM Foundation
    Copyright (C) 2019-2020 OpenCFD Ltd.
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

    brae instrument: OpenFOAM v2412's radiationModels/P1/P1.C and
    radiationModel::Sh (radiationModel.C:247-262) with WRITES ONLY added.
    Every equation, coefficient and operation order is OpenFOAM's: the G
    equation is the same expression handed to the same Foam::solve, only
    held in a named tmp between its construction and the solve so that the
    assembled system can be written first.

\*---------------------------------------------------------------------------*/

#include "P1Dump.H"
#include "fvmLaplacian.H"
#include "fvmSup.H"
#include "fvcDiv.H"
#include "absorptionEmissionModel.H"
#include "scatterModel.H"
#include "constants.H"
#include "basicThermo.H"
#include "mixedFvPatchFields.H"
#include "OFstream.H"
#include "OSspecific.H"
#include "addToRunTimeSelectionTable.H"

using namespace Foam::constant;

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{
    namespace radiation
    {
        defineTypeNameAndDebug(P1Dump, 0);
        addToRadiationRunTimeSelectionTables(P1Dump);
    }
}


// * * * * * * * * * * * * * * * brae dump helpers * * * * * * * * * * * * * //

namespace
{

// Whether this time index is one BRAE_DUMP_STAGE_ITER lists ("1,5": the
// first and the fifth SIMPLE iterations; default 1)
bool braeDumpThisIter(const Foam::label timeIndex)
{
    const char* e = ::getenv("BRAE_DUMP_STAGE_ITER");
    const std::string s((e && *e) ? e : "1");
    std::size_t at = 0;
    while (at <= s.size())
    {
        const std::size_t comma = s.find(',', at);
        const std::string tok =
            s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (!tok.empty() && std::atol(tok.c_str()) == long(timeIndex))
        {
            return true;
        }
        if (comma == std::string::npos)
        {
            break;
        }
        at = comma + 1;
    }
    return false;
}


Foam::fileName braeDumpDir(const Foam::fvMesh& mesh)
{
    const Foam::fileName dir
    (
        mesh.time().path()/"dumpP1"/Foam::name(mesh.time().timeIndex())
    );
    Foam::mkDir(dir);
    return dir;
}


// One value a line, 17 significant digits: what OpenFOAM held, to the bit
// that %.17g carries
void braeWriteList
(
    const Foam::fileName& dir,
    const Foam::word& name,
    const Foam::UList<Foam::scalar>& f
)
{
    Foam::OFstream os(dir/name);
    os.precision(17);
    for (const Foam::scalar v : f)
    {
        os << v << Foam::nl;
    }
}


// A vol field: its cells as <name>, each patch as <name>@<patch>
void braeWriteVol
(
    const Foam::fileName& dir,
    const Foam::word& name,
    const Foam::volScalarField& f
)
{
    braeWriteList(dir, name, f.primitiveField());
    forAll(f.boundaryField(), patchi)
    {
        braeWriteList
        (
            dir,
            name + "@" + f.mesh().boundary()[patchi].name(),
            f.boundaryField()[patchi]
        );
    }
}


// A surface field: its internal faces as <name>, each patch as <name>@<patch>
void braeWriteSurf
(
    const Foam::fileName& dir,
    const Foam::word& name,
    const Foam::surfaceScalarField& f
)
{
    braeWriteList(dir, name, f.primitiveField());
    forAll(f.boundaryField(), patchi)
    {
        braeWriteList
        (
            dir,
            name + "@" + f.mesh().boundary()[patchi].name(),
            f.boundaryField()[patchi]
        );
    }
}


// An assembled scalar system: diag, upper, lower (upper when symmetric),
// source, and per patch internalCoeffs and boundaryCoeffs; the face flux
// correction when the laplacian made one
void braeWriteMatrix
(
    const Foam::fileName& dir,
    const Foam::word& name,
    const Foam::fvScalarMatrix& M
)
{
    braeWriteList(dir, name + "_diag", M.diag());
    if (M.hasUpper())
    {
        braeWriteList(dir, name + "_upper", M.upper());
    }
    if (M.hasLower())
    {
        braeWriteList(dir, name + "_lower", M.lower());
    }
    else if (M.hasUpper())
    {
        braeWriteList(dir, name + "_lower", M.upper());
    }
    braeWriteList(dir, name + "_source", M.source());
    const Foam::fvMesh& mesh = M.psi().mesh();
    forAll(mesh.boundary(), patchi)
    {
        const Foam::word pn(mesh.boundary()[patchi].name());
        braeWriteList(dir, name + "_internalCoeffs@" + pn, M.internalCoeffs()[patchi]);
        braeWriteList(dir, name + "_boundaryCoeffs@" + pn, M.boundaryCoeffs()[patchi]);
    }
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::radiation::P1Dump::P1Dump(const volScalarField& T)
:
    radiationModel(typeName, T),
    G_
    (
        IOobject
        (
            "G",
            mesh_.time().timeName(),
            mesh_,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_
    ),
    qr_
    (
        IOobject
        (
            "qr",
            mesh_.time().timeName(),
            mesh_,
            IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimMass/pow3(dimTime), Zero)
    ),
    a_
    (
        IOobject
        (
            "a",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimless/dimLength, Zero)
    ),
    e_
    (
        IOobject
        (
            "e",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimless/dimLength, Zero)
    ),
    E_
    (
        IOobject
        (
            "E",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimMass/dimLength/pow3(dimTime), Zero)
    )
{}


Foam::radiation::P1Dump::P1Dump(const dictionary& dict, const volScalarField& T)
:
    radiationModel(typeName, dict, T),
    G_
    (
        IOobject
        (
            "G",
            mesh_.time().timeName(),
            mesh_,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_
    ),
    qr_
    (
        IOobject
        (
            "qr",
            mesh_.time().timeName(),
            mesh_,
            IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimMass/pow3(dimTime), Zero)
    ),
    a_
    (
        IOobject
        (
            "a",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimless/dimLength, Zero)
    ),
    e_
    (
        IOobject
        (
            "e",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimless/dimLength, Zero)
    ),
    E_
    (
        IOobject
        (
            "E",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh_,
        dimensionedScalar(dimMass/dimLength/pow3(dimTime), Zero)
    )
{}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

bool Foam::radiation::P1Dump::read()
{
    if (radiationModel::read())
    {
        // nothing to read

        return true;
    }

    return false;
}


void Foam::radiation::P1Dump::calculate()
{
    const bool dump = braeDumpThisIter(mesh_.time().timeIndex());
    const fileName dir(dump ? braeDumpDir(mesh_) : fileName());

    // WHERE in the energy equation's assembly this runs: whether he's patches
    // were already updated by an fvMatrix(he) constructor (fvMatrix.C:396)
    // when fvOptions(rho, he) asked for the radiation source -- i.e. which
    // operand of EEqn.H's `==` the compiler evaluated first. True on a
    // non-coupled patch means the left-hand side's terms were built before
    // this call, and with them the thermal conditions' Tw.evaluate().
    {
        const basicThermo& thermo =
            mesh_.lookupObject<basicThermo>(basicThermo::dictName);
        const volScalarField& he = thermo.he();
        label nUpdated = 0;
        label nNonCoupled = 0;
        forAll(he.boundaryField(), patchi)
        {
            const fvPatchScalarField& pf = he.boundaryField()[patchi];
            if (!pf.coupled() && pf.size())
            {
                ++nNonCoupled;
                if (pf.updated())
                {
                    ++nUpdated;
                }
            }
        }
        Info<< "P1Dump::calculate timeIndex " << mesh_.time().timeIndex()
            << " he patches updated before the radiation solve: "
            << nUpdated << " of " << nNonCoupled << endl;
    }

    if (dump)
    {
        // the inputs as this call finds them
        braeWriteVol(dir, "T", T_);
        braeWriteVol(dir, "G0", G_);
        braeWriteVol(dir, "qr0", qr_);
    }

    a_ = absorptionEmission_->a();
    e_ = absorptionEmission_->e();
    E_ = absorptionEmission_->E();
    const volScalarField sigmaEff(scatter_->sigmaEff());

    const dimensionedScalar a0("a0", a_.dimensions(), ROOTVSMALL);

    // Construct diffusion
    const auto tgamma = volScalarField::New
    (
        "gammaRad",
        IOobject::REGISTER,  // used by boundary conditions
        1.0/(3.0*a_ + sigmaEff + a0)
    );
    const auto& gamma = tgamma();

    if (dump)
    {
        braeWriteVol(dir, "a", a_);
        braeWriteVol(dir, "e", e_);
        braeWriteVol(dir, "E", E_);
        braeWriteVol(dir, "sigmaEff", sigmaEff);
        braeWriteVol(dir, "gammaRad", gamma);
    }

    // Solve G transport equation: OpenFOAM's expression, held in a named tmp
    // so the assembled system can be written before the same Foam::solve
    tmp<fvScalarMatrix> tGEqn
    (
        fvm::laplacian(gamma, G_)
      - fvm::Sp(a_, G_)
     ==
      - 4.0*(e_*physicoChemical::sigma*pow4(T_)) - E_
    );

    if (dump)
    {
        braeWriteMatrix(dir, "GEqn", tGEqn());
        if (tGEqn().hasFaceFluxCorrection())
        {
            braeWriteSurf(dir, "GEqn_faceFluxCorrection", *tGEqn.constCast().faceFluxCorrectionPtr());
        }
        // the condition coefficients the assembly read (MarshakRadiation and
        // MarshakRadiationFixedTemperature are mixed)
        forAll(G_.boundaryField(), patchi)
        {
            const fvPatchScalarField& pf = G_.boundaryField()[patchi];
            const word pn(mesh_.boundary()[patchi].name());
            if (isA<mixedFvPatchScalarField>(pf))
            {
                const mixedFvPatchScalarField& mp =
                    refCast<const mixedFvPatchScalarField>(pf);
                braeWriteList(dir, "G_refValue@" + pn, mp.refValue());
                braeWriteList(dir, "G_refGrad@" + pn, mp.refGrad());
                braeWriteList(dir, "G_valueFraction@" + pn, mp.valueFraction());
            }
            braeWriteList(dir, "deltaCoeffs@" + pn, mesh_.boundary()[patchi].deltaCoeffs());
        }
        // the system's two other operands on their own, assembled from the
        // same fields before the solve moves G (an fvMatrix(G) constructor
        // finds G's patches already updated, so these move nothing)
        {
            tmp<fvScalarMatrix> tLap(fvm::laplacian(gamma, G_));
            braeWriteMatrix(dir, "GLap", tLap());
            const volScalarField rhs(-4.0*(e_*physicoChemical::sigma*pow4(T_)) - E_);
            braeWriteVol(dir, "GRhs", rhs);
            braeWriteList(dir, "V", mesh_.V());
        }
        // the residual of the system at the incoming G: what the solver's
        // initial residual is normalised from
        braeWriteList(dir, "GEqn_residual0", tGEqn().residual()());
    }

    const solverPerformance perf = solve(tGEqn);

    if (dump)
    {
        OFstream os(dir/"GEqn_perf");
        os.precision(17);
        os  << perf.solverName() << nl
            << perf.initialResidual() << nl
            << perf.finalResidual() << nl
            << perf.nIterations() << nl;
        braeWriteVol(dir, "G", G_);
    }

    // Calculate radiative heat flux on boundaries.
    volScalarField::Boundary& qrBf = qr_.boundaryFieldRef();
    const volScalarField::Boundary& GBf = G_.boundaryField();
    const volScalarField::Boundary& gammaBf = gamma.boundaryField();

    forAll(mesh_.boundaryMesh(), patchi)
    {
        if (!GBf[patchi].coupled())
        {
            qrBf[patchi] = -gammaBf[patchi]*GBf[patchi].snGrad();
        }
    }

    if (dump)
    {
        braeWriteVol(dir, "qr", qr_);
    }
}


Foam::tmp<Foam::volScalarField> Foam::radiation::P1Dump::Rp() const
{
    return volScalarField::New
    (
        "Rp",
        IOobject::NO_REGISTER,
        4.0*absorptionEmission_->eCont()*physicoChemical::sigma
    );
}


Foam::tmp<Foam::DimensionedField<Foam::scalar, Foam::volMesh>>
Foam::radiation::P1Dump::Ru() const
{
    const volScalarField::Internal& G = G_();
    const volScalarField::Internal E = absorptionEmission_->ECont()()();
    const volScalarField::Internal a = absorptionEmission_->aCont()()();

    return a*G - E;
}


Foam::label Foam::radiation::P1Dump::nBands() const
{
    return absorptionEmission_->nBands();
}


Foam::tmp<Foam::fvScalarMatrix> Foam::radiation::P1Dump::Sh
(
    const basicThermo& thermo,
    const volScalarField& he
) const
{
    const volScalarField Cpv(thermo.Cpv());
    const volScalarField T3(pow3(T_));

    tmp<fvScalarMatrix> tSh
    (
        Ru()
      - fvm::Sp(4.0*Rp()*T3/Cpv, he)
      - Rp()*T3*(T_ - 4.0*he/Cpv)
    );

    if (braeDumpThisIter(mesh_.time().timeIndex()))
    {
        const fileName dir(braeDumpDir(mesh_));
        braeWriteVol(dir, "he", he);
        braeWriteVol(dir, "Cpv", Cpv);
        braeWriteList(dir, "Rp", Rp()().primitiveField());
        braeWriteList(dir, "Ru", Ru()().field());
        braeWriteList(dir, "Sh_diag", tSh().diag());
        braeWriteList(dir, "Sh_source", tSh().source());
        braeWriteVol(dir, "T_Sh", T_);
    }

    return tSh;
}


// ************************************************************************* //
