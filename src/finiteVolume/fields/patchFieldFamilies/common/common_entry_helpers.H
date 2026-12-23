// fv_patch_field.cuh, family common:
//     the patch-entry readers and the case gravity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// THE PRESSURE FAMILY OF U11: the patch's own dictionary in the field file it was read from (PatchFieldData::sourcePath),
// for a condition whose entries the shared reader does not keep, and a key of it taken literally (FoamDict::find falls
// back to a regex key, and a written file's nonuniform lists can match one)
inline FoamDict patchEntryDict(
    const std::string& sourcePath,
    const std::string& patchName,
    const std::string& who)
{
    if (sourcePath.empty())
    {
        throw std::runtime_error(who + "its field file is not known");
    }
    const FoamDict file = readDict(sourcePath);
    const FoamDict* bf = file.subDict("boundaryField");
    const FoamDict* e = bf ? bf->subDict(patchName) : nullptr;
    if (!e)
    {
        throw std::runtime_error(who + "no boundaryField entry in " + sourcePath);
    }
    return *e;
}

inline const std::vector<std::string>* literalEntry(
    const FoamDict& e,
    const std::string& key)
{
    const std::vector<std::string>* hit = nullptr;
    for (const auto& l : e.leaves)
    {
        if (l.first == key)
        {
            hit = &l.second;
        }
    }
    return hit;
}

// dict.get<scalar>(key): required, one number
inline scalar requiredScalarEntry(
    const FoamDict& e,
    const std::string& key,
    const std::string& who,
    const std::string& where)
{
    const std::vector<std::string>* v = literalEntry(e, key);
    if (!v || v->empty())
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing (" + where + ").");
    }
    try
    {
        return std::stod(v->back());
    }
    catch (const std::exception&)
    {
        throw std::runtime_error(who + "entry '" + key + "' is not a number (" + where + ").");
    }
}

// a required vector entry, `(x y z)`
inline vector requiredVectorEntry(
    const FoamDict& e,
    const std::string& key,
    const std::string& who,
    const std::string& where)
{
    if (!literalEntry(e, key))
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing (" + where + ").");
    }
    const std::vector<scalar> c = e.scalarListOr(key, {});
    if (c.size() != 3)
    {
        throw std::runtime_error(who + "entry '" + key + "' is not a vector of three components (" + where + ").");
    }
    return vector{c[0], c[1], c[2]};
}

// meshObjects::gravity: the case's constant/g, a uniformDimensionedVectorField read READ_MODIFIED, so OpenFOAM stops
// without the file (gravityMeshObject.C:44-56). The case is the field file's time directory's parent.
inline vector caseGravity(
    const std::string& sourcePath,
    const std::string& who)
{
    const std::string timeDir = sourcePath.substr(0, sourcePath.rfind('/'));
    const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
    const std::string path = caseDir + "/constant/g";
    std::ifstream probe(path);
    if (!probe.good())
    {
        throw std::runtime_error(who + "it reads g from " + path + ", which is not there; OpenFOAM's gravity mesh object "
                                 "requires the file (gravityMeshObject.C:44-56, READ_MODIFIED).");
    }
    const FoamDict gd = readDict(path);
    return requiredVectorEntry(gd, "value", who + "constant/g: ", "uniformDimensionedField");
}

