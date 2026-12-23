// advective's ddt scheme
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::setAdvectiveDdtScheme(const std::string& entry)
    {
        // advectiveFvPatchField.C:180-183 makes a word of the entry: its first token
        std::istringstream in(entry);
        std::string word;
        in >> word;
        if (word == "Euler" || word == "CrankNicolson")
        {
            advScheme_ = 0;
        }
        else if (word == "backward")
        {
            advScheme_ = 1;
        }
        else
        {
            throw std::runtime_error(
                "brae: an advective U patch under the ddt scheme `" + entry + "` (the fvSchemes entry U's name looks up). "
                "OpenFOAM's advectiveFvPatchField forms Euler, CrankNicolson, backward and localEuler, and stops on any "
                "other (advectiveFvPatchField.C:259, :309); brae ports the first three and refuses the rest.");
        }
    }
