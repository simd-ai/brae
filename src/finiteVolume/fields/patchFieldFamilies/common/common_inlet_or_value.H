// fv_patch_field.cuh, family common:
//     inletOrValue
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// inletOutlet / totalPressure take their operating value from the inletValue slot, falling back to the plain `value`
// when inletValue is omitted. One accessor for that choice (returns a view; the referenced vector outlives the call).
template <typename T>
struct InletOrValue
{
    bool uniform;
    T uniformValue;
    const std::vector<T>& values;
};
template <typename T>
inline InletOrValue<T> inletOrValue(const PatchFieldData<T>& d)
{
    return d.hasInletValue ? InletOrValue<T>{d.inletUniform, d.inletUniformValue, d.inletValues}
                           : InletOrValue<T>{d.valueUniform, d.uniformValue,      d.values};
}

