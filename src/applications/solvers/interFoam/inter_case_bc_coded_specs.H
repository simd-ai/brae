// inter_case_bc_coded_specs.H -- the coded and expression patches' specs
//
// PART OF buildInterFields (inter_case_cpp.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The coded patches of U and p_rgh and the expression patches of p_rgh: what each one's updates run, read from the
// field files' text (inter_coded_bc_cpp.cuh).
//
// These lines were cut verbatim from inter_case_cpp.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_case_cpp.cu, verbatim ----
    // the coded patches of U and p_rgh and the expression patches of p_rgh: what each one's updates run, from the field
    // files' text. A patch whose type comes from an entry not keyed by its own name (a pattern, a group) is refused: the
    // snippet and the expressions are read from the patch's own entry
    {
        auto readCoded = [&](const std::string& field,
                             const auto& data,
                             std::vector<std::pair<std::size_t, CodedBCSpec>>& out)
        {
            const std::vector<CodedBCSpec> specs = parseCodedBCs(startDir + "/" + field);
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                const auto* entry = findPatchEntry(data, patches[pi]);
                if (!entry || (entry->type != "codedFixedValue" && entry->type != "codedMixed"))
                {
                    continue;
                }
                const CodedBCSpec* hit = nullptr;
                for (const CodedBCSpec& c : specs)
                {
                    if (c.patch == patches[pi].name)
                    {
                        hit = &c;
                    }
                }
                if (!hit || hit->mixed != (entry->type == "codedMixed"))
                {
                    throw std::runtime_error(
                        "brae interFoam: " + field + " patch `" + patches[pi].name + "` is " + entry->type + " from an "
                        "entry that is not keyed by the patch's own name (a pattern or a group); the snippet is read from "
                        "the patch's own entry only.");
                }
                out.emplace_back(pi, *hit);
            }
        };
        readCoded("U", UData, f.codedU);
        readCoded("p_rgh", prghData, f.codedPrgh);
        const std::vector<ExprBCSpec> exprSpecs = parseExprBCs(startDir + "/p_rgh");
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const auto* entry = findPatchEntry(prghData, patches[pi]);
            if (!entry || (entry->type != "exprFixedValue" && entry->type != "exprMixed"))
            {
                continue;
            }
            const ExprBCSpec* hit = nullptr;
            for (const ExprBCSpec& e : exprSpecs)
            {
                if (e.patch == patches[pi].name)
                {
                    hit = &e;
                }
            }
            if (!hit)
            {
                throw std::runtime_error(
                    "brae interFoam: p_rgh patch `" + patches[pi].name + "` is " + entry->type + " from an entry that is "
                    "not keyed by the patch's own name (a pattern or a group); the expressions are read from the patch's "
                    "own entry only.");
            }
            InterFields::ExprPatch e;
            e.spec = *hit;
            e.plan = exprPatchPlan(*hit, "brae interFoam");
            f.exprPrgh.emplace_back(pi, std::move(e));
        }
    }
