// Tests that no architecture file names its per-CGRA section cgra_defaults.
// The parser reads per_cgra_defaults and ignores every other section name
// without a diagnostic, so a file with the old name is mapped as the default
// 4x4 grid whatever it declares.

// RUN: not grep -l "^cgra_defaults:" %S/../arch_spec/*.yaml
