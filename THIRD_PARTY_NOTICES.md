# Third-Party Notices & Model Distribution

This repository bundles pure-Python symbolic kernel modules (`spinor_mcts`, `spinor_egraph_mcts`)
authored by the project contributors alongside pretrained checkpoints (`position_whole.pt`, `joint.pt`,
`bridge.pt`, `large.pt`) trained exclusively on synthetic forward-certified algebraic curricula
(no external proprietary datasets or reference amplitudes).

## Runtime Dependencies (Installed via PyPI / Official Indexes)

1. **FLINT & python-flint**
   - Homepage: https://flintlib.org/ , https://github.com/flintlib/python-flint
   - Licenses: FLINT is LGPL-3.0-or-later; `python-flint` bindings are MIT.
2. **PyTorch**
   - Homepage: https://pytorch.org/
   - License: BSD-3-Clause.
3. **NumPy**
   - Homepage: https://numpy.org/
   - License: BSD-3-Clause.
4. **platformdirs**
   - License: MIT.
5. **tomli** (Python < 3.11)
   - License: MIT.
6. **pytest** & **build** (optional `[dev]` dependencies; not required at runtime)
   - Licenses: MIT.

## Pretrained Checkpoints & Licensing

The bundled checkpoints below are distributed together with the source code under the **MIT License**
(see [LICENSE](LICENSE)). All four files are verified against `src/spinor_simplify/assets/models/registry.json`
using SHA-256 checksums on every load and in `spinor-simplify doctor`:

- `src/spinor_simplify/assets/models/position_whole.pt` (`PositionModelV4`, 893,187 parameters, SHA-256: `62e1a13c2dcab3089101a8a9c86b5db6591954e0f415ec32e7eb839eca0012df`)
- `src/spinor_simplify/assets/models/joint.pt` (legacy optional checkpoint, SHA-256: `c034e71ddabb4304d2ad36619a270571958e67f25dea544805172177bbffdcff`)
- `src/spinor_simplify/assets/models/bridge.pt` (opt-in Dual Zero `ZeroNet` self-play Bridge expert, SHA-256: `4762cdb891fd316d2c03986764fbda89bc0ed977f8506b013c4e5f6bd807d333`)
- `src/spinor_simplify/assets/models/large.pt` (opt-in Dual Zero `SignedZeroNet` self-play Large expert, SHA-256: `d007548b912ec68ccf93891e7bea652fdf05b2998562feaa5282c5469a1c93a9`)
