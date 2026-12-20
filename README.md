# Dual Information-Projection Rigidity and Quantum Umegaki Certificates

## Contents

- `main.tex`, `main.pdf`: Full manuscript on dual information-projection rigidity and quantum Umegaki divergence structure.
- `lean/DualProjectionRigidity1698.lean`: Zero-Mathlib Lean 4.37.1 algebraic certificates (`lean -DwarningAsError=true` and `leanchecker --fresh` clean).
- `analysis/1698_information_projection_dominos_verify.py` & `tests/test_1698_information_projection_dominos.py`: Exact verification and pytest regression suite.

## Verification

```bash
lean -DwarningAsError=true lean/DualProjectionRigidity1698.lean
pytest -q tests/test_1698_information_projection_dominos.py
```
