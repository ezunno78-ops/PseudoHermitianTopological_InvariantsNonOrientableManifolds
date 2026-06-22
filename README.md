# Pseudo-Hermitian Topological Chains on Non-Orientable Manifolds
## Code Repository

**Author:** Ennio Zunino (E. Zunino)  
**ORCID:** 0000-0003-2145-0273  
**DOI (Paper 1):** [10.5281/zenodo.20742056](https://doi.org/10.5281/zenodo.20742056)  
**DOI (Paper 2):** [10.5281/zenodo.20760367](https://doi.org/10.5281/zenodo.20760367)  
**DOI (MPaper):** [10.5281/zenodo.20792122](https://doi.org/10.5281/zenodo.20792122)

---

## Overview

Python code supporting a series of papers on pseudo-Hermitian
topological chains defined by the operator family

```
H(k; λ) = a(k) σ₃ + iλ σ₁ ,   a(k) = m − 2t Σⱼ cos kⱼ
```

on non-orientable manifolds (Möbius chain, Klein bottle, RP³, X⁴)
in dimensions d = 1, 2, 3, 4.

---

## Files

### Verification suites

| File | Checks | Covers |
|---|---|---|
| `verify_all_final.py` | 82/82 PASS | Paper 1 (d=1) |
| `verify_mpaper.py` | 57/57 PASS | MPaper §1–§9 |
| `mpaper_unified.py` | 52/52 PASS | MPaper + Supplement (Planck scale) |

### Simulation codes

| File | Content | Checks |
|---|---|---|
| `simulate_2d_v2.py` | Klein bottle, W(λ;d=2) | 25/25 PASS |
| `simulate_3d_v2.py` | RP³, selection rules | 39/39 PASS |
| `simulate_x4_mc_v2.py` | X⁴ Monte Carlo | 10/10 PASS |

**Total: 265/265 PASS.**

---

## Requirements

```bash
pip install numpy scipy mpmath
```

Python ≥ 3.8. Runtime: 5–10 min per suite.

---

## Quick start

```bash
python verify_all_final.py     # Paper 1: 82 checks
python verify_mpaper.py        # MPaper: 57 checks
python mpaper_unified.py       # MPaper+Supplement: 52 checks
python simulate_2d_v2.py       # Klein bottle: 25 checks
python simulate_3d_v2.py       # RP³: 39 checks
python simulate_x4_mc_v2.py   # X⁴: 10 checks
```

---

## Epistemic labels

| Label | Meaning |
|---|---|
| `[T]` | Theorem: closed analytic proof |
| `[T\|H]` | Theorem given Hypothesis H (λ=m_P, t=m_P/2) |
| `[V]` | Verification: numerical confirmation |
| `[E]` | Empirical: numerical observation |

---

## Key results

**Paper 1:** W_TM = 1 ↔ λ ∈ (|m−2t|, m+2t); ξ = 1.222a;
W_point-gap = 0 for full BDI† family; geometric
bifurcation at ε = 0⁺.

**MPaper:** ‖α‖²_{H¹} = ∞ ↔ W_TM = 1; |ĉₙ| ~ n⁻¹;
C_loc = λ/(2t sin k*); spectral balance f = 1/2 ↔ λ = m;
Freed-Hopkins C1–C4 explicit.

**Supplement (in MPaper):** Under Hypothesis H (λ=m_P):
k* = arccos(m/m_P − 1) encodes SM masses geometrically;
v_F = c; ξ → 1.135 ℓ_P universal; Shell IV (5–78 GeV)
empty — confirmed LHC/LEP; entanglement S_tot = 0.54269
universal.

---

## Paper series

1. **Paper 1** — Axiomatic Construction of the Bott Sequence  
   [10.5281/zenodo.20742056](https://doi.org/10.5281/zenodo.20742056)

2. **Paper 2** — Selection Rules, Weyl Spinors, Lorentz Algebra  
   [10.5281/zenodo.20760367](https://doi.org/10.5281/zenodo.20760367)

3. **MPaper** (with Supplement) — Spectral Reduction,
   Freed-Hopkins, Harmonic Structure, Planck-scale mass encoding  
   [10.5281/zenodo.20792122](https://doi.org/10.5281/zenodo.20792122)

---

## License

MIT License — see `LICENSE`.

---

## Citation

```bibtex
@misc{zunino2026_mpaper,
  author = {Zunino, Ennio},
  title  = {Pseudo-Hermitian Topological Invariants on
            Non-Orientable Manifolds},
  year   = {2026},
  doi    = {10.5281/zenodo.20792122},
  url    = {https://doi.org/10.5281/zenodo.20792122}
}
```
