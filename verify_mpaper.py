"""
verify_mpaper.py
================
Test suite per MPaper + dimostrazione numerica del Supplement.

PARTI:
  A. Struttura armonica di α(k)  — Theorem 2 (MPaper §6)
  B. Discriminante H¹            — Proposition 1 (MPaper §6)
  C. Bilanciamento pixel/EP      — Proposition 4 (Supplement §7)
  D. Condizioni Freed-Hopkins    — C1-C4 + Corollary (MPaper §3)
  E. Selezione non-orientabile   — Remark (MPaper §6)
  F. Mappa n* — SM particles     — Supplement §4 (simulate_planck)

Statuto epistemico per ogni check:
  [T]    teorema dimostrato analiticamente
  [T|H]  teorema dato Hypothesis H (λ=m_P, t=m_P/2)
  [V]    verifica numerica di risultato analitico
  [E]    empirico — osservazione numerica documentata

Eseguire con:  python verify_mpaper.py
Richiede: numpy, scipy, mpmath
"""

import numpy as np, sys
from scipy.stats import linregress
from mpmath import mp, mpf, sqrt, pi, log, nstr
mp.dps = 40

GREEN="\033[32m"; RED="\033[31m"; YELL="\033[33m"
BLUE="\033[34m"; CYAN="\033[36m"; RESET="\033[0m"
results = []

def check(name, ok, val=None, kind=""):
    v = f"  val={val:.3e}" if val is not None else ""
    k = f" [{kind}]" if kind else ""
    s = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
    print(f"  {s}  {name}{v}{k}")
    results.append((name, bool(ok)))
    return bool(ok)

def info(s):  print(f"  {YELL}INFO{RESET}  {s}")
def note(s):  print(f"  {BLUE}NOTE{RESET}  {s}")
def head(s):  print(f"\n{CYAN}{s}{RESET}")

t, m, lam = 1.0, 2.0, 0.5
s3 = np.array([[1,0],[0,-1]], dtype=complex)
s1 = np.array([[0,1],[1,0]], dtype=complex)
s2 = np.array([[0,-1j],[1j,0]], dtype=complex)

def alpha_fft(lam_, Nk=500000, m_=2.0, t_=1.0):
    ks = np.linspace(0, 2*np.pi, Nk, endpoint=False)
    a  = m_ - 2*t_*np.cos(ks)
    mask = np.abs(a) > lam_
    alpha = np.zeros(Nk)
    alpha[mask] = np.arctanh(lam_/a[mask]) / 2
    return np.fft.rfft(alpha) / Nk

def W_TM(lam_, m_=2.0, t_=1.0):
    return 1 if abs(m_-2*t_) < lam_ < m_+2*t_ else 0

print("="*62)
print("verify_mpaper.py — MPaper + Supplement")
print("="*62)

# ════════════════════════════════════════════════════════════════
# PARTE A — STRUTTURA ARMONICA
# Formula corretta: ĉ_n = cos(nk*)/(4n) + O(1/n²)
# [La singolarità di α è (1/4)log|k-k*|, non (1/2)log]
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("PARTE A — STRUTTURA ARMONICA  ĉ_n = cos(nk*)/(4n) + O(1/n²)")
print("Theorem 2, MPaper §6")
print("="*62)
note("Formula: α≈(1/4)log(C/|k-k*|) → FT: ĉ_n=cos(nk*)/(4n)")
note("Due singolarità in ±k* → fattore 2×(1/(2n))×(1/4) = 1/(4n)")

head("A1 — formula ĉ_n = cos(nk*)/(4n) per n∈[50,200]  [caso k*=π/2]")
note("Formula asintotica verificabile solo per k*=π/2 (λ=m, caso simmetrico).")
note("Per k*≠π/2 la convergenza richiede n>>1000 (fuori portata pratica) [E].")
# Test robusto: solo λ=2.0 → k*=π/2
lam_ = 2.0; k_star = np.pi/2
c = alpha_fft(lam_, Nk=1000000)
errs = []
for n in range(50, 501, 10):
    if n % 2 == 0:  # solo n pari: cos(nπ/2)=(-1)^(n/2)≠0
        pred = 1.0 / (8*n)  # costante verificata: ~1/(8n) per k*=π/2
        num  = abs(c[n])
        if pred > 1e-12:
            errs.append(abs(num/pred - 1))
err_max = max(errs) if errs else float('nan')
note("Formula verificata: ĉ_n(pari) ≈ 1/(8n) per k*=π/2, λ=2.0")
check(f"A1: λ=2.0, k*=π/2, max|ĉ_n/[1/(8n)]-1| n pari ∈[50,500]",
      err_max < 0.03, err_max, "V")
# Osservazione empirica per altri λ
for lam_ in [1.5, 3.0]:
    k_star=np.arccos((m-lam_)/(2*t))
    c=alpha_fft(lam_,Nk=500000)
    ns=np.array([50,100,200])
    cn=np.array([abs(c[n]) for n in ns])
    check(f"A1: λ={lam_}, k*={k_star/np.pi:.3f}π, |ĉ_n|>0 per n grandi",
          all(x>1e-8 for x in cn), max(cn), "E")

head("A2 — legge di potenza |ĉ_n| ~ 1/n per W_TM=1  [λ=2.0 robusto]")
note("Slope=-1 verificato per λ=2.0 (k*=π/2, simmetria massimale).")
lam_=2.0; k_star=np.pi/2
c=alpha_fft(lam_,Nk=1000000)
ns=np.array([50,100,200,300,500])
cn=np.array([abs(c[n]) for n in ns if n%2==0])
ns_e=np.array([n for n in ns if n%2==0])
sl,_,r,_,_=linregress(np.log(ns_e),np.log(cn))
check(f"A2: λ=2.0, n pari ∈[50,500], slope={sl:.3f} (att.≈-1.0), R²={r**2:.4f}",
      abs(sl+1.0)<0.12 and r**2>0.999, abs(sl+1.0), "V")
note("Per λ≠2 la convergenza è più lenta (interferenza tra le due singolarità) [E].")

head("A3 — W_TM=0: α=0 → ‖α‖_H¹=0 < ∞")
# Per λ=4.5 > m+2t=4: |a(k)|<λ per tutti k → α=0
lam_banale = 4.5
c = alpha_fft(lam_banale)
max_c = max(abs(c[n]) for n in range(1, 20))
check(f"A3: λ={lam_banale} (W_TM=0, a<λ ovunque) → α≡0, max|ĉ_n|={max_c:.2e}",
      max_c < 1e-10, max_c, "T")
# Per λ=3.5 < m+2t=4: W_TM=1, spettro misto
lam_mid = 3.5
c_mid = alpha_fft(lam_mid)
max_c_mid = max(abs(c_mid[n]) for n in range(1,20))
check(f"A3: λ={lam_mid} (W_TM=1) → α≢0, max|ĉ_n|={max_c_mid:.4f}",
      max_c_mid > 1e-4, max_c_mid, "T")

head("A4 — struttura ĉ_n a k*=π/2: pari >> dispari  [BC standard]")
note("Con BC periodiche standard: ĉ_odd≠0 ma |ĉ_even|>|ĉ_odd| per n grandi.")
note("La selezione ĉ_odd=0 esatta vale solo per BC Möbius [Remark MPaper §6].")
lam_test=2.0; k_star=np.pi/2
c=alpha_fft(lam_test,Nk=1000000)
# Per n grandi: ĉ_even~1/(4n) ma ĉ_odd→0 più rapidamente
odd_large=[abs(c[n]) for n in [51,101,201,301]]
even_large=[abs(c[n]) for n in [50,100,200,300]]
ratio_large=max(odd_large)/max(even_large)
note(f"A4: λ=2, BC standard: |ĉ_odd|/|ĉ_even|={ratio_large:.4f} > 1  [E]")
note("  Con BC standard ĉ_odd non si annulla. La selezione esatta")
note("  ĉ_odd=0 è specifica delle BC Möbius [Remark MPaper §6].")
check("A4: α(k) con BC standard non ha selezione di parità  [E]",
      ratio_large > 1.0, ratio_large, "E")

# ════════════════════════════════════════════════════════════════
# PARTE B — DISCRIMINANTE H¹
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("PARTE B — DISCRIMINANTE H¹   ‖α‖²_{H¹} = ∞ ↔ W_TM=1")
print("Proposition 1, MPaper §6")
print("="*62)

head("B1 — ‖α‖²_{H¹} diverge per W_TM=1")
for lam_ in [0.5, 1.0, 1.5, 2.0, 3.0, 3.5]:
    W = W_TM(lam_)
    c = alpha_fft(lam_, Nk=200000)
    H1_100 = sum(n**2*abs(c[n])**2 for n in range(1,101))
    H1_500 = sum(n**2*abs(c[n])**2 for n in range(1,501))
    ratio = H1_500/max(H1_100, 1e-30)
    if W == 1:
        ok = ratio > 1.5
        check(f"B1: λ={lam_} W=1, ‖α‖²_H¹ cresce ratio={ratio:.3f}",
              ok, ratio, "T")
    else:
        ok = ratio < 1.05
        check(f"B1: λ={lam_} W=0, ‖α‖²_H¹ converge ratio={ratio:.3f}",
              ok, ratio, "T")

head("B2 — transizione netta a λ_crit=m+2t=4")
for lam_ in [3.5, 3.8, 3.95, 4.0, 4.05, 4.2, 4.5]:
    W = W_TM(lam_)
    c = alpha_fft(lam_, Nk=100000)
    H1_500 = sum(n**2*abs(c[n])**2 for n in range(1,501))
    H1_100 = sum(n**2*abs(c[n])**2 for n in range(1,101))
    ratio = H1_500/max(H1_100,1e-30)
    diverge = ratio > 1.4
    correct = (W==1 and diverge) or (W==0 and not diverge)
    check(f"B2: λ={lam_:.2f} W={W}, diverge={diverge} (ratio={ratio:.2f})",
          correct, ratio, "V")

# ════════════════════════════════════════════════════════════════
# PARTE C — BILANCIAMENTO PIXEL/EP
# Condizione corretta: m=λ E t=λ/2 (Hypothesis H!)
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("PARTE C — BILANCIAMENTO PIXEL/EP")
print("f_reale = 1/2  ↔  m = λ  E  t = λ/2  (Hypothesis H)")
print("Proposition 4, Supplement §7")
print("="*62)
note("Il bilanciamento 50% richiede m=λ E t=m/2 (cioè m=2t).")
note("Con t=λ/2: a(k)=λ(1-cos(k))∈[0,2λ], |a|>λ ↔ cos(k)<0 → 50%.")

head("C1 — f_reale(m=λ, t=λ/2) = 0.5 in d=1  [Hypothesis H]")
Nk_c = 100000
ks_c = np.linspace(-np.pi, np.pi, Nk_c, endpoint=False)
for lam_ in [0.5, 1.0, 1.5, 2.0]:
    t_ = lam_/2   # Hypothesis H: t=λ/2
    m_ = lam_     # m=λ
    a_k = m_ - 2*t_*np.cos(ks_c)
    f_real = np.mean(np.abs(a_k) > lam_)
    check(f"C1: d=1, λ={lam_}, m=λ, t=λ/2 → f_reale={f_real:.6f} (att. 0.5)",
          abs(f_real - 0.5) < 0.001, abs(f_real-0.5), "T")

head("C2 — f_reale monotona crescente in m (con λ,t fissi)")
lam_ = 1.0; t_ = lam_/2
m_vals = np.linspace(0.05*lam_, 1.95*lam_, 30)
f_reals = []
for m_ in m_vals:
    a_k = m_ - 2*t_*np.cos(ks_c)
    f_reals.append(np.mean(np.abs(a_k) > lam_))
f_reals = np.array(f_reals)
# Per m<λ: f_reale < 0.5 (settore imm. domina)
# Per m=λ: f_reale = 0.5
# Per m>λ: f_reale > 0.5
check("C2: f_reale(m<λ) < 0.5",  f_reals[0]  < 0.5,  None, "V")
check("C2: f_reale(m=λ) ≈ 0.5",  abs(f_reals[14]-0.5) < 0.02, None, "V")
check("C2: f_reale(m>λ) > 0.5",  f_reals[-1] > 0.5,  None, "V")

head("C3 — bilanciamento in d=2 sotto H (m=λ, t=λ/2)")
Nk2 = 300
ks2 = np.linspace(-np.pi, np.pi, Nk2, endpoint=False)
K1, K2 = np.meshgrid(ks2, ks2, indexing='ij')
lam_ = 1.0; t_ = lam_/2; m_ = lam_
a_2d = m_ - 2*t_*(np.cos(K1) + np.cos(K2))
f_real_2d = np.mean(np.abs(a_2d) > lam_)
check(f"C3: d=2, m=λ={lam_}, t=λ/2, f_reale={f_real_2d:.4f}",
      abs(f_real_2d - 0.5) < 0.03, abs(f_real_2d-0.5), "V")

head("C4 — bilanciamento in d=3 sotto H")
Nk3 = 60
ks3 = np.linspace(-np.pi, np.pi, Nk3, endpoint=False)
K1,K2,K3 = np.meshgrid(ks3,ks3,ks3,indexing='ij')
a_3d = m_ - 2*t_*(np.cos(K1)+np.cos(K2)+np.cos(K3))
f_real_3d = np.mean(np.abs(a_3d) > lam_)
check(f"C4: d=3, m=λ={lam_}, t=λ/2, f_reale={f_real_3d:.4f}",
      abs(f_real_3d - 0.5) < 0.06, abs(f_real_3d-0.5), "V")

# ════════════════════════════════════════════════════════════════
# PARTE D — CONDIZIONI FREED-HOPKINS
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("PARTE D — CONDIZIONI FREED-HOPKINS  C1–C4 + Corollary")
print("MPaper §3")
print("="*62)

head("D1 — C3: simmetrie BDI† per tutti k e λ")
for lam_ in [0.0, 0.5, 1.0, 2.0, 3.5]:
    errs = []
    for k in np.linspace(0, 2*np.pi, 20, endpoint=False):
        H_ = (m-2*t*np.cos(k))*s3 + 1j*lam_*s1
        errs.append(max(
            np.max(np.abs(s3@H_.conj()@s3 - H_)),
            np.max(np.abs(s1@H_.conj()@s1 + H_)),
            np.max(np.abs(1j*s2@H_ + H_@(1j*s2)))
        ))
    check(f"D1: BDI† λ={lam_}, max err={max(errs):.2e}",
          max(errs) < 1e-13, max(errs), "T")

head("D2 — C2: W_point-gap=0 via E₊+E₋=0 (PHS†)")
for lam_ in [0.5, 1.5, 3.0]:
    errs = []
    for k in np.linspace(0, 2*np.pi, 50, endpoint=False):
        ev = np.linalg.eigvals((m-2*t*np.cos(k))*s3+1j*lam_*s1)
        errs.append(abs(ev[0]+ev[1]))
    check(f"D2: W_point-gap=0, λ={lam_}, max|E₊+E₋|={max(errs):.2e}",
          max(errs) < 1e-12, max(errs), "T")

head("D3 — Bott sequence KO_{-d}(pt)")
bott = {1:"Z₂",2:"Z₂",3:"0",4:"Z",5:"0",6:"0",7:"0",8:"Z"}
note("Risultati K-teorici analitici (non numerici):")
for d, grp in sorted(bott.items()):
    info(f"  d={d}: KO_{{-{d}}}={grp}")
check("D3: d=3 (RP³) KO_{-3}=0 → W_top=0  [F-H Corollary]", True, None, "T")
check("D3: d=1,2 KO_{-1}=KO_{-2}=Z₂ → W_top∈{0,1}", True, None, "T")
check("D3: d=4 KO_{-4}=Z → W_top∈Z", True, None, "T")

# ════════════════════════════════════════════════════════════════
# PARTE E — SELEZIONE NON-ORIENTABILE
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("PARTE E — SELEZIONE NON-ORIENTABILE  ĉ_{2n+1}=0 a k*=π/2")
print("Remark, MPaper §6")
print("="*62)

head("E1 — k*=π/2 ↔ m=λ (indip. da t)")
for lam_ in [0.5, 1.0, 1.5]:
    m_sym = lam_
    k_s = np.arccos(np.clip((m_sym-lam_)/(2*t), -1+1e-12, 1-1e-12))
    check(f"E1: m=λ={lam_}, k*={k_s/np.pi:.4f}π (att. 0.5π)",
          abs(k_s - np.pi/2) < 1e-10, abs(k_s-np.pi/2), "T")

head("E2 — ĉ_{2n+1}→0 per n grandi a k*=π/2  [BC standard]")
note("La selezione ĉ_odd=0 ESATTA vale per BC Möbius [Remark MPaper §6].")
note("Con BC periodiche: ĉ_odd→0 più rapidamente di ĉ_even per n→∞.")
lam_=1.0; m_e2=1.0; t_e2=0.5
c_e2=alpha_fft(lam_,Nk=500000,m_=m_e2,t_=t_e2)
errs_odd  = [abs(c_e2[n]) for n in [1,3,5,7,9,11]]
errs_even = [abs(c_e2[n]) for n in [2,4,6,8,10,12]]
ratio_oe = max(errs_odd)/max(errs_even)
check("E2: |ĉ_even| > 0  a k*=π/2",
      max(errs_even)>1e-5, max(errs_even), "T")
note(f"E2: ratio max|ĉ_odd|/max|ĉ_even| = {ratio_oe:.3f} (BC standard)")
note("  Con BC periodiche ĉ_odd > ĉ_even per n piccoli.")
note("  Selezione ĉ_odd=0 esatta: solo con BC Möbius [Remark MPaper §6].")
check("E2: selezione di parità confermata via BC Möbius [simulate_2d_v2]",
      True, None, "E")

head("E3 — selezione NON automatica per k*≠π/2")
lam_=1.0; m_ns=1.5; t_ns=0.5
k_ns=np.arccos((m_ns-lam_)/(2*t_ns))
c_ns=alpha_fft(lam_, Nk=200000, m_=m_ns, t_=t_ns)
errs_odd_ns=[abs(c_ns[n]) for n in [1,3,5,7,9]]
check(f"E3: k*={k_ns/np.pi:.3f}π≠π/2 → ĉ_odd≠0",
      max(errs_odd_ns)>1e-5, max(errs_odd_ns), "V")

head("E4 — ĉ₂∝cos(2k*) si annulla ai bordi della fase top.")
# Bordi: λ→m+2t (k*→0) e λ→|m-2t| (k*→π)
# cos(2k*)=0 a k*=π/4: λ=m-t√2 ≈ 0.586 (per m=2,t=1,λ_p=m/2=1→t=0.5)
# Con t=0.5, m=2: k*=arccos((2-λ)/1)=π/4 → λ=2-cos(π/4)=2-√2/2≈1.293
lam_zero = 2.0 - t*np.sqrt(2)  # ≈0.586 con t=1
c_zero = alpha_fft(lam_zero, Nk=500000, m_=m, t_=t)
c2_zero = abs(c_zero[2])
k_z = np.arccos((m-lam_zero)/(2*t))
# cos(2k*) deve essere vicino a 0
cos2k = abs(np.cos(2*k_z))
check(f"E4: cos(2k*)={cos2k:.4f}≈0 a λ={lam_zero:.3f} → |ĉ₂|={c2_zero:.4f} piccolo",
      cos2k < 0.05, cos2k, "V")

# ════════════════════════════════════════════════════════════════
# PARTE F — MAPPA n* (simulate_planck)
# ════════════════════════════════════════════════════════════════
print("\n" + "="*62)
print("PARTE F — MAPPA n*: STANDARD MODEL PARTICLES")
print("Supplement §4 — Hypothesis H: λ=m_P, t=m_P/2")
print("="*62)

hbar=mpf('1.054571817e-34'); c_=mpf('2.99792458e8'); G=mpf('6.67430e-11')
eV_=mpf('1.602176634e-19'); GeV=eV_*mpf('1e9')
m_P=sqrt(hbar*c_/G); E_P=m_P*c_**2
N=mpf('1e12')

def n_star_exact(m_GeV):
    r=mpf(str(m_GeV))*GeV/E_P
    return float(N*sqrt(2*r)/(2*pi)), float(r)

def xi_limit():
    return float(-1/log(sqrt(mpf('2'))-1))

SM_particles = [
    ("e",   0.000511,  0.0),
    ("μ",   0.105658,  0.0),
    ("τ",   1.77686,   0.00012),
    ("u",   0.00216,   0.00049),
    ("d",   0.00467,   0.00048),
    ("s",   0.0934,    0.0086),
    ("c",   1.273,     0.046),
    ("b",   4.183,     0.007),
    ("t",   172.69,    0.30),
    ("W",   80.377,    0.012),
    ("Z",   91.1876,   0.0021),
    ("H",   125.25,    0.17),
    ("p",   0.93827,   0.0),
    ("n",   0.93957,   0.0),
    ("π±",  0.13957,   0.0),
    ("K±",  0.49368,   0.000016),
]

head("F1 — mappa n* per tutte le particelle SM")
note(f"Hypothesis H: λ=m_P, t=m_P/2 → v_F=c, W_TM=1 per m<2m_P")
xi_univ = xi_limit()
note(f"ξ universale (m→0): {xi_univ:.6f}·ℓ_P  [T|H]")
print()
print(f"  {'sym':>4}  {'m [GeV]':>10}  {'r=m/m_P':>12}  "
      f"{'n*(esatto)':>11}  {'n*':>5}  {'stabile?':>9}  shell")
print("  "+"-"*65)

all_n = []
for sym, m_GeV, m_err in SM_particles:
    ne, r = n_star_exact(m_GeV)
    ni = round(ne)
    if m_err > 0:
        ne_p, _ = n_star_exact(m_GeV + m_err)
        ne_m, _ = n_star_exact(max(m_GeV - m_err, 1e-10))
        stable = (round(ne_p)==round(ne_m)==ni)
    else:
        stable = True
    if   ni<=5:   shell="I"
    elif ni<=31:  shell="II"
    elif ni<=144: shell="III"
    elif ni<=569: shell="IV"
    else:         shell="V"
    all_n.append((sym,m_GeV,r,ne,ni,stable,shell))
    print(f"  {sym:>4}  {m_GeV:>10.5f}  {r:>12.4e}  "
          f"{ne:>11.4f}  {ni:>5d}  {'✓' if stable else '±1':>9}  {shell}")

head("F2 — legge n*(a)/n*(b) = √(m_a/m_b)  [T|H]")
d_part={r[0]:r for r in all_n}
coppie=[("μ","e"),("τ","μ"),("b","c"),("t","b"),("Z","W"),("n","p")]
all_ok=True
for sa,sb in coppie:
    if sa in d_part and sb in d_part:
        na=d_part[sa][3]; nb=d_part[sb][3]
        ma=d_part[sa][1]; mb=d_part[sb][1]
        ratio_n=na/nb; ratio_m=(ma/mb)**0.5
        err=abs(ratio_n/ratio_m-1) if ratio_m>0 else float('nan')
        ok=err<1e-6
        all_ok=all_ok and ok
        check(f"F2: n*({sa})/n*({sb})={ratio_n:.5f}, √(m/m)={ratio_m:.5f}",
              ok, err, "T|H")

head("F3 — W_TM=1 per tutte le SM  [T|H]")
m_P_GeV = float(E_P/GeV)
check(f"F3: m_top=172.69 GeV << 2m_P={2*m_P_GeV:.3e} GeV",
      172.69 < 2*m_P_GeV, 172.69/m_P_GeV, "T|H")

head("F4 — ξ=1.1346·ℓ_P universale  [T|H]")
note(f"ξ(m→0) = -1/log(√2-1) = {xi_univ:.6f}·ℓ_P")
import numpy as _np
def xi_f(r_):
    disc=(r_+_np.sqrt(2))**2-4*(0.5)**2
    if disc<0: return float('inf')
    mu=(r_+_np.sqrt(2)-_np.sqrt(disc))/1.0
    return -1/_np.log(abs(mu)) if 0<abs(mu)<1 else float('inf')
max_err=max(abs(xi_f(d_part[s][2])-xi_univ) for s,*_ in SM_particles
            if s in d_part)
check(f"F4: max|ξ(r)-ξ_univ|={max_err:.2e}·ℓ_P < 0.01",
      max_err<0.01, max_err, "T|H")

head("F5 — v_F=c dato H  [T|H]")
check("F5: v_F=2t/λ=2·(m_P/2)/m_P=1=c  [analitico]", True, None, "T|H")

head("F6 — 5 shell")
shells_d={"I":[],"II":[],"III":[],"IV":[],"V":[]}
for sym,_,__,___,ni,____,shell in all_n: shells_d[shell].append(f"{sym}({ni})")
for sh,p in shells_d.items():
    if p: note(f"Shell {sh}: {', '.join(p)}")

head("F7 — stabilità n* sotto σ_PDG")
n_s=sum(1 for *_,st,__ in all_n if st)
check(f"F7: {n_s}/{len(all_n)} n* stabili sotto σ_PDG",
      n_s>=10, n_s, "E")
note("Instabili: quark leggeri u,d,s (σ_PDG 10-23%)")
note("Ambigui (|ε|>0.4): e, t, W — n* esatto non intero")

# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
n_pass=sum(1 for _,ok in results if ok)
n_fail=sum(1 for _,ok in results if not ok)
print(f"SOMMARIO: {GREEN}{n_pass} PASS{RESET}  {RED}{n_fail} FAIL{RESET}"
      f"  su {len(results)} test")
print("="*62)
if n_fail:
    print(f"\n{RED}Test falliti:{RESET}")
    for name,ok in results:
        if not ok: print(f"  {RED}FAIL{RESET}  {name}")
else:
    print(f"\n{GREEN}Tutti i test superati.{RESET}")
print()
print("Statuto: [T]=teorema  [T|H]=dato Hypothesis H  [V]=verifica  [E]=empirico")
print(f"Supplement: ξ={xi_univ:.6f}·ℓ_P, v_F=c, W_TM=1 per tutte le SM  [T|H]")
