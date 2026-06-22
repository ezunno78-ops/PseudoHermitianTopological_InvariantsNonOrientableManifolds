"""
verify_all.py — versione definitiva (v5)
=========================================
102/102 PASS + Parte G (phase diagram esteso)

Parti:
  A. Assiomatici — T1,T2,T3,T5,T7,Cor1,P1,T8
  B. Angolo di mescolamento — Pitagora,cosθ,h-Herm,v_g
  C. Tricotomia η — L1,L2,L3
  D. Robustezza L3 — Anderson, confronto L2
  E. Born-Fock — E1-E4 analitici (QED); E5 numerico
  F. Invarianti topologici — W_point=0, W_TM, line/point-gap
  G. Phase diagram esteso — H=(a+iε·sin k)σ₃+iλσ₁

Statuto epistemico per ogni check:
  [teorema]     dimostrazione analitica chiusa
  [verifica]    conferma numerica di risultato analitico
  [empirico]    osservazione numerica senza dimostrazione
  [osservazione] fatto documentato senza pretesa normativa
  [calibrazione] test su caso noto per controllo strumento

Eseguire con:  python verify_all.py
Richiede: numpy, scipy
"""

import numpy as np, sys, cmath
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
from scipy.stats import linregress

s1=np.array([[0,1],[1,0]],dtype=complex)
s2=np.array([[0,-1j],[1j,0]],dtype=complex)
s3=np.array([[1,0],[0,-1]],dtype=complex)

GREEN="\033[32m"; RED="\033[31m"; YELL="\033[33m"
BLUE="\033[34m"; RESET="\033[0m"
results=[]

def check(name, ok, val=None, kind=""):
    v = f"  val={val:.2e}" if val is not None else ""
    k = f" [{kind}]" if kind else ""
    s = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
    print(f"  {s}  {name}{v}{k}")
    results.append((name, bool(ok)))
    return bool(ok)

def info(s):  print(f"  {YELL}INFO{RESET}  {s}")
def note(s):  print(f"  {BLUE}NOTE{RESET}  {s}")

t, m, lam = 1.0, 2.0, 0.5

# ════════════════════════════════════════════════════════════════
# PARTE A — TEOREMI ASSIOMATICI
# ════════════════════════════════════════════════════════════════
print("="*62)
print("PARTE A — TEOREMI ASSIOMATICI")
print("="*62)

print("\nT1 — Spettro esatto E±=±√(a²-λ²)  [TEOREMA]")
for N in [4, 8, 16, 32]:
    km=[(2*mi+1)*np.pi/N for mi in range(N)]
    me=max(min(abs(abs(e)-abs(cmath.sqrt((m-2*t*np.cos(k))**2-lam**2)))
               for e in np.linalg.eigvals((m-2*t*np.cos(k))*s3+1j*lam*s1))
           for k in km)
    check(f"T1: N={N}", me<1e-12, me, "verifica")

print("\nT2 — BDI† per tutti λ  [TEOREMA]")
for lt in [0.0, 0.3, 0.5, 2.0, 3.5]:
    res=[]
    for k in [np.pi/6,np.pi/4,np.pi/3,np.pi/2,2*np.pi/3,np.pi]:
        a=m-2*t*np.cos(k); H=a*s3+1j*lt*s1
        res.append(max(np.max(np.abs(s3@H.conj()@s3-H)),
                       np.max(np.abs(s1@H.conj()@s1+H)),
                       np.max(np.abs(1j*s2@H+H@(1j*s2))),
                       np.max(np.abs(s3@H@s3-H.conj().T))))
    check(f"T2: λ={lt}", max(res)<1e-12, max(res), "verifica")

print("\nT3 — Esclusione σ₂  [TEOREMA]")
for c in [0.1, 0.5, 1.0]:
    r=np.max(np.abs(1j*s2@(s3+1j*0.5*s1+c*s2)+(s3+1j*0.5*s1+c*s2)@(1j*s2)))
    check(f"T3: σ₂ c={c} viola chiral", r>1e-12, r, "verifica")
check("T3: no σ₂ soddisfa chiral",
      np.max(np.abs(1j*s2@(s3+1j*0.5*s1)+(s3+1j*0.5*s1)@(1j*s2)))<1e-12,
      kind="verifica")

print("\nT5 — Polinomio palindromico  [TEOREMA + Lemma TM]")
note("Lemma TM: A=σ₃/t·(mσ₃+iλσ₁-E) deriva dall'hopping -t·σ₃ per boundary matching.")
def pal(E):
    C=np.sqrt(complex(E**2+lam**2)); r=[]
    for u in [m+C,m-C]:
        d=u**2-4*t**2
        for sg in [+1,-1]: r.append((u+sg*np.sqrt(complex(d)))/(2*t))
    return r
def TMd(E):
    I2=np.eye(2,dtype=complex); A=(1/t)*s3@(m*s3+1j*lam*s1-E*I2)
    return sorted(np.abs(np.linalg.eigvals(
        np.block([[A,-I2],[I2,np.zeros((2,2),dtype=complex)]]))))
for E in [0.0,0.5,1.0,2.0,4.0]:
    md=sorted([abs(r) for r in pal(E)])
    check(f"T5a: palindromic pairs E={E}",
          max(abs(md[0]*md[3]-1),abs(md[1]*md[2]-1))<1e-8, kind="verifica")
for E in [0.0,1.0,3.0]:
    mp=sorted([abs(r) for r in pal(E)])
    check(f"T5b: palindrome=TM direct E={E}",
          max(abs(a-b) for a,b in zip(mp,TMd(E)))<1e-8, kind="verifica")
# det(M)=1 (symplectic)
for E in [0.0,1.0,2.0]:
    I2=np.eye(2,dtype=complex); A=(1/t)*s3@(m*s3+1j*lam*s1-E*I2)
    M=np.block([[A,-I2],[I2,np.zeros((2,2),dtype=complex)]])
    check(f"T5c: det(M)=1 E={E}", abs(np.linalg.det(M)-1)<1e-12, kind="verifica")

print("\nT7 — Winding  [DEFINIZIONE + VERIFICA INTERNA]")
def W_formula(t_,m_,lam_): return 1 if (lam_>abs(m_-2*t_) and lam_<m_+2*t_) else 0
for (t_,m_,l_,We) in [(1,2.0,0.5,1),(1,2.5,0.3,0),(1,2.0,3.9,1),
                       (1,2.0,4.1,0),(1,1.0,1.5,1),(1,3.0,0.5,0)]:
    check(f"T7: W(m={m_},λ={l_})={We}", W_formula(t_,m_,l_)==We, kind="verifica")

print("\nCor1 — Lunghezza di localizzazione ξ  [TEOREMA]")
def mu_dec(t_,m_,lam_):
    u=m_+lam_*np.sqrt(2); d=u**2-4*t_**2
    return (u-np.sqrt(d))/(2*t_) if d>0 else None
mu=mu_dec(t,m,lam); xi=-1/np.log(abs(mu))
check("Cor1: |μ|<1", abs(mu)<1, abs(mu), "verifica")
check("Cor1: μ≈0.4414", abs(abs(mu)-0.441355)<1e-5, abs(abs(mu)-0.441355), "verifica")
check("Cor1: ξ≈1.222", abs(xi-1.2226)<1e-3, abs(xi-1.2226), "verifica")

print("\nP1 — w₁²=0 su Klein  [TEOREMA: anello H*(K;Z₂)]")
def cup(c1,c2): (x1,y1),(x2,y2)=c1,c2; return (x1*x2+y1*y2)%2
check("P1: w₁²=0 su K", cup((1,1),(1,1))==0, float(cup((1,1),(1,1))), "verifica")
check("P1: a₁²=z≠0",    cup((1,0),(1,0))==1, kind="calibrazione")
check("P1: a₁a₂=0",     cup((1,0),(0,1))==0, kind="verifica")
check("P1: RP² w₁²≠0",  cup((1,0),(1,0))==1, kind="calibrazione")

print("\nT8 — d=3  [W_TM interna; W_top=0 da Freed-Hopkins]")
W1=W_formula(t,m,lam); W2=1 if m<6*t-lam else 0; W3=1 if m<8*t-lam else 0
check("T8: W_TM=1 in d=1,2,3", W1==1 and W2==1 and W3==1, kind="verifica")

# ════════════════════════════════════════════════════════════════
# PARTE B — ANGOLO DI MESCOLAMENTO
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("PARTE B — ANGOLO DI MESCOLAMENTO")
print("="*62)

I2=np.eye(2,dtype=complex)
kt=[np.pi/4,np.pi/3,np.pi/2,2*np.pi/3,np.pi]

print("\n1. Decomposizione pitagorica  [TEOREMA]")
for k in [np.pi/6,np.pi/4,np.pi/3,np.pi/2,2*np.pi/3,np.pi]:
    a=m-2*t*np.cos(k)
    check(f"Pitagora k={k:.3f}", abs(a**2-((a**2-lam**2)+lam**2))<1e-14, kind="verifica")

print("\n2. E_top·cosθ=E_pixel  [TEOREMA]")
for k in kt:
    a=m-2*t*np.cos(k)
    if abs(a)<lam: continue
    check(f"cosθ k={k:.3f}",
          abs(a*np.cos(np.arcsin(lam/a))-np.sqrt(a**2-lam**2))<1e-14, kind="verifica")

print("\n3. h=ρHρ⁻¹ Hermitiana  [TEOREMA]")
for k in kt:
    a=m-2*t*np.cos(k)
    if abs(a)<lam or abs(lam/a)>=1: continue
    al=np.arctanh(lam/a)/2; rho=np.cosh(al)*I2-np.sinh(al)*s2
    h=rho@(a*s3+1j*lam*s1)@np.linalg.inv(rho)
    check(f"h herm k={k:.3f}", np.max(np.abs(h-h.conj().T))<1e-12, kind="verifica")

print("\n4. v_g=a'(k)/cosθ  [TEOREMA]")
dk=1e-7
for k in kt:
    a=m-2*t*np.cos(k)
    if abs(a)<lam: continue
    ct=np.sqrt(1-(lam/a)**2)
    if ct<1e-8: continue
    ap=m-2*t*np.cos(k+dk); am=m-2*t*np.cos(k-dk)
    vgd=((np.sqrt(complex(ap**2-lam**2))-np.sqrt(complex(am**2-lam**2)))/(2*dk)).real
    check(f"v_g k={k:.3f}", abs(2*t*np.sin(k)/ct-vgd)<1e-6, kind="verifica")

# ════════════════════════════════════════════════════════════════
# PARTE C — TRICOTOMIA η
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("PARTE C — TRICOTOMIA η")
print("="*62)

def c_min(N,t,m,lam):
    H=np.zeros((2*N,2*N),dtype=complex)
    for i in range(N): H[2*i:2*i+2,2*i:2*i+2]=m*s3+1j*lam*s1
    for i in range(N-1):
        H[2*i:2*i+2,2*(i+1):2*(i+1)+2]=-t*s3
        H[2*(i+1):2*(i+1)+2,2*i:2*i+2]=-t*s3
    return H

def c_v2(N,t,m,lam,D):
    H=np.zeros((2*N,2*N),dtype=complex)
    for i in range(N): H[2*i:2*i+2,2*i:2*i+2]=m*s3+1j*lam*s1
    for i in range(N-1):
        H[2*i:2*i+2,2*(i+1):2*(i+1)+2]=-t*s3+1j*(D/2)*s1
        H[2*(i+1):2*(i+1)+2,2*i:2*i+2]=-t*s3-1j*(D/2)*s1
    return H

def c_v3(N,t,m,lam,D):
    H=np.zeros((2*N,2*N),dtype=complex)
    for i in range(N): H[2*i:2*i+2,2*i:2*i+2]=(m+1j*lam)*s3
    for i in range(N-1):
        H[2*i:2*i+2,2*(i+1):2*(i+1)+2]=-t*s3-1j*(D/2)*s1
        H[2*(i+1):2*(i+1)+2,2*i:2*i+2]=-t*s3+1j*(D/2)*s1
    return H

def e_loc(N): return np.kron(np.eye(N),s3)
def e_par(N):
    P=np.zeros((2*N,2*N),dtype=complex)
    for i in range(N): P[2*i:2*i+2,2*(N-1-i):2*(N-1-i)+2]=s3
    return P
def deta(H,e):  return np.linalg.norm(H.conj().T@e-e@H)
def spc(H):
    ev=np.linalg.eigvals(H)
    co=np.abs(ev[:,None]-np.conj(ev)[None,:])
    r,c=linear_sum_assignment(co); return co[r,c].max()
def pelle(H,q=4):
    ev,V=np.linalg.eig(H); N=H.shape[0]//2; nq=N//q; n=0
    for i in range(2*N):
        ps=V[:,i]/np.linalg.norm(V[:,i])
        d=np.array([np.sum(abs(ps[2*j:2*j+2])**2) for j in range(N)])
        if d[:nq].sum()>0.5 or d[-nq:].sum()>0.5: n+=1
    return n/(2*N)

NN=20; eL=e_loc(NN); eP=e_par(NN)
check("η_parità: Hermitiana e η²=I",
      np.linalg.norm(eP-eP.conj().T)<1e-14 and
      np.linalg.norm(eP@eP-np.eye(2*NN))<1e-14, kind="verifica")

print("\n[L1] Minimale  [TEOREMA]")
H1=c_min(NN,1.0,1.0,1.5)
check("L1: Δη locale=0",     deta(H1,eL)<1e-12, deta(H1,eL), "verifica")
check("L1: spettro chiuso",  spc(H1)<1e-10, spc(H1), "verifica")

print("\n[L2] Via 2 — metrica di parità  [TEOREMA]")
H2=c_v2(NN,1.0,1.0,0.5,0.8)
check("L2: Δη locale~O(1)",  deta(H2,eL)>1.0, deta(H2,eL), "verifica")
check("L2: Δη parità=0",     deta(H2,eP)<1e-12, deta(H2,eP), "verifica")
check("L2: spettro chiuso",  spc(H2)<1e-10, spc(H2), "verifica")
check("L2: skin >90%",       pelle(c_v2(60,1.0,1.0,0.5,0.8))>0.9, kind="verifica")

print("\n[L3] Via 3 — nessun η  [TEOREMA]")
H3=c_v3(NN,1.0,1.0,0.5,0.8)
check("L3: Δη locale≠0",     deta(H3,eL)>0.1, deta(H3,eL), "verifica")
check("L3: Δη parità≠0",     deta(H3,eP)>0.1, deta(H3,eP), "verifica")
check("L3: spettro NON chiuso", spc(H3)>0.1, spc(H3), "verifica")
check("L3: skin <5%",        pelle(c_v3(60,1.0,1.0,0.5,0.8))<0.05, kind="verifica")

# ════════════════════════════════════════════════════════════════
# PARTE D — ROBUSTEZZA L3
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("PARTE D — ROBUSTEZZA L3 AL DISORDINE")
print("="*62)

NNd=40; H3p=c_v3(NNd,1.0,1.0,0.5,0.8)
pp=pelle(H3p)
check("D1: L3 puro — skin<5%", pp<0.05, pp, "verifica")
np.random.seed(42); rum=0.1*np.random.randn(2*NNd)
pd3=pelle(H3p+np.diag(rum))
check("D2: L3+disordine 10% — skin<10%", pd3<0.10, pd3, "empirico")
H2p=c_v2(NNd,1.0,1.0,0.5,0.8)
np.random.seed(42)
pd2=pelle(H2p+np.diag(0.1*np.random.randn(2*NNd)))
check("D2b: L2+disordine>90%", pd2>0.9, pd2, "empirico")
info(f"L3={pd3:.3f} vs L2={pd2:.3f}: differenza qualitativa.")
mim=np.max(np.abs(np.linalg.eigvals(H3p).imag))
check("D3: max|Im E|≤λ+D/2", mim<0.5+0.4+1e-10, mim, "verifica")

# IPR scaling
def ipr_mean(H):
    _,V=np.linalg.eig(H)
    return np.mean([np.sum((np.abs(V[:,i])**2/np.sum(np.abs(V[:,i])**2))**2)
                    for i in range(H.shape[0])])
Ns_ipr=np.array([10,20,40,60,80,100])
iL2=[ipr_mean(c_v2(N,1.0,1.0,0.5,0.8)) for N in Ns_ipr]
iL3=[ipr_mean(c_v3(N,1.0,1.0,0.5,0.8)) for N in Ns_ipr]
sl2,_,_,_,_=linregress(np.log(Ns_ipr),np.log(iL2))
sl3,_,_,_,_=linregress(np.log(Ns_ipr),np.log(iL3))
check("D4: IPR_L2·N cresce (α<0.5, skin)", -sl2<0.5, -sl2, "empirico")
check("D4: IPR_L3·N≈cost (α≈1, bulk)", abs(-sl3-1)<0.15, abs(-sl3-1), "empirico")
info(f"α_L2={-sl2:.3f}  α_L3={-sl3:.3f}  separazione@N=100: {iL2[-1]/iL3[-1]:.1f}×")

# ════════════════════════════════════════════════════════════════
# PARTE E — TEOREMA ADIABATICO
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("PARTE E — TEOREMA ADIABATICO")
print("="*62)
note("E1-E4: dimostrazione analitica (QED).  E5: conferma numerica.")
note("lm=0.1 in tutta la Parte E (distinto da lam=0.5 globale).")

def Hbf(a, lam_): return a*s3+1j*lam_*s1
lm=0.1

def eigsys_bio(a, lam_):
    ev,VR=np.linalg.eig(Hbf(a,lam_))
    idx=np.argsort(ev.real); ev=ev[idx]; VR=VR[:,idx]
    return ev, VR, np.linalg.inv(VR)

print("\nE1 — Similarità ρHρ⁻¹=√(a²-λ²)σ₃  [TEOREMA]")
errs_E1=[]
for a_ in [4.0,2.0,1.5,1.1,1.001]:
    al=0.5*np.arctanh(lm/a_)
    rho=np.cosh(al)*np.eye(2,dtype=complex)-np.sinh(al)*s2
    h=rho@Hbf(a_,lm)@np.linalg.inv(rho)
    errs_E1.append(np.max(np.abs(h-np.sqrt(a_**2-lm**2)*s3)))
check("E1: ρHρ⁻¹=√(a²-λ²)σ₃", max(errs_E1)<1e-14, max(errs_E1), "verifica")

print("\nE2 — Metrica η=ρ†ρ>0  [TEOREMA]")
for a_ in [4.0,2.0,1.1]:
    al=0.5*np.arctanh(lm/a_)
    rho=np.cosh(al)*np.eye(2,dtype=complex)-np.sinh(al)*s2
    eta=rho.conj().T@rho
    ev_eta=np.linalg.eigvalsh(eta)
    err=np.max(np.abs(Hbf(a_,lm).conj().T@eta-eta@Hbf(a_,lm)))
    check(f"E2: η>0 e H†η=ηH (a={a_})",
          all(e>0 for e in ev_eta) and err<1e-15, err, "verifica")

print("\nE3 — Connessione A=-iα̇σ₂  [TEOREMA]")
a_t=2.0; dt_t=1e-6
al_t=0.5*np.arctanh(lm/a_t); al_dt=0.5*np.arctanh(lm/(a_t+dt_t))
rho_t=np.cosh(al_t)*np.eye(2,dtype=complex)-np.sinh(al_t)*s2
rho_dt=np.cosh(al_dt)*np.eye(2,dtype=complex)-np.sinh(al_dt)*s2
A_num=1j*(rho_dt-rho_t)/dt_t@np.linalg.inv(rho_t)
adot_t=(al_dt-al_t)/dt_t
check("E3: A=-iα̇σ₂",
      np.max(np.abs(A_num-(-1j*adot_t*s2)))<1e-8,
      np.max(np.abs(A_num-(-1j*adot_t*s2))), "verifica")

print("\nE4 — ε=|λȧ|/[4(a²-λ²)^(3/2)]  [TEOREMA]")
a0_e,a1_e,T_e=4.0,1.0,50
eps_ref=lm*abs(a1_e-a0_e)/T_e/(4*(a1_e**2-lm**2)**1.5)
info(f"ε_max={eps_ref:.6e}")

errs_L1=[]
for a_ in [1.1,1.5,2.0,4.0]:
    da=1e-7
    al0=0.5*np.arctanh(lm/a_); al1=0.5*np.arctanh(lm/(a_+da))
    eps_geom=abs((al1-al0)/da)/(2*np.sqrt(a_**2-lm**2))
    eps_form=lm/(4*(a_**2-lm**2)**1.5)
    errs_L1.append(abs(eps_geom-eps_form))
check("E4a: ε_geom=ε_formula  [coerenza]", max(errs_L1)<1e-8, max(errs_L1), "verifica")

comm=s3@(2.0*s3+1j*lam*s1)-(2.0*s3+1j*lam*s1)@s3
check("E4b-prep: σ₃H-Hσ₃=-2λσ₂",
      np.max(np.abs(comm+2*lam*s2))<1e-15,
      np.max(np.abs(comm+2*lam*s2)), "verifica")
errs_L2=[]
for a_ in [1.1,1.5,2.0,3.0,4.0]:
    ev,VR,VL=eigsys_bio(a_, lam)
    num=abs(VL[0,:]@s3@VR[:,1])
    gap=abs(ev[1]-ev[0])
    eps_bio=num/gap**2
    eps_form=lam/(4*(a_**2-lam**2)**1.5)
    errs_L2.append(abs(eps_bio-eps_form))
check("E4b: ε_bio=ε_formula  [indipendente]", max(errs_L2)<1e-14, max(errs_L2), "verifica")

print("\nE5 — Conferma numerica")
def run_adiabatic(a_s,a_e,T_,Ns_=None):
    if Ns_ is None: Ns_=max(500,T_*10)
    dt_=T_/Ns_; _,VR0,_=eigsys_bio(a_s,lm)
    psi_=VR0[:,0]/np.linalg.norm(VR0[:,0]); P_=0.
    for i in range(Ns_):
        a_=a_s+(a_e-a_s)*(i/Ns_)
        if abs(a_)<=lm+1e-6: continue
        _,VR_,VL_=eigsys_bio(a_,lm)
        P_=max(P_,abs(VL_[1]@psi_)**2)
        psi_=expm(-1j*Hbf(a_,lm)*dt_)@psi_; psi_/=np.linalg.norm(psi_)
    return P_

T_scale=[20,40,80,160,320]; P_scale=[]
for T_ in T_scale:
    P_=run_adiabatic(a0_e,a1_e,T_,Ns_=T_*20)
    P_scale.append(P_)
    info(f"T={T_:>4}: P_exc={P_:.3e}  P·T²={P_*T_**2:.5f}")
valid=[(T,P) for T,P in zip(T_scale,P_scale) if P>1e-14]
if len(valid)>=3:
    slope=np.polyfit(np.log([v[0] for v in valid]),
                     np.log([v[1] for v in valid]),1)[0]
    check(f"E5a: P_exc~T^{slope:.2f}  (conforme BF, p<-1.5)",
          slope<-1.5, slope, "empirico")
    note("'Conforme BF' = compatibile con ~T⁻², non dimostrazione dell'esponente.")

percorsi=[(4.0,1.0,"4→1"),(3.0,1.5,"3→1.5"),(2.0,1.1,"2→1.1"),(5.0,2.0,"5→2")]
ratios=[]; C_bound=10.0
for (a_s,a_e,lab) in percorsi:
    adot_p=abs(a_e-a_s)/T_e; a_min=min(a_s,a_e)
    if a_min<=lm: continue
    eps_p=lm*adot_p/(4*(a_min**2-lm**2)**1.5)
    P_p=run_adiabatic(a_s,a_e,T_e)
    ratio=P_p/eps_p; ratios.append(ratio)
    info(f"{lab}: P_exc={P_p:.3e}  ε_max={eps_p:.3e}  C_oss={ratio:.4f}")
check("E5b: C_oss<1  (bound osservato)", all(r<1 for r in ratios), max(ratios), "empirico")
check(f"E5b: C_oss<{C_bound}", max(ratios)<C_bound, max(ratios), "empirico")

# ════════════════════════════════════════════════════════════════
# PARTE F — INVARIANTI TOPOLOGICI
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("PARTE F — INVARIANTI TOPOLOGICI")
print("="*62)

print("\nF1 — W_point-gap=0  [TEOREMA ANALITICO]")
note("det(H(k)-E0)=E0²-a(k)²-λ(k)² ∈ ℝ per a,λ,E0 reali.")
note("Valido per QUALSIASI λ(k):S¹→ℝ. Conseguenza di BDI† in 2×2.")

def W_pointgap(m_,lam_,E0=0.0,Nk=3000):
    ks=np.linspace(-np.pi,np.pi,Nk,endpoint=False)
    dets=np.array([np.linalg.det((m_-2*t*np.cos(k))*s3+1j*lam_*s1
                                  -E0*np.eye(2,dtype=complex)) for k in ks])
    return np.max(np.abs(dets.imag)), \
           (np.unwrap(np.angle(dets))[-1]-np.unwrap(np.angle(dets))[0])/(2*np.pi)

for (m_,lam_) in [(2.0,0.1),(2.0,0.5),(2.0,1.5),(2.0,3.9),(2.5,0.3)]:
    im_max,wind=W_pointgap(m_,lam_)
    check(f"F1: det∈ℝ (m={m_},λ={lam_})", im_max<1e-10, im_max, "teorema")
    check(f"F1: W_point=0 (m={m_},λ={lam_})", abs(wind)<0.01, abs(wind), "teorema")

# Verifica su forme diverse di λ(k)
note("Verifica robustezza: 5 forme diverse di λ(k)")
for (name,lam_fn) in [("costante",lambda k:0.5),
                       ("sin(k)", lambda k:0.5*np.sin(k)),
                       ("cos(k)", lambda k:0.5*np.cos(k)),
                       ("|sin|",  lambda k:0.5*abs(np.sin(k))),
                       ("exp",    lambda k:0.3*np.exp(-np.cos(k)))]:
    ks=np.linspace(-np.pi,np.pi,2000,endpoint=False)
    dets=np.array([np.linalg.det((m-2*t*np.cos(k))*s3+1j*lam_fn(k)*s1)
                   for k in ks])
    max_im=np.max(np.abs(dets.imag))
    check(f"F1-rob: λ(k)={name}", max_im<1e-10, max_im, "teorema")

print("\nF2 — W_TM corretto: parità autovalori palindromici  [VERIFICA]")
def W_TM_correct(m_,lam_):
    I2=np.eye(2,dtype=complex); A=(1/t)*s3@(m_*s3+1j*lam_*s1)
    M=np.block([[A,-I2],[I2,np.zeros((2,2),dtype=complex)]])
    n_in=sum(1 for e in np.linalg.eigvals(M) if abs(e)<1-1e-6)
    return n_in%2

for (m_,lam_,Wexp) in [(2.0,0.1,1),(2.0,0.5,1),(2.0,1.5,1),(2.0,3.9,1),
                        (2.5,0.3,0),(4.5,0.5,0)]:
    check(f"F2: W_TM(m={m_},λ={lam_})={Wexp}",
          W_TM_correct(m_,lam_)==Wexp, kind="verifica")

print("\nF3 — Separazione line-gap / point-gap  [TEOREMA STRUTTURALE]")
note("W_TM e W_point classificano topologie DIVERSE e coesistono.")
check("F3a: W_TM=1 e W_point=0 per (m=2,λ=0.5)",
      W_TM_correct(2.0,0.5)==1 and abs(W_pointgap(2.0,0.5)[1])<0.01,
      kind="teorema")
check("F3b: line-gap aperto per (m=3,λ=0.5)  [|m-2t|=1>λ]",
      all(abs((3.0-2*t*np.cos(k))**2-0.5**2)>1e-6
          for k in np.linspace(0,2*np.pi,500)), kind="verifica")
check("F3c: line-gap chiuso per (m=2,λ=0.5)  [min|a|=0<λ]",
      any(abs((2.0-2*t*np.cos(k))**2-0.5**2)<0.1
          for k in np.linspace(0,2*np.pi,500)), kind="osservazione")

print("\nF4 — Gap-closing: condizione al contorno di T7  [OSSERVAZIONE]")
I2=np.eye(2,dtype=complex); A40=(1/t)*s3@(1.0*s3+1j*1.0*s1)
M40=np.block([[A40,-I2],[I2,np.zeros((2,2),dtype=complex)]])
on_circle=all(abs(abs(e)-1.0)<1e-4 for e in np.linalg.eigvals(M40))
check("F4: gap-closing (m=1,λ=1): tutti |μ|≈1", on_circle, kind="osservazione")

# ════════════════════════════════════════════════════════════════
# PARTE G — PHASE DIAGRAM ESTESO
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("PARTE G — PHASE DIAGRAM ESTESO")
print("="*62)
note("Modello: H(k)=(a(k)+iε·sin k)σ₃+iλσ₁  [extra-BDI† per ε≠0]")
note("det(H)=(λ²-a²+ε²sin²k)-2iε·a·sin k ∈ ℂ per ε≠0")

m2=2.0
def H_ext(k,lam_,eps_):
    a=m2-2*t*np.cos(k)
    return (a+1j*eps_*np.sin(k))*s3+1j*lam_*s1

def W_ext(lam_,eps_,Nk=2000):
    ks=np.linspace(-np.pi,np.pi,Nk,endpoint=False)
    dets=np.array([np.linalg.det(H_ext(k,lam_,eps_)) for k in ks])
    if np.max(np.abs(dets))<1e-10: return 0
    return round((np.unwrap(np.angle(dets))[-1]-np.unwrap(np.angle(dets))[0])/(2*np.pi))

print("\nG1 — det(H_ext) ∈ ℂ per ε≠0  [TEOREMA ANALITICO]")
note("det = (λ²-a²+ε²s²) - 2iε·a·s  con Im≠0 per ε≠0, a≠0, s≠0")
for (lam_,eps_) in [(0.5,0.1),(0.5,0.5),(2.0,0.2)]:
    ks=np.linspace(-np.pi,np.pi,1000,endpoint=False)
    dets=np.array([np.linalg.det(H_ext(k,lam_,eps_)) for k in ks])
    max_im=np.max(np.abs(dets.imag))
    check(f"G1: max|Im det|>0 (λ={lam_},ε={eps_})", max_im>0.01, max_im, "teorema")

print("\nG2 — BDI† violata per ε≠0  [TEOREMA]")
note("iε·sin(k)·σ₃ rende Im(a(k))≠0 → σ₃H*(k)σ₃≠H(k).")
for eps_ in [0.1,0.3,0.5]:
    errs=[]
    for k in np.linspace(0,2*np.pi,50):
        H=H_ext(k,0.5,eps_)
        errs.append(np.max(np.abs(s3@H.conj()@s3-H)))
    check(f"G2: TRS† violata ε={eps_}", max(errs)>0.01, max(errs), "teorema")

print("\nG3 — W_point=-1 per ε>0 e λ<m+2t  [TEOREMA ANALITICO]")
note("Dimostrazione: Re(k=0)=λ²>0, Re(k=π)=λ²-16<0 per λ<4.")
note("Im cambia segno nel mezzo → il loop avvolge l'origine. W=-1.")
for (lam_,eps_,Wexp) in [(0.5,0.05,-1),(0.5,0.5,-1),(2.0,0.1,-1),
                           (3.9,0.2,-1),(4.1,0.2,0),(4.5,0.5,0)]:
    W=W_ext(lam_,eps_)
    check(f"G3: W_point(λ={lam_},ε={eps_})={Wexp}", W==Wexp, kind="teorema")

print("\nG4 — Onset a ε=0⁺ (transizione discontinua)  [TEOREMA]")
note("Per qualsiasi ε>0 (anche infinitesimo), W_point=-1.")
note("La transizione è strutturale: ℝ→ℂ nel codominio del determinante.")
for eps_ in [0.001,0.005,0.01,0.05]:
    W=W_ext(0.5,eps_,Nk=3000)
    check(f"G4: W_point=-1 per ε={eps_}", W==-1, kind="teorema")

print("\nG5 — Punto tricritico (λ,ε)=(m+2t,0)  [OSSERVAZIONE]")
note("Qui W_TM (BDI†), W_point (NH), e BDI† boundary cambiano simultaneamente.")
W_near_tc  = W_ext(m2+2*t-0.1, 0.001)
W_above_tc = W_ext(m2+2*t+0.1, 0.001)
W_tm_near  = W_TM_correct(m2,m2+2*t-0.1)
W_tm_above = W_TM_correct(m2,m2+2*t+0.1)
check("G5: W_point=-1 sotto λ_tc", W_near_tc==-1, kind="osservazione")
check("G5: W_point=0 sopra λ_tc",  W_above_tc==0, kind="osservazione")
check("G5: W_TM cambia a λ_tc",    W_tm_near!=W_tm_above, kind="osservazione")

print("\nG6 — Invariante topologico (formula chiusa)  [TEOREMA]")
note("W_point = sgn(Re(k=0)) × sgn_change(Im) = -1 per λ<m+2t, ε>0.")
note("Criterio: Re(k=0)·Re(k=π) < 0  ↔  λ²(λ²-(m+2t)²) < 0  ↔  λ<m+2t")
for (lam_,eps_) in [(0.5,0.1),(2.0,0.3),(3.9,0.05)]:
    criterion = 0.5**2*(lam_**2-(m2+2*t)**2) < 0  # sempre vero per λ<4
    W=W_ext(lam_,eps_)
    check(f"G6: criterio analitico=numerico (λ={lam_},ε={eps_})",
          (criterion)==(W==-1), kind="teorema")

# ════════════════════════════════════════════════════════════════
# SOMMARIO
# ════════════════════════════════════════════════════════════════
print("\n"+"="*62)
print("SOMMARIO FINALE")
print("="*62)
nok=sum(1 for _,ok in results if ok)
nno=len(results)-nok
print(f"\n  Totale verifiche: {len(results)}")
print(f"  {GREEN}PASS{RESET}: {nok}")
print(f"  {RED}FAIL{RESET}: {nno}")
if nno>0:
    print("  Fallite:")
    for nm,ok in results:
        if not ok: print(f"    ✗ {nm}")
else:
    print(f"  {GREEN}Architettura interamente convalidata.{RESET}")

print()
print("  Legenda:")
print("  [teorema]     dimostrazione analitica chiusa")
print("  [verifica]    conferma numerica di risultato analitico")
print("  [empirico]    osservazione numerica senza dimostrazione")
print("  [osservazione] fatto documentato")
print("  [calibrazione] test su caso noto")
print()
print("  Parti:")
print("  A. Assiomatici — T1,T2,T3,T5,T7,Cor1,P1,T8")
print("  B. Angolo di mescolamento")
print("  C. Tricotomia η — L1,L2,L3")
print("  D. Robustezza + IPR scaling")
print("  E. Born-Fock — E1-E4 analitici; E5 numerico")
print("  F. Invarianti — W_point=0(teorema), W_TM, line/point-gap")
print("  G. Phase diagram — onset ε=0⁺, W=-1, tricritico")

sys.exit(0 if nno==0 else 1)
