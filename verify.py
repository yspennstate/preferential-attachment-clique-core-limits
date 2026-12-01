#!/usr/bin/env python3
"""preferential_attachment_clique_core_limits reproducible, bounded verification. Numerical checks are not proofs.

Run: OMP_NUM_THREADS=1 python3 -u verify.py > VERIFICATION.txt 2>&1
Only numpy, scipy and matplotlib are required. No network or platform-specific API.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import itertools as it
import json
import math
import platform
import sys
import time
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import scipy
from scipy.special import gammaln, betaln
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 1760398
rng = np.random.default_rng(SEED)
HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
CHECKS = 0

def check(condition, message):
    global CHECKS
    if not condition:
        raise AssertionError(message)
    CHECKS += 1

def rising(x, d):
    return math.prod(x + h for h in range(d))

def mixed(a, b, d, h):
    return rising(a, d) * rising(b, h) / rising(a+b, d+h)

def compositions(total, parts):
    if parts == 1:
        yield (total,)
    else:
        for c in range(total + 1):
            for tail in compositions(total-c, parts-1):
                yield (c,) + tail

def multcoef(cs):
    return math.factorial(sum(cs)) // math.prod(math.factorial(x) for x in cs)

def cmult(rows, vertices):
    return math.prod(rows[b].get(a, 0) for a, b in it.combinations(vertices, 2))

def brute_count(rows, n, r):
    return sum(cmult(rows, vs) for vs in it.combinations(range(1, n+1), r))

def birth_count(rows, n, r):
    result = 0
    for j in range(3, n+1):
        for vs in it.combinations(sorted(rows[j]), r-1):
            result += cmult(rows, vs) * math.prod(rows[j][i] for i in vs)
    return result

def environment_graph_probability(rows, n, m, delta):
    a, c = m+delta, 2*m+delta
    prob = F(1)
    for j in range(3, n+1):
        prob *= multcoef([rows[j].get(i, 0) for i in range(1, j)])
    for t in range(2, n):
        hits = sum(rows[j].get(t, 0) for j in range(t+1, n+1))
        crosses = sum(v for j in range(t+1, n+1)
                      for i, v in rows[j].items() if i < t)
        prob *= mixed(a, c*(t-1)-m, hits, crosses)
    return prob

def exact_theta_clique(vs, m, delta):
    """Integrate the edge-probability monomial directly (no graph histories)."""
    a, c = m+delta, 2*m+delta
    exponents = {}
    for i,j in it.combinations(vs,2):
        if i>1:
            exponents.setdefault(i,[0,0])[0]+=1
        for t in range(max(2,i+1),j):
            exponents.setdefault(t,[0,0])[1]+=1
    return math.prod(mixed(a,c*(t-1)-m,d,h) for t,(d,h) in exponents.items())

def exact_enumeration(n, m, delta):
    """Enumerate multigraphs, compare two independent exact probability formulas."""
    rows = {1: {}, 2: {1:m}}
    degrees = [0, m, m]
    law = {r: Counter() for r in range(4, min(n, m+1)+1)}
    mass, leaves = F(0), 0
    def rec(j, prob):
        nonlocal mass, leaves
        if j > n:
            leaves += 1
            check(prob == environment_graph_probability(rows, n, m, delta),
                  'exact sequential / integrated-Beta graph probability')
            mass += prob
            for r in law:
                value = brute_count(rows, n, r)
                check(value == birth_count(rows, n, r), 'birth decomposition')
                law[r][value] += prob
            return
        weights = [degrees[i]+delta for i in range(1, j)]
        denominator = rising(sum(weights), m)
        for cs in compositions(m, j-1):
            p = F(multcoef(cs)) * math.prod(rising(w, d) for w, d in zip(weights, cs)) / denominator
            rows[j] = {i:d for i, d in enumerate(cs, 1) if d}
            for i, d in enumerate(cs, 1): degrees[i] += d
            degrees.append(m)
            rec(j+1, prob*p)
            degrees.pop()
            for i, d in enumerate(cs, 1): degrees[i] -= d
        del rows[j]
    rec(3, F(1))
    check(mass == 1, 'total exact probability')
    print(f'EXACT n={n} m={m} delta={delta} multigraphs={leaves} mass={mass}')
    for r, dist in law.items():
        mean = sum(v*p for v, p in dist.items())
        expected = math.prod(rising(m-s+1, s) for s in range(r)) * sum(
            exact_theta_clique(vs,m,delta) for vs in it.combinations(range(1,n+1),r))
        check(mean == expected, 'exact mean from independent clique-kernel integration')
        print(f'  r={r} support={len(dist)} mean={mean} ({float(mean):.10g})')
        if n == 4 and m == 3:
            check(set(dist) == {0, 6}, 'K_4,4 support')
            print('  complete law:', {v:str(p) for v,p in sorted(dist.items())})
    return law

def logmixed(a, b, d, h):
    return (sum(math.log(a+l) for l in range(d)) +
            sum(math.log(b+l) for l in range(h)) -
            sum(math.log(a+b+l) for l in range(d+h)))

class Kernel:
    def __init__(self, m, delta, maxn, maxpower):
        self.a, self.c, self.m = m+delta, 2*m+delta, m
        self.beta = self.a/self.c
        self.prefix = np.zeros((maxpower+1, maxn+1))
        ts = np.arange(2, maxn+1, dtype=float)
        bs = self.c*(ts-1)-m
        logs = np.zeros_like(ts)
        for h in range(1, maxpower+1):
            logs += np.log(bs+h-1) - np.log(bs+self.a+h-1)
            self.prefix[h, 2:] = np.cumsum(logs)
    def logmoment(self, vs):
        r, ans = len(vs), 0.0
        for s, v in enumerate(vs, 1):
            d, h = r-s, (s-1)*(r-s)
            if v > 1:
                ans += logmixed(self.a, self.c*(v-1)-self.m, d, h)
            if s < r:
                h = s*(r-s)
                ans += self.prefix[h, vs[s]-1]-self.prefix[h, v]
        return ans

def kernel_checks():
    for m, delta, r in [(3,-1,4),(3,-1.5,4),(3,-2,4),
                         (4,-3,5),(5,-4,6),(8,-7.5,9)]:
        beta = (m+delta)/(2*m+delta)
        xs = np.array([(r-s)*(1-beta)+(s-1)*beta for s in range(1,r+1)])
        check(np.all(xs[:-1] > 1), 'all core exponents strictly exceed one')
        check(abs(xs[-2]-1-(r-3)*beta)<1e-12, 'tail exponent identity')
        check(abs(xs[-1]-(r-1)*beta)<1e-12, 'tip exponent identity')
        kernel = Kernel(m, delta, 50000, r*r)
        ratios = []
        tuples = [tuple(range(1,r+1)), tuple(range(50000-r+1,50001))]
        tuples += [tuple(sorted(rng.choice(np.arange(1,50001),r,replace=False))) for _ in range(250)]
        for vs in tuples:
            ratio = math.exp(kernel.logmoment(vs) + np.dot(xs, np.log(vs)))
            check(math.isfinite(ratio) and ratio > 0, 'positive finite kernel ratio')
            ratios.append(ratio)
        print(f'KERNEL m={m} delta={delta} r={r} beta={beta:.8g} '
              f'core_min={xs[-2]:.8g} ratio_range=[{min(ratios):.6g},{max(ratios):.6g}]')
        # Exact integer moments of the global product versus gamma constant.
        k = r-1
        cq = math.exp(sum(gammaln(1+(delta+h)/(2*m+delta)) -
                           gammaln(1+(-m+h)/(2*m+delta)) for h in range(k)))
        finite_cq = math.exp(k*beta*math.log(50000)+kernel.prefix[k,50000])
        rel = abs(finite_cq/cq-1)
        check(rel < .002, 'gamma product asymptotics at n=50000')
        print(f'  c_k={cq:.10g}, finite_n_relative_error={rel:.3g}')
        if r==4 and k*beta<=1+1e-12:
            a, c = m+delta, 2*m+delta
            b3=c*2-m
            eq2=mixed(a,a,0,3)
            eq3=mixed(a,b3,0,3)
            anchor_mean=(m*(m-1)*(m-2))*m*m*(m-1)*mixed(a,a,2,2)*mixed(a,b3,1,2)*cq/(eq2*eq3)
            kernel_anchor=(m*(m-1)*(m-2))*m*m*(m-1)*math.exp(
                3*beta*math.log(50000)+kernel.logmoment((1,2,3,50000)))
            check(abs(kernel_anchor/anchor_mean-1)<.0002, 'anchored mean constant from independent kernel limit')
            print(f'  anchored mean constant={anchor_mean:.10g}; independent kernel proxy={kernel_anchor:.10g}')

def structural_checks():
    # Exact rational grid, including every admissible clique size for these m.
    for m in range(3,13):
        for r in range(4,m+2):
            for h in range(1,20):
                delta=-F(m*h,20)
                beta=(m+delta)/(2*m+delta)
                xs=[(r-s)*(1-beta)+(s-1)*beta for s in range(1,r+1)]
                check(all(x>1 for x in xs[:-1]), 'rational core summability grid')
                check(xs[-2]==1+(r-3)*beta, 'exact rational tail exponent')
                check(xs[-1]==(r-1)*beta, 'exact rational tip exponent')
                threshold=-F(m*(r-3),r-2)
                check((beta* (r-1)>1)==(delta>threshold), 'phase-threshold equivalence')
    for m in range(3,9):
        rows={1:{},2:{1:m}}
        for j in range(3,m+2):
            rows[j]={i:1 for i in range(1,j)}
            rows[j][1]+=m-(j-1)
        check(cmult(rows,tuple(range(1,m+2)))>0,'attainable clique at maximum size')
        check(max(len(row) for row in rows.values())<=m, 'older-neighbor budget')
        check(len(tuple(range(1,m+2)))>m, 'larger clique would exceed tip edge budget')
    # Analytic majorant used in the tail proof, sampled independently as a p-series.
    for eta in [.01,.1,.25,.5,1.5]:
        for M in [1,4,20,100]:
            partial=sum(i**(-1-eta) for i in range(M+1,20001))
            bound=M**(-eta)/eta
            check(partial<=bound, 'p-series tail upper bound finite partial sum')
    xx=np.linspace(1e-8,1-1e-8,3000)
    remainder=-np.log1p(-xx)-xx
    check(np.all(remainder>=-1e-15), 'log-product lower remainder bound')
    check(np.all(remainder<=xx**2/(2*(1-xx))+1e-15), 'log-product upper remainder bound')
    check(np.all(np.log1p(-xx)**2<=xx**2/(1-xx)**2+1e-15), 'log-product second moment pointwise bound')
    for m,delta in [(3,-1),(3,-1.5),(3,-2),(8,-7.5)]:
        a,c=m+delta,2*m+delta
        for t in [20,100,1000]:
            b=c*(t-1)-m
            inv1=math.exp(betaln(a+2,b-1)-betaln(a,b))
            inv2=math.exp(betaln(a+2,b-2)-betaln(a,b))
            check(abs(inv1/(a*(a+1)/((b-1)*(a+b)))-1)<5e-9, 'first beta inverse moment identity')
            check(abs(inv2/(a*(a+1)/((b-1)*(b-2)))-1)<5e-9, 'second beta inverse moment identity')
    print('STRUCTURAL: exact rational phase/exponent grid m=3..12, all r; attainable-size and tail-majorant checks')
    print('PRODUCT: logarithm bounds on 3000 x values; inverse beta moment identities at t=20,100,1000')

def sample_environment(n, m, delta):
    a, c = m+delta, 2*m+delta
    psi = np.ones(n+1)
    ts = np.arange(2, n+1)
    psi[2:] = rng.beta(a, c*(ts-1)-m)
    check(np.all((psi[2:] > 0) & (psi[2:] < 1)), 'interior sampled Betas')
    A = np.zeros(n+1)
    A[2:] = np.cumsum(-np.log1p(-psi[2:]))
    # CDF(endpoint <= i | psi) = exp(A_i - A_{j-1}).
    js = np.arange(3, n+1)
    threshold = A[js-1,None] + np.log(rng.random((n-2,m)))
    endpoints = np.searchsorted(A[1:], threshold, side='left')+1
    check(np.all(endpoints < js[:,None]), 'all endpoints older')
    return psi, A, endpoints

def graph_from_endpoints(ep, m):
    rows = {1:{},2:{1:m}}
    for j, es in enumerate(ep,3): rows[j] = dict(Counter(map(int,es)))
    return rows

def clique_list(rows, cutoff, k):
    result=[]
    for j in range(3,cutoff+1):
        for vs in it.combinations(sorted(rows[j]),k-1):
            value=cmult(rows,vs)*math.prod(rows[j][i] for i in vs)
            if value: result.append((vs+(j,), value))
    return result

def triangle_list(rows, cutoff):
    return clique_list(rows,cutoff,3)

def simulate_global():
    n, repeats, cutoff = 16000, 100, 600
    checkpoints = [1000,4000,n]
    summaries = {}
    for delta in [-1.0,-1.5,-2.0]:
        m, r = 3, 4
        beta=(m+delta)/(2*m+delta)
        H=np.cumsum(np.arange(1,n+1,dtype=float)**(-3*beta))
        H -= H[1]
        trajectories=[]; truncations=[]; anchored=[]
        for rep in range(repeats):
            psi,A,ep=sample_environment(n,m,delta)
            rows=graph_from_endpoints(ep,m)
            vals=[]; count=0; anchor=0
            for j in range(3,n+1):
                ps=sorted(rows[j])
                if len(ps)==3:
                    add=cmult(rows,ps)*math.prod(rows[j].values())
                    count+=add
                    if ps==[1,2,3]: anchor+=add
                if j in checkpoints: vals.append(count/H[j-1])
            # Finite-product proxy, not an exact sample of the infinite limit.
            Z=psi*np.exp(beta*math.log(n)-A[n]+A)
            tris=triangle_list(rows,cutoff)
            lm=6*sum(c*math.prod(Z[i] for i in s) for s,c in tris)
            la=6*cmult(rows,(1,2,3))*math.prod(Z[1:4])
            if 3*beta<=1+1e-12:
                trajectories.append(vals); truncations.append(lm)
                anchored.append((anchor/H[n-1],la))
            else:
                trajectories.append([v*H[j-1] for v,j in zip(vals,checkpoints)])
        data=np.array(trajectories)
        print(f'MONTE_CARLO m=3 r=4 delta={delta} n={n} reps={repeats} cutoff={cutoff}')
        for col,j in enumerate(checkpoints):
            print(f'  n={j}: mean={data[:,col].mean():.7g} '
                  f'stderr={data[:,col].std(ddof=1)/math.sqrt(repeats):.4g} '
                  f'median={np.median(data[:,col]):.7g}')
        if truncations:
            tr=np.array(truncations); an=np.array(anchored)
            print(f'  proxy L_M mean={tr.mean():.7g}; '
                  f'mean|K/H-proxy|={np.mean(abs(data[:,-1]-tr)):.7g}')
            print(f'  anchored: mean K/H={an[:,0].mean():.7g}; '
                  f'mean proxy={an[:,1].mean():.7g}; MAE={np.mean(abs(an[:,0]-an[:,1])):.7g}')
            summaries[str(delta)]={'K_over_H':data.tolist(),'L_proxy':tr.tolist()}
        else:
            summaries[str(delta)]={'K':data.tolist()}
    print('MONTE_CARLO measurements only: no asymptotic acceptance test or fitted theorem.')
    (HERE/'SIMULATION.json').write_text(json.dumps(summaries,indent=2)+'\n')
    return summaries

def obstruction_and_series_checks():
    n,m,delta,cutoff=40000,3,-2.0,1200
    beta=(m+delta)/(2*m+delta)
    psi,A,ep=sample_environment(n,m,delta)
    rows=graph_from_endpoints(ep,m)
    Z=psi*np.exp(beta*math.log(n)-A[n]+A)
    values=[]
    for q in range(m+1):
        rows[3]={i:v for i,v in [(1,q),(2,m-q)] if v}
        value=6*sum(c*math.prod(Z[i] for i in s) for s,c in triangle_list(rows,cutoff))
        values.append(value)
    diff=np.diff(values,2)
    predicted=-2*6*m*math.prod(Z[1:4])
    check(np.allclose(diff,predicted,rtol=1e-9,atol=1e-10), 'exact quadratic residual curvature')
    probs=np.array([math.comb(m,q)*(1-psi[2])**q*psi[2]**(m-q) for q in range(m+1)])
    variance=float(np.dot(probs,(np.array(values)-np.dot(probs,values))**2))
    check(variance>0, 'positive residual conditional variance')
    print('OBSTRUCTION same Betas and rows >=4, varying M_13=q')
    print('  L_M finite-product proxy by q:',values)
    print(f'  second differences={diff.tolist()}, predicted={predicted:.12g}')
    print(f'  conditional variance={variance:.12g}')
    # Check the proposed series identity exactly at finite cutoff/product length.
    k=3
    kernel=Kernel(m,delta,n,k)
    logd=kernel.prefix[k,n]
    M=1000
    direct=0.0
    for i in range(1,M+1):
        numerator=psi[i]**k
        logterm=math.log(numerator)-kernel.prefix[k,i]
        logterm+=-k*(A[n]-A[i])-(kernel.prefix[k,n]-kernel.prefix[k,i])
        direct+=math.exp(logterm)
    ck_n=math.exp(k*beta*math.log(n)+logd)
    reduced=sum(Z[1:M+1]**k)/ck_n
    check(abs(direct/reduced-1)<1e-10,'Beta series = power sum / product constant')
    print(f'BETA_SERIES finite identity: direct={direct:.12g}, reduced={reduced:.12g}')
    # Conditional non-atomicity: the derivative has a unique zero at 1/2.
    for k in range(3,10):
        u=np.linspace(.001,.999,1001)
        derivative=k*(u**(k-1)-(1-u)**(k-1))
        check(np.all(derivative[u<.5]<0) and np.all(derivative[u>.5]>0),
              'power-sum nonconstant polynomial')
    a=F(1)
    atom=2*rising(a,m)/rising(2*a,m)
    print(f'ANCHORED zero atom m=3 delta=-2: {atom}; exact q law has this mass at q=0,m')
    check(atom==F(1,2),'anchored zero atom exact constant')
    for mr,dr,rr in [(4,-3.0,5),(5,-4.0,6)]:
        kr,nt=rr-1,6000
        br=(mr+dr)/(2*mr+dr)
        ps,ar,es=sample_environment(nt,mr,dr)
        graph=graph_from_endpoints(es,mr)
        for j in range(4,kr+1):
            graph[j]={i:1 for i in range(1,j)}
            graph[j][1]+=mr-(j-1)
        zr=ps*np.exp(br*math.log(nt)-ar[nt]+ar)
        f=math.prod(range(mr-kr+1,mr+1))
        ys=[]
        for qr in range(mr+1):
            graph[3]={i:v for i,v in [(1,qr),(2,mr-qr)] if v}
            cores=clique_list(graph,1000,kr)
            ys.append(f*sum(v*math.prod(zr[i] for i in s) for s,v in cores))
        curvature=np.diff(ys,2)
        check(np.allclose(curvature,curvature[0],rtol=1e-8,atol=1e-10), 'higher-r quadratic core identity')
        check(curvature[0]<0,'positive higher-r residual coefficient on prescribed completion event')
        print(f'  r={rr}, m={mr}, forced legal initial core: proxy values={ys}, second difference={curvature[0]:.10g}')
    return np.array(values), probs

def figures(summaries,values,probs):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    u=np.linspace(.001,.999,600)
    for r in [4,5,6]:
        beta=(1-u)/(2-u)
        axes[0].plot(u,np.maximum(1-(r-1)*beta,0),label=f'r = {r}')
        uc=(r-3)/(r-2)
        axes[0].axvline(uc,color='0.75',lw=.8,ls=':')
    axes[0].set(xlabel=r'$-\delta/m$',ylabel='Polynomial exponent',title='Proved scaling; logarithmic at thresholds')
    axes[0].legend(frameon=False)
    axes[1].plot(range(4),values,'o-',color='#085e8a')
    for q,v,p in zip(range(4),values,probs): axes[1].annotate(f'p={p:.3f}',(q,v),xytext=(0,8),textcoords='offset points',ha='center')
    axes[1].set(xlabel=r'$q=M_{13}$ (fixed environment)',ylabel=r'Truncated $L_4$ proxy',title='Early-edge randomness survives')
    axes[1].set_xticks(range(4)); axes[1].margins(y=.25)
    for ext in ['png','pdf']:fig.savefig(FIG/f'phase_and_obstruction.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,delta in zip(axes,[-1.5,-2.0]):
        d=summaries[str(delta)]; x=np.array(d['L_proxy']); y=np.array(d['K_over_H'])[:,-1]
        ax.scatter(x,y,s=15,alpha=.65,color='#126e82')
        lim=max(x.max(),y.max())*1.04
        ax.plot([0,lim],[0,lim],color='0.4',ls='--',lw=1)
        ax.set(xlabel=r'Finite $M=600$ limit proxy',ylabel=r'$K_{4,n}/H_n$, $n=16000$',title=f'delta = {delta}; 100 coupled samples')
    for ext in ['png','pdf']:fig.savefig(FIG/f'finite_n_comparison.{ext}',dpi=180)
    plt.close(fig)
    print('FIGURES: phase_and_obstruction and finite_n_comparison, each PNG + PDF')

def main():
    start=time.perf_counter()
    print('preferential_attachment_clique_core_limits the full open problem LIVE VERIFICATION')
    print('seed=',SEED,'Python=',sys.version.split()[0],'platform=',platform.system(),platform.machine())
    print('numpy=',np.__version__,'scipy=',scipy.__version__,'matplotlib=',matplotlib.__version__)
    print('OMP_NUM_THREADS=',os.environ['OMP_NUM_THREADS'])
    print('Enumeration is exact rational arithmetic. Asymptotic numerical checks are finite diagnostics.')
    for delta in [F(-1),F(-3,2),F(-2)]:
        exact_enumeration(4,3,delta)
        exact_enumeration(5,3,delta)
    exact_enumeration(5,4,F(-3))
    structural_checks()
    kernel_checks()
    vals,probs=obstruction_and_series_checks()
    summary=simulate_global()
    figures(summary,vals,probs)
    print(f'PASS: {CHECKS} assertions; elapsed_seconds={time.perf_counter()-start:.3f}')
    print('LIMITATION: no finite computation proves an infinite-n theorem or marginal equality of proposed laws.')

if __name__=='__main__': main()
