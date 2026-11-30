"""Parte C.2/3: SVD, singularidades, mapa J3 x J5 e elipsoides lineares."""
import argparse,csv,time
from pathlib import Path
import numpy as np
import mujoco
from .fkine import BASE,PADRAO,CinematicaUR5e
from .jacobiana import jacobiana


def metricas(J):
    s=np.linalg.svd(J,compute_uv=False)
    return float(np.prod(s)),float(s[0]/s[-1]) if s[-1]>1e-12 else np.inf,float(s[-1])


def exemplos(fk):
    # Para a família UR, cotovelo alinhado e punho alinhado são candidatos.
    # A SVD verifica, não se força sigma a zero. A condição de ombro é
    # localizada numericamente minimizando sigma_min ao variar J2/J4.
    from scipy.optimize import minimize
    q=np.deg2rad([0,-65,85,-55,65,0]); e=q.copy(); e[2]=0
    w=q.copy(); w[4]=0
    def f(x):
        z=q.copy(); z[[1,3]]=x; return metricas(jacobiana(fk,z))[2]
    candidates=[]
    for seed in ([0,0],[-1,1],[1,-1],[2,-2],[-2,2]):
        r=minimize(f,seed,method='Nelder-Mead',options={'maxiter':400,'xatol':1e-10,'fatol':1e-12})
        z=q.copy(); z[[1,3]]=(r.x+np.pi)%(2*np.pi)-np.pi; candidates.append(z)
    shoulder=min(candidates,key=lambda z:metricas(jacobiana(fk,z))[2])
    return [('cotovelo_fronteira_candidato',e),('punho_interna',w),('ombro_interna_candidata',shoulder)]

