"""ECOM062 Parte B: IK numérica de pose completa por DLS e múltiplas sementes.
Referencial global, metros e radianos. Teste geométrico, não de colisões.
Reusa a FK PoE validada na Parte A; não chama a IK/Jacobiana do MuJoCo.
"""
from pathlib import Path
import argparse, csv, time
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco
from .fkine import CinematicaUR5e, PADRAO, BASE, exp_revoluta, erro_pose, homog

from .jacobiana import jacobiana

POS_TOL = 0.0001  # m: tolerância interna, mais estrita que 1 mm
ORI_TOL = np.deg2rad(0.05)
L = 0.30  # m/rad: peso para balancear posição e orientação no ajuste




def erro(fk, q, Td):
    T = fk.fkine(q)
    ep = Td[:3,3]-T[:3,3]
    er = Rotation.from_matrix(Td[:3,:3] @ T[:3,:3].T).as_rotvec()
    return np.r_[ep, er]


def normalizar(q, low, high):
    # Se possível, representa ângulos equivalentes dentro dos limites.
    q = np.asarray(q,float).copy()
    for i in range(6):
        kmin = np.ceil((low[i]-q[i])/(2*np.pi))
        kmax = np.floor((high[i]-q[i])/(2*np.pi))
        if kmin <= kmax:
            k = np.clip(np.round(-q[i]/(2*np.pi)), kmin, kmax)
            q[i] += 2*np.pi*k
    return np.clip(q,low,high)


def dls(fk, Td, seed, low, high, max_iter=120):
    q = np.clip(np.asarray(seed,float),low,high)
    weight = np.array([1,1,1,L,L,L])
    for it in range(max_iter+1):
        e = erro(fk,q,Td)
        if np.linalg.norm(e[:3]) <= POS_TOL and np.linalg.norm(e[3:]) <= ORI_TOL:
            return q,it,True
        if it == max_iter: break
        J = weight[:,None]*jacobiana(fk,q)
        ew = weight*e
        cost = np.linalg.norm(ew)
        U,s,Vt = np.linalg.svd(J,full_matrices=False)
        # Amortecimento aumenta quando o menor valor singular diminui.
        damping = max(0.001, 0.02*(1-min(s[-1]/0.04,1)))
        accepted = False
        for lam in (damping, 0.05, 0.15):
            dq = Vt.T @ ((s/(s*s+lam*lam))*(U.T@ew))
            norm = np.max(np.abs(dq))
            if norm > 0.35: dq *= 0.35/norm
            for a in (1., .5, .25, .125, .0625):
                trial = np.clip(q+a*dq,low,high)
                if np.linalg.norm(weight*erro(fk,trial,Td)) < cost-1e-10:
                    q = trial; accepted = True; break
            if accepted: break
        if not accepted: break
    return q,it,False


def ikine(fk,Td,low,high,home,rng, tentativas=24, todas=False):
    Td = np.asarray(Td,float)
    if (Td.shape != (4,4) or not np.all(np.isfinite(Td)) or
        not np.allclose(Td[3],[0,0,0,1]) or
        not np.allclose(Td[:3,:3].T@Td[:3,:3],np.eye(3),atol=1e-6) or
        not np.isclose(np.linalg.det(Td[:3,:3]),1,atol=1e-6)):
        raise ValueError('Td precisa ser uma transformação homogênea rígida válida.')
    seeds = [home, fk.qref]
    seeds += [rng.uniform(np.maximum(low,-np.pi),np.minimum(high,np.pi)) for _ in range(max(0,tentativas-2))]
    solutions=[]; total_iter=0; best=(float('inf'),None)
    for seed in seeds[:tentativas]:
        q,it,ok = dls(fk,Td,seed,low,high)
        total_iter += it
        e = erro(fk,q,Td)
        cost = np.linalg.norm(np.r_[e[:3],L*e[3:]])
        if cost < best[0]: best=(cost,q.copy())
        if not ok: continue
        q = normalizar(q,low,high)
        ep,eo = erro_pose(fk.fkine(q),Td)
        if ep >= 1 or eo >= .5: continue
        # Não contar apenas voltas de 2*pi como soluções distintas.
        if all(np.linalg.norm((q-solution+np.pi)%(2*np.pi)-np.pi) > .05 for solution in solutions):
            solutions.append(q)
        if not todas: break
    if not solutions:
        return None, total_iter, [], best[1]
    solutions.sort(key=lambda q: np.linalg.norm((q-home+np.pi)%(2*np.pi)-np.pi))
    return solutions[0],total_iter,solutions,best[1]

