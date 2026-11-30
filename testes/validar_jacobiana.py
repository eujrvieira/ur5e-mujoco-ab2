"""Parte C.1: Jacobiana geométrica PoE versus diferenças finitas e MuJoCo."""
import argparse, csv
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from cinematica.fkine import CinematicaUR5e, BASE, PADRAO
from cinematica.jacobiana import jacobiana


def jac_fd(fk,q,h=1e-6):
    J=np.zeros((6,6))
    for i in range(6):
        delta=np.zeros(6); delta[i]=h
        A,B=fk.fkine(q+delta),fk.fkine(q-delta)
        J[:3,i]=(A[:3,3]-B[:3,3])/(2*h)
        J[3:,i]=Rotation.from_matrix(A[:3,:3]@B[:3,:3].T).as_rotvec()/(2*h)
    return J


def main():
    p=argparse.ArgumentParser(); p.add_argument('--modelo',type=Path,default=PADRAO); a=p.parse_args()
    m=mujoco.MjModel.from_xml_path(str(a.modelo.resolve())); d=mujoco.MjData(m); fk=CinematicaUR5e(m)
    low,high=m.jnt_range[fk.jids].T; rng=np.random.default_rng(2026)
    dofs=[m.jnt_dofadr[j] for j in fk.jids]; rows=[]
    for i,q in enumerate([fk.qref,*rng.uniform(low,high,(20,6))]):
        J=jacobiana(fk,q); F=jac_fd(fk,q)
        d.qpos[fk.addrs]=q; mujoco.mj_forward(m,d)
        jp=np.zeros((3,m.nv)); jr=np.zeros_like(jp); mujoco.mj_jacSite(m,d,jp,jr,fk.site)
        S=np.vstack((jp,jr))[:,dofs]
        errors=[np.max(np.abs((J-F)[:3])),np.max(np.abs((J-F)[3:])),np.max(np.abs(J-S))]
        ok=max(errors)<1e-5; rows.append([i,*np.degrees(q),*errors,ok]); print(i,*[f'{x:.3e}' for x in errors], 'OK' if ok else 'FALHA')
    folder=BASE/'figuras'; folder.mkdir(exist_ok=True)
    with (folder/'validacao_jacobiana.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['caso',*[f'q{i+1}_graus' for i in range(6)],'erro_linear_fd_m_rad','erro_angular_fd','erro_max_mujoco','ok']); w.writerows(rows)
    print(f'Aprovados: {sum(r[-1] for r in rows)}/{len(rows)} | tolerancia absoluta 1e-5 por elemento. J: global, 6x6 [linear; angular].')
    if not all(r[-1] for r in rows): raise SystemExit('Jacobiana nao validada.')
if __name__=='__main__': main()
