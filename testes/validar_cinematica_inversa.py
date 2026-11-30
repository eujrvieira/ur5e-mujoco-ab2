"""Parte B — ida e volta e demonstração das soluções."""
from pathlib import Path
import argparse,csv,time
import numpy as np
import mujoco
from cinematica.fkine import BASE,PADRAO,CinematicaUR5e,erro_pose
from cinematica.ikine import ikine

def mostrar(m,fk,solutions):
    import mujoco.viewer
    d=mujoco.MjData(m)
    with mujoco.viewer.launch_passive(m,d) as viewer:
        for i,q in enumerate(solutions):
            print(f'Solução {i+1}:',np.round(np.degrees(q),2),flush=True)
            end=time.monotonic()+4
            with viewer.lock():
                d.qpos[fk.addrs]=q; d.qvel[:]=0; mujoco.mj_forward(m,d)
            while viewer.is_running() and time.monotonic()<end:
                viewer.sync(); time.sleep(.03)
            if not viewer.is_running(): break


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--modelo',type=Path,default=PADRAO)
    parser.add_argument('--n',type=int,default=100)
    parser.add_argument('--tentativas',type=int,default=24)
    parser.add_argument('--mostrar-solucoes',action='store_true')
    args=parser.parse_args()
    if args.n<100 or args.tentativas<2: parser.error('Use N >= 100 e pelo menos 2 tentativas.')
    m=mujoco.MjModel.from_xml_path(str(args.modelo.resolve())); fk=CinematicaUR5e(m)
    low,high=m.jnt_range[fk.jids].T
    d=mujoco.MjData(m)
    key=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_KEY,'home')
    if key>=0: mujoco.mj_resetDataKeyframe(m,d,key)
    home=d.qpos[fk.addrs].copy()
    rng_targets=np.random.default_rng(2026); rng_solver=np.random.default_rng(73)
    rows=[]; folder=BASE/'figuras'; folder.mkdir(exist_ok=True)
    print('IK DLS, pose completa, referencial global. N=',args.n,flush=True)
    for i in range(args.n):
        qref=rng_targets.uniform(low,high); Td=fk.fkine(qref)
        q,it,solutions,best=ikine(fk,Td,low,high,home,rng_solver,args.tentativas)
        ok=q is not None
        evaluated=q if ok else best
        ep,eo=erro_pose(fk.fkine(evaluated),Td) if evaluated is not None else (float('nan'),float('nan'))
        rows.append([i+1,*np.degrees(qref),* (np.degrees(q) if ok else [float('nan')]*6),ep,eo,it,ok])
        print(f'{i+1:3d}/{args.n}: {"OK" if ok else "FALHA"} | {ep:.6f} mm | {eo:.6f} graus | {it} iteracoes',flush=True)
    path=folder/'validacao_ik.csv'
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['caso',*[f'q{i+1}_original_graus' for i in range(6)],*[f'q{i+1}_ik_graus' for i in range(6)],'erro_pos_mm','erro_ori_graus','iteracoes_total','aprovado']); w.writerows(rows)
    good=[r for r in rows if r[-1]]
    print(f'\nSucesso: {len(good)}/{args.n} ({100*len(good)/args.n:.1f}%)')
    if good:
        print(f'Erro maximo entre sucessos: {max(r[-4] for r in good):.6f} mm; {max(r[-3] for r in good):.6f} graus')
        print(f'Media de iteracoes por sucesso (inclui reinicios): {np.mean([r[-2] for r in good]):.2f}')
    print('CSV:',path)
    # Pose de demonstração não singular escolhida previamente, não usada como semente.
    qdemo=np.deg2rad([30,-70,85,-60,65,20]); Td=fk.fkine(qdemo)
    q,it,solutions,_=ikine(fk,Td,low,high,home,np.random.default_rng(97),max(40,args.tentativas),todas=True)
    print('\nMultiplas solucoes para a mesma pose:',len(solutions))
    with (folder/'solucoes_ik.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['solucao',*[f'q{i+1}_graus' for i in range(6)],'erro_pos_mm','erro_ori_graus'])
        for i,s in enumerate(solutions):
            ep,eo=erro_pose(fk.fkine(s),Td)
            w.writerow([i+1,*np.degrees(s),ep,eo]); print(i+1,np.round(np.degrees(s),2),f'erro {ep:.4f} mm / {eo:.4f} graus')
    impossible=Td.copy(); impossible[:3,3]=[2.,2.,2.]
    q,_,_,_=ikine(fk,impossible,low,high,home,np.random.default_rng(11),6)
    print('Pose inalcançavel (2,2,2 m):', 'REJEITADA (sem solucao convergente)' if q is None else 'FALHA: aceita indevidamente')
    print('Limites: cada iteracao limitada ao intervalo do MJCF. Falhas retornam None, nao uma pose falsa.')
    print('Testes geometricos; nao garantem configuracao ou trajetoria sem colisoes.')
    if args.mostrar_solucoes and solutions: mostrar(m,fk,solutions)

if __name__=='__main__': main()
