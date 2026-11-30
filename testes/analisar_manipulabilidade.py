"""Parte C — singularidades, mapa e elipsoides."""
import argparse,csv,time
from pathlib import Path
import numpy as np
import mujoco
from cinematica.fkine import BASE,PADRAO,CinematicaUR5e
from cinematica.jacobiana import jacobiana
from cinematica.manipulabilidade import metricas,exemplos

def main():
    p=argparse.ArgumentParser();p.add_argument('--modelo',type=Path,default=PADRAO);p.add_argument('--mostrar',action='store_true');a=p.parse_args()
    import matplotlib.pyplot as plt
    m=mujoco.MjModel.from_xml_path(str(a.modelo.resolve()));fk=CinematicaUR5e(m); out=BASE/'figuras';out.mkdir(exist_ok=True)
    qbase=np.deg2rad([0,-65,85,-55,65,0]); vals=exemplos(fk)
    rows=[]
    for name,q in vals:
        J=jacobiana(fk,q); U,s,Vt=np.linalg.svd(J);w,k,sm=metricas(J); direction=U[:,-1]
        rank=int(np.linalg.matrix_rank(J,tol=1e-7))
        print(name, 'q=',np.round(np.degrees(q),2),'w=',f'{w:.3e}', 'kappa=',f'{k:.3e}', 'sigma_min=',f'{sm:.3e}', 'posto=',rank, 'direcao inacessivel/mais fraca [v;omega]=',np.round(direction,4))
        if rank == 6: print('  ATENCAO: candidato nao confirmado como singular pelo limiar de posto 1e-7.')
        else: print('  Singularidade confirmada pelo posto; U identifica uma direcao no complemento da imagem de J.')
        rows.append([name,*np.degrees(q),w,k,sm,int(np.linalg.matrix_rank(J,tol=1e-7)),*direction])
    with (out/'singularidades.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['tipo_candidato',*[f'q{i+1}_graus' for i in range(6)],'w','kappa','sigma_min','posto',*[f'u_perdido_{i+1}' for i in range(6)]]);wr.writerows(rows)
    angles=np.linspace(-160,160,81); wrist=np.linspace(-180,180,91); W=np.zeros((len(wrist),len(angles))); S=W.copy()
    for iy,b in enumerate(wrist):
        for ix,c in enumerate(angles):
            q=qbase.copy();q[[2,4]]=np.deg2rad([c,b]);W[iy,ix],_,S[iy,ix]=metricas(jacobiana(fk,q))
    xx,yy=np.meshgrid(angles,wrist);np.savetxt(out/'mapa_w.csv',np.c_[xx.ravel(),yy.ravel(),W.ravel(),S.ravel()],delimiter=',',header='q3_graus,q5_graus,w,sigma_min',comments='')
    fig,ax=plt.subplots(figsize=(9,6));im=ax.pcolormesh(xx,yy,W,shading='auto',cmap='viridis');fig.colorbar(im,ax=ax,label='w (m³, Jacobiana geométrica sem escala)');ax.axvline(0,color='white',ls='--',label='J3=0 (cotovelo)');ax.axhline(0,color='orange',ls='--',label='J5=0° ou ±180° (punho)');ax.axhline(180,color='orange',ls='--');ax.axhline(-180,color='orange',ls='--');ax.set(xlabel='J3 (°)',ylabel='J5 (°)',title='UR5e — mapa de manipulabilidade (demais juntas fixas)');ax.legend();fig.tight_layout();fig.savefig(out/'mapa_w.png',dpi=160);plt.close(fig)
    # Escolhe três configurações pelo condicionamento da Jacobiana LINEAR.
    rng=np.random.default_rng(12);low,high=m.jnt_range[fk.jids].T; qs=list(rng.uniform(np.maximum(low,-np.pi),np.minimum(high,np.pi),(700,6)))
    qs.sort(key=lambda q: np.linalg.svd(jacobiana(fk,q)[:3],compute_uv=False)[-1]); near=[]
    for _,q in vals:
        for i in range(20):
            z=q+rng.normal(0,.003,6)
            if np.all(z>=low) and np.all(z<=high):near.append(z)
    near=[q for q in near if metricas(jacobiana(fk,q))[2]<.01]
    # O criterio de selecao e a menor velocidade linear realizavel (sigma3 de Jv).
    # Inclui candidatos proximos de singularidades e ordena pelo mesmo criterio.
    pool=qs+near
    pool.sort(key=lambda q: np.linalg.svd(jacobiana(fk,q)[:3],compute_uv=False)[-1])
    selected=[pool[-1],pool[len(pool)//2],pool[0]]
    # Elipsoide linear: próximo de uma singularidade de pose não implica necessariamente perda linear.
    phi,theta=np.meshgrid(np.linspace(0,2*np.pi,45),np.linspace(0,np.pi,25));sphere=np.stack([np.cos(phi)*np.sin(theta),np.sin(phi)*np.sin(theta),np.cos(theta)])
    fig=plt.figure(figsize=(15,6));maxr=max(np.linalg.svd(jacobiana(fk,q)[:3],compute_uv=False)[0] for q in selected)
    er=[]
    for i,(name,q) in enumerate(zip(['Maior σmin linear amostrado','σmin linear intermediário','Menor σmin linear amostrado'],selected)):
        J=jacobiana(fk,q);U,s,_=np.linalg.svd(J[:3],full_matrices=False);xyz=(U@np.diag(s)@sphere.reshape(3,-1)).reshape(sphere.shape);ax=fig.add_subplot(1,3,i+1,projection='3d');ax.plot_surface(*xyz,cmap='viridis',alpha=.7);ax.set(xlim=(-maxr,maxr),ylim=(-maxr,maxr),zlim=(-maxr,maxr),xlabel='vx (m/s)',ylabel='vy (m/s)',zlabel='vz (m/s)',title=f'{name}\nσmin linear={s[-1]:.3g} | pose={metricas(J)[2]:.3g}');ax.set_box_aspect((1,1,1));er.append([name,*np.degrees(q),*s,metricas(J)[2],metricas(J)[1]]);print(name, 'sigma_min_linear=',f'{s[-1]:.6g}', 'sigma_min_pose=',f'{metricas(J)[2]:.6g}', 'kappa_pose=',f'{metricas(J)[1]:.6g}')
    fig.suptitle('Elipsoides de velocidade linear — mesma escala; ||q̇||₂ ≤ 1 rad/s',y=0.98);fig.tight_layout(rect=(0,0,1,0.87),w_pad=2.0);fig.savefig(out/'elipsoides.png',dpi=160);plt.close(fig)
    with (out/'elipsoides.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['caso',*[f'q{i+1}_graus' for i in range(6)],'sigma1_linear','sigma2_linear','sigma3_linear','sigma_min_pose','kappa_pose']);wr.writerows(er)
    print('Mapa e elipsoides em',out,'; candidatos precisam ser interpretados pela SVD; o ombro pode nao pertencer ao corte J3/J5.')
    print('Interpretacao: cotovelo estendido J3=0 (fronteira de alcance do braco); punho J5=0 (interna, alinhamento dos eixos do punho).')
    print('O ombro exige interpretacao geometrica adicional; o candidato numerico nao estabelece sozinho a classificacao.')
    print('J de pose sem escala: kappa e sigma dependem da escolha de unidades de metros e radianos. Os elipsoides usam somente Jv.')
    if a.mostrar:
        from mujoco import viewer
        d=mujoco.MjData(m)
        with viewer.launch_passive(m,d) as v:
            for name,q in vals:
                print('Mostrando',name,flush=True)
                with v.lock():d.qpos[fk.addrs]=q;d.qvel[:]=0;mujoco.mj_forward(m,d)
                end=time.monotonic()+5
                while v.is_running() and time.monotonic()<end:v.sync();time.sleep(.03)
                if not v.is_running():break
if __name__=='__main__':main()
