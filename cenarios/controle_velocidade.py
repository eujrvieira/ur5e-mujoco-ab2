"""Parte D: resolved-rate em malha fechada, atuadores de velocidade MuJoCo.
PoE/J independentes; estados e velocidade do efetuador MEDIDOS no simulador.
Os cenários são propostas experimentais: somente a execução local valida o resultado.
"""
import argparse, csv, time, json
from contextlib import nullcontext
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from cinematica.fkine import BASE, PADRAO, CinematicaUR5e, homog
from cinematica.jacobiana import jacobiana
from cinematica.ikine import dls, L
from cinematica.manipulabilidade import metricas

OUT=BASE/'figuras'; VMAX=np.deg2rad(180); REAL=np.deg2rad([360,360,160,360,360,360])
WEIGHT=np.array([1,1,1,L,L,L]); DT_CTRL=.01; KP=4.; KV=35.


def smooth(t,T):
    # Perfil trapezoidal com rampas de aceleração/desaceleração (20% da duração).
    t=np.clip(t,0,T); a=.2*T; vmax=1/(T-a)
    if t<a: return .5*vmax*t*t/a,vmax*t/a
    if t>T-a: return 1-.5*vmax*(T-t)**2/a,vmax*(T-t)/a
    return vmax*(t-.5*a),vmax


def reta(A,B,T):
    # Interpolação de pose com rotação no referencial global; R(t)=exp(s*r)R0.
    r=Rotation.from_matrix(B[:3,:3]@A[:3,:3].T).as_rotvec(); dp=B[:3,3]-A[:3,3]
    def ref(t):
        s,ds=smooth(t,T); return homog(Rotation.from_rotvec(s*r).as_matrix()@A[:3,:3],A[:3,3]+s*dp), np.r_[dp*ds,r*ds]
    return ref


def concatenar(segments):
    total=sum(T for T,_ in segments)
    def ref(t):
        t=max(t,0.)
        for T,fn in segments:
            if t<=T: return fn(t)
            t-=T
        T,fn=segments[-1]; return fn(T)
    return total,ref


class Experimento:
    def __init__(self,path):
        self.m=mujoco.MjModel.from_xml_path(str(path.resolve()));m=self.m
        self.fk=CinematicaUR5e(m);self.d=mujoco.MjData(m);self.scratch=mujoco.MjData(m)
        self.dofs=np.array([m.jnt_dofadr[j] for j in self.fk.jids]);self.addrs=self.fk.addrs
        lo,hi=m.jnt_range[self.fk.jids].T;self.lo=np.maximum(lo,-REAL);self.hi=np.minimum(hi,REAL)
        self.aids=[]
        for jid in self.fk.jids:
            a=[i for i in range(m.nu) if m.actuator_trntype[i]==mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[i,0]==jid]
            if len(a)!=1: raise RuntimeError('Esperado um atuador de junta por eixo.')
            a=a[0]
            if not np.allclose(m.actuator_gear[a],[1,0,0,0,0,0]):raise RuntimeError('Transmissao diferente de gear=1; revisar controlador.')
            self.aids.append(a)
            # Servo de velocidade equivalente a <velocity kv="35"/>: f=kv*(ctrl-vel).
            # Mantém os limites de força/torque originais. Não integra posição desejada.
            m.actuator_dyntype[a]=mujoco.mjtDyn.mjDYN_NONE
            m.actuator_gaintype[a]=mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a]=mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[a,:]=0;m.actuator_gainprm[a,0]=KV
            m.actuator_biasprm[a,:]=0;m.actuator_biasprm[a,2]=-KV
            m.actuator_ctrllimited[a]=1;m.actuator_ctrlrange[a]=[-VMAX,VMAX]
        self.aids=np.array(self.aids);self.rng=np.random.default_rng(24)
        self.nstep=max(1,round(DT_CTRL/m.opt.timestep));self.dt=self.nstep*m.opt.timestep
        print('Atuadores em velocidade: ganho',KV,'bias [0,0,-kv], ctrl em rad/s; compensacao de qfrc_bias simulada.')
    def contato(self,d,threshold=-.0005):
        for c in d.contact[:d.ncon]:
            if c.dist<threshold:
                return f'{mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_GEOM,c.geom1)} / {mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_GEOM,c.geom2)} ({c.dist:.4g} m)'
        return ''
    def livre(self,q):
        if np.any(q<self.lo+.025) or np.any(q>self.hi-.025):return False
        d=self.scratch;d.qpos[self.addrs]=q;d.qvel[:]=0;d.ctrl[:]=0;mujoco.mj_forward(self.m,d)
        return not self.contato(d,.002)
    def validar_ref(self,q,ref,T,min_sigma=.02):
        # Amostras estáticas; não garantem a trajetória dinâmica. Semente contínua.
        for t in np.linspace(0,T,31):
            Td,_=ref(t);q,_,ok=dls(self.fk,Td,q,self.lo+.035,self.hi-.035,80)
            if not ok or not self.livre(q) or metricas(jacobiana(self.fk,q))[2]<min_sigma:return False
        return True
    def cenario1(self):
        seeds=[np.deg2rad(x) for x in ([0,-65,85,-55,65,0],[30,-90,100,-50,80,0],[90,-65,85,-55,65,0])]
        seeds+=list(self.rng.uniform(np.deg2rad([-180,-130,25,-150,25,-180]),np.deg2rad([180,-30,130,30,150,180]),(100,6)))
        for q in seeds:
            if not self.livre(q) or metricas(jacobiana(self.fk,q))[2]<.06:continue
            A=self.fk.fkine(q)
            for delta in ([.10,0,0],[0,.10,0],[0,0,.10],[-.10,0,0],[0,-.10,0]):
                B=A.copy();B[:3,3]+=delta;T=5.;ref=reta(A,B,T)
                if self.validar_ref(q,ref,T,.04):return q,T,ref
        raise RuntimeError('Nao foi encontrada reta bem condicionada livre de contato.')
    def cenario2(self):
        # Aproxima o alinhamento do punho, solicita uma pequena excursão
        # na direção articular menos eficaz (SVD da Jacobiana ponderada),
        # e depois atravessa J5=0. A família de poses é construída offline
        # para ser geometricamente alcançável. O controlador recebe apenas
        # a pose e o twist cartesianos, nunca os ângulos dessa família.
        seeds=[np.deg2rad(x) for x in ([0,-75,90,-45,25,0],[90,-70,85,-80,25,20],[-90,-90,100,-65,25,0])]
        seeds+=list(self.rng.uniform(np.deg2rad([-180,-130,35,-150,25,-180]),np.deg2rad([180,-35,130,30,25.0001,180]),(200,6)))
        for q in seeds:
            q=q.copy();q[4]=np.deg2rad(25)
            near=q.copy();near[4]=np.deg2rad(2.)
            end=q.copy();end[4]=np.deg2rad(-12.)
            sing=q.copy();sing[4]=0.
            if metricas(jacobiana(self.fk,sing))[2]>1e-6:continue
            if not all(self.livre(x) for x in np.linspace(q,end,61)):continue
            Jw=WEIGHT[:,None]*jacobiana(self.fk,near)
            _,sv,Vt=np.linalg.svd(Jw)
            direction=Vt[-1].copy()
            # Normalização pela maior componente: amplitude em graus da
            # junta que mais gira. Sinal fixado para reprodutibilidade.
            idx=np.argmax(np.abs(direction));direction/=direction[idx]
            for amp_deg in (12.,8.,5.):
                for sign in (1.,-1.):
                    dq=sign*np.deg2rad(amp_deg)*direction
                    if not all(self.livre(near+u*dq) for u in np.linspace(0,1,61)):continue
                    # Mantém a excursão próxima da singularidade do punho.
                    if max(abs(near[4]),abs((near+dq)[4]))>np.deg2rad(5.):continue
                    T1,Tp,T2=4.,.65,4.
                    def pose_twist(qr,qdr):
                        return self.fk.fkine(qr),jacobiana(self.fk,qr)@qdr
                    def ref(t):
                        if t<=T1:
                            u,du=smooth(t,T1);return pose_twist(q+u*(near-q),du*(near-q))
                        if t<=T1+Tp:
                            phase=np.clip((t-T1)/Tp,0.,1.)
                            u=np.sin(np.pi*phase)**2
                            du=np.pi/Tp*np.sin(2*np.pi*phase)
                            return pose_twist(near+u*dq,du*dq)
                        u,du=smooth(t-T1-Tp,T2);return pose_twist(near+u*(end-near),du*(end-near))
                    print(f'Cenario 2: excursao de {amp_deg:g} graus na direcao fraca, '
                          f'janela {T1:.2f}--{T1+Tp:.2f} s; sigma ponderado inicial da excursao={sv[-1]:.6g}. '
                          f'Pico articular nominal da familia={amp_deg*np.pi/Tp:.2f} graus/s.',flush=True)
                    return q,T1+Tp+T2,ref
        raise RuntimeError('Nao encontrei passagem e excursao perto da singularidade sem contato estatico.')
    def cenario3(self):
        # Prateleira anterior. Varredura na frente/acima das peças, com orientação fixa.
        m=self.m;d=self.scratch;mujoco.mj_forward(m,d)
        targets=[]
        for cor in ('azul','vermelha','verde'):
            sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'alvo_'+cor)
            if sid<0:raise RuntimeError('Cena sem alvo_'+cor)
            targets.append(d.site_xpos[sid].copy())
        from scipy.optimize import least_squares
        for zoff in (0.,.035,.07,-.025):
            ps=np.array(targets);ps[:,2]+=zoff
            seeds=[np.deg2rad([115,-35,-15,0,40,0]),np.deg2rad([120,-70,80,-80,90,0])]
            seeds+=list(self.rng.uniform(np.maximum(self.lo,-np.pi),np.minimum(self.hi,np.pi),(100,6)))
            for seed in seeds:
                seed=np.clip(seed,self.lo+.04,self.hi-.04)
                # Só procura uma orientação inicial viável. Depois mantém R constante.
                def residual(q):return np.r_[self.fk.fkine(q)[:3,3]-ps[0],.002*(q-seed)]
                def jac(q):return np.vstack((jacobiana(self.fk,q)[:3],.002*np.eye(6)))
                fit=least_squares(residual,seed,jac=jac,bounds=(self.lo+.035,self.hi-.035),max_nfev=85)
                q=fit.x;A=self.fk.fkine(q)
                if np.linalg.norm(A[:3,3]-ps[0])>.002 or not self.livre(q):continue
                B=A.copy();B[:3,3]=ps[1];C=A.copy();C[:3,3]=ps[2]
                # Paradas para inspeção. A referência inicial é a pose geométrica alcançada.
                def hold(P):return lambda t:(P.copy(),np.zeros(6))
                T,ref=concatenar([(1.,hold(A)),(4.,reta(A,B,4.)),(1.,hold(B)),(4.,reta(B,C,4.)),(1.,hold(C))])
                if self.validar_ref(q,ref,T,.025):
                    print('Varredura: azul -> vermelha -> verde. Offset vertical',zoff,'m; orientacao fixa escolhida por viabilidade, nao necessariamente camera para baixo.')
                    return q,T,ref
        raise RuntimeError('Nao encontrei varredura cartesiana com orientacao constante e margem de colisao; revisar geometria/waypoints.')
    def executar(self,q0,T,ref,metodo,nome,viewer_on=False):
        m,d=self.m,self.d;mujoco.mj_resetData(m,d);d.qpos[self.addrs]=q0;d.qvel[:]=0;mujoco.mj_forward(m,d)
        if viewer_on:
            from mujoco import viewer
            ctx=viewer.launch_passive(m,d)
        else:ctx=nullcontext(None)
        rows=[];status='CONCLUIDO';out=OUT/(nome+'.csv');raw_max=0.;sat_count=0
        # Include t=0 and the final settled sample. Measure site velocity independently of PoE.
        with ctx as v:
            try:
                for k in range(int(np.ceil((T+1.)/self.dt))+1):
                    if v is not None and not v.is_running():raise RuntimeError('Viewer fechado pelo usuario.')
                    t=float(d.time);mujoco.mj_forward(m,d)
                    q=d.qpos[self.addrs].copy();qd=d.qvel[self.dofs].copy();P=homog(d.site_xmat[self.fk.site].reshape(3,3).copy(),d.site_xpos[self.fk.site].copy())
                    vel=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,self.fk.site,vel,0)
                    Td,tw=ref(min(t,T));e=np.r_[Td[:3,3]-P[:3,3],Rotation.from_matrix(Td[:3,:3]@P[:3,:3].T).as_rotvec()]
                    J=jacobiana(self.fk,q);w,kap,sm=metricas(J);U,s,Vt=np.linalg.svd(WEIGHT[:,None]*J)
                    lam=0. if metodo=='pinv' else .04
                    gains=np.divide(1.,s,out=np.zeros_like(s),where=s>1e-10) if metodo=='pinv' else s/(s*s+lam*lam)
                    raw=Vt.T@(gains*(U.T@(WEIGHT*(tw+KP*e))));raw_max=max(raw_max,float(np.max(np.abs(raw))))
                    cmd=raw.copy();scale=min(1.,VMAX/max(np.max(np.abs(cmd)),1e-12))
                    # Redução uniforme conserva a direção do vetor de comando.
                    # Zona de frenagem de 0,25 s e margem de 0,02 rad.
                    for i in range(6):
                        if cmd[i]>0:scale=min(scale,max(0.,(self.hi[i]-.02-q[i])/(.25*cmd[i])))
                        elif cmd[i]<0:scale=min(scale,max(0.,(q[i]-self.lo[i]-.02)/(-.25*cmd[i])))
                    cmd*=scale;sat_count+=scale<.999
                    rows.append([t,*q,*qd,*raw,*cmd,*Td[:3,3],*P[:3,3],*tw[:3],*vel[3:],np.linalg.norm(e[:3]),np.linalg.norm(e[3:]),w,kap,sm,scale])
                    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):raise RuntimeError('Estado nao finito.')
                    if np.any(q<self.lo-1e-4) or np.any(q>self.hi+1e-4) or np.max(np.abs(qd))>VMAX+1e-4:raise RuntimeError('Limite REAL medido excedido; teste interrompido.')
                    if self.contato(d):raise RuntimeError('Contato: '+self.contato(d))
                    if k==int(np.ceil((T+1.)/self.dt)):break
                    for _ in range(self.nstep):
                        d.ctrl[self.aids]=cmd
                        # Compensação das forças de viés (gravidade + Coriolis); não altera q/qdot.
                        d.qfrc_applied[:]=d.qfrc_bias
                        mujoco.mj_step(m,d);mujoco.mj_forward(m,d)
                        if self.contato(d):raise RuntimeError('Contato: '+self.contato(d))
                        if np.any(d.qpos[self.addrs]<self.lo-1e-4) or np.any(d.qpos[self.addrs]>self.hi+1e-4) or np.max(np.abs(d.qvel[self.dofs]))>VMAX+1e-4:
                            raise RuntimeError('Limite REAL excedido entre amostras; teste interrompido.')
                    if v is not None:v.sync();time.sleep(self.dt)
            except (RuntimeError,KeyboardInterrupt) as exc:status='INTERROMPIDO: '+str(exc);print(status)
            finally:d.ctrl[:]=0
        names=['tempo_s']+[f'{label}{i+1}_{unit}' for label,unit in [('q','rad'),('qd','rad_s'),('raw','rad_s'),('cmd','rad_s')] for i in range(6)]+[f'{label}_{axis}_{unit}' for label,unit in [('pd','m'),('p','m'),('vd','m_s'),('v','m_s')] for axis in 'xyz']+['erro_m','erro_ori_rad','w','kappa','sigma_min','escala']
        OUT.mkdir(exist_ok=True)
        with out.open('w',newline='',encoding='utf-8') as f:
            wr=csv.writer(f);wr.writerow(names);wr.writerows(rows)
        arr=np.asarray(rows,float);summary={'status':status,'amostras':len(rows),'duracao_ref_s':T,'lambda':lam if rows else None,'saturacoes':int(sat_count),'pico_bruto_graus_s':float(np.degrees(raw_max))}
        if len(rows):
            summary.update(pico_medido_graus_s=float(np.degrees(np.max(np.abs(arr[:,7:13])))),erro_max_mm=float(np.max(arr[:,-6])*1000),sigma_min=float(np.min(arr[:,-2])))
        (OUT/(nome+'_resumo.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8');print(nome,summary,flush=True)
        return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--cenario',type=int,choices=[1,2,3],required=True);p.add_argument('--mostrar',action='store_true');p.add_argument('--metodo',choices=['ambos','pinv','dls'],default='ambos');a=p.parse_args()
    if a.cenario==3:
        from simulacao.criar_cenario import criar_prateleira, SCENE
        criar_prateleira(False);path=SCENE
    else:path=PADRAO
    exp=Experimento(path);q,T,ref=getattr(exp,'cenario'+str(a.cenario))();print('Pose inicial (graus):',np.round(np.degrees(q),2),'duracao',T,flush=True)
    methods=['pinv','dls'] if a.cenario==2 and a.metodo=='ambos' else [a.metodo if a.metodo!='ambos' else 'dls']
    files=[exp.executar(q,T,ref,m,f'cenario{a.cenario}_{m}',a.mostrar) for m in methods]
    from cenarios.graficos import plotar
    plotar(a.cenario,files)
if __name__=='__main__':main()
