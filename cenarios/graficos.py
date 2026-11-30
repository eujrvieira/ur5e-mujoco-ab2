"""Gráficos dos dados MEDIDOS: três blocos, oito subpainéis, eixo temporal comum."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from cinematica.fkine import BASE
OUT=BASE/'figuras'


def plotar(cenario,files):
    datasets=[]
    for path in files:
        a=np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8');a=np.atleast_1d(a)
        if not len(a): print('Sem amostras:',path);continue
        datasets.append((path.stem.rsplit('_',1)[-1].upper(),a))
    if not datasets: return
    fig,axs=plt.subplots(8,1,sharex=True,figsize=(13,18),layout='constrained');colors=plt.cm.tab10.colors
    for n,(name,a) in enumerate(datasets):
        t=a['tempo_s'];ls='-' if n==0 else '--';suffix=' '+name if len(datasets)>1 else ''
        for j in range(6):
            axs[0].plot(t,np.degrees(a[f'q{j+1}_rad']),ls,color=colors[j],label=f'J{j+1}'+suffix)
            axs[1].plot(t,np.degrees(a[f'qd{j+1}_rad_s']),ls,color=colors[j],label=f'J{j+1}'+suffix)
        for j,axis in enumerate('xyz'):
            if n==0:axs[2].plot(t,a[f'pd_{axis}_m'],':',color=colors[j],label=f'{axis} desejada')
            axs[2].plot(t,a[f'p_{axis}_m'],ls,color=colors[j],label=f'{axis} medida'+suffix)
        vd=np.linalg.norm(np.column_stack([a[f'vd_{axis}_m_s'] for axis in 'xyz']),axis=1);v=np.linalg.norm(np.column_stack([a[f'v_{axis}_m_s'] for axis in 'xyz']),axis=1)
        if n==0:axs[3].plot(t,vd,':',color='black',label='Desejada')
        axs[3].plot(t,v,ls,label='Medida '+name);axs[4].plot(t,a['erro_m']*1000,ls,label=name)
        axs[5].plot(t,np.degrees(a['erro_ori_rad']),ls,label=name)
        axs[6].plot(t,a['w'],ls,label=name);axs[7].plot(t,a['sigma_min'],ls,label=name)
        print(f'{name}: erro maximo de orientacao = {np.max(np.abs(np.degrees(a["erro_ori_rad"]))):.6f} graus')
        idx=np.nanargmin(a['sigma_min']);critical=t[idx]
        for ax in axs:ax.axvline(critical,color=colors[7+n],ls='-.',alpha=.65)
        print(f'{name}: instante menor sigma = {critical:.3f}s, sigma={a["sigma_min"][idx]:.4g}; pico qdot medido={np.max(np.abs(np.degrees(np.column_stack([a[f"qd{j+1}_rad_s"] for j in range(6)])))):.2f} graus/s')
    for limit in [-360,360]:axs[0].axhline(limit,color='gray',ls=':',label='Limite J1/2/4/5/6' if limit>0 else None)
    for limit in [-160,160]:axs[0].axhline(limit,color=colors[2],ls=':',label='Limite J3' if limit>0 else None)
    for limit in [-180,180]:axs[1].axhline(limit,color='black',ls=':',label='Limite real' if limit>0 else None)
    titles=['1 · Juntas — posição medida','1 · Juntas — velocidade medida','2 · Efetuador — posição','2 · Efetuador — módulo da velocidade','2 · Efetuador — erro de rastreamento','2 · Efetuador — erro de orientação','3 · Manipulabilidade — w','3 · Manipulabilidade — menor valor singular']
    units=['Ângulo (°)','Velocidade (°/s)','Posição (m)','Velocidade (m/s)','Erro (mm)','Erro (°)','w (m³)','σmin (J sem escala)']
    for ax,title,unit in zip(axs,titles,units):ax.set(title=title,ylabel=unit);ax.grid(alpha=.25);ax.legend(fontsize=7,ncol=4,loc='best')
    axs[-1].set_xlabel('Tempo de simulação (s)');fig.suptitle(f'UR5e — Cenário {cenario} | linhas verticais: menor σmin de cada execução',fontsize=15);path=OUT/f'cenario{cenario}_paineis.png';fig.savefig(path,dpi=160);plt.close(fig);print('Figura:',path)
    if cenario==2:
        # Complemento de leitura: os limites ±180 graus/s nos painéis
        # principais podem esconder diferenças pequenas. Curvas em escala
        # comum para os dois métodos, sem substituir os gráficos obrigatórios.
        fig2,axes=plt.subplots(4,1,sharex=True,figsize=(10,9),layout='constrained')
        for n,(name,a) in enumerate(datasets):
            t=a['tempo_s'];ls='-' if name=='PINV' else '--';color=colors[0] if name=='PINV' else colors[1]
            def peak(prefix):
                return np.max(np.abs(np.degrees(np.column_stack([a[f'{prefix}{j+1}_rad_s'] for j in range(6)]))),axis=1)
            axes[0].plot(t,peak('qd'),ls,color=color,label=name)
            axes[1].plot(t,peak('raw'),ls,color=color,label=name)
            axes[2].plot(t,a['erro_m']*1000,ls,color=color,label=name)
            axes[3].plot(t,np.degrees(a['erro_ori_rad']),ls,color=color,label=name)
        for ax,title,unit in zip(axes,['Maior velocidade articular medida a cada instante','Maior comando bruto antes da saturação','Erro de posição','Erro de orientação'],['°/s','°/s','mm','°']):
            ax.set(title=title,ylabel=unit);ax.grid(alpha=.25);ax.legend()
            ax.axvspan(4.,4.65,color='gray',alpha=.12)
        axes[-1].set_xlabel('Tempo de simulação (s)')
        fig2.suptitle('Cenário 2 — comparação PINV × DLS | faixa cinza: excursão na direção fraca')
        extra=OUT/'cenario2_comparacao_detalhada.png';fig2.savefig(extra,dpi=160);plt.close(fig2);print('Figura complementar:',extra)
    fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(111,projection='3d')
    for n,(name,a) in enumerate(datasets):
        if n==0:ax.plot(a['pd_x_m'],a['pd_y_m'],a['pd_z_m'],'k--',label='Desejada')
        ax.plot(a['p_x_m'],a['p_y_m'],a['p_z_m'],label=name)
    # Mesma escala métrica nos três eixos, usando todas as trajetórias.
    pontos=np.concatenate([np.column_stack([a[f'{prefix}_{axis}_m'] for axis in 'xyz']) for _,a in datasets for prefix in ('pd','p')],axis=0)
    pontos=pontos[np.all(np.isfinite(pontos),axis=1)]
    if not len(pontos): raise ValueError('Nenhuma coordenada finita para a trajetória.')
    minimo=pontos.min(axis=0);maximo=pontos.max(axis=0);centro=(minimo+maximo)/2
    raio=max(float(np.max(maximo-minimo))*0.55,0.001)
    ax.set_xlim(centro[0]-raio,centro[0]+raio)
    ax.set_ylim(centro[1]-raio,centro[1]+raio)
    ax.set_zlim(centro[2]-raio,centro[2]+raio)
    ax.set_box_aspect((1,1,1))
    ax.set_proj_type('ortho')
    ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title=f'Cenário {cenario} — trajetória da ferramenta\nMesma escala em X, Y e Z');ax.legend();fig.tight_layout();fig.savefig(OUT/f'cenario{cenario}_trajetoria.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cenario',type=int,choices=[1,2,3],required=True);a=p.parse_args();plotar(a.cenario,sorted(OUT.glob(f'cenario{a.cenario}_*.csv')))
