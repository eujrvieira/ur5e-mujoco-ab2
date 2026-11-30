"""Parte A — validação contra MuJoCo."""
import argparse,csv
from pathlib import Path
import numpy as np
import mujoco
from cinematica.fkine import BASE,PADRAO,CinematicaUR5e,erro_pose,homog

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--modelo', type=Path, default=PADRAO)
    args = parser.parse_args()
    if not args.modelo.is_file():
        raise FileNotFoundError(f'Modelo não encontrado: {args.modelo}')
    m = mujoco.MjModel.from_xml_path(str(args.modelo.resolve()))
    d = mujoco.MjData(m)
    fk = CinematicaUR5e(m)
    if not all(m.jnt_limited[j] for j in fk.jids):
        raise ValueError('Esperava limites explícitos nas seis juntas do modelo.')
    low, high = m.jnt_range[fk.jids].T
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, 'home')
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m,d,key)
        home = d.qpos[fk.addrs].copy()
    else:
        home = fk.qref.copy()
    if np.any(home < low) or np.any(home > high):
        raise ValueError('Home fora dos limites do modelo; verificar referência.')
    casos = [('home' if key >= 0 else 'referencia_modelo',home.copy())]
    for i in range(6):
        for nome, limites in [('min',low),('max',high)]:
            q = home.copy(); q[i] = limites[i]
            casos.append((f'J{i+1}_{nome}',q))
    rng = np.random.default_rng(42)
    casos.extend((f'aleatoria_{i+1}',rng.uniform(low,high)) for i in range(5))
    print('Metodo: produto de exponenciais (PoE). Referencial: global do modelo.')
    print('Limites do modelo em graus:\n',np.round(np.degrees(np.c_[low,high]),3))
    print('M (pose na configuracao qref):\n',np.round(fk.M,6))
    print('\nCaso                 Erro pos(mm)   Erro ori(graus)   Resultado')
    rows = []
    for nome,q in casos:
        Tcalc = fk.fkine(q)
        # Referência independente: lê a pose retornada pelo MuJoCo.
        d.qpos[fk.addrs] = q; d.qvel[:] = 0
        mujoco.mj_forward(m,d)
        Tsim = homog(d.site_xmat[fk.site].reshape(3,3).copy(),d.site_xpos[fk.site].copy())
        ep,eo = erro_pose(Tcalc,Tsim)
        ok = ep < 1 and eo < .5
        print(f'{nome:20s} {ep:13.6f} {eo:17.6f}   {"OK" if ok else "FALHA"}')
        rows.append([nome,*np.degrees(q),*Tcalc[:3,3],*Tsim[:3,3],ep,eo,ok])
    pasta = BASE/'figuras'; pasta.mkdir(exist_ok=True)
    arquivo = pasta/'validacao_fk.csv'
    with arquivo.open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['caso',*[f'q{i+1}_graus' for i in range(6)],
                         'x_calc_m','y_calc_m','z_calc_m','x_sim_m','y_sim_m','z_sim_m',
                         'erro_pos_mm','erro_ori_graus','aprovado'])
        writer.writerows(rows)
    total = sum(r[-1] for r in rows)
    print(f'\nAprovados: {total}/{len(rows)}')
    print(f'Erro maximo: {max(r[-3] for r in rows):.6f} mm; {max(r[-2] for r in rows):.6f} graus')
    print('CSV:',arquivo)
    print('Teste de geometria: poses nos limites podem colidir; nenhum movimento fisico e executado.')
    if total != len(rows):
        raise SystemExit('FK ainda nao validada: investigar convencoes, offsets e referenciais.')


if __name__ == '__main__':
    main()
