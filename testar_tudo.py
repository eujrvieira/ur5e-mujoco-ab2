"""Executa os testes em processos independentes, mesmo se algum falhar."""
import argparse,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
COMMANDS={'A':['-m','testes.validar_cinematica_direta'],'B':['-m','testes.validar_cinematica_inversa'],'C1':['-m','testes.validar_jacobiana'],'C2':['-m','testes.analisar_manipulabilidade'],'D1':['-m','cenarios.movimento_retilineo'],'D2':['-m','cenarios.proximo_singularidade'],'D3':['-m','cenarios.inspecao_industrial']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--etapas',nargs='+',choices=COMMANDS,default=list(COMMANDS));a=p.parse_args();results={}
    for k in a.etapas:
        print('\n'+'='*70+'\nETAPA '+k+'\n'+'='*70,flush=True)
        results[k]=subprocess.run([sys.executable,*COMMANDS[k]],cwd=BASE).returncode
    print('\nCodigos de saida (0 = processo terminou; conferir métricas e status dos CSV/JSON):',results)
    sys.exit(int(any(results.values())))
