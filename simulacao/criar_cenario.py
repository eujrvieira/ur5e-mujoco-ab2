"""Geração da cena AB2 a partir da cena oficial do Menagerie."""
from pathlib import Path
import xml.etree.ElementTree as ET
BASE = Path(__file__).resolve().parents[1]
ROBO = BASE / "mujoco_menagerie" / "universal_robots_ur5e"
SCENE = ROBO / "scene_prateleira_ab2.xml"

def criar_prateleira(defeito_vermelha=False):
    """Aproveita a cena original, preservando o UR5e, o chao e as texturas."""
    origem = ROBO / 'scene.xml'
    if not origem.exists():
        raise FileNotFoundError(f'Arquivo nao encontrado: {origem}')
    arvore = ET.parse(origem)
    raiz = arvore.getroot()
    raiz.set('model', 'UR5e - prateleira com tres pecas')
    mundo = raiz.find('worldbody')
    if mundo is None:
        raise ValueError('A cena original nao possui worldbody')

    def geom(nome, tipo, pos, size, cor):
        ET.SubElement(mundo, 'geom', {
            'name': nome, 'type': tipo,
            'pos': ' '.join(map(str, pos)),
            'size': ' '.join(map(str, size)),
            'rgba': cor, 'contype': '1', 'conaffinity': '1',
        })

    cinza = '0.40 0.43 0.47 1'
    escuro = '0.27 0.30 0.34 1'
    # Tampo: superficie em z=0,26 m. O robô esta na origem (0,0,0).
    geom('prateleira_base', 'box', (.48, -.38, .245), (.225, .12, .015), cinza)
    # Fundo e bordas baixas, para evitar a postura muito dobrada da bancada antiga.
    geom('prateleira_fundo', 'box', (.48, -.49, .31), (.225, .01, .05), cinza)
    geom('prateleira_lateral_1', 'box', (.255, -.38, .305), (.009, .12, .045), cinza)
    geom('prateleira_lateral_2', 'box', (.705, -.38, .305), (.009, .12, .045), cinza)
    geom('prateleira_divisoria_1', 'box', (.415, -.38, .30), (.006, .105, .034), escuro)
    geom('prateleira_divisoria_2', 'box', (.545, -.38, .30), (.006, .105, .034), escuro)
    for x in (.29, .67):
        geom(f'prateleira_pe_{x}', 'box', (x, -.38, .12), (.014, .018, .12), escuro)

    pecas = (
        ('azul', 'box', (.35, -.38, .29), (.03, .03, .03), '0.12 0.35 0.96 1'),
        ('vermelha', 'cylinder', (.48, -.38, .29), (.027, .03), '0.92 0.15 0.12 1'),
        ('verde', 'box', (.61, -.38, .285), (.032, .026, .025), '0.12 0.73 0.27 1'),
    )
    for nome, tipo, centro, tamanho, cor in pecas:
        geom(f'peca_{nome}', tipo, centro, tamanho, cor)
        # Alvo de posicionamento: acima da peca (nao e uma camera fisica).
        ET.SubElement(mundo, 'site', {
            'name': f'alvo_{nome}',
            'pos': f'{centro[0]} {centro[1]} 0.455',
            'size': '.007', 'rgba': '0 0 0 0',
        })

    # Camera virtual movel: segue o efetuador, aponta para a peca ativa.
    # Nao interfere nas juntas nem na trajetoria do robô.
    suporte = ET.SubElement(mundo, 'body', {
        'name': 'suporte_camera_visao', 'mocap': 'true', 'pos': '0 0 1',
    })
    ET.SubElement(suporte, 'camera', {
        'name': 'camera_visao', 'fovy': '44', 'pos': '0 0 0',
    })

    if defeito_vermelha:
        # Pequena mancha ESCURA na parte superior do cilindro vermelho.
        # Ambos sao objetos estaticos, portanto sem alterar trajetorias.
        # topo cilindro: 0.29 + 0.03 = 0.32 m.
        geom('mancha_simulada_vermelha', 'box',
             (.48, -.38, .3205), (.010, .010, .0010),
             '0.015 0.015 0.015 1')
        print('[CENARIO] Defeito visual didatico na peca vermelha.')

    ET.indent(arvore, space='  ')
    arvore.write(SCENE, encoding='unicode', xml_declaration=True)
    print('Cenario criado:', SCENE)
    print('Pecas: azul x=0.35, vermelha x=0.48, verde x=0.61 (metros).')

if __name__ == "__main__":
    criar_prateleira(False)
