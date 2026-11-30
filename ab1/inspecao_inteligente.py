"""UR5e + MuJoCo: 3 pecas, camera virtual, identificacao de cores e relatorio.

Uso, na mesma pasta do projeto que ja funciona:
  python inspecao_inteligente.py --inspecao
  python inspecao_inteligente.py --inspecao --rapido
  python inspecao_inteligente.py --inspecao --defeito-vermelha
  python inspecao_inteligente.py --juntas

Nao substitui apresentacao_final.py. Gera XML independente e uma pasta
relatorio_inspecao com fotografias, imagens anotadas, CSV e HTML.
A camera virtual busca o melhor enquadramento perto da prateleira.
Nao e fisicamente presa ao punho. A segmentacao da peca usa IDs do MuJoCo. Cor detectada != qualidade industrial:
a classificacao e didatica, por cor e por mancha escura visivel.
"""
from pathlib import Path
import argparse
import time
import xml.etree.ElementTree as ET
import csv
import html
from datetime import datetime

import cv2

import numpy as np
import mujoco
import mujoco.viewer

BASE = Path(__file__).resolve().parents[1]
ROBO = BASE / 'mujoco_menagerie' / 'universal_robots_ur5e'
SCENE = ROBO / 'scene_prateleira_3pecas.xml'
NOMES = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)
CORES = ('azul', 'vermelha', 'verde')
ERRO_MAX = 0.035  # tolerancia do planejamento: 3,5 cm
RNG = np.random.default_rng(42)  # resultado repetivel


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


class InspetorVisual:
    """Fotografa cada peca com uma camera virtual orientavel e separa o alvo
    por segmentacao de geometria do MuJoCo, antes da analise de cor no OpenCV.

    IMPORTANTE: o recorte da peca usa o ID da geometria fornecido pelo simulador.
    Portanto, nao e um detector visual autonomo de objetos desconhecidos.
    A analise da COR e da MANCHA e feita sobre os pixels renderizados da imagem.
    """

    LIMITES_HSV = {
        'azul': [((95, 65, 35), (135, 255, 255))],
        'vermelha': [((0, 75, 35), (14, 255, 255)),
                     ((170, 75, 35), (179, 255, 255))],
        'verde': [((35, 60, 30), (89, 255, 255))],
    }

    # Posicoes relativas ao CENTRO da peca, em metros (X, Y, Z).
    # A prateleira esta no eixo Y negativo: a frente acessivel fica em Y positivo.
    # Testamos diversos pontos de vista SEM mover o robo nem alterar a trajetoria.
    DESLOCAMENTOS_CAMERA = (
        (0.00, 0.18, 0.25),
        (0.00, 0.22, 0.33),
        (-0.09, 0.19, 0.28),
        (0.09, 0.19, 0.28),
        (-0.12, 0.25, 0.36),
        (0.12, 0.25, 0.36),
        (0.00, 0.08, 0.38),
        (0.00, 0.30, 0.33),
    )

    def __init__(self, model, site_id, pasta_saida):
        self.model = model
        self.site_id = site_id
        self.pasta = pasta_saida
        self.pasta.mkdir(exist_ok=True, parents=True)
        self.registros = []

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                               'suporte_camera_visao')
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA,
                               'camera_visao')
        if bid < 0 or cid < 0 or model.body_mocapid[bid] < 0:
            raise RuntimeError('Camera nao encontrada na cena: confira criar_prateleira().')
        self.mocap_id = int(model.body_mocapid[bid])
        self.camera_id = int(cid)
        self.geoms = {}
        for cor in CORES:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                   f'peca_{cor}')
            if gid < 0:
                raise RuntimeError(f'Nao encontrei peca_{cor} na cena.')
            self.geoms[cor] = int(gid)

        try:
            self.renderer = mujoco.Renderer(model, height=480, width=640)
        except Exception as exc:
            raise RuntimeError(
                'Nao foi possivel iniciar o renderizador OpenGL do MuJoCo. '
                'Confira os drivers e execute no Windows com interface grafica.'
            ) from exc

    @staticmethod
    def orientacao(olho, alvo):
        """Quaternion para camera enxergar alvo ao longo do eixo local -Z."""
        direcao = np.asarray(alvo, dtype=float) - np.asarray(olho, dtype=float)
        norma = np.linalg.norm(direcao)
        if norma < 1e-8:
            return np.array([1., 0., 0., 0.])
        z = -direcao / norma
        up = np.array([0., 0., 1.])
        if abs(np.dot(up, z)) > .96:
            up = np.array([0., 1., 0.])
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        rot = np.column_stack((x, y, z))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        return quat

    def posicionar_camera(self, data, olho, alvo):
        data.mocap_pos[self.mocap_id] = np.asarray(olho, dtype=float)
        data.mocap_quat[self.mocap_id] = self.orientacao(olho, alvo)
        # CORRECAO PRINCIPAL: a versao antiga chamava so mj_kinematics().
        # mj_camlight() tambem e necessaria para atualizar data.cam_xpos/xmat.
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_camlight(self.model, data)

    def fotografar(self, data, cor):
        """Escolhe visao com maior area visivel da peca e salva RGB + mascara.

        A camera virtual e reposicionada perto da frente da prateleira, NAO
        colada ao punho. Isso evita enquadrar a propria estrutura do UR5e.
        A camera NAO esta fisicamente acoplada ao efetuador do robo.
        """
        alvo_geom = data.geom_xpos[self.geoms[cor]].copy()
        ponto_foco = alvo_geom + np.array([0., 0., .007])
        melhor = None
        tipo_geom = int(mujoco.mjtObj.mjOBJ_GEOM)

        try:
            self.renderer.enable_segmentation_rendering()
            for deslocamento in self.DESLOCAMENTOS_CAMERA:
                olho = alvo_geom + np.asarray(deslocamento, dtype=float)
                self.posicionar_camera(data, olho, ponto_foco)
                self.renderer.update_scene(data, camera=self.camera_id)
                seg = self.renderer.render().copy()
                if seg.ndim != 3 or seg.shape[2] != 2:
                    raise RuntimeError('Formato inesperado do mapa de segmentacao do MuJoCo.')
                mascara = ((seg[:, :, 0] == self.geoms[cor]) &
                           (seg[:, :, 1] == tipo_geom))
                area = int(np.count_nonzero(mascara))
                if area == 0:
                    pontuacao = -1
                else:
                    ys, xs = np.nonzero(mascara)
                    altura, largura = mascara.shape
                    centro_x = xs.mean() / largura - .5
                    centro_y = ys.mean() / altura - .5
                    afastamento = np.hypot(centro_x, centro_y)
                    pontuacao = area * max(.25, 1 - 1.1 * afastamento)
                if melhor is None or pontuacao > melhor[0]:
                    melhor = (pontuacao, olho.copy(), mascara.copy(), area)
        finally:
            self.renderer.disable_segmentation_rendering()

        if melhor is None:
            raise RuntimeError(f'Falha ao encontrar enquadramento da peca {cor}.')
        _, olho, mascara, area = melhor
        self.posicionar_camera(data, olho, ponto_foco)
        self.renderer.update_scene(data, camera=self.camera_id)
        rgb = self.renderer.render().copy()
        print(f'  [CAMERA] Peca {cor}: {area} pixels visiveis; '
              f'camera={np.round(olho, 3)} m', flush=True)
        return rgb, mascara.astype(np.uint8) * 255, olho

    @classmethod
    def mascara_cor(cls, hsv, cor):
        saida = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in cls.LIMITES_HSV[cor]:
            saida = cv2.bitwise_or(saida, cv2.inRange(
                hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)))
        return cv2.morphologyEx(saida, cv2.MORPH_OPEN,
                                np.ones((3, 3), dtype=np.uint8))

    @classmethod
    def analisar(cls, frame_rgb, esperado, mascara_peca):
        """Segmenta SO a geometria alvo e verifica cor e mancha nos pixels RGB.

        Sem pixels visiveis suficientes, responde INCONCLUSIVA, nunca APROVADA.
        A segmentacao usa a ID real da peca no simulador (ground truth).
        """
        h, w = frame_rgb.shape[:2]
        hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
        obj = (mascara_peca > 0).astype(np.uint8) * 255
        pixels_visiveis = int(cv2.countNonZero(obj))
        areas = {}
        for cor in CORES:
            masc = cls.mascara_cor(hsv, cor)
            areas[cor] = int(cv2.countNonZero(cv2.bitwise_and(masc, obj)))

        detectada = max(areas, key=areas.get) if any(areas.values()) else None
        proporcao_cor = (areas[esperado] / pixels_visiveis
                         if pixels_visiveis else 0.)
        # Uma peca parcialmente escondida, muito pequena ou com cor inesperada
        # NAO deve ser classificada automaticamente como aprovada/reprovada.
        visivel_suficiente = pixels_visiveis >= 450
        cor_certa = (visivel_suficiente and detectada == esperado
                     and proporcao_cor >= 0.40)

        mancha = False
        pixels_mancha = 0
        mascara_mancha = np.zeros((h, w), dtype=np.uint8)
        if cor_certa:
            contornos, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            if contornos:
                contorno = max(contornos, key=cv2.contourArea)
                hull = cv2.convexHull(contorno)
                interior = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(interior, hull, 255)
                x, y, bw, bh = cv2.boundingRect(contorno)
                margem = max(2, min(7, int(min(bw, bh) * .05)))
                interior = cv2.erode(
                    interior,
                    np.ones((2 * margem + 1, 2 * margem + 1), dtype=np.uint8))

                # Uma mancha quase preta possui saturacao BAIXA e valor BAIXO.
                # Sombras sobre superf. colorida geralmente continuam saturadas.
                v, s = hsv[:, :, 2], hsv[:, :, 1]
                escuro = (v < 72) & (s < 105)
                candidatos = np.where((interior > 0) & escuro,
                                      255, 0).astype(np.uint8)
                n, labels, stats, _ = cv2.connectedComponentsWithStats(candidatos, 8)
                area_interna = max(1, int(cv2.countNonZero(interior)))
                minimo = max(28, int(.006 * area_interna))
                for i in range(1, n):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    if area >= minimo:
                        mascara_mancha[labels == i] = 255
                        pixels_mancha = max(pixels_mancha, area)
                mancha = pixels_mancha >= minimo

        if not visivel_suficiente:
            status = 'INCONCLUSIVA'
            observacao = ('Peca pouco visivel na foto; nao e possivel avaliar '
                          'cor ou possiveis defeitos com confianca.')
        elif not cor_certa:
            status = 'INCONCLUSIVA'
            observacao = ('Cor esperada nao confirmada na superficie da peca '
                          'pela segmentacao HSV.')
        elif mancha:
            status = 'REPROVADA'
            observacao = ('Possivel mancha escura visivel no objeto; '
                          'criterio didatico, sujeito a falsos positivos.')
        else:
            status = 'APROVADA'
            observacao = ('Cor esperada detectada; nenhuma mancha escura '
                          'foi identificada pela regra simples.')

        img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        contours, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(img, contours, -1, (30, 210, 245), 2)
            maior = max(contours, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(maior)
            cv2.rectangle(img, (x, y), (x+bw, y+bh), (20, 220, 240), 2)
        if pixels_mancha:
            manchas, _ = cv2.findContours(mascara_mancha,
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, manchas, -1, (0, 0, 255), 2)
        cv2.rectangle(img, (0, 0), (w, 72), (24, 27, 36), -1)
        rotulo_detectada = str(detectada or 'nenhuma').upper()
        cv2.putText(img, f'ALVO: {esperado.upper()} | DETECTADA: {rotulo_detectada}',
                    (14, 26), cv2.FONT_HERSHEY_SIMPLEX, .60,
                    (245, 245, 245), 2)
        cor_status = ((20, 200, 240) if status == 'INCONCLUSIVA'
                      else ((40, 40, 240) if status == 'REPROVADA'
                            else (65, 225, 100)))
        cv2.putText(img, f'{status} | VISIVEL: {pixels_visiveis} px | COR: '
                         f'{proporcao_cor:.0%}',
                    (14, 56), cv2.FONT_HERSHEY_SIMPLEX, .57, cor_status, 2)
        return {
            'peca': esperado,
            'cor_detectada': detectada or 'nenhuma',
            'status': status,
            'pixels_cor': int(areas[esperado]),
            'pixels_visiveis': pixels_visiveis,
            'proporcao_cor': round(proporcao_cor * 100, 1),
            'pixels_mancha': pixels_mancha,
            'observacao': observacao,
            'anotada_bgr': img,
        }

    def registrar(self, data, cor, erro_cm):
        rgb, mask, olho = self.fotografar(data, cor)
        bruto = f'camera_{cor}.png'
        anotado = f'analise_{cor}.png'
        mask_path = f'mascara_{cor}.png'
        cv2.imwrite(str(self.pasta / bruto), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(self.pasta / mask_path), mask)
        result = self.analisar(rgb, cor, mask)
        cv2.imwrite(str(self.pasta / anotado), result.pop('anotada_bgr'))
        result.update({
            'erro_cm': round(float(erro_cm), 2),
            'foto': bruto,
            'mascara': mask_path,
            'imagem_analisada': anotado,
            'camera_pos': ', '.join(f'{float(v):.3f}' for v in olho),
        })
        self.registros.append(result)
        print(f'  [VISAO] Alvo={cor}; detectado={result["cor_detectada"]}; '
              f'status={result["status"]}; cor={result["proporcao_cor"]:.1f}%; '
              f'mancha={result["pixels_mancha"]} px', flush=True)
        return result

    def salvar_relatorio(self):
        colunas = ['peca', 'cor_detectada', 'status', 'pixels_cor',
                   'pixels_visiveis', 'proporcao_cor', 'pixels_mancha',
                   'erro_cm', 'observacao', 'camera_pos', 'foto',
                   'mascara', 'imagem_analisada']
        with (self.pasta / 'resultados.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=colunas, delimiter=';')
            writer.writeheader()
            writer.writerows(self.registros)

        aprovadas = sum(r['status'] == 'APROVADA' for r in self.registros)
        reprovadas = sum(r['status'] == 'REPROVADA' for r in self.registros)
        inconclusivas = sum(r['status'] == 'INCONCLUSIVA' for r in self.registros)
        cards = []
        for r in self.registros:
            status = r['status']
            tag = 'bom' if status == 'APROVADA' else (
                'ruim' if status == 'REPROVADA' else 'neutro')
            cards.append(f'''<article class="card">
              <h2>Peça {html.escape(r['peca'].capitalize())} <span class="{tag}">{status}</span></h2>
              <img src="{html.escape(r['imagem_analisada'])}" alt="Imagem anotada">
              <p>Cor detectada: <strong>{html.escape(r['cor_detectada'])}</strong> |
                 Erro posicional: <strong>{r['erro_cm']:.2f} cm</strong></p>
              <p>Pixels da peça visíveis: <strong>{r['pixels_visiveis']}</strong> |
                 Cor esperada: <strong>{r['proporcao_cor']:.1f}%</strong></p>
              <p>{html.escape(r['observacao'])}</p>
              <p><a href="{html.escape(r['foto'])}">Foto original</a> ·
                 <a href="{html.escape(r['mascara'])}">Máscara do objeto</a></p>
            </article>''')
        pagina = f'''<!doctype html><html lang="pt-BR"><head><meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Inspeção UR5e — Relatório corrigido</title>
        <style>body{{font-family:Segoe UI,Arial,sans-serif;background:#101827;color:#e9eef7;
        max-width:1120px;margin:35px auto;padding:0 20px}}h1{{font-size:30px}}
        .resumo{{display:flex;gap:16px;flex-wrap:wrap;margin:25px 0}}
        .numero{{background:#202c40;padding:15px 25px;border-radius:14px;min-width:115px}}
        .numero b{{font-size:30px;display:block}}.cards{{display:grid;grid-template-columns:
        repeat(auto-fit,minmax(280px,1fr));gap:18px}}
        .card{{background:#1e293b;border:1px solid #34445a;border-radius:15px;
        padding:18px}}.card img{{width:100%;border-radius:8px}}
        h2{{font-size:21px}}span{{font-size:12px;padding:6px;border-radius:8px;float:right}}
        .bom{{background:#166534}}.ruim{{background:#991b1b}}.neutro{{background:#92400e}}
        a{{color:#8dc6ff}}.nota{{color:#aebdd0;font-size:14px;line-height:1.6}}
        </style></head><body><h1>UR5e · Inspeção visual simulada</h1>
        <p>Registro gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}.</p>
        <div class="resumo"><div class="numero"><b>{len(self.registros)}</b>capturas</div>
        <div class="numero"><b>{aprovadas}</b>aprovadas</div>
        <div class="numero"><b>{reprovadas}</b>reprovadas</div>
        <div class="numero"><b>{inconclusivas}</b>inconclusivas</div></div>
        <div class="cards">{''.join(cards)}</div>
        <p class="nota">Demonstração didática de inspeção: OpenCV avalia a cor HSV e
        manchas escuras nos pixels fotografados. Para localizar a peça com precisão,
        usa-se uma máscara com o ID da geometria fornecido pelo MuJoCo (informação
        conhecida pelo simulador); portanto não é reconhecimento independente de
        objetos desconhecidos. A câmera é VIRTUAL e muda de posição para obter um
        enquadramento desobstruído; ela não está fisicamente presa ao punho.
        APROVADA significa apenas que essas regras visuais passaram. Os resultados
        não equivalem à certificação de qualidade industrial.</p>
        </body></html>'''
        (self.pasta / 'relatorio.html').write_text(pagina, encoding='utf-8')
        print(f'\n[RELATORIO] Abra no navegador: {self.pasta / "relatorio.html"}', flush=True)
        print(f'[RELATORIO] Planilha CSV: {self.pasta / "resultados.csv"}', flush=True)

    def fechar(self):
        self.renderer.close()


class UR5e:
    def __init__(self, arquivo):
        self.model = mujoco.MjModel.from_xml_path(str(arquivo))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)  # usado somente no planejamento
        m = self.model
        self.jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in NOMES]
        if any(j < 0 for j in self.jids):
            raise RuntimeError('Alguma junta do UR5e nao foi encontrada no XML.')
        self.addrs = np.array([m.jnt_qposadr[j] for j in self.jids], dtype=int)
        self.dofs = np.array([m.jnt_dofadr[j] for j in self.jids], dtype=int)
        self.aids = []
        for jid in self.jids:
            associados = [i for i in range(m.nu) if int(m.actuator_trnid[i, 0]) == jid]
            if len(associados) != 1:
                raise RuntimeError('Nao foi encontrado um unico atuador para uma junta.')
            self.aids.append(associados[0])
        self.aids = np.array(self.aids, dtype=int)

        self.low, self.high = [], []
        for jid, aid in zip(self.jids, self.aids):
            lo, hi = (-2 * np.pi, 2 * np.pi)
            if m.jnt_limited[jid]:
                lo, hi = m.jnt_range[jid]
            if m.actuator_ctrllimited[aid]:
                alo, ahi = m.actuator_ctrlrange[aid]
                lo, hi = max(lo, alo), min(hi, ahi)
            self.low.append(lo + 0.015)
            self.high.append(hi - 0.015)
        self.low = np.array(self.low)
        self.high = np.array(self.high)

        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, 'home')
        if key >= 0:
            mujoco.mj_resetDataKeyframe(m, self.data, key)
        else:
            mujoco.mj_resetData(m, self.data)
        self.home = np.clip(self.data.qpos[self.addrs].copy(), self.low, self.high)
        self.data.ctrl[self.aids] = self.home
        mujoco.mj_forward(m, self.data)

        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'attachment_site')
        if self.site < 0:
            raise RuntimeError('O modelo nao tem o site attachment_site.')

    def forward(self, q):
        """Cinematica direta calculada no estado auxiliar; nao mexe no viewer."""
        self.scratch.qpos[self.addrs] = q
        self.scratch.qvel[:] = 0
        mujoco.mj_forward(self.model, self.scratch)
        return self.scratch.site_xpos[self.site].copy()

    def livre(self, q):
        """Cheque de posicao: limites e contatos detectados pelo MuJoCo."""
        if np.any(q < self.low) or np.any(q > self.high):
            return False
        self.forward(q)
        return not any(self.scratch.contact[k].dist < 0.004
                       for k in range(self.scratch.ncon))

    def segmento_livre(self, a, b):
        # Verifica as configuracoes intermediarias (~3,5 graus em cada junta).
        n = max(2, int(np.ceil(np.max(np.abs(b - a)) / 0.06)))
        for t in np.linspace(0, 1, n + 1):
            if not self.livre(a + (b - a) * t):
                return False
        return True

    def buscar_inicio(self):
        if self.livre(self.home):
            return self.home.copy()
        print('A pose inicial do modelo tem contatos. Procurando pose inicial livre...')
        for sigma in (.25, .5, .9, 1.3):
            for _ in range(40):
                q = np.clip(self.home + RNG.normal(0, sigma, 6), self.low, self.high)
                if self.livre(q):
                    return q
        raise RuntimeError('Nao encontrei pose inicial sem colisao; revise a cena.')

    def buscar_poses(self, alvo, inicial, tentativas=28):
        """IK numerica por posicao com varios pontos iniciais."""
        from scipy.optimize import least_squares
        resultados = []
        m = self.model
        para = self.scratch
        lam = 0.003
        bases = [inicial, self.home]
        bases += [np.clip(inicial + RNG.normal(0, 0.85, 6), self.low, self.high)
                  for _ in range(tentativas - 2)]
        for seed in bases:
            seed = np.clip(seed, self.low + 0.001, self.high - 0.001)

            def residual(q):
                p = self.forward(q)
                return np.r_[p - alvo, lam * (q - seed)]

            def jacobiano(q):
                self.forward(q)
                jacp = np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, para, jacp, None, self.site)
                return np.vstack((jacp[:, self.dofs], lam * np.eye(6)))

            ajuste = least_squares(residual, seed, jac=jacobiano,
                                   bounds=(self.low, self.high), max_nfev=115)
            q = ajuste.x
            erro = float(np.linalg.norm(self.forward(q) - alvo))
            if erro <= ERRO_MAX and self.livre(q):
                if not any(np.linalg.norm(q - antigo[0]) < 0.20 for antigo in resultados):
                    resultados.append((q.copy(), erro))
            if len(resultados) >= 7:
                break
        resultados.sort(key=lambda item: (item[1] * 5 + np.linalg.norm(item[0] - inicial) * .02))
        return resultados

    def rrt(self, inicio, fim, max_iter=1400):
        """RRT-Connect simples no espaco das juntas: desvio caso a reta colida."""
        if self.segmento_livre(inicio, fim):
            return [inicio.copy(), fim.copy()]
        if not self.livre(inicio) or not self.livre(fim):
            return None
        A, B = [(inicio.copy(), -1)], [(fim.copy(), -1)]
        lado_a = 0  # 0: arvore A parte do inicio; 1: arvore A parte do fim

        def caminho(arvore, i):
            pontos = []
            while i >= 0:
                q, pai = arvore[i]
                pontos.append(q)
                i = pai
            return pontos[::-1]

        def estender(arvore, alvo):
            pontos = np.array([par[0] for par in arvore])
            i = int(np.argmin(np.linalg.norm(pontos - alvo, axis=1)))
            q = arvore[i][0]
            delta = alvo - q
            norma = np.linalg.norm(delta)
            proximo = alvo.copy() if norma <= .28 else q + delta * (.28 / norma)
            if not self.segmento_livre(q, proximo):
                return None, False
            arvore.append((proximo.copy(), i))
            return len(arvore) - 1, norma <= .28

        for it in range(max_iter):
            if it % 5 == 0:
                amostra = B[0][0]
            elif it % 9 == 0:
                amostra = RNG.uniform(self.low, self.high)
            else:
                t = RNG.uniform()
                amostra = np.clip(inicio * (1 - t) + fim * t +
                                  RNG.normal(0, 0.65, 6), self.low, self.high)
            ia, _ = estender(A, amostra)
            if ia is not None:
                objetivo = A[ia][0]
                ib = None
                conectado = False
                for _ in range(70):
                    ib, conectado = estender(B, objetivo)
                    if ib is None or conectado:
                        break
                if conectado:
                    if lado_a == 0:
                        p_inicio, p_fim = caminho(A, ia), caminho(B, ib)
                    else:
                        p_inicio, p_fim = caminho(B, ib), caminho(A, ia)
                    resposta = p_inicio + list(reversed(p_fim))[1:]
                    # Encurta a rota, mas so quando os segmentos sao seguros.
                    for _ in range(90):
                        if len(resposta) <= 2:
                            break
                        x, y = sorted(RNG.integers(0, len(resposta), size=2))
                        if y > x + 1 and self.segmento_livre(resposta[x], resposta[y]):
                            resposta = resposta[:x + 1] + resposta[y:]
                    return resposta
            A, B = B, A
            lado_a = 1 - lado_a
        return None

    def planejar(self, inicial):
        atual = inicial.copy()
        roteiros = []
        for cor in CORES:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f'alvo_{cor}')
            if sid < 0:
                raise RuntimeError(f'Nao foi encontrado alvo_{cor}.')
            self.forward(atual)
            alvo = self.scratch.site_xpos[sid].copy()
            print(f'\nProcurando pose para {cor.upper()}, alvo {np.round(alvo, 3)}...', flush=True)
            poses = self.buscar_poses(alvo, atual)
            if not poses:
                raise RuntimeError(f'Nao foi encontrada pose livre suficientemente proxima da peca {cor}.')
            # Procura uma pose e uma trajetoria segura, em vez de aceitar a primeira pose.
            escolhido = None
            for q, erro in poses:
                if self.segmento_livre(atual, q):
                    escolhido = ([atual.copy(), q.copy()], q, erro)
                    break
            if escolhido is None:
                for q, erro in poses[:5]:
                    rota = self.rrt(atual, q)
                    if rota is not None:
                        escolhido = (rota, q, erro)
                        break
            if escolhido is None:
                raise RuntimeError(f'A pose da peca {cor} foi encontrada, mas nao ha rota segura validada.')
            rota, q, erro = escolhido
            print(f'  Pose: {np.round(np.degrees(q), 1)} graus')
            print(f'  Erro previsto: {erro * 100:.2f} cm; segmentos: {len(rota)-1}')
            roteiros.append((cor, alvo, rota))
            atual = q.copy()
        return roteiros

    def executar(self, movimentos, inicial, rapido=False, visao=False):
        m, d = self.model, self.data
        d.qpos[self.addrs] = inicial
        d.qvel[:] = 0
        d.ctrl[self.aids] = inicial
        mujoco.mj_forward(m, d)
        sim_passos = 0
        inspetor = InspetorVisual(m, self.site, BASE / 'relatorio_inspecao') if visao else None

        with mujoco.viewer.launch_passive(m, d) as viewer:
            def passo():
                nonlocal sim_passos
                if not viewer.is_running():
                    raise KeyboardInterrupt('O visualizador foi fechado.')
                mujoco.mj_step(m, d)
                sim_passos += 1
                for k in range(d.ncon):
                    c = d.contact[k]
                    if c.dist < -0.0005:
                        def nome(g):
                            return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g)
                        raise RuntimeError(f'Contato fisico em {d.time:.2f}s: '
                                           f'{nome(c.geom1)} / {nome(c.geom2)}')
                viewer.sync()
                time.sleep(m.opt.timestep)

            def esperar(segundos):
                for _ in range(max(1, round(segundos / m.opt.timestep))):
                    passo()

            def mover(destino, titulo):
                origem = d.qpos[self.addrs].copy()
                amplitude = float(np.max(np.abs(destino - origem)))
                duracao = max(1.6, 3.6 * amplitude) * (0.75 if rapido else 1.0)
                passos = max(1, round(duracao / m.opt.timestep))
                print(titulo, flush=True)
                for k in range(passos):
                    t = (k + 1) / passos
                    s = 3 * t * t - 2 * t * t * t
                    d.ctrl[self.aids] = origem + (destino - origem) * s
                    passo()
                esperar(.45 if rapido else .85)

            try:
                if movimentos == 'juntas':
                    for i, graus in enumerate((40, -30, 35, 30, -25, 40)):
                        destino = inicial.copy()
                        destino[i] = np.clip(inicial[i] + np.radians(graus),
                                             self.low[i], self.high[i])
                        mover(destino, f'Junta {i+1}: {NOMES[i]}, {graus:+} graus')
                        mover(inicial, 'Retorno da junta')
                else:
                    for cor, alvo, rota in movimentos:
                        print(f'\n=== APROXIMACAO DA PECA {cor.upper()} ===')
                        for i, q in enumerate(rota[1:], 1):
                            mover(q, f'  Trecho {i}/{len(rota)-1}')
                        pos = d.site_xpos[self.site].copy()
                        erro = np.linalg.norm(pos - alvo) * 100
                        print(f'  Posicao real: {np.round(pos, 4)} m')
                        print(f'  Distancia ao alvo: {erro:.2f} cm')
                        if erro > ERRO_MAX * 100 + 1:
                            raise RuntimeError(f'Peca {cor}: erro acima da tolerancia apos movimento.')
                        print(f'  [OK] Posicionamento para inspecao da peca {cor}.')
                        esperar(.7 if rapido else 1.5)
                        if inspetor is not None:
                            inspetor.registrar(d, cor, erro)
                print('\nDEMONSTRACAO CONCLUIDA.')
                print('Inspecao visual didatica: cor + regra simples para manchas escuras.')
            except (KeyboardInterrupt, RuntimeError) as exc:
                print('\nEXECUCAO INTERROMPIDA:', exc)
            finally:
                if inspetor is not None:
                    try:
                        inspetor.salvar_relatorio()
                    finally:
                        inspetor.fechar()
                print('Feche a janela do MuJoCo para encerrar.')
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.04)


def main():
    parser = argparse.ArgumentParser(description='UR5e: juntas ou 3 pecas na prateleira')
    modos = parser.add_mutually_exclusive_group(required=True)
    modos.add_argument('--juntas', action='store_true')
    modos.add_argument('--inspecao', action='store_true')
    parser.add_argument('--rapido', action='store_true')
    parser.add_argument('--defeito-vermelha', action='store_true',
                        help='Adiciona mancha preta didatica ao cilindro vermelho')
    parser.add_argument('--sem-visao', action='store_true',
                        help='Executa so o movimento, sem camera/relatorio')
    parser.add_argument('--apenas-planejar', action='store_true',
                        help='Procura as 3 trajetorias sem abrir a janela 3D')
    args = parser.parse_args()
    if args.defeito_vermelha and not args.inspecao:
        parser.error('--defeito-vermelha so pode ser usado com --inspecao')

    if args.inspecao:
        criar_prateleira(defeito_vermelha=args.defeito_vermelha)
        caminho = SCENE
    else:
        caminho = ROBO / 'ur5e.xml'
    robo = UR5e(caminho)
    if args.juntas:
        robo.executar('juntas', robo.home, rapido=args.rapido)
        return
    inicio = robo.buscar_inicio()
    print('\nPlanejando as tres aproximacoes. Nao abra o viewer ate a validacao terminar.')
    movimentos = robo.planejar(inicio)
    print('\nAs trajetorias planejadas nao apresentam contatos na verificacao estatica.')
    print('Durante a execucao, qualquer colisao detectada interrompe o movimento.')
    if args.apenas_planejar:
        print('Planejamento encerrado. Execute --inspecao para visualizar.')
        return
    robo.executar(movimentos, inicio, rapido=args.rapido, visao=not args.sem_visao)


if __name__ == '__main__':
    main()
