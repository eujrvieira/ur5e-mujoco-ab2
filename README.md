# UR5e — Cinemática e controle de velocidade

**ECOM062 — Robótica | Instituto de Computação, UFAL | 2026.2 | Projeto 2 (AB2)**

O projeto expande a célula de inspeção industrial da AB1: um UR5e articulado de seis juntas revolutas visita três peças (azul, vermelha e verde) em uma prateleira. Nesta etapa a movimentação é comandada por **velocidade articular**, a partir de referências cartesianas em malha fechada. A inspeção da AB2 consiste no posicionamento e na varredura com paradas; a câmera e a análise visual da AB1 não fazem parte do controlador da AB2.

## 1. Estrutura

```text
Robotica-UR5e-Projeto2/
├── cinematica/       # FK PoE, IK DLS, Jacobiana, manipulabilidade
├── testes/           # Validação da FK, IK, Jacobiana e análise singular
├── cenarios/         # 3 cenários, controlador compartilhado e gráficos
├── simulacao/        # Gerador MJCF e fragmento dos objetos da prateleira
├── figuras/          # CSV, PNG e JSON dos experimentos
├── evidencias_ia/    # Evidências históricas e diffs
├── ab1/              # Inspeção visual anterior (opcional)
├── IA.md             # Diário de IA
├── testar_tudo.py    # Execução em lote
├── requirements.txt
└── README.md
```

## 2. Instalação

Ambiente utilizado nos testes: Windows, Python 3.11 e MuJoCo 3.15.0. É necessário o modelo oficial `universal_robots_ur5e` do MuJoCo Menagerie, incluindo `ur5e.xml`, `scene.xml` e `assets/`.

### Instalação limpa (PowerShell, na raiz deste projeto)

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
git clone https://github.com/google-deepmind/mujoco_menagerie.git
& $py -m simulacao.criar_cenario
```

Se o modelo já existir, não faça outro clone. Preferencialmente use a mesma revisão do Menagerie utilizada nos experimentos, pois mudanças na geometria ou nos atuadores podem mudar os resultados. A revisão exata não foi registrada nos logs compartilhados; se o checkout original tiver Git, registre `git -C mujoco_menagerie rev-parse HEAD` no relatório ou README.

### Reaproveitar o ambiente e os resultados do projeto anterior

Extraia a nova pasta ao lado de `Robotica-UR5e`, abra o terminal dentro de `Robotica-UR5e-Projeto2` e execute:

```powershell
$origem = '..\Robotica-UR5e'
Copy-Item "$origem\mujoco_menagerie" -Destination . -Recurse
Copy-Item "$origem\figuras\*" -Destination .\figuras -Recurse
$py = "$origem\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m simulacao.criar_cenario
```

Faça a cópia do modelo uma única vez, se ele ainda não estiver na nova pasta. Não mova a `.venv` antiga. Se abrir outro terminal, defina `$py` novamente. A pasta de figuras original permanece intacta. Reexecutar testes na pasta nova pode sobrescrever os arquivos copiados; guarde uma cópia dos resultados antes de novos experimentos.

## 3. Execução dos testes

Execute a partir da raiz. Os nomes dos módulos estão por extenso para facilitar a identificação.

| Parte | Teste | Comando PowerShell |
|---|---|---|
| A | Cinemática direta | `& $py -m testes.validar_cinematica_direta` |
| B | Cinemática inversa | `& $py -m testes.validar_cinematica_inversa` |
| C | Validação da Jacobiana | `& $py -m testes.validar_jacobiana` |
| C | Singularidades e manipulabilidade | `& $py -m testes.analisar_manipulabilidade` |
| D | Cenário 1 — reta cartesiana | `& $py -m cenarios.movimento_retilineo` |
| D | Cenário 2 — singularidade, PINV × DLS | `& $py -m cenarios.proximo_singularidade` |
| D | Cenário 3 — inspeção industrial | `& $py -m cenarios.inspecao_industrial` |

Demonstrações visuais:

```powershell
& $py -m testes.validar_cinematica_inversa --mostrar-solucoes
& $py -m testes.analisar_manipulabilidade --mostrar
& $py -m cenarios.movimento_retilineo --mostrar
& $py -m cenarios.proximo_singularidade --mostrar
& $py -m cenarios.inspecao_industrial --mostrar
```

No cenário 2, PINV e DLS são executados em sequência. As visualizações da IK e das singularidades mostram configurações estáticas: não demonstram trajetórias físicas livres de colisão. Os gráficos dos cenários são salvos ao final; para o vídeo, abra os gráficos já gerados ao lado do simulador durante uma nova execução.

Execução completa, sem janelas:

```powershell
& $py testar_tudo.py
```

O código de saída do lote não substitui a inspeção das métricas e dos estados `CONCLUIDO` / `INTERROMPIDO` nos resumos JSON. A análise da IK deve verificar também a taxa de sucesso, as falhas e a rejeição de poses inalcançáveis.

Regeneração de gráficos a partir dos CSVs, sem repetir a física:

```powershell
& $py -m cenarios.graficos --cenario 1
& $py -m cenarios.graficos --cenario 2
& $py -m cenarios.graficos --cenario 3
```

## 4. Fundamentação matemática

- **A — Cinemática direta:** produto de exponenciais (PoE), usando a geometria estática do MJCF. `CinematicaUR5e.fkine(q)` calcula a transformação homogênea 4×4 no referencial global. A configuração de referência utiliza `qpos0`, e a matriz de referência M inclui o `attachment_site`. A validação compara o cálculo com `mj_forward`, em 18 configurações (home, 12 limites, cinco aleatórias). Erro de posição: norma euclidiana; erro angular: ângulo da rotação relativa. Os limites da validação geométrica são os do MJCF.
- **B — Cinemática inversa:** mínimos quadrados amortecidos (DLS) iterativos, posição e orientação no referencial global. A busca utiliza múltiplas sementes; o teste usa 100 poses geradas pela FK, sem fornecer ao algoritmo a configuração sorteada como semente. O código limita iterações ao intervalo articular, retorna `None` se não convergir e distingue configurações que não são apenas equivalentes por voltas de 2π. Quando solicitadas todas as soluções, ordena pela distância angular periódica ao home; a busca comum termina na primeira solução válida. Isso não garante mínimo global nem ausência de colisões.
- **C — Jacobiana:** J geométrica 6×6 global, ordem [velocidade linear; velocidade angular]. Cada coluna revoluta utiliza o produto vetorial entre eixo e vetor até o efetuador e a direção do eixo. Validação independente por diferenças finitas centrais de FK e `mj_jacSite` (tolerância absoluta 1e-5 por elemento).
- **C — Singularidades:** SVD da Jacobiana. A perda de posto indica perda de uma direção de twist independente; o último vetor singular esquerdo identifica a combinação inacessível. Cotovelo J3=0: configuração de fronteira de alcance do braço; punho J5=0: singularidade interna por alinhamento. O candidato do ombro tem posto 5, mas sua classificação geométrica permanece não estabelecida. O mapa J3 × J5 fixa as demais juntas; não representa todo o workspace nem regiões livres de colisão.
- **C — Manipulabilidade:** w = produto dos valores singulares = √det(JJᵀ); κ = σmax/σmin. A Jacobiana completa não escalada mistura metros e radianos; seu condicionamento depende das unidades. Os elipsoides são da parte linear Jv, com ||q̇||₂ ≤ 1 rad/s, escolhidos pelo maior, mediano e menor σ mínimo linear amostrados, não por extremos globais garantidos.
- **D — Controle:** resolved-rate com realimentação da pose, q̇ = J†(ẋd + Ke). Ganho K=4 s⁻¹; ponderação do erro de orientação com comprimento característico L=0,30 m; DLS com λ=0,04 fixo na Jacobiana ponderada. PINV usa corte numérico 1e-10 e a mesma ponderação, referência e limites no cenário 2. Os atuadores são convertidos em memória em servos de velocidade f=35(ctrl−q̇), com limites originais de torque e compensação simulada das forças de viés. Durante os movimentos, a posição articular não é imposta diretamente; `qpos` é atribuído apenas na inicialização. O comando em rad/s é escalonado uniformemente para respeitar a velocidade máxima e a margem de frenagem perto dos limites. A interseção adotada entre modelo e especificação conservadora do manual UR5e SW10.10 é ±360°, exceto J3 ±160°, e 180°/s. A/B usam os limites geométricos do modelo, incluindo J3 ±179,995°. O programa monitora limites medidos e penetração de contato (limiar de 0,5 mm); isso não certifica segurança industrial.
- **Dados experimentais:** `qpos`, `qvel`, `site_xpos`, `site_xmat` e `mj_objectVelocity` vêm do simulador; a manipulabilidade é calculada com as posições articulares medidas. Os gráficos compartilham tempo e incluem posição e velocidade articulares, referência e medida do efetuador, erros de posição e orientação, w e σ mínimo. As trajetórias 3D têm escala métrica igual nos três eixos.

## 5. Cenários e resultados registrados

Os números abaixo foram reportados pelo aluno nos testes do pacote anterior à reorganização. Os algoritmos foram preservados; a execução completa da estrutura reorganizada ainda deve ser verificada no ambiente local.

| Validação | Resultado |
|---|---|
| Cinemática direta | 18/18; erro máximo de posição 0,000000 mm (arredondado); orientação 0,000003° |
| Cinemática inversa | 100/100; erro máximo 0,096946 mm e 0,043297°; média 59,21 iterações incluindo reinícios |
| Múltiplas soluções | 8 configurações para uma pose; demonstração estática realizada |
| Pose inalcançável | (2,2,2 m) rejeitada por ausência de solução convergente |
| Jacobiana | 21/21; maior diferença por elemento reportada 3,154×10⁻¹⁰ |
| Singularidades | Três candidatos confirmados por posto 5; classificação do ombro ainda em aberto |

| Cenário / método | Erro máx. posição (mm) | Erro máx. orientação (°) | Pico medido (°/s) | σ mínimo | Saturações |
|---|---:|---:|---:|---:|---:|
| 1 / DLS | 0,386522 | 0,032737 | 4,63 | 0,2083 | 0 |
| 2 / PINV | 1,610492 | 0,175667 | 133,65 | 3,545e-5 | 1 |
| 2 / DLS | 0,710249 | 0,319420 | 7,20 | 1,128e-4 | 0 |
| 3 / DLS | ≈ 1,55 (leitura gráfica) | 0,108634 | 12,85 | 0,08688 | consultar JSON |

**Cenário 1:** reta de 10 cm, perfil trapezoidal (0,025 m/s no trecho constante), referência de orientação constante. O baixo erro e σ mínimo distante de zero indicam rastreamento em região não singular.

**Cenário 2:** aproximação do alinhamento J5=0, excursão de 12° na direção articular fraca obtida pela SVD da Jacobiana ponderada, seguida de passagem pela singularidade. A referência cartesiana e o twist são gerados offline pela família alcançável; o controlador não recebe as juntas dessa família. O pico bruto da PINV foi 324,99°/s, reduzido por saturação, contra 7,21°/s no DLS. O amortecimento diminuiu a amplificação de velocidade e, neste experimento, o erro de posição, ao custo de maior erro de orientação. Isso não implica que DLS sempre terá menor erro de posição.

**Cenário 3:** varredura azul → vermelha → verde, com paradas e orientação fixa escolhida por viabilidade. O controle de velocidade permite especificar o perfil de deslocamento da ferramenta e medir seu rastreamento. A execução visual foi confirmada pelo aluno; não é uma análise visual de defeitos nem uma validação de segurança em robô físico.

## 6. Arquivos de saída

Todos em `figuras/`: `validacao_fk.csv`, `validacao_ik.csv`, `solucoes_ik.csv`, `validacao_jacobiana.csv`, `singularidades.csv`, `mapa_w.csv/png`, `elipsoides.csv/png`, `cenarioN_METODO.csv`, `cenarioN_METODO_resumo.json`, `cenarioN_paineis.png`, `cenarioN_trajetoria.png` e `cenario2_comparacao_detalhada.png`.

A entrega deve incluir os CSVs e PNGs reais, não imagens recriadas por IA. Os arquivos finais devem ser copiados do projeto anterior ou gerados novamente. O gráfico de trajetória em XYZ complementa os painéis; não é uma sobreposição no mapa de w (que está em coordenadas articulares J3/J5). Caso seja feita essa sobreposição, deve ser interpretada apenas como projeção em um corte com outras juntas fixas.

## 7. Uso de IA e referências

O ChatGPT auxiliou a implementação, a depuração e a análise. O aluno executou os testes e forneceu as evidências. O [diário de IA](IA.md) contém os episódios, resultados e diffs. A revisão pessoal e as evidências finais do terceiro episódio devem ser completadas pelo aluno. A organização em módulos foi verificada por comparação estrutural das rotinas e validação de sintaxe; não foi realizada uma nova execução física nesta etapa.

- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) — modelo UR5e.
- [Documentação MuJoCo](https://mujoco.readthedocs.io/).
- [Universal Robots — ficha técnica UR5e, SW10.10](https://www.universal-robots.com/manuals/EN/HTML/SW10_10/Content/prod-usr-man/complianceUR5e/H_g5_sections/appendix_g5/tech_spec_sheet.htm).
- [Material da disciplina — cinemática diferencial](https://github.com/glauberrleite/curso-robotica/tree/main/06-cinematica-diferencial).
- Lynch e Park, *Modern Robotics*, caps. 4–6; Siciliano et al., *Robotics: Modelling, Planning and Control*, caps. 2–3.

## 8. Antes da entrega

- Conferir a execução após reorganização e a revisão do modelo oficial.
- Incluir figuras e CSVs finais; conferir o JSON do cenário 3 e a aparência das trajetórias regeneradas.
- Completar a análise geométrica do candidato de ombro ou explicitar sua limitação; o mapa não cobre necessariamente essa singularidade.
- Revisar IA.md com a própria interpretação e incluir as figuras corrigidas do terceiro episódio.
- Acrescentar o relatório curto (até quatro páginas) ou seção de relatório definitiva neste README; inserir o link do vídeo de até cinco minutos.
- Publicar o repositório e confirmar acesso aos materiais antes do envio no Classroom.
