# Diário de IA — Projeto 2 de Robótica (ECOM062)

**Projeto:** UR5e no MuJoCo — cinemática e controle de velocidade  
**Período:** 26 a 30 de novembro de 2026  
**Ferramenta:** ChatGPT (versão específica do modelo durante os episódios não registrada).

O assistente foi utilizado para implementar os scripts em Python, sugerir testes e interpretar resultados. O aluno executou os programas no ambiente local, apresentou as saídas do terminal e as figuras, solicitou ajustes e repetiu os testes. Os resultados abaixo provêm dessas execuções; não são resultados previstos pela IA. As alterações de código foram propostas pelo assistente e aplicadas/testadas pelo aluno. O relato é uma reconstrução das interações, não uma transcrição integral.

## Validação inicial — 26 e 27/11/2026

A IA propôs cinemática direta por Produto de Exponenciais (PoE), cinemática inversa numérica por mínimos quadrados amortecidos (DLS) e Jacobiana geométrica. O aluno verificou:

- Cinemática direta: 18/18 configurações; erro máximo de posição impresso como 0,000000 mm e de orientação de 0,000003°.
- Cinemática inversa: 100/100 poses; erro máximo de posição de 0,096946 mm e de orientação de 0,043297°; média de 59,21 iterações, incluindo reinícios; oito soluções para uma pose e rejeição do alvo inalcançável (2, 2, 2) m.
- Jacobiana: 21/21 configurações aprovadas; maior discrepância numérica apresentada de 3,154 × 10⁻¹⁰.

A demonstração das oito soluções foi executada em 30/11. O aluno observou que a ponta permanecia praticamente parada. Esses testes validam a geometria, não garantem trajetórias sem colisão. Não houve erro confirmado nessas implementações iniciais; portanto, não são contabilizadas como intervenções.

## Intervenção 1 — Comparação pouco expressiva entre PINV e DLS (27/11)

**Objetivo:** demonstrar o efeito de uma singularidade sobre o controle de velocidade, comparando a pseudoinversa pura (PINV) com DLS.

**Pedido à IA:** implementar os três cenários exigidos pelo roteiro, incluindo passagem perto de singularidade; posteriormente, corrigir a comparação após a análise dos gráficos e do terminal.

**O que veio:** a primeira versão de `controle_velocidade_ab2.py` gerava uma referência cartesiana a partir de uma família de configurações que atravessava J5 = 0°. O controlador recebia pose e velocidade cartesianas.

**Estava correto?** Parcialmente. A passagem realmente se aproximava da singularidade, mas o movimento solicitado pouco excitava a direção de baixa mobilidade. Assim, os dois métodos apresentaram picos de velocidade praticamente iguais, o que enfraquecia a demonstração solicitada.

**Verificação e participação do aluno:** executei o cenário, enviei o gráfico e, a pedido do assistente, os valores completos do terminal. Solicitei prosseguir com a correção e executei novamente o cenário modificado, enviando os dois gráficos e os novos resultados. A identificação técnica da direção fraca e o código da alteração foram propostos pela IA.

**Correção e motivo:** a SVD da Jacobiana ponderada foi usada para obter o último vetor singular direito (`Vt[-1]`), isto é, a direção articular de menor efeito no espaço da tarefa ponderado. A referência passou a incluir uma excursão de 12° (normalizada pela maior componente articular) perto de J5 = 2°, entre 4,00 e 4,65 s, antes de cruzar J5 = 0°. A trajetória cartesiana foi gerada a partir dessa família alcançável; os comandos do controlador continuaram sendo velocidades articulares calculadas em malha fechada. Também foi incluído um gráfico detalhado. Não se alteraram os controladores dos cenários 1 e 3.

| Indicador | PINV antes | DLS antes | PINV depois | DLS depois |
|---|---:|---:|---:|---:|
| Pico bruto (°/s) | 5,162 | 5,145 | 324,991 | 7,205 |
| Pico medido (°/s) | 5,161 | 5,145 | 133,645 | 7,205 |
| Erro máximo de posição (mm) | 0,0117 | 0,0574 | 1,6105 | 0,7102 |
| Saturações | 0 | 0 | 1 | 0 |
| Menor valor singular | 2,006e-4 | 1,183e-5 | 3,545e-5 | 1,128e-4 |

**Resultado:** no cenário corrigido, com λ = 0,04 no DLS, ambos os métodos concluíram a tarefa; o amortecimento limitou a amplificação das velocidades na região singular. O pico bruto da PINV ultrapassou o limite adotado de 180°/s, mas o comando foi saturado; o pico medido ficou em 133,65°/s. O DLS também apresentou maior erro máximo de orientação (0,319420° contra 0,175667° da PINV), evidenciando um compromisso entre precisão e regularização. A comparação antes/depois envolve referências diferentes; a comparação justa entre controladores é dentro de cada versão, usando a mesma referência.

**Evidências:** [gráfico antes](evidencias_ia/01_singularidade/antes_paineis.png), [painéis depois](evidencias_ia/01_singularidade/depois_paineis.png), [comparação detalhada depois](evidencias_ia/01_singularidade/depois_comparacao.png), [diff do controlador](evidencias_ia/01_singularidade/controle.diff), [diff dos gráficos](evidencias_ia/01_singularidade/graficos.diff) e [resultados de terminal](evidencias_ia/01_singularidade/resultados.txt).

## Intervenção 2 — Classificação dos elipsoides (27 a 30/11)

**Objetivo:** gerar três elipsoides de velocidade linear com configurações representativas de diferentes graus de mobilidade.

**Pedido à IA:** analisar os gráficos de manipulabilidade produzidos pelos testes e corrigir a classificação dos elipsoides.

**O que veio:** `analisar_manipulabilidade_ab2.py` ordenava amostras pela menor singularidade linear, mas escolhia o último caso em um subconjunto próximo de singularidades de pose, rotulando-o como próximo de singularidade de pose. Isso misturava critérios.

**Estava correto?** Parcialmente. Os elipsoides eram calculados a partir de Jv (parte linear da Jacobiana), mas o título e o conjunto de seleção do último caso não seguiam um único critério. Por exemplo, o σ mínimo de pose do caso intermediário era menor que o do caso denominado próximo de singularidade de pose.

**Verificação e participação do aluno:** executei a análise original e enviei o mapa e os elipsoides. Após a indicação da inconsistência pela IA, apliquei a versão corrigida, executei a análise e compartilhei as figuras e a saída do terminal. A correção do critério de seleção foi proposta pela IA.

**Correção e motivo:** reunir as amostras aleatórias e as candidatas próximas de singularidade em um único conjunto, ordenar todas por σ mínimo de Jv, selecionar maior, mediana amostral e menor; usar a mesma escala nos três eixos. O valor singular da Jacobiana de pose completa e seu número de condição são apresentados separadamente.

| Caso | σ mínimo linear antes | σ mínimo de pose antes | σ mínimo linear depois | σ mínimo de pose depois |
|---|---:|---:|---:|---:|
| Maior | 0,319 | 0,225 | 0,319119 | 0,225049 |
| Intermediário | 0,152 | 8,57e-5 | 0,147682 | 0,0297776 |
| Menor | 0,0165 | 0,000291 | 0,000774449 | 3,57165e-6 |

**Resultado:** os gráficos passaram a usar um critério consistente com o elipsoide linear, e o último caso ficou quase degenerado em uma direção. Os extremos são amostrados, não ótimos globais garantidos. A perda de mobilidade linear não é equivalente à perda de posto da Jacobiana de pose completa; o condicionamento de pose sem escala depende das unidades adotadas.

**Evidências:** [elipsoides antes](evidencias_ia/02_elipsoides/antes.png), [elipsoides depois](evidencias_ia/02_elipsoides/depois.png), [diff](evidencias_ia/02_elipsoides/analise.diff) e [resultados](evidencias_ia/02_elipsoides/resultados.txt).

## Intervenção 3 — Escalas das trajetórias e ausência de gráfico de orientação (30/11)

**Objetivo:** produzir figuras fiéis às medições e adequadas à comparação entre trajetória desejada e realizada.

**Pedido à IA:** ajustar os gráficos finais após a revisão das trajetórias dos três cenários.

**O que veio:** a versão original de `graficos_ab2.py` utilizava limites automáticos independentes nos eixos 3D, apesar de todos estarem em metros. Os painéis temporais também não mostravam o erro angular, embora ele estivesse registrado no CSV.

**Estava correto?** Parcialmente. Os dados registrados não foram identificados como incorretos, mas a visualização exagerava desvios transversais pequenos. No cenário 1, o deslocamento em X era da ordem de 0,1 m, enquanto as variações em Y e Z eram inferiores a 0,001 m. O gráfico transmitia uma impressão enganosa de grandes oscilações.

**Verificação e participação do aluno:** enviei as três trajetórias e solicitei os ajustes. Uma resposta intermediária do assistente gerou imagens ilustrativas em vez de corrigir os scripts, o que não atendia à exigência de gráficos reproduzíveis a partir de dados medidos. O assistente reconheceu o problema e entregou os scripts corrigidos. Executei os comandos de regeneração e enviei a saída do terminal. Ainda falta conferir visualmente os PNGs finais e anexá-los à evidência deste episódio.

**Correção e motivo:** calcular o maior intervalo espacial considerando os pontos desejados e medidos de todos os métodos do cenário, aplicar o mesmo intervalo nos três eixos, usar caixa cúbica e projeção ortográfica. Acrescentar um painel do erro de orientação (conversão de radianos para graus), mantendo o eixo temporal compartilhado. Ajustar também a legenda do mapa de w para indicar J5 = 0° ou ±180° e reservar espaço para os títulos dos elipsoides. A correção não altera os valores medidos nem o controlador.

| Cenário / método | Erro máximo de orientação (°) |
|---|---:|
| 1 / DLS | 0,032737 |
| 2 / PINV | 0,175667 |
| 2 / DLS | 0,319420 |
| 3 / DLS | 0,108634 |

**Resultado:** a execução dos scripts de gráficos foi confirmada pelo terminal; os novos valores de orientação foram obtidos a partir dos CSVs existentes, sem repetir os movimentos físicos. A validação visual das figuras finais permanece pendente. Imagens redesenhadas por IA não são evidência de simulação e não foram incluídas neste pacote.

**Evidências:** [trajetória 1 antes](evidencias_ia/03_graficos/antes_cenario1.png), [trajetória 2 antes](evidencias_ia/03_graficos/antes_cenario2.png), [trajetória 3 antes](evidencias_ia/03_graficos/antes_cenario3.png), [mapa antes](evidencias_ia/03_graficos/antes_mapa.png), [diff dos gráficos](evidencias_ia/03_graficos/graficos.diff), [diff da análise](evidencias_ia/03_graficos/analise.diff), [saída de terminal](evidencias_ia/03_graficos/resultados.txt).

## Considerações sobre o uso crítico

O assistente não executou a física das versões geradas no ambiente do aluno. A verificação dependeu das execuções locais, dos CSVs e da observação das figuras e movimentos. Os episódios mostram que executar um código sem erros não é suficiente: é necessário verificar se ele demonstra o fenômeno exigido, usa métricas coerentes e apresenta dados sem distorção visual. A singularidade do ombro foi confirmada numericamente pela perda de posto, mas sua classificação geométrica ainda não foi estabelecida de forma conclusiva.

