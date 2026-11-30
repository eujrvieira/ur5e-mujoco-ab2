# Cena da simulação

`criar_cenario.py` gera `mujoco_menagerie/universal_robots_ur5e/scene_prateleira_ab2.xml` a partir do `scene.xml` oficial, mantendo caminhos relativos de malhas. `prateleira_objetos.xml` registra os objetos próprios da cena, extraídos do mesmo gerador; é um fragmento, não o modelo completo do robô. Execute `python -m simulacao.criar_cenario` na raiz. Os cenários 1 e 2 usam `ur5e.xml`; o cenário 3 gera e usa a cena da prateleira. O modelo e as malhas oficiais não são redistribuídos neste pacote.
