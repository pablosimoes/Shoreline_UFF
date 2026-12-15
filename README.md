# costa_br

[![testes](https://github.com/pablosimoes/Shoreline_UFF/actions/workflows/testes.yml/badge.svg)](https://github.com/pablosimoes/Shoreline_UFF/actions/workflows/testes.yml)
[![licença: Apache 2.0](https://img.shields.io/badge/licen%C3%A7a-Apache%202.0-blue.svg)](LICENSE)

Linha de costa por satélite a partir de catálogos STAC abertos, sem Google
Earth Engine e sem planilha de marés.

Porte do fluxo original em GEE (LAGEF/UFF) para um ambiente aberto, com
quatro mudanças de método que o GEE dificultava: Otsu sobre o histograma
completo, contorno sub-pixel, maré prevista no instante exato da aquisição e
— a partir da versão 0.2.0 — separação água/continente por agrupamento com
rotulagem, no lugar do limiar de duas classes.

**Definição adotada:** a linha de costa é o contato da **massa d'água** com
algo sólido — continente, vegetação, areia ou rocha. Lama, banco saturado,
água turva e sedimento em suspensão pertencem à massa d'água, porque não são
continente. Essa escolha governa todo o método.

---

## Instalação

```bash
git clone https://github.com/pablosimoes/Shoreline_UFF
cd Shoreline_UFF
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[full]"
```

No PowerShell, os colchetes precisam de aspas: `pip install -e ".[full]"`.

Instalação mínima, só o pipeline: `pip install -e .`. Os extras são
`tides` (pyTMD e h5py), `mpc` (assinatura do Planetary Computer), `kmeans`
(scikit-learn), `notebook` (matplotlib, ipywidgets, ipyleaflet) e `dev`.
O método padrão de classificação **não** precisa do scikit-learn.

Os arquivos do modelo de maré são baixados uma vez, à parte. Para o FES2022,
registro gratuito no AVISO; para o EOT20, download direto do DGFI-TUM. A
estrutura esperada é a do pyTMD:

```
tide_models/
  EOT20/ocean_tides/*.nc
  fes2022b/ocean_tide_20241025/*.nc
```

Aponte a pasta `tide_models` (a pai, não a do modelo). O código a procura
sozinho subindo a partir do diretório atual; para fixar, use a variável de
ambiente `COSTA_BR_TIDE_DIR`. Sem os arquivos, use o motor de constantes
locais.

## Uso

### Em notebook, com interface

```python
from costa_br import interativo
painel = interativo.painel()
```

Desenhe o retângulo no mapa, ajuste as abas (área e período, maré,
classificação, saídas) e clique em **Rodar**. Em **Saídas**, `tudo` mostra
uma figura por etapa; `mapa` mostra só o resultado; `progresso` só texto.
O painel de salvamento aparece sozinho ao final.

### Em script

```python
from costa_br import interativo

r = interativo.rodar(
    bbox=(-43.20, -22.95, -43.10, -22.87),
    ano_inicial=2013, ano_final=2015,
    nome="guanabara", saidas="progresso",
)
print(r.resumo)
print("anos não confiáveis:", r.anos_nao_confiaveis)
```

### Na linha de comando

```bash
python -m costa_br.cli exemplo > guanabara.json     # configuração de partida
python -m costa_br.cli mares  --config guanabara.json   # só catálogo e maré
python -m costa_br.cli rodar  --config guanabara.json   # até as linhas
python -m costa_br.cli taxas  --config guanabara.json --baseline base.gpkg --flip
```

Rode `mares` primeiro, sempre. Ele lista quantas cenas existem por ano, qual
janela de maré foi escolhida e se há viés de amostragem — em segundos, sem
baixar um único pixel.

## De onde vêm os dados

**`backend: "inpe"`** — `https://data.inpe.br/bdc/stac/v1/`, coleção
`landsat-2`. Arquivo brasileiro do Landsat Collection 2 Level-2: Landsat 4 e
5 (TM), 7 (ETM+), 8 e 9 (OLI/TIRS), cenas individuais WRS-2, COGs públicos,
sem token. Verificado: busca em 1995 na Baía de Guanabara devolve cenas
`LT05_L2SP_217076_...`; em 2020, `LC08_L2SP_217076_...`.

**Armadilha do backend INPE, já tratada no código:** os itens publicam
`datetime` como **meia-noite** (`2020-12-27T00:00:00Z`), e não publicam
`platform` nem `landsat:wrs_path`/`row`. Calcular maré à meia-noite em vez de
12h51 erra por meio ciclo de maré. `catalog.py` resolve: plataforma e
path/row saem do identificador do produto, e o instante real vem do asset
`mtl.json` (`SCENE_CENTER_TIME`), com cache em disco. Se o MTL falhar, cai
numa estimativa pela órbita (nó descendente + longitude), boa a poucos
minutos — e a cena é marcada com `time_source="estimated"` no relatório.

**`backend: "mpc"`** — Microsoft Planetary Computer, coleção `landsat-c2-l2`.
Publica o `datetime` completo e a extensão `landsat`. Gratuito, sem conta,
mas os assets precisam de assinatura (pacote `planetary-computer`).

**Não use os cubos de 16 dias** (`LANDSAT-16D-1`, `S2-16D-2`). São composições
temporais: não existe "a maré daquela imagem".

## Maré

Três motores, mesma interface:

| Motor | Quando usar |
|---|---|
| `PyTMDEngine` | Modelo global (FES2022, EOT20). Automatizável para toda a costa. |
| `HarmonicEngine` | Constantes locais (FEMAR, CHM/DHN, RMPG/IBGE). Melhor em ambiente semifechado. |
| `TableEngine` | Série tabulada. Reproduz o comportamento antigo, serve de referência. |

### O datum é a pegadinha que mais custa

As tábuas brasileiras dão altura sobre o **Nível de Redução**. Os modelos
globais dão altura sobre o **nível médio do mar**. A diferença é o `z0` da
estação. A janela de 0,51 a 0,96 m do código original, com `z0 = 0,65 m`,
corresponde a **−0,14 a 0,31 m** sobre o NMM. Reaproveitar os números sem
converter desloca sistematicamente todas as linhas de costa — e o resultado
parece bom, porque o erro é constante.

Use `tide_window_nr` na configuração e o código converte, exigindo um `z0`
declarado. Preencha `data/estacoes_MODELO.json` com dados reais da sua
estação; o arquivo vem com zeros de propósito.

## Para a costa brasileira inteira

Uma janela absoluta de maré não generaliza: a amplitude vai de cerca de meio
metro no Rio e em Santa Catarina a mais de seis metros no Maranhão e no Amapá.
A janela de 0,51 a 0,96 m não seleciona nada em São Luís.

A solução implementada em `composite.py`, na linha do DEA Coastlines:
janela **relativa**, calculada por sítio como o percentil central da faixa de
maré efetivamente amostrada pelo satélite, centrada no nível médio. Sem
constante mágica, e o mesmo arquivo de configuração roda em qualquer trecho.

A fração central é escolhida pelo **regime de maré** do sítio, classificado
automaticamente (Davies): 1,00 em micromaré, 0,50 em mesomaré, 0,25 em
macromaré. Em micromaré a maré inteira desloca a linha cerca de um pixel, e
filtrar custaria metade da amostra para ganhar menos de um pixel — enquanto
a amostra é o que combate o erro de limiar, que ali domina.

`composite.tide_statistics` relata o **viés de amostragem maré-órbita**: o
Landsat revisita a cada 16 dias, que é quase múltiplo de vários ciclos de
maré, então em alguns sítios o satélite enxerga preferencialmente uma fase.
Nenhum filtro de nuvem revela isso, e o produto final sai deslocado.

## Separação continente / massa d'água

> Mudança de comportamento na 0.2.0. Para o resultado idêntico ao da 0.1.0,
> informe `threshold_method="otsu"` explicitamente.

### O problema

Em estuário com sedimento em suspensão, o histograma do MNDWI tem **três**
modas — continente, água turva, água limpa — e o corte de maior variância
nem sempre é o contato com o continente. Quando o continente ocupa menos de
cerca de um quarto da área válida, o Otsu de duas classes **salta para
dentro do corpo d'água**:

| continente na área válida | Otsu 2 classes | onde caiu | multi-Otsu, corte inferior |
|---|---|---|---|
| 30% | −0,003 | contato | −0,133 |
| 20% | +0,140 | **dentro da água** | −0,129 |
| 12% | +0,216 | **dentro da água** | −0,128 |
| 8%  | +0,244 | **dentro da água** | −0,121 |
| 5%  | +0,256 | **dentro da água** | −0,111 |

Cena sintética, modas em −0,35 (mangue), +0,10 (água turva) e +0,48 (água
limpa), desvio 0,09. O algoritmo não erra: ele resolve corretamente a
pergunta errada.

**A consequência prática é pior que o erro.** A fração de continente na área
válida não é constante entre anos, mesmo com o mesmo retângulo — máscara de
nuvem, maré e número de cenas na mediana a alteram. Basta cruzar aquele
limite para a linha saltar centenas de metros sem que nada tenha mudado no
terreno, e o artefato é indistinguível de erosão no produto final.

### A resposta

`waterline.classificar` separa duas decisões que o Otsu de duas classes
funde: **onde estão as classes** e **quais delas são massa d'água**.

O agrupamento é por multi-Otsu sobre o MNDWI (padrão) ou por k-médias sobre
vários índices. Em uma dimensão os dois otimizam o mesmo critério e diferem
abaixo do ruído (~0,005 em MNDWI, medido): com um atributo só, prefira o
multi-Otsu, que é determinístico e mais rápido.

A rotulagem ordena os agrupamentos pelo centroide em MNDWI e corta no
**maior vão** que seja fisicamente plausível:

- o corte tem de atravessar o pivô do índice (−0,05): todo agrupamento do
  lado continente abaixo, todo do lado água acima;
- com NDVI disponível, agrupamento com NDVI acima de 0,25 é forçado ao lado
  continente, qualquer que seja o MNDWI — resolve mangue denso em maré alta.

O critério de maior vão, e não o corte mais baixo, é necessário porque o
continente pode ter mais de uma assinatura: com mangue (−0,35), areia seca
(−0,15) e água (+0,45), cortar no mais baixo classificaria a areia como água.

### Guarda de sanidade

Nenhum agrupador se recusa a achar `k` classes: numa ROI toda oceânica o
multi-Otsu parte a água em três e devolve um limiar. Quando nenhuma partição
plausível existe, o ano é marcado **não confiável**, com o motivo
registrado, e é excluído por padrão de `run_rates` — porque um ano cuja
linha nasceu dentro do corpo d'água entra na regressão como salto de
centenas de metros e produz tendência significativa sem ser real.

### Contraste: separar margem de pluma sem depender do limiar

Cada linha carrega o atributo `contraste`, o degrau de MNDWI atravessando-a
em unidades por 100 m:

| feição | contraste |
|---|---|
| praia, degrau de um pixel | 0,86 |
| margem de mangue, transição de 90 m | 0,70 |
| planície de lama de 300 m | 0,27 |
| borda de pluma de 1,5 km | 0,05 |
| borda de pluma de 6 km | 0,01 |

A separação é de uma a duas ordens de grandeza, o que permite escolher um
corte sem calibração fina — entre 0,10 e 0,15 descarta pluma preservando
margem larga. O corte **não é aplicado por padrão** (`contraste_minimo=None`):
margem de mangue tem contraste naturalmente baixo, e um corte agressivo
apagaria linha boa. Meça no seu sítio antes de filtrar.

### Comparar os métodos no seu dado

`comparar_metodos.ipynb` roda Otsu, multi-Otsu e k-médias sobre as mesmas
composições anuais em cache, e compara por concordância entre sensores no
mesmo ano, estabilidade interanual por transecto e deriva do limiar. Baixa
uma vez e itera em segundos.

## Exportar os resultados

```python
interativo.painel_exportar(painel.resultado)   # com botões
```

ou

```python
from costa_br.exportar import exportar
arquivos, avisos = exportar(resultado, r"C:\destino", formatos=("gpkg", "kml"))
```

GeoPackage (padrão), Shapefile, GeoJSON, KML e CSV com WKT, mais as tabelas,
a configuração da rodada e o mapa interativo como HTML autônomo. Duas perdas
de informação são **avisadas em vez de silenciosas**: o Shapefile trunca
nome de campo em 10 letras, e GeoJSON e KML exigem WGS84, então a reprojeção
acontece e o código diz que aconteceu.

## O que foi medido, e o que não foi

A maior parte dos números abaixo sai de `tests/` ou `validation/`, sobre
dado sintético com a resposta conhecida. A seção seguinte traz a primeira
validação com dado real. **Nada foi validado contra marégrafo ou contra
levantamento de campo** — veja Limitações.

### Validação com dado real: concordância entre sensores

Executado em 11/12/2026 na Baía de Guanabara (bbox -43,20/-22,95/-43,10/
-22,87), catálogo `landsat-2` do INPE, ano de sobreposição de 2013, via
`testar_sensores_2013.py`, **com o Otsu de duas classes** (método padrão à
época). A costa é a mesma nos dois conjuntos, então qualquer diferença
sistemática é viés instrumental.

| | Landsat 7 (ETM+) | Landsat 8 (OLI) |
|---|---|---|
| cenas com nuvem <= 60% | 9 | 9 |
| cenas aproveitadas | 5 | 8 |
| limiar de Otsu | +0,076 | +0,114 |
| separabilidade | 0,74 | 0,85 |
| segmentos de linha | 8 | 4 |
| comprimento total | 58.758 m | 59.006 m |

Desvio entre as duas linhas, em 742 pontos amostrados a cada 30 m:

| mediana | média | p90 | máximo |
|---|---|---|---|
| 4,5 m | 6,3 m | 13,8 m | 47,6 m |

Leitura: a mediana de 4,5 m é 0,15 pixel, e os comprimentos totais diferem
em 0,4%. **Os sensores concordam, e a série pode ser tratada como
homogênea** — não há degrau de transição a corrigir entre as eras do
Landsat 5/7 e do Landsat 8. Era o maior risco metodológico para uma
tendência de 37 anos.

**Astronomia de maré.** Validada contra as longitudes médias em J2000.0 e os
períodos tabelados das componentes: `s` a 0,012°, `h` a 0,0006°, períodos de
M2, S2, K1 e O1 ao milissegundo. O teste das luas novas (que caem onde
`s − h = 0`) encontrou um erro de época de 12 h na primeira versão, que
adiantava `s` em 6,6° e **invertia todas as componentes diurnas** sem afetar
as semidiurnas. Há teste de regressão para isso.

**Contorno sub-pixel.** Erro mediano de 2 a 3 m num pixel de 30 m, contra
15 m de meio pixel na vetorização de raster. Ganho de 5 a 10×.

**Limiar é a maior fonte de erro, não a vetorização.** Em cena sintética
heterogênea (mata, mancha urbana, lagoas interiores, pluma turva junto à
costa), o erro mediano foi de 17 m. Tentativas de melhorar o limiar
restringindo o histograma a uma faixa costeira **pioraram**: 821 m com faixa
auto-inicializada (ela trava na borda da pluma), 28 a 180 m com faixa em
torno de linha de referência externa. Não há opção universalmente melhor, e
por isso o pipeline registra limiar e separabilidade de cada ano, e a defesa
principal é estatística, não um limiar mais esperto.

**Separabilidade.** A razão variância-entre/variância-total tem piso
`2/π = 0,637` para dado **unimodal** — uma cena de puro ruído devolve 0,638 e
passaria por "razoavelmente bimodal". A métrica é reescalada pelo piso, de
modo que 0 significa homogêneo e 1 bem separado.

**Ganho de abandonar uma imagem por ano** (Monte Carlo em
`validation/monte_carlo_ganho.py`, 400 realizações, 30 anos, tendência
verdadeira de −0,5 m/ano):

| estratégia | dispersão da posição | viés | erro da tendência | detecção |
|---|---|---|---|---|
| 1 cena/ano, janela absoluta | 11,8 m | −5,7 m | 0,257 m/ano | 66% |
| mediana de 15 cenas | 4,4 m | −12,3 m | 0,100 m/ano | 99% |
| mediana + correção de maré | 3,5 m | −12,2 m | 0,078 m/ano | 100% |
| mediana + correção + Hs < 2 m | 3,8 m | −9,6 m | 0,080 m/ano | 100% |

"Detecção" é a fração de realizações que recuperam a tendência com o sinal
certo e erro abaixo de 50%. Com uma imagem por ano, **uma em cada três
realizações erra a tendência** — e não há como saber qual.

**Correção por declividade.** Em 60 realizações, `estimate_slope` recuperou
`tan β = 0,0500` (verdade 0,0500) em 60 de 60, e a correção reduziu a
dispersão da tendência em 40%.

**Bug encontrado nos próprios testes:** remoção de outliers por MAD sobre
distâncias brutas remove o primeiro e o último ano de uma série com
tendência, porque são os pontos mais distantes da mediana, e achata a taxa de
−0,500 para −0,331 m/ano. O MAD passou a ser calculado sobre os resíduos de
uma reta. Se o seu fluxo atual faz remoção de outliers, verifique isso.

## Ressaca: o que a mediana resolve e o que não resolve

A maré prevista é **astronômica**. Maré meteorológica e espraiamento ficam
fora do modelo. Os dois se comportam de forma diferente:

- **Maré meteorológica** é aproximadamente simétrica e aleatória em relação
  à passagem do satélite. A mediana anual a remove, e a dispersão cai com a
  raiz do número de cenas.
- **Espraiamento é viés, não ruído.** A onda empurra a linha d'água sempre
  para terra. A mediana **não** remove: o viés fica em −12 m nas três
  estratégias com mediana da tabela acima.

A consequência prática é mais tranquilizadora do que parece: um viés
constante **não contamina a tendência**, que é o que interessa em estudo de
erosão. Ele desloca a posição absoluta. O viés só vaza para a tendência se o
clima de ondas mudar ao longo da série — o que, numa série de 40 anos, é uma
hipótese a verificar, não a assumir.

Note o detalhe perverso da primeira linha da tabela: a estratégia de uma
imagem por ano tem viés **menor** (−5,7 m), porque a janela absoluta de maré
alta empurra a linha para o mar e compensa parte do espraiamento. Ela acerta
a posição absoluta pelo motivo errado, e é a pior de todas para tendência.

Para atacar o viés há `correct.runup_offset` e o filtro por Hs, que precisam
de série de altura de onda (ERA5, WAVERYS, boias do PNBOIA) — não incluída.

## Limitações

- **Validação com dado real é parcial.** Há uma execução real contra o
  catálogo do INPE (ver a concordância entre sensores, acima), que exercita
  catálogo, leitura, limiarização e vetorização. Mas não há comparação com
  marégrafo, com levantamento de campo, nem com linha de costa de referência
  independente: a concordância entre sensores mede consistência interna, não
  exatidão absoluta. Os números de incerteza do Monte Carlo seguem sendo
  sintéticos.
- **Os números da tabela de deslocamento do limiar são sintéticos.** Eles
  demonstram o mecanismo, não medem o efeito no seu sítio. Use o
  `comparar_metodos.ipynb` para isso.
- **Resolução do modelo global de maré.** O EOT20 tem células de 0,125°,
  cerca de 14 km. Dentro de baía, estuário ou canal estreito, a célula válida
  mais próxima pode estar mar afora e o modelo extrapola. O problema é pior
  justamente onde a maré é maior, porque ali o mesmo erro vertical vale mais
  metros horizontais. Em macromaré, constantes locais deixam de ser
  refinamento e viram requisito.
- **Macromaré.** Acima de 4 m de faixa a correção linear por declividade
  deixa de valer; acima de 6 m, "linha de costa" exige datum explícito.
- `estimate_slope` é a versão por minimização de variância, mais simples que
  a formulação espectral de Vos et al. (2020).
- As correções nodais (fator `f`, correção `u`) só são aplicadas se o pyTMD
  estiver instalado. Sem ele, erro de até ~4% na amplitude de M2 ao longo do
  ciclo de 18,6 anos, o que para M2 de 0,40 m são ~1,6 cm.
- A correção de maré supõe perfil linear na faixa de varrido. Falha em praia
  com berma, degrau ou terraço de maré baixa.
- Sem paralelização. Para a costa inteira, divida em ROIs e rode em paralelo
  por fora (um processo por tile).

## Problemas conhecidos de ambiente

**`The EPSG code is unknown` / `proj.db ... It comes from another PROJ
installation`.** Outro programa instalado na máquina (PostGIS, QGIS,
ArcGIS, Oracle, SAGA) definiu `PROJ_LIB`/`PROJ_DATA` no sistema apontando
para um `proj.db` antigo, e o GDAL do rasterio passa a usá-lo. Nenhum código
EPSG resolve e toda leitura de cena falha — o erro aparece como falha do
dado, o que leva a culpar o sensor. O `costa_br` detecta e repõe isso no
import (`costa_br/_projdata.py`), lendo o campo
`DATABASE.LAYOUT.VERSION.MINOR` do SQLite, e altera apenas o ambiente do
processo. `verificar_ambiente.py` relata o que encontrou. Visto em campo com
PostgreSQL 16 + PostGIS 3.4.

**`TypeError: an integer is required` ao ler qualquer cena.** Era
`GDAL_CACHEMAX` passado como string em `imagery.GDAL_ENV`; o rasterio exige
int nessa chave. Corrigido, com teste de regressão.

**`HTTP error code: 503` ao ler COGs do Planetary Computer.** É limitação de
taxa do Azure Blob, não falha do código: o GDAL repete e segue. A leitura
usa pedaços de 1 MB e HTTP/2 com multiplexação justamente para reduzir o
número de requisições. **Só é falha de verdade quando aparece `falha ao
carregar <cena>`**, do logger do pipeline, que é quando as tentativas se
esgotaram. Para abaixar o ruído sem perder o sinal:
`costa_br.imagery.silenciar_avisos_de_rede()`.

**`import file mismatch` no pytest.** Há duas cópias de um arquivo de teste
na árvore — tipicamente uma pasta de backup dentro do projeto. O
`pyproject.toml` já traz `testpaths`, `norecursedirs` e
`--import-mode=importlib`, que resolvem o caso. Se persistir, mova a cópia
para fora da pasta do projeto.

**`ModuleNotFoundError: No module named 'sklearn'`.** O k-médias é extra
opcional: `pip install -e ".[kmeans]"`. O método padrão não precisa dele.

## Estrutura

```
costa_br/
  catalog.py     STAC: INPE e MPC, resolução do instante de aquisição
  tides.py       marés: pyTMD, constantes locais, tabela, datum NR/NMM
  imagery.py     COGs, QA_PIXEL, fator de escala C2, MNDWI/NDVI/NDWI
  waterline.py   classificação com rotulagem, limpeza, contorno sub-pixel
  composite.py   estatística de maré, regime, janela adaptativa, mediana
  transects.py   transectos, interseções, outliers, taxas EPR/LRR com IC
  correct.py     correção dx=(z−z0)/tanβ, estimativa de declividade, runup
  pipeline.py    orquestração — a ÚNICA implementação do fluxo
  observador.py  eventos do pipeline (Silencioso, Texto)
  graficos.py    figuras, como funções puras
  interativo.py  mapa, formulário, painel de exportação
  exportar.py    gravação em GPKG/SHP/GeoJSON/KML/CSV e mapa HTML
  cli.py         linha de comando
tests/           198 testes, sem rede
validation/      Monte Carlo do ganho estatístico
data/            modelo de arquivo de estações (preencher)
comparar_metodos.ipynb   comparação de métodos de classificação
```

Há um pipeline só. O uso interativo passa um observador para
`pipeline.run`; não existe cópia do fluxo dentro de notebook, e um teste
falha se alguém reintroduzir uma.

## Equivalências com o código original

| Original (GEE) | Aqui |
|---|---|
| `filterDate` / `filterBounds` / `WRS_PATH` | `catalog.StacCatalog.search` |
| `mask_l8_sr`, `QA_PIXEL` bitwise | `imagery.qa_mask` |
| `apply_scale_factor` (estava comentado) | `imagery.C2_SR_SCALE/OFFSET`, aplicado |
| `get_bands_for_mndwi` (despacho por sensor) | desnecessário: common names do STAC |
| `mndwi.sample()` + `getInfo()` + Otsu | `waterline.classificar` no array todo |
| `removerfalhas` / `reduceConnectedComponents` | `waterline.clean_binary` (em m², não pixels) |
| `reduceToVectors` + `simplify` | `waterline.subpixel_contours` |
| planilha + `merge_asof` + `Horat == 9` | `tides.tag_scenes` no instante exato |
| `matching_image_ids[0]` | `composite.median_composite` de todas as cenas |
| `Export.table.toDrive` | GeoPackage local, ou `exportar.exportar` |
| área do polígono | `transects.rates` (EPR/LRR por transecto) |

## Licença e citação

Apache License 2.0. Veja [LICENSE](LICENSE) e [NOTICE](NOTICE).

Se usar em trabalho acadêmico, cite conforme [CITATION.cff](CITATION.cff).
O GitHub lê esse arquivo e oferece a citação formatada no botão **Cite this
repository**, na barra lateral do repositório.

O método descrito aqui se apoia em EOT20 (Hart-Davis et al., 2021) e na
abordagem do DEA Coastlines (Bishop-Taylor et al., 2021; 2019). A descrição
metodológica completa está em `costa_br_metodologia.docx`.
