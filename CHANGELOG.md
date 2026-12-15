# Histórico de mudanças

Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).
As versões seguem [SemVer](https://semver.org/lang/pt-BR/).

## [0.2.0] — 2026-12-15

Esta versão muda o comportamento padrão da classificação água/continente.
Quem precisar do resultado idêntico ao da 0.1.0 deve informar
`threshold_method="otsu"` explicitamente.

### O problema que motivou a versão

Em estuário com sedimento em suspensão, o limiar de Otsu de duas classes
**salta para dentro do corpo d'água** quando o continente ocupa menos de
cerca de um quarto da área válida: ele passa a separar água turva de água
limpa, e a linha extraída acompanha a borda de uma pluma, às vezes fechando
anel em água aberta.

A fração de continente na área válida não é constante entre anos, mesmo com
o mesmo retângulo — máscara de nuvem, condição de maré e número de cenas na
mediana a alteram. Basta a composição cruzar aquele limite para a linha
saltar centenas de metros sem que nada tenha mudado no terreno. O artefato é
indistinguível de erosão para quem olha apenas o produto final.

Medido em cena sintética, variando só a proporção de continente:

| continente na área válida | Otsu 2 classes | onde caiu | multi-Otsu, corte inferior |
|---|---|---|---|
| 30% | −0,003 | contato | −0,133 |
| 20% | +0,140 | **dentro da água** | −0,129 |
| 12% | +0,216 | **dentro da água** | −0,128 |
| 5%  | +0,256 | **dentro da água** | −0,111 |

### Adicionado

- `waterline.classificar`: separação continente / massa d'água por
  agrupamento com **rotulagem explícita**. O corte é escolhido pelo maior vão
  entre centroides, restrito às partições fisicamente plausíveis — que
  atravessam o pivô do MNDWI e não deixam vegetação do lado da água.
  Métodos: `multiotsu` (padrão), `kmeans` multi-atributo e `otsu`.
- Guarda de sanidade: quando nenhuma partição plausível existe (área toda
  oceânica, área toda continental), o ano é marcado como **não confiável**,
  com o motivo registrado, e passa a ser excluído por padrão de `run_rates`.
- `waterline.contraste_das_linhas`: degrau de MNDWI atravessando cada linha,
  em unidades por 100 m. Discrimina margem de borda de pluma sem depender do
  limiar. Gravado sempre como atributo `contraste`; o corte
  (`contraste_minimo`) fica a critério do usuário, porque margem de mangue
  tem contraste naturalmente baixo.
- `imagery.load_indices`: NDVI e NDWI opcionais, além do MNDWI.
- `costa_br.observador`: protocolo de eventos do pipeline, com as
  implementações `Silencioso` e `Texto`.
- `costa_br.graficos`: figuras do fluxo como funções puras e testáveis.
- `costa_br.interativo`: seletor de área em mapa, formulário de entradas em
  abas e `rodar()`. Substitui o notebook `costa_br_interativo.ipynb`.
- `costa_br.exportar` e o painel de salvamento: grava linhas e tabelas numa
  pasta à escolha do usuário, em GeoPackage, Shapefile, GeoJSON, KML ou CSV,
  mais o mapa interativo como HTML autônomo.
- `comparar_metodos.ipynb`: compara Otsu, multi-Otsu e k-médias por
  concordância entre sensores e estabilidade interanual, sobre composições
  anuais em cache.
- `imagery.silenciar_avisos_de_rede`, para abaixar o ruído dos 503 que o
  GDAL já resolveu sozinho.

### Alterado

- **`threshold_method` passa de `"otsu"` para `"multiotsu"`.**
- **`tide_central_fraction` aceita `None`** (padrão), que usa a fração
  recomendada pelo regime de maré do sítio: 1,00 micro, 0,50 meso, 0,25
  macro. Antes era fixo em 0,50.
- `pipeline.run` recebe `observador` e absorveu a classificação de regime,
  que antes só existia na cópia do pipeline escrita dentro do notebook.
  **Agora há um pipeline só**, e um teste falha se a cópia voltar.
- `run_rates` exclui por padrão os anos marcados como não confiáveis: um ano
  cuja linha nasceu dentro do corpo d'água entra na regressão como salto de
  centenas de metros e produz tendência significativa sem ser real.
- Leitura de COG ajustada contra os 503 do Planetary Computer: pedaços de
  1 MB em vez de 16 KB, HTTP/2 com multiplexação, mais tentativas. Reduz o
  número de requisições, e com isso a exposição ao erro.
- `Result` ganhou `regime`, `resumo` e `anos_nao_confiaveis`.

### Corrigido

- `compute_threshold`: a documentação da ordem dos limiares do multi-Otsu
  estava **invertida**. `index=0` é o limiar continente/lama, e não
  água/lama. O padrão sempre esteve certo; a descrição é que estava errada.
- `load_mndwi` não quebrou: virou casca fina sobre `load_indices`, com a
  mesma assinatura, de modo que o CLI, os testes e os scripts de validação
  seguem funcionando.
- Configuração do pytest no `pyproject.toml` (`testpaths`, `norecursedirs`,
  `--import-mode=importlib`), que elimina o `import file mismatch` quando há
  cópia de arquivo de teste em outra pasta da árvore.

### Testes

De 56 para 198. Os novos cobrem a classificação e sua guarda, o filtro de
contraste, a exportação em todos os formatos e o observador rodando de
verdade — este último porque dois defeitos de observador passaram batidos
quando os testes substituíam os métodos por um gravador em vez de deixá-los
desenhar.

## [0.1.0]

Porte inicial do fluxo em Google Earth Engine para ambiente aberto, com três
mudanças de método: Otsu sobre o histograma completo em vez de amostra,
contorno sub-pixel em vez de vetorização do binário, e maré prevista no
instante exato da aquisição em vez de lida de planilha.
