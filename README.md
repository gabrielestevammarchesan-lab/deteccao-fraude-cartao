# Detecção de fraude em cartão de crédito

Projeto de machine learning que treina e compara modelos para detectar fraudes em transações reais de cartão de crédito, desde a exploração dos dados até a explicação das decisões com SHAP.

Desenvolvido no Desafio de Projeto da DIO. Todo o trabalho está no notebook [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb), salvo com todas as saídas, tabelas e gráficos.

## O problema

A base tem **284.807 transações**, mas só **492 são fraude (0,17%)**. Nesse cenário, a **acurácia engana**: um modelo que responde "não é fraude" para tudo acerta 99,83% das vezes e não encontra nenhuma fraude.

Por isso, a avaliação foca na **classe de fraude**:

| Métrica | O que responde |
|---|---|
| **Recall** | De todas as fraudes reais, quantas o modelo encontrou? |
| **Precisão** | Das transações marcadas como fraude, quantas eram mesmo fraude? |
| **F1** | Qual é o equilíbrio entre precisão e recall? |
| **PR-AUC** | Qual é a área sob a curva de precisão e recall? É a melhor métrica para comparar modelos num problema desbalanceado. |

![Desbalanceamento](imagens/01_desbalanceamento.png)

## Preparação dos dados

- A base é lida **direto pelo link** com `pd.read_csv`. O arquivo tem mais de 100 MB e não está no repositório.
- Não há valores nulos.
- **`Amount`** passou por `np.log1p`, porque os valores são muito assimétricos.
- **`Time`** virou **`Hora`** do dia, uma variável nova. A hora é contada a partir da primeira transação da base. Nas horas 2 e 4, a proporção de fraude chega a ser de 6 a 10 vezes maior que a média:

  ![Fraude por hora](imagens/02_fraude_por_hora.png)
- Separação em **80% treino e 20% teste com `stratify`**. Os dois conjuntos ficaram com 0,17% de fraude, e o teste tem 98 fraudes.
- **`StandardScaler` dentro de um `Pipeline`** em todos os modelos, para que a padronização aprenda só com os dados de treino.

## Comparação dos modelos

Resultados no conjunto de teste, para a classe de fraude:

| Modelo | Limiar | Precisão | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Sempre "normal" (referência) | — | 0,000 | 0,000 | 0,000 | 0,002 |
| Regressão logística (baseline) | 0,5 | 0,831 | 0,653 | 0,731 | 0,737 |
| Random Forest (`class_weight='balanced'`) | 0,5 | 0,880 | 0,827 | 0,853 | 0,868 |
| **XGBoost** | **0,589** | **0,883** | **0,847** | **0,865** | **0,878** |

O **XGBoost** foi o melhor modelo. Ele encontrou **83 das 98 fraudes** e gerou só **11 alarmes falsos** em quase 57 mil transações normais.

![Curvas ROC e de precisão e recall](imagens/03_curvas_roc_pr.png)

Na curva ROC, os três modelos parecem quase iguais (AUC entre 0,96 e 0,98). Na **curva de precisão e recall**, a diferença aparece: a regressão logística perde precisão muito antes dos modelos de árvore.

![Matrizes de confusão](imagens/04_matrizes_confusao.png)

### GridSearchCV escolhendo pelo recall

Testei 16 combinações de `C` e `class_weight` na regressão logística, com validação cruzada em 5 partes. Escolhendo **só pelo recall**, o vencedor foi `class_weight='balanced'`, com **recall de 0,91 e precisão de 0,055**. Isso significa que cerca de 95% dos alertas seriam falsos. Esse resultado mostra por que o recall sozinho não basta.

## Limiar de decisão

| Modelo | Limiar 0,5 (precisão / recall) | Limiar 0,3 (precisão / recall) |
|---|---|---|
| Regressão logística | 0,831 / 0,653 | 0,736 / 0,684 |
| Random Forest | 0,880 / 0,827 | 0,789 / 0,878 |
| XGBoost | 0,883 / 0,847 | 0,857 / 0,857 |

Baixar o limiar para 0,3 aumenta o recall em todos os modelos, mas sempre com mais alarmes falsos.

**Limiar escolhido: 0,589.** Escolher o limiar olhando o teste seria "colar na prova". Por isso gerei probabilidades fora da amostra no **treino** com `cross_val_predict` e escolhi o limiar que **maximiza o F1**. Só depois apliquei esse limiar no teste.

![Escolha do limiar](imagens/06_escolha_limiar.png)

No teste, o limiar 0,589 deu o mesmo resultado que 0,5: o XGBoost dá probabilidades muito próximas de 0 ou de 1, e nenhuma transação ficou nessa faixa. Se o banco preferir pegar mais fraudes, o limiar 0,3 encontra uma fraude a mais, em troca de 3 alarmes falsos a mais.

## O que o SHAP mostrou

![SHAP resumo](imagens/08_shap_resumo.png)

- **V14** é a variável mais importante. Valores muito baixos de V14 são o sinal mais forte de fraude.
- Em seguida vêm **V4**, em que valores altos indicam fraude, e **V12** e **V10**, em que valores baixos indicam fraude.
- O valor da transação (`Amount_log`) tem pouca influência.
- A importância de variáveis do XGBoost e do Random Forest concorda: **V14, V4, V10, V12 e V17** estão no topo dos dois.

![Importância das variáveis](imagens/07_importancia_variaveis.png)

O gráfico abaixo explica **uma fraude real** detectada pelo modelo. O V14 muito baixo sozinho somou +4,93 à previsão, que terminou em 99,9% de probabilidade de fraude:

![SHAP de uma transação](imagens/09_shap_transacao.png)

## O que mudei em relação à aula

1. **Undersampling × oversampling (SMOTE):** testei os dois na regressão logística e no XGBoost, com a reamostragem dentro de um `Pipeline` do `imbalanced-learn` para afetar só o treino.

   | Modelo | Reamostragem | Precisão | Recall | F1 |
   |---|---|---|---|---|
   | XGBoost | Nenhuma | 0,930 | 0,816 | **0,870** |
   | XGBoost | Undersampling | 0,038 | 0,918 | 0,072 |
   | XGBoost | SMOTE | 0,596 | 0,888 | 0,713 |
   | Regressão logística | Nenhuma | 0,831 | 0,653 | 0,731 |
   | Regressão logística | Undersampling | 0,037 | 0,918 | 0,071 |
   | Regressão logística | SMOTE | 0,054 | 0,918 | 0,102 |

   As duas técnicas sobem o recall para cerca de 0,92, mas derrubam a precisão. **Nesta base, não reamostrar foi melhor.**

   ![Reamostragem](imagens/05_reamostragem.png)
2. **Random Forest e XGBoost no Pipeline com ajuste de limiar:** a aula aplicou o limiar 0,3 só na regressão logística. Eu comparei os três modelos.
3. **Limiar escolhido por validação cruzada**, maximizando o F1, em vez de um valor fixo e sem usar o conjunto de teste.
4. **Variável de tempo `Hora`:** a taxa de fraude de madrugada é bem maior, mas a variável ficou em 21º lugar de 30 em importância. As variáveis V1 a V28 já capturam esse comportamento.
5. **`scale_pos_weight` com a raiz quadrada da razão entre as classes** no XGBoost, em vez do peso cheio de cerca de 578, para não gerar alarmes falsos demais.

## Como executar

**No Google Colab:** abra o notebook e use *Executar tudo*. Todas as bibliotecas já vêm instaladas.

**Localmente:**
```bash
pip install -r requirements.txt
jupyter notebook deteccao_fraude_cartao.ipynb
```

A execução completa levou cerca de 13 minutos num notebook comum. O tempo vai principalmente para o Random Forest, a validação cruzada e o SMOTE.

## Tecnologias

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, Matplotlib e Seaborn.

## Estrutura

```
├── deteccao_fraude_cartao.ipynb   notebook completo, com as saídas salvas
├── imagens/                       gráficos gerados pelo notebook
├── requirements.txt
└── README.md
```

Base de dados: [Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), com transações de cartões europeus em setembro de 2013. As variáveis V1 a V28 foram transformadas por PCA para proteger a privacidade.
