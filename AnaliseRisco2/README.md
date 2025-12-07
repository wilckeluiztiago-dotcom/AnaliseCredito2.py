# AnaliseRisco2: Sistema Avançado de Risco de Crédito

**Autor:** Luiz Tiago Wilcke  
**Versão:** 2.0.0 (High-Performance Stochastic Edition)

## Descrição do Projeto

O **AnaliseRisco2** é um sistema de alta complexidade para modelagem e gestão de risco de crédito em portfólios corporativos. Diferente de modelos tradicionais, este sistema utiliza uma abordagem totalmente estocástica e acoplada, integrando fatores macroeconômicos, dinâmica de ativos e dependência não-linear.

### Principais Inovações Matemáticas

1.  **Dinâmica Acoplada (Coupled SDEs)**:
    *   **Fator Sistêmico ($X_t$)**: Modelado por um processo *Ornstein-Uhlenbeck com Saltos* (Mean-Reverting Jump-Diffusion). Captura ciclos econômicos e choques repentinos (crises).
        $$ dX_t = \kappa(\theta - X_t)dt + \sigma_X dW_t^X + J_X dN_t $$
    *   **Valor dos Ativos ($A_t$)**: Modelado por um processo geométrico com difusão e saltos, onde o drift é função do fator sistêmico (acoplamento).
        $$ \frac{dA_t}{A_t} = (\mu + \beta X_t)dt + \sigma_A dW_t^A + J_A dN_t $$

2.  **Estrutura de Dependência (Cópulas)**:
    *   Utiliza **Cópulas Arquimedianas (Clayton)** para modelar a dependência entre os ativos. Isso permite capturar a *correlação de cauda*, ou seja, o fato de que em momentos de crise, a correlação entre os ativos tende a aumentar drasticamente (efeito contágio), algo que a correlação linear de Pearson falha em capturar.

3.  **Teoria dos Valores Extremos (EVT)**:
    *   Para o cálculo de métricas de risco extremo (VaR 99.9%, Expected Shortfall), o sistema não assume normalidade. Ele ajusta uma **Distribuição de Pareto Generalizada (GPD)** à cauda das perdas simuladas (método Peaks Over Threshold - POT), garantindo precisão muito maior para eventos raros ("Cisnes Negros").

## Estrutura Modular

O projeto segue uma arquitetura modular robusta em Python:

*   `src/configuracao.py`: Central de parâmetros (Financeiros, Estatísticos, Simulação).
*   `src/equacoes/`: Implementação numérica das Equações Diferenciais Estocásticas.
*   `src/estatistica/`: Módulos para Cópulas e EVT (Extreme Value Theory).
*   `src/simulacao/`: Engine de Monte Carlo otimizada e vetorizada.
*   `src/analise/`: Cálculo de métricas de risco (VaR, ES, Capital Econômico).
*   `src/visualizacao/`: Geração de gráficos avançados (Heatmaps, Distribuições com Cauda GPD).

## Como Executar

1.  Instale as dependências:
    ```bash
    pip install numpy scipy matplotlib seaborn
    ```
2.  Execute o script principal:
    ```bash
    python main.py
    ```

## Resultados

O sistema gera:
1.  **Relatório no Terminal**: Métricas detalhadas de risco.
2.  **Gráficos (`resultados_graficos/`)**:
    *   `distribuicao_perdas_evt.png`: Histograma das perdas com ajuste de cauda e linhas de VaR/ES.
    *   `dinamica_macro.png`: Trajetórias simuladas do fator de risco sistêmico.
    *   `heatmap_risco.png`: Mapa de calor relacionando frequência de defaults e severidade das perdas.

---
*Desenvolvido por Luiz Tiago Wilcke - 2025*
