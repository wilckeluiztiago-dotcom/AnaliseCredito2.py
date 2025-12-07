# main.py
import os
import sys
from src.configuracao import Configuracao
from src.simulacao.monte_carlo import MotorMonteCarlo
from src.analise.metricas import CalculadoraRisco
from src.visualizacao.plotagem import VisualizadorRisco

def main():
    print("=== ANALISERISCO2: SISTEMA AVANÇADO DE RISCO DE CRÉDITO ===")
    print("Autor: Luiz Tiago Wilcke")
    print("-----------------------------------------------------------")
    
    # 1. Configuração
    config = Configuracao()
    print(f"Configuração Carregada: {config.NUM_SIMULACOES} simulações, {config.NUM_ATIVOS} ativos.")
    
    # 2. Simulação
    motor = MotorMonteCarlo(config)
    resultados = motor.executar()
    
    # 3. Análise de Risco
    print("\nCalculando Métricas de Risco (incluindo EVT)...")
    calc_risco = CalculadoraRisco(config)
    metricas = calc_risco.calcular_metricas(resultados['perdas'])
    
    # Exibir Relatório
    print("\n" + "="*50)
    print("RELATÓRIO FINAL DE RISCO")
    print("="*50)
    print(f"Perda Esperada (EL):        R$ {metricas['EL']:,.2f}")
    print(f"Volatilidade (UL):          R$ {metricas['UL']:,.2f}")
    print("-" * 30)
    print(f"VaR 99% (Histórico):        R$ {metricas['VaR_99_Hist']:,.2f}")
    print(f"VaR 99.9% (EVT - GPD):      R$ {metricas['VaR_99.9_EVT']:,.2f}")
    print(f"ES 99% (EVT - GPD):         R$ {metricas['ES_99_EVT']:,.2f}")
    print("-" * 30)
    print(f"Ajuste EVT (Cauda):         {'Sucesso' if metricas['EVT_Params']['sucesso'] else 'Falha'}")
    if metricas['EVT_Params']['sucesso']:
        print(f"Parâmetro de Forma (xi):    {metricas['EVT_Params']['shape']:.4f}")
    print("="*50)
    
    # 4. Visualização
    print("\nGerando Gráficos Avançados...")
    visualizador = VisualizadorRisco(config)
    
    # Criar pasta para gráficos se não existir
    if not os.path.exists("resultados_graficos"):
        os.makedirs("resultados_graficos")
        
    visualizador.plotar_distribuicao_perdas(
        resultados['perdas'], 
        metricas, 
        arquivo="resultados_graficos/distribuicao_perdas_evt.png"
    )
    
    visualizador.plotar_trajetorias_macro(
        resultados['fator_sistemico'], 
        arquivo="resultados_graficos/dinamica_macro.png"
    )
    
    visualizador.plotar_superficie_perda(
        resultados['perdas'], 
        resultados['num_defaults'], 
        arquivo="resultados_graficos/heatmap_risco.png"
    )
    
    print("\nProcesso Concluído com Sucesso!")
    print("Verifique a pasta 'resultados_graficos' para visualizar os outputs.")

if __name__ == "__main__":
    main()
