# src/visualizacao/plotagem.py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

class VisualizadorRisco:
    """
    Gera visualizações avançadas para análise de risco.
    """
    def __init__(self, config):
        self.config = config
        # Configuração de estilo
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_context("talk")

    def plotar_distribuicao_perdas(self, perdas, metricas, arquivo="distribuicao_perdas.png"):
        """
        Plota o histograma e a densidade das perdas, destacando VaR e ES.
        """
        plt.figure(figsize=(12, 7))
        
        # Histograma e KDE
        sns.histplot(perdas, kde=True, stat="density", color="skyblue", alpha=0.6, label='Distribuição de Perdas')
        
        # Linhas Verticais para Métricas
        plt.axvline(metricas['EL'], color='green', linestyle='--', linewidth=2, label=f"EL (Média): {metricas['EL']:,.0f}")
        plt.axvline(metricas['VaR_99_Hist'], color='orange', linestyle='--', linewidth=2, label=f"VaR 99%: {metricas['VaR_99_Hist']:,.0f}")
        plt.axvline(metricas['VaR_99.9_EVT'], color='red', linestyle='-', linewidth=2, label=f"VaR 99.9% (EVT): {metricas['VaR_99.9_EVT']:,.0f}")
        
        plt.title("Distribuição de Perdas de Crédito (com Cauda EVT)", fontsize=16)
        plt.xlabel("Perda Financeira (R$)", fontsize=12)
        plt.ylabel("Densidade", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(arquivo)
        plt.close()

    def plotar_trajetorias_macro(self, trajetorias, arquivo="trajetorias_macro.png"):
        """
        Plota uma amostra das trajetórias do fator sistêmico.
        """
        plt.figure(figsize=(12, 6))
        
        # Plotar apenas as primeiras 50 simulações para não poluir
        amostra = trajetorias[:50, :]
        tempo = np.linspace(0, self.config.HORIZONTE_TEMPO, trajetorias.shape[1])
        
        plt.plot(tempo, amostra.T, alpha=0.3, color='gray', linewidth=0.8)
        
        # Média
        media = np.mean(trajetorias, axis=0)
        plt.plot(tempo, media, color='blue', linewidth=2, label='Média do Fator')
        
        plt.title("Dinâmica do Fator de Risco Sistêmico (OU com Saltos)", fontsize=16)
        plt.xlabel("Tempo (Anos)", fontsize=12)
        plt.ylabel("Nível do Fator", fontsize=12)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(arquivo)
        plt.close()

    def plotar_superficie_perda(self, perdas, num_defaults, arquivo="heatmap_risco.png"):
        """
        Plota um Hexbin plot relacionando Número de Defaults vs Perda Total.
        """
        plt.figure(figsize=(10, 8))
        
        plt.hexbin(num_defaults, perdas, gridsize=30, cmap='inferno', mincnt=1)
        cb = plt.colorbar(label='Frequência')
        
        plt.title("Mapa de Calor: Defaults vs Perda Financeira", fontsize=16)
        plt.xlabel("Número de Defaults", fontsize=12)
        plt.ylabel("Perda Total (R$)", fontsize=12)
        
        plt.tight_layout()
        plt.savefig(arquivo)
        plt.close()
