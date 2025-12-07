# src/analise/metricas.py
import numpy as np
from src.estatistica.evt import AnalisadorEVT

class CalculadoraRisco:
    """
    Calcula métricas de risco de crédito (VaR, ES, Capital Econômico)
    utilizando estatística robusta e Teoria dos Valores Extremos (EVT).
    """
    def __init__(self, config):
        self.config = config
        self.evt = AnalisadorEVT(config)

    def calcular_metricas(self, perdas):
        """
        Calcula um conjunto completo de métricas de risco.
        
        Args:
            perdas: Array de perdas simuladas.
            
        Retorna:
            dict com as métricas calculadas.
        """
        # Estatísticas Básicas
        perda_media = np.mean(perdas) # Expected Loss (EL)
        perda_std = np.std(perdas)    # Unexpected Loss (UL) - Volatilidade
        
        # Métricas Históricas (Empíricas)
        var_99_hist = np.percentile(perdas, 99.0)
        var_999_hist = np.percentile(perdas, 99.9)
        es_99_hist = np.mean(perdas[perdas >= var_99_hist])
        
        # Métricas via EVT (GPD)
        # Ajusta a cauda da distribuição
        params_evt = self.evt.ajustar_cauda(perdas)
        
        if params_evt['sucesso']:
            var_999_evt = self.evt.calcular_var_evt(params_evt, 0.999)
            es_99_evt = self.evt.calcular_es_evt(params_evt, self.evt.calcular_var_evt(params_evt, 0.99))
        else:
            # Fallback se EVT falhar
            var_999_evt = var_999_hist
            es_99_evt = es_99_hist

        return {
            'EL': perda_media,
            'UL': perda_std,
            'VaR_99_Hist': var_99_hist,
            'VaR_99.9_Hist': var_999_hist,
            'ES_99_Hist': es_99_hist,
            'VaR_99.9_EVT': var_999_evt,
            'ES_99_EVT': es_99_evt,
            'EVT_Params': params_evt
        }
