# src/estatistica/evt.py
import numpy as np
from scipy.stats import genpareto

class AnalisadorEVT:
    """
    Implementa Teoria dos Valores Extremos (EVT) usando a abordagem
    Peaks Over Threshold (POT) com distribuição Generalized Pareto (GPD).
    """
    def __init__(self, config):
        self.config = config

    def ajustar_cauda(self, perdas):
        """
        Ajusta uma GPD às perdas que excedem o limiar (u).
        
        Args:
            perdas: Array 1D de perdas simuladas.
            
        Retorna:
            dict com parâmetros (shape, loc, scale) e o limiar u.
        """
        # Definir limiar u (ex: quantil 95%)
        u = np.quantile(perdas, self.config.LIMIAR_EVT)
        
        # Filtrar excessos
        excessos = perdas[perdas > u] - u
        
        if len(excessos) < 10:
            # Fallback se não houver dados suficientes na cauda
            return {'shape': 0, 'scale': 1, 'u': u, 'sucesso': False}
            
        # Ajuste da GPD
        # shape (c), loc (fixed at 0 for excesses), scale
        c, loc, scale = genpareto.fit(excessos, floc=0)
        
        return {
            'shape': c,   # xi (índice de cauda)
            'scale': scale, # sigma
            'u': u,
            'n_total': len(perdas),
            'n_excessos': len(excessos),
            'sucesso': True
        }

    def calcular_var_evt(self, params, nivel_confianca):
        """
        Calcula o VaR usando a fórmula fechada da GPD.
        VaR_p = u + (sigma/xi) * [ ((n/Nu) * (1-p))^(-xi) - 1 ]
        """
        if not params['sucesso']:
            return 0.0
            
        u = params['u']
        sigma = params['scale']
        xi = params['shape']
        n = params['n_total']
        Nu = params['n_excessos']
        p = nivel_confianca
        
        # Fórmula do VaR via GPD
        termo = ( (n / Nu) * (1 - p) ) ** (-xi)
        var = u + (sigma / xi) * (termo - 1)
        
        return var

    def calcular_es_evt(self, params, var_evt):
        """
        Calcula o Expected Shortfall (ES) usando a GPD.
        ES_p = (VaR_p + sigma - xi*u) / (1 - xi)
        """
        if not params['sucesso']:
            return 0.0
            
        u = params['u']
        sigma = params['scale']
        xi = params['shape']
        
        # Fórmula do ES para GPD (válida se xi < 1)
        if xi >= 1:
            return var_evt * 1.5 # Fallback para cauda infinita (variância infinita)
            
        es = (var_evt + sigma - xi * u) / (1 - xi)
        return es
