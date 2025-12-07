# src/equacoes/sde_sistemica.py
import numpy as np

class SDESistemica:
    """
    Modela o Fator de Risco Sistêmico (Macro) usando um processo
    Ornstein-Uhlenbeck com Saltos (Mean-Reverting Jump-Diffusion).
    
    dX_t = kappa * (theta - X_t) * dt + sigma * dW_t + J * dN_t
    """
    def __init__(self, config):
        self.config = config

    def simular(self, n_sim=None):
        """
        Simula uma trajetória do fator sistêmico.
        Retorna: array numpy com a trajetória simulada.
        """
        dt = self.config.DT
        T = self.config.PASSOS_TEMPO
        N = n_sim if n_sim is not None else self.config.NUM_SIMULACOES
        
        # Inicialização
        X = np.zeros((N, T + 1))
        X[:, 0] = self.config.THETA_MACRO # Começa no equilíbrio
        
        # Geração de números aleatórios
        dW = np.random.normal(0, np.sqrt(dt), (N, T))
        
        # Processo de Poisson para saltos
        # Probabilidade de salto em dt: lambda * dt
        poisson_prob = self.config.LAMBDA_JUMP_MACRO * dt
        dN = np.random.binomial(1, poisson_prob, (N, T))
        
        # Magnitude dos saltos (Normal)
        J = np.random.normal(
            self.config.MU_JUMP_MACRO, 
            self.config.SIGMA_JUMP_MACRO, 
            (N, T)
        )
        
        # Evolução temporal
        for t in range(T):
            drift = self.config.KAPPA_MACRO * (self.config.THETA_MACRO - X[:, t]) * dt
            diffusao = self.config.SIGMA_MACRO * dW[:, t]
            salto = J[:, t] * dN[:, t]
            
            X[:, t+1] = X[:, t] + drift + diffusao + salto
            
        return X
