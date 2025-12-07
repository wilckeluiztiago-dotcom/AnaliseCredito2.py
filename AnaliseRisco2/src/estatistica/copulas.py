# src/estatistica/copulas.py
import numpy as np
from scipy.stats import norm, gamma

class GeradorCopulas:
    """
    Gera variáveis aleatórias correlacionadas usando Cópulas Arquimedianas.
    Foca na Cópula de Clayton para capturar dependência de cauda inferior (risco de contágio).
    """
    def __init__(self, config):
        self.config = config

    def gerar_residuos_correlacionados(self, n_sim=None):
        """
        Gera resíduos dW correlacionados para os ativos.
        Retorna: Array (N_SIM, N_ATIVOS, T) com distribuição N(0,1) mas dependência via Cópula.
        """
        N_SIM = n_sim if n_sim is not None else self.config.NUM_SIMULACOES
        N_ATIVOS = self.config.NUM_ATIVOS
        T = self.config.PASSOS_TEMPO
        theta = self.config.THETA_COPULA
        
        # Algoritmo para amostragem da Cópula de Clayton:
        # 1. Gerar V ~ Gamma(1/theta, 1)
        # 2. Gerar U_i independentes ~ Uniform(0,1)
        # 3. X_i = (1 - log(U_i)/V)^(-1/theta) são uniformes correlacionadas na cópula Clayton
        
        # Otimização: Gerar tudo vetorizado
        # V: (N_SIM, T) -> Um valor comum para todos os ativos em cada cenário/tempo
        # Para simplificar e manter a estrutura temporal independente (random walk),
        # geramos dependência ENTRE ATIVOS no mesmo instante t.
        
        # V deve variar por simulação e por tempo? 
        # Normalmente, a dependência é espacial (entre ativos).
        # Vamos gerar um V para cada (simulação, tempo) compartilhado por todos os ativos.
        
        V = gamma.rvs(a=1.0/theta, scale=1.0, size=(N_SIM, T)) # (N_SIM, T)
        
        # Expande V para (N_SIM, N_ATIVOS, T)
        V_expandido = V[:, np.newaxis, :] # Broadcast no eixo dos ativos
        
        # Uniformes independentes
        U_indep = np.random.uniform(size=(N_SIM, N_ATIVOS, T))
        
        # Transformação Marshall-Olkin para Clayton
        # X_uniforme_corr = (1 + -log(U_indep)/V)^(-1/theta)
        # Nota: A fórmula padrão é baseada em frailty models.
        # X_u = (1 + E_i / V )^(-1/theta) onde E_i ~ Exp(1) = -log(U)
        
        E = -np.log(U_indep)
        X_uniforme_corr = (1 + E / V_expandido) ** (-1.0 / theta)
        
        # Agora transformamos as uniformes correlacionadas em Normais Padrão
        # usando a inversa da CDF da Normal (ppf)
        dW_corr = norm.ppf(X_uniforme_corr)
        
        # Correção numérica para infinitos (casos extremos de float)
        dW_corr = np.nan_to_num(dW_corr, nan=0.0, posinf=5.0, neginf=-5.0)
        
        return dW_corr
