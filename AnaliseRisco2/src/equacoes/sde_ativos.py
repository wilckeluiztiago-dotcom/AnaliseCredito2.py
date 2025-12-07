# src/equacoes/sde_ativos.py
import numpy as np

class SDEAtivos:
    """
    Modela a dinâmica do valor dos ativos das firmas.
    Modelo Geométrico com Difusão e Saltos, acoplado ao Fator Sistêmico.
    
    dA_t/A_t = (mu + beta * X_t) * dt + sigma_A * dW_t + J_A * dN_t
    """
    def __init__(self, config):
        self.config = config

    def simular(self, fator_sistemico, dW_ativos):
        """
        Simula as trajetórias dos ativos para todas as firmas.
        
        Args:
            fator_sistemico: Array (N_SIM, T+1) com o fator macro X_t.
            dW_ativos: Array (N_SIM, N_ATIVOS, T) com ruído browniano correlacionado (via Cópula).
            
        Retorna:
            Array (N_SIM, N_ATIVOS, T+1) com os valores dos ativos.
        """
        dt = self.config.DT
        T = self.config.PASSOS_TEMPO
        # N_SIM é inferido do input dW_ativos para flexibilidade (lotes)
        N_SIM = dW_ativos.shape[0]
        N_ATIVOS = self.config.NUM_ATIVOS
        N_ATIVOS = self.config.NUM_ATIVOS
        
        # Inicialização
        A = np.zeros((N_SIM, N_ATIVOS, T + 1))
        A[:, :, 0] = self.config.EXPOSICAO_INICIAL
        
        # Parâmetros locais para performance
        mu = self.config.DRIFT_ATIVO
        sigma = self.config.VOLATILIDADE_ATIVO
        beta = self.config.BETA_SISTEMICO
        
        # Evolução temporal
        # Nota: Implementação vetorizada para eficiência
        # Parâmetros de Saltos
        lambda_jump = self.config.LAMBDA_JUMP_ATIVO
        mu_jump = self.config.MU_JUMP_ATIVO
        sigma_jump = self.config.SIGMA_JUMP_ATIVO
        
        # Evolução temporal
        # Nota: Implementação vetorizada para eficiência
        for t in range(T):
            # Fator sistêmico no tempo t (broadcast para N_ATIVOS)
            X_t = fator_sistemico[:, t].reshape(-1, 1) # (N_SIM, 1)
            
            # --- Componente de Salto (Poisson) ---
            # Probabilidade de salto em dt: lambda * dt
            # Gerar número de saltos (Poisson) ou Bernoulli para dt pequeno
            # Para dt pequeno, prob de >1 salto é desprezível. Usaremos Bernoulli(lambda*dt)
            prob_salto = lambda_jump * dt
            ocorreu_salto = np.random.rand(N_SIM, N_ATIVOS) < prob_salto
            
            # Tamanho do salto (Log-Normal no preço -> Normal no log-retorno)
            # Se J ~ N(mu_J, sigma_J^2), então o salto no preço é exp(J) - 1?
            # No modelo Merton: d(ln S) = ... + J dN. Onde J ~ N(mu_J, sigma_J).
            # O tamanho do salto no log-preço é J.
            
            tamanho_salto = np.random.normal(mu_jump, sigma_jump, size=(N_SIM, N_ATIVOS))
            
            # Componente de salto total para o passo t
            salto_log = tamanho_salto * ocorreu_salto
            
            # --- Atualização Geométrica com Saltos ---
            # d(ln A) = (mu + beta*X - 0.5*sigma^2)dt + sigma*dW + J*dN
            
            termo_drift_diffusion = (
                (mu + beta * X_t - 0.5 * sigma**2) * dt + 
                sigma * dW_ativos[:, :, t] * np.sqrt(dt)
            )
            
            # A_{t+1} = A_t * exp( drift_diff + jumps )
            A[:, :, t+1] = A[:, :, t] * np.exp(termo_drift_diffusion + salto_log)
            
        return A
