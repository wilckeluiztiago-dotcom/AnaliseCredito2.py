# src/configuracao.py

class Configuracao:
    """
    Classe central de configuração para o sistema AnaliseRisco2.
    Define parâmetros globais, financeiros e de simulação.
    """
    
    # --- Parâmetros de Simulação ---
    NUM_SIMULACOES = 10000      # Número de cenários de Monte Carlo
    HORIZONTE_TEMPO = 1.0       # Horizonte de tempo em anos
    PASSOS_TEMPO = 252          # Dias úteis (passos de tempo)
    DT = HORIZONTE_TEMPO / PASSOS_TEMPO
    SEED = 42                   # Semente para reprodutibilidade
    TAMANHO_LOTE = 1000         # Número de simulações por lote (para economizar memória)

    # --- Parâmetros do Fator Sistêmico (SDE Ornstein-Uhlenbeck com Saltos) ---
    KAPPA_MACRO = 2.0           # Velocidade de reversão à média
    THETA_MACRO = 0.05          # Nível de equilíbrio de longo prazo (ex: taxa de juros neutra)
    SIGMA_MACRO = 0.15          # Volatilidade do fator macro
    LAMBDA_JUMP_MACRO = 0.5     # Intensidade de saltos (eventos de crise por ano)
    MU_JUMP_MACRO = -0.10       # Média do tamanho do salto (impacto negativo)
    SIGMA_JUMP_MACRO = 0.05     # Volatilidade do tamanho do salto

    # --- Parâmetros da Carteira de Crédito ---
    NUM_ATIVOS = 50             # Número de contrapartes na carteira
    EXPOSICAO_INICIAL = 1_000_000.0 # Exposição média por ativo (R$)
    
    # --- Parâmetros de Correlação (Cópulas) ---
    TIPO_COPULA = 'clayton'     # Tipo de cópula: 'clayton', 'gumbel', 'gaussian'
    THETA_COPULA = 2.5          # Parâmetro de dependência da cópula (Clayton > 0)

    # --- Parâmetros de Ativos Individuais (Merton Jump-Diffusion) ---
    DRIFT_ATIVO = 0.08          # Retorno esperado do ativo
    VOLATILIDADE_ATIVO = 0.25   # Volatilidade idiossincrática
    BETA_SISTEMICO = 1.2        # Sensibilidade ao fator macro (CAPM-like)
    
    # --- Parâmetros de Saltos nos Ativos (Merton) ---
    LAMBDA_JUMP_ATIVO = 0.1     # Intensidade de saltos (1 a cada 10 anos)
    MU_JUMP_ATIVO = -0.20       # Média do tamanho do salto (queda de 20%)
    SIGMA_JUMP_ATIVO = 0.10     # Volatilidade do tamanho do salto
    
    # --- Parâmetros de Default ---
    BARREIRA_DEFAULT = 0.4      # Fração do valor inicial que dispara default (Merton estrutural)
    LGD_MEDIA = 0.60            # Loss Given Default média (60%)
    LGD_BETA_A = 2.0            # Parâmetro Alpha da distribuição Beta para LGD
    LGD_BETA_B = 1.5            # Parâmetro Beta da distribuição Beta para LGD

    # --- Parâmetros de EVT (Extreme Value Theory) ---
    LIMIAR_EVT = 0.95           # Quantil a partir do qual ajustamos a GPD (95%)
