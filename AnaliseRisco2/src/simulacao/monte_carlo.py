# src/simulacao/monte_carlo.py
import numpy as np
from src.equacoes.sde_sistemica import SDESistemica
from src.equacoes.sde_ativos import SDEAtivos
from src.estatistica.copulas import GeradorCopulas

class MotorMonteCarlo:
    """
    Orquestra a simulação de Monte Carlo para o sistema de risco de crédito.
    Integra SDEs sistêmicas, dinâmica de ativos e estrutura de dependência.
    """
    def __init__(self, config):
        self.config = config
        self.sde_sistemica = SDESistemica(config)
        self.sde_ativos = SDEAtivos(config)
        self.copulas = GeradorCopulas(config)

    def executar(self):
        """
        Executa a simulação completa em lotes para otimização de memória.
        
        Retorna:
            dict contendo:
            - 'perdas': Array de perdas totais por cenário.
            - 'fator_sistemico': Trajetórias do fator macro (amostra ou total).
            - 'num_defaults': Número de defaults por cenário.
        """
        try:
            from tqdm import tqdm
        except ImportError:
            # Fallback simples se tqdm não estiver instalado
            def tqdm(iterable, desc=None, total=None):
                print(f"{desc}...")
                return iterable

        print("Iniciando Simulação de Monte Carlo (Otimizada)...")
        
        num_simulacoes = self.config.NUM_SIMULACOES
        tamanho_lote = getattr(self.config, 'TAMANHO_LOTE', 1000)
        
        # Arrays para acumular resultados leves
        todas_perdas = []
        todos_defaults = []
        
        # Para o fator sistêmico, podemos guardar tudo se couber na memória (10k x 252 floats ~ 20MB)
        # Ou processar em lotes também. Vamos processar em lotes para consistência.
        todos_fatores_sistemicos = []
        
        # Loop em lotes
        for i in tqdm(range(0, num_simulacoes, tamanho_lote), desc="Simulando Lotes", total=(num_simulacoes + tamanho_lote - 1) // tamanho_lote):
            # Tamanho do lote atual (pode ser menor no último)
            n_atual = min(tamanho_lote, num_simulacoes - i)
            
            # 1. Simular Fator Sistêmico (Macro) para o lote
            X_t_lote = self.sde_sistemica.simular(n_sim=n_atual)
            todos_fatores_sistemicos.append(X_t_lote)
            
            # 2. Gerar Resíduos Correlacionados (Cópulas) para o lote
            dW_ativos_lote = self.copulas.gerar_residuos_correlacionados(n_sim=n_atual)
            
            # 3. Simular Valor dos Ativos (Acoplado ao Macro) para o lote
            A_t_lote = self.sde_ativos.simular(X_t_lote, dW_ativos_lote)
            
            # 4. Calcular Perdas e Defaults para o lote
            perdas_lote, num_defaults_lote = self._calcular_perdas(A_t_lote)
            
            # Acumular resultados
            todas_perdas.append(perdas_lote)
            todos_defaults.append(num_defaults_lote)
            
            # Liberar memória explícita (opcional, garbage collector deve cuidar)
            del dW_ativos_lote
            del A_t_lote
            
        # Concatenar resultados
        perdas_final = np.concatenate(todas_perdas)
        num_defaults_final = np.concatenate(todos_defaults)
        fator_sistemico_final = np.concatenate(todos_fatores_sistemicos)
        
        return {
            'perdas': perdas_final,
            'fator_sistemico': fator_sistemico_final,
            'ativos': None, # Removido para economizar memória (não é usado na visualização)
            'num_defaults': num_defaults_final
        }

    def _calcular_perdas(self, A_t):
        """
        Calcula as perdas baseadas no valor final dos ativos.
        Default ocorre se A_T < Barreira.
        """
        # Valor final dos ativos
        A_final = A_t[:, :, -1]
        
        # Barreira de Default (definida como fração do valor inicial)
        barreira = self.config.EXPOSICAO_INICIAL * self.config.BARREIRA_DEFAULT
        
        # Identificar Defaults
        defaults = A_final < barreira
        
        # Calcular LGD Estocástica (Beta Distribution)
        # LGD varia por cenário e por ativo
        N_SIM, N_ATIVOS = A_final.shape
        lgd = np.random.beta(
            self.config.LGD_BETA_A, 
            self.config.LGD_BETA_B, 
            size=(N_SIM, N_ATIVOS)
        )
        
        # Exposição no Default (EAD) - Assumimos valor fixo inicial por simplificação
        ead = self.config.EXPOSICAO_INICIAL
        
        # Perda Individual = Indicador_Default * EAD * LGD
        perdas_individuais = defaults * ead * lgd
        
        # Perda Total da Carteira por Cenário
        perdas_totais = np.sum(perdas_individuais, axis=1)
        
        # Contagem de Defaults
        num_defaults = np.sum(defaults, axis=1)
        
        return perdas_totais, num_defaults
