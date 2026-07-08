"""
Implementação Concreta do Provedor de Embeddings utilizando Hugging Face e PyTorch.
Este módulo gerencia o ciclo de vida do modelo local e processamento de tensores.
"""

import logging
import torch
from typing import List, Any
from transformers import AutoTokenizer, AutoModel
from src.interfaces.embedding import EmbeddingProvider

# Configuração básica de log para monitoramento de infraestrutura em produção
logger = logging.getLogger(__name__)


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """
    Provedor de embeddings baseado em modelos do Hugging Face executados localmente.
    
    Modelo Utilizado por Padrão: 'intfloat/multilingual-e5-small'
    Motivo Técnico: Modelo de última geração (SOTA) focado em eficiência e RAG multilíngue.
    Possui apenas ~118M de parâmetros, dimensão de saída estável em 384 e performance 
    comparável a modelos muito maiores, sendo perfeito para microsserviços de baixa latência.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        """
        Inicializa o tokenizador e o modelo, alocando-os dinamicamente no melhor hardware.
        """
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
        except Exception as e:
            logger.critical(f"Falha crítica ao carregar o modelo de IA {model_name}: {str(e)}")
            raise RuntimeError(f"Impossível inicializar o EmbeddingProvider: {str(e)}")

        # Coloca o modelo explicitamente em modo de avaliação.
        # Isso desativa camadas de Dropout e Batch Normalization, garantindo inferências determinísticas.
        self.model.eval()

        # Gerenciamento Dinâmico de Hardware (Aceleração Computacional)
        # Suporta: CUDA (Nvidia), MPS (Apple Silicon para desenvolvimento local) e fallback para CPU.
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.model.to(self.device)
        logger.info(f"Modelo {model_name} carregado com sucesso no dispositivo: {self.device}")

    def _mean_pooling(self, model_output: Any, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Realiza o colapso espacial dos embeddings de tokens individuais para um vetor de frase único.
        
        Por que é necessário? Modelos baseados em BERT/Transformer geram uma matriz de vetores
        (um para cada palavra/token de entrada). Para fazer busca semântica, precisamos de um único
        vetor denso que resuma o texto inteiro. O Mean Pooling calcula a média ponderada desses tokens,
        ignorando os preenchimentos (paddings) através da máscara de atenção.
        """
        # O primeiro elemento do output contém os hidden-states (tensores latentes de todos os tokens)
        token_embeddings = model_output[0] 
        
        # Expande a máscara de atenção para alinhar as dimensões com os embeddings dos tokens
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # Multiplica os embeddings pela máscara (zerando tokens de padding) e soma verticalmente
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        
        # Calcula a soma dos tokens válidos para servir de divisor (com clamp para evitar divisão por zero)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        
        return sum_embeddings / sum_mask

    def _prepare_text(self, text: str, is_query: bool) -> str:
        """
        Aplica a formatação estrita exigida por modelos de busca assimétrica (família E5).
        Passagens guardadas no banco exigem o prefixo 'passage: ' e buscas exigem 'query: '.
        """
        prefix = "query: " if is_query else "passage: "
        return f"{prefix}{text.strip()}"

    def generate_embedding(self, text: str, is_query: bool = False) -> List[float]:
        """Gera o embedding para um texto único reaproveitando o fluxo otimizado de lote."""
        if not text or not text.strip():
            return [0.0] * self.model.config.hidden_size # Fallback seguro para strings vazias
            
        return self.generate_embeddings_batch([text], is_query=is_query)[0]

    def generate_embeddings_batch(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        Vetoriza uma lista de textos em lote aplicando normalização geométrica.
        Altamente performático para execuções em pipelines assíncronos e processamento em lote (ETL).
        """
        if not texts:
            return []

        # 1. Preparação e sanitização dos textos com os prefixos regulamentados do modelo
        prepared_texts = [self._prepare_text(t, is_query) for t in texts]

        # 2. Tokenização: Converte texto em IDs numéricos (tensores) inteligíveis pelo modelo
        encoded_input = self.tokenizer(
            prepared_texts,
            padding=True,          # Preenche dinamicamente textos menores para igualar o tamanho do lote
            truncation=True,       # Corta textos que excedam o limite máximo do modelo (geralmente 512 tokens)
            max_length=512,
            return_tensors="pt"    # Retorna tensores nativos do PyTorch
        ).to(self.device)

        # 3. Inferência Matemática com Bloqueio de Gradiente
        # O gerenciador de contexto 'torch.no_grad()' desativa o grafo de retropropagação (backpropagation).
        # Isso reduz o consumo de memória RAM/VRAM em mais de 50% e acelera drasticamente a velocidade de predição.
        with torch.no_grad():
            model_output = self.model(**encoded_input)

        # 4. Agrupamento Semântico via Mean Pooling
        embeddings = self._mean_pooling(model_output, encoded_input["attention_mask"])

        # 5. Normalização L2 (Mapeamento Geométrico na Esfera Unitária)
        # Essencial para RAG: Dividindo o vetor pela sua norma euclidiana, garantimos que a distância 
        # linear entre dois vetores passe a ser puramente dependente do seu ângulo (Similaridade de Cosseno).
        # Isso transforma buscas matemáticas complexas em operações lineares ultra velozes (Produto Escalar).
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        # 6. Desalocação de memória de hardware e conversão para tipos primitivos do Python
        return embeddings.cpu().tolist()