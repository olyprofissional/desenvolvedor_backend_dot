"""
Contrato abstrato para Provedores de Embeddings.
Garante o desacoplamento de bibliotecas de Machine Learning da lógica de negócio.
"""

from abc import ABC, abstractmethod
from typing import List


class EmbeddingProvider(ABC):
    """
    Interface Abstrata (Strategy Pattern) para geração de vetores densos.
    Toda integração com LLMs ou modelos locais de embeddings deve herdar desta classe.
    """

    @abstractmethod
    def generate_embedding(self, text: str, is_query: bool = False) -> List[float]:
        """
        Gera a representação vetorial (embedding) para um único bloco de texto.

        Args:
            text (str): O texto a ser convertido em vetor.
            is_query (bool): Identifica se o texto é uma busca (query) ou um documento (passage).
                             Crucial para modelos de embeddings assimétricos.

        Returns:
            List[float]: Lista de floats representando o vetor na dimensão do modelo.
        """
        pass

    @abstractmethod
    def generate_embeddings_batch(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        Gera representações vetoriais para múltiplos blocos de texto em um único lote.
        Esta abordagem é altamente recomendada para otimização de I/O e uso de paralelismo (CPU/GPU).

        Args:
            texts (List[str]): Lista de textos a serem vetorizados.
            is_query (bool): Identifica se os textos são consultas ou passagens de conteúdo.

        Returns:
            List[List[float]]: Matriz onde cada linha corresponde ao embedding do respectivo texto de entrada.
        """
        pass