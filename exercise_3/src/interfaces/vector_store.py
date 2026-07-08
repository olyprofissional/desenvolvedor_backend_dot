"""
Contrato abstrato para Repositórios Vetoriais.
Isola a engine matemática ou banco de dados vetorial do restante da aplicação.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple
from src.domain.models import Document


class VectorStoreRepository(ABC):
    """
    Interface Abstrata (Repository Pattern) para persistência e recuperação vetorial.
    Abstrai as operações de busca por vizinhos mais próximos (KNN / ANN).
    """

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """
        Indexa uma lista de documentos já vetorizados na estrutura do banco de vetores.

        Args:
            documents (List[Document]): Lista de entidades contendo texto, metadados e seus embeddings.

        Raises:
            ValueError: Se algum documento não possuir embeddings gerados pré-indexação.
        """
        pass

    @abstractmethod
    def similarity_search(self, query_vector: List[float], top_k: int = 3) -> List[Tuple[Document, float]]:
        """
        Executa a busca por similaridade semântica (K-Nearest Neighbors) utilizando o vetor da consulta.

        Args:
            query_vector (List[float]): O embedding da consulta gerado pelo EmbeddingProvider.
            top_k (int): Quantidade de documentos mais relevantes a serem retornados.

        Returns:
            List[Tuple[Document, float]]: Lista de tuplas, onde cada elemento contém a entidade Document 
                                          e seu respectivo score de similaridade (ex: distância de cosseno).
        """
        pass