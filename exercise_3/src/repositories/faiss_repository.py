"""
Implementação Concreta do Repositório Vetorial utilizando FAISS (Facebook AI Similarity Search).
Provê busca semântica por vizinhos mais próximos (KNN) com segurança para concorrência (Thread-Safe).
"""

import logging
import threading
import faiss
import numpy as np
from typing import List, Dict, Tuple, Optional
from src.domain.models import Document
from src.interfaces.vector_store import VectorStoreRepository

logger = logging.getLogger(__name__)


class FAISSVectorRepository(VectorStoreRepository):
    """
    Engine de indexação vetorial de alta velocidade em memória via FAISS.
    
    Tipo de Índice Utilizado: faiss.IndexFlatIP (Inner Product)
    Justificativa Matemática: Como nosso provedor de infraestrutura (HuggingFace) já aplica
    a normalização L2 nos vetores gerados, o Produto Escalar (Inner Product) calculado pelo FAISS
    torna-se matematicamente idêntico à Similaridade de Cosseno.
    
    A equação de similaridade reduz-se a:
    $$ \text{Similarity}(\mathbf{u}, \mathbf{v}) = \mathbf{u} \cdot \mathbf{v} $$
    
    Isso elimina a necessidade de recalcular as normas Euclidiana em tempo de execução, 
    permitindo varreduras na memória em velocidade de hardware pura (SIMD).
    """

    def __init__(self, dimension: int = 384):
        """
        Inicializa a estrutura do FAISS e as tabelas de lookup internas.
        """
        self.dimension = dimension
        
        # Criação do índice baseado em produto interno bruto (exato/flat)
        self.index = faiss.IndexFlatIP(self.dimension)
        
        # Tabela de Lookup para associar o ID autoincremental do FAISS ao Objeto Documento do Domínio
        self._id_to_document_map: Dict[int, Document] = {}
        self._current_id = 0
        
        # Mecanismo de concorrência: Garante atomicidade em operações de leitura/escrita simultâneas
        self._lock = threading.Lock()
        
        logger.info(f"Indexador FAISS inicializado com sucesso para vetores de {self.dimension} dimensões.")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Injeta e indexa uma lista de documentos na base de dados vetorial.
        Garante a manipulação correta dos tipos primitivos do NumPy exigidos pelo binário do FAISS.
        """
        if not documents:
            return

        valid_embeddings: List[List[float]] = []
        temporary_map: Dict[int, Document] = {}

        # O uso do Lock impede que duas threads tentem incrementar o '_current_id' ou modificar o mapa ao mesmo tempo
        with self._lock:
            for doc in documents:
                if not doc.has_embedding():
                    logger.error(f"Falha de Ingestão: O documento [{doc.id}] não passou pelo pipeline de embeddings.")
                    raise ValueError(f"O documento com ID '{doc.id}' necessita de embeddings válidos para indexação.")
                
                # Validação de consistência dimensional defensiva
                if len(doc.embedding) != self.dimension:
                    raise ValueError(
                        f"Incompatibilidade Dimensional no documento [{doc.id}]. "
                        f"Esperado: {self.dimension}, Recebido: {len(doc.embedding)}"
                    )

                valid_embeddings.append(doc.embedding)
                temporary_map[self._current_id] = doc
                self._current_id += 1

            # O FAISS exige que a matriz de dados seja estritamente float32 e contígua em memória (C-contiguous)
            vectors_np = np.array(valid_embeddings, dtype=np.float32)
            if not vectors_np.flags['C_CONTIGUOUS']:
                vectors_np = np.ascontiguousarray(vectors_np)

            try:
                # Ingestão de baixo nível na memória do FAISS
                self.index.add(vectors_np)
                
                # Atualização atômica do mapa de lookup do domínio
                self._id_to_document_map.update(temporary_map)
                logger.info(f"Sucesso: {len(documents)} novos documentos injetados no repositório vetorial.")
                
            except Exception as e:
                logger.critical(f"Erro crítico ao persistir vetores no buffer C++ do FAISS: {str(e)}")
                raise RuntimeError(f"Falha interna da engine FAISS: {str(e)}")

    def similarity_search(self, query_vector: List[float], top_k: int = 3) -> List[Tuple[Document, float]]:
        """
        Executa a busca semântica por vizinhos mais próximos (K-NN).
        Retorna as entidades originais de domínio associadas aos seus respectivos scores de similaridade.
        """
        if not query_vector:
            return []

        # Validação de segurança dimensional para a query
        if len(query_vector) != self.dimension:
            logger.warning(f"Dimensão da Query inválida ({len(query_vector)}). Ignorando busca.")
            return []

        # Bloqueio de leitura para proteger contra mutações de dados na tabela de lookup durante a busca
        with self._lock:
            total_indexed = self.index.ntotal
            if total_indexed == 0:
                return []

            # Trata casos onde o usuário pede mais vizinhos do que o total de elementos existentes na base
            k = min(top_k, total_indexed)

            # Formata o vetor da query como uma matriz 2D contendo 1 linha e N colunas (float32)
            query_np = np.array([query_vector], dtype=np.float32)

            # Executa a busca vetorial de alta performance. 
            # D = Matriz de Distâncias/Scores, I = Matriz de Índices Inteiros correspondentes
            scores, indices = self.index.search(query_np, k)

        results: List[Tuple[Document, float]] = []

        # Faz o unpack da primeira (e única) linha de resultados
        for score, idx in zip(scores[0], indices[0]):
            # O FAISS retorna -1 se o indexador não possuir vizinhos suficientes para preencher o 'k' requisitado
            if idx == -1:
                continue

            # Recupera a entidade de domínio de volta através do mapeamento de IDs
            document = self._id_to_document_map.get(int(idx))
            if document:
                # Retorna o par ordenado (Entidade, Score de Cosseno)
                results.append((document, float(score)))

        return results