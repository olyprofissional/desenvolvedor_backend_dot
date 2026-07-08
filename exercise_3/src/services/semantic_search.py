"""
Módulo de Aplicação: Caso de Uso para Busca Semântica Avançada.
Orquestra os contratos de IA e persistência, adicionando resiliência e calibração de scores.
"""

import logging
from typing import List, Dict, Any, Tuple
from src.domain.models import Document
from src.interfaces.embedding import EmbeddingProvider
from src.interfaces.vector_store import VectorStoreRepository

logger = logging.getLogger(__name__)


class SemanticSearchService:
    """
    Serviço Orquestrador que implementa as regras de aplicação para o pipeline de RAG.
    Isola os controladores de transporte (FastAPI Routers, Django Views ou Celery Workers)
    de qualquer detalhe técnico sobre algoritmos de IA.
    """

    def __init__(
        self, 
        embedding_provider: EmbeddingProvider, 
        vector_repository: VectorStoreRepository
    ):
        """
        Injeção de dependência pura baseada em contratos/interfaces (Inversão de Dependência).
        """
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository

    def index_raw_documents(self, raw_documents: List[Document], batch_size: int = 64) -> None:
        """
        Pipeline Atômico de Ingestão: Processa documentos brutos, calcula seus embeddings
        utilizando fatiamento em lotes de segurança e persiste-os no repositório vetorial.

        Args:
            raw_documents (List[Document]): Lista de entidades de domínio desprovidas de vetor.
            batch_size (int): Tamanho máximo de cada bloco enviado ao hardware por vez.
                              Evita estouros de memória (OOM).
        """
        if not raw_documents:
            logger.warning("Pipeline de Ingestão invocado com lista vazia de documentos.")
            return

        total_docs = len(raw_documents)
        logger.info(f"Iniciando ingestão em lote de {total_docs} documentos (Batch Size: {batch_size}).")

        # Fatiamento em mini-batches (Chunking defensivo em nível de aplicação)
        for i in range(0, total_docs, batch_size):
            mini_batch = raw_documents[i : i + batch_size]
            
            # Extrai apenas os conteúdos de texto para o lote atual
            batch_texts = [doc.content for doc in mini_batch]
            
            try:
                # Geração de embeddings otimizada pelo paralelismo do provedor de infraestrutura
                logger.debug(f"Processando bloco de embeddings: {i} até {min(i + batch_size, total_docs)}")
                batch_embeddings = self.embedding_provider.generate_embeddings_batch(
                    batch_texts, 
                    is_query=False
                )
                
                # Atribuição atômica dos vetores de volta para as entidades do domínio
                for doc, embedding in zip(mini_batch, batch_embeddings):
                    doc.update_embedding(embedding)
                    
                # Indexação incremental imediata no repositório vetorial
                self.vector_repository.add_documents(mini_batch)
                
            except Exception as e:
                logger.error(f"Falha catastrófica ao processar o bloco de indexação {i}-{i+batch_size}: {str(e)}")
                raise RuntimeError(f"Falha no pipeline de ingestão semântica: {str(e)}")

        logger.info(f"Pipeline concluído. {total_docs} documentos foram totalmente processados e indexados.")

    def search(self, query: str, limit: int = 3, min_similarity: float = 0.0) -> List[Dict[str, Any]]:
        """
        Pipeline de Recuperação (Retrieval): Converte a intenção do usuário em vetor,
        interroga a base vetorial e calibra os resultados filtrando por relevância mínima.

        Args:
            query (str): Texto de busca enviado pelo usuário final.
            limit (int): Número máximo de documentos relevantes (Top K).
            min_similarity (float): Threshold de similaridade (Nota de Corte). Filtra resultados
                                    com baixo casamento semântico (Valores válidos: 0.0 a 1.0).

        Returns:
            List[Dict[str, Any]]: Lista estruturada de dicionários limpos, pronta para ser
                                  diretamente serializada como JSONResponse na camada HTTP.
        """
        sanitized_query = query.strip() if query else ""
        if not sanitized_query:
            return []

        # 1. Transforma o texto da query em embedding acionando a flag de busca assimétrica
        query_vector = self.embedding_provider.generate_embedding(sanitized_query, is_query=True)

        # 2. Interroga o repositório vetorial buscando os vizinhos mais próximos
        raw_results: List[Tuple[Document, float]] = self.vector_repository.similarity_search(
            query_vector, 
            top_k=limit
        )

        formatted_results: List[Dict[str, Any]] = []

        # 3. Processamento, filtragem por nota de corte e mapeamento para DTO de saída
        for doc, score in raw_results:
            # Filtro defensivo: Se o score for menor do que o threshold estipulado, ele é descartado.
            # Em sistemas de RAG reais, scores abaixo de 0.65-0.70 com o modelo E5 costumam ser ruído.
            if score < min_similarity:
                logger.debug(f"Resultado [{doc.id}] descartado. Score {score:.4f} abaixo do threshold {min_similarity}")
                continue

            # Constrói uma estrutura limpa de transferência de dados (DTO Pattern), ocultando o array numérico
            formatted_results.append({
                "document_id": doc.id,
                "content": doc.content,
                "metadata": doc.metadata,
                "similarity_score": round(score, 4)
            })

        logger.debug(f"Busca por '{sanitized_query}' retornou {len(formatted_results)} resultados válidos pós-filtro.")
        return formatted_results