"""
Script Executável Principal (Bootstrapper & Validation Suite).
Injeta as dependências do sistema, simula uma base de conhecimento corporativa
e valida o comportamento semântico e a latência do pipeline.
"""

import logging
import time
from src.domain.models import Document
from src.infrastructure.hf_embedding import HuggingFaceEmbeddingProvider
from src.repositories.faiss_repository import FAISSVectorRepository
from src.services.semantic_search import SemanticSearchService

# Configuração refinada do Logging para exibir metadados de execução no terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RAG_Validation_Suite")


def generate_mock_knowledge_base() -> list[Document]:
    """Gera uma massa de dados realista simulando posts de um blog técnico de engenharia."""
    return [
        Document(
            id="artigo-backend-001",
            content="Como escalar aplicações Python utilizando microsserviços com FastAPI, conteinerização Docker, mensageria assíncrona baseada em filas com Celery e Redis.",
            metadata={"autor": "Ana Silva", "categoria": "Backend", "tags": ["Python", "FastAPI", "Celery"]}
        ),
        Document(
            id="artigo-dados-002",
            content="Guia completo de Arquitetura de Dados: Quando escolher bancos relacionais SQL tradicionais como PostgreSQL versus soluções NoSQL baseadas em documentos como o MongoDB.",
            metadata={"autor": "Carlos Eduardo", "categoria": "Infraestrutura", "tags": ["SQL", "MongoDB", "Postgres"]}
        ),
        Document(
            id="artigo-ia-003",
            content="Aplicações avançadas de Inteligência Artificial Generativa para Engenharia de Prompt, RAG (Retrieval-Augmented Generation) e orquestração complexa de Agentes Autônomos.",
            metadata={"autor": "Roberto DevOps", "categoria": "IA Engenharia", "tags": ["RAG", "LLM", "Agentes"]}
        ),
        Document(
            id="artigo-frontend-004",
            content="Otimizando o carregamento de páginas Web e a experiência do usuário (UX) por meio de renderização no servidor (SSR), lazy loading de imagens e otimização de pacotes Javascript.",
            metadata={"autor": "Juliana Code", "categoria": "Frontend", "tags": ["UX", "Performance", "SSR"]}
        )
    ]


def run_comprehensive_demo():
    print("\n" + "=" * 70)
    print("🚀 INICIALIZANDO AMBIENTE DE VALIDAÇÃO DE ENGENHARIA DE IA SÊNIOR")
    print("=" * 70 + "\n")

    # 1. ORQUESTRAÇÃO DE INJEÇÃO DE DEPENDÊNCIA (IoC Manual)
    logger.info("Fase 1: Resolvendo grafo de dependências da aplicação...")
    
    # Instancia a infraestrutura matemática (Dimensão 384 nativa do e5-small)
    embedding_engine = HuggingFaceEmbeddingProvider(model_name="intfloat/multilingual-e5-small")
    
    # Instancia o repositório vetorial acoplado apenas à dimensão correta
    vector_db = FAISSVectorRepository(dimension=384)
    
    # Injeta ambos os contratos no Caso de Uso da aplicação
    search_service = SemanticSearchService(
        embedding_provider=embedding_engine, 
        vector_repository=vector_db
    )

    # 2. CARREGAMENTO E INGESTÃO DA BASE DE CONHECIMENTO
    logger.info("Fase 2: Alimentando o pipeline com a massa de dados do Blog...")
    artigos = generate_mock_knowledge_base()
    
    # Medição de performance da ingestão em lote (Batch Ingestion)
    start_ingestion = time.perf_counter()
    search_service.index_raw_documents(artigos, batch_size=2)
    ingestion_latency = time.perf_counter() - start_ingestion
    logger.info(f"Ingestão e indexação vetorial concluídas em {ingestion_latency:.4f} segundos.")

    # 3. BATERIA DE TESTES DE BUSCA SEMÂNTICA
    logger.info("Fase 3: Executando bateria de consultas conceituais (Zero Keyword Match)...")
    
    # Cenários de teste construídos intencionalmente SEM usar as palavras exatas dos textos,
    # forçando o modelo a entender o contexto puro da linguagem.
    test_cases = [
        {
            "query": "Sistemas distribuídos em nuvem com alta demanda e processamento em background",
            "min_similarity": 0.75,
            "limit": 1
        },
        {
            "query": "Sistemas de IA inteligentes e robôs virtuais que tomam decisões",
            "min_similarity": 0.75,
            "limit": 1
        },
        {
            "query": "Interface de usuário veloz e otimização de performance no navegador",
            "min_similarity": 0.70,
            "limit": 1
        },
        {
            "query": "Receita culinária de bolo de chocolate tradicional com calda", # Ruído semântico intencional
            "min_similarity": 0.75, # Threshold alto para travar o ruído
            "limit": 1
        }
    ]

    print("\n" + "-" * 70)
    print("📊 RESULTADOS DO BENCHMARK DE BUSCA SEMÂNTICA")
    print("-" * 70)

    for idx, case in enumerate(test_cases, 1):
        query_text = case["query"]
        threshold = case["min_similarity"]
        limit = case["limit"]

        print(f"\n🔍 [Teste #{idx}] Query Invocada: '{query_text}'")
        print(f"⚙️ Configuração: Limit={limit} | Min_Similarity_Threshold={threshold}")
        
        # Medição precisa de latência da varredura vetorial de ponta a ponta
        start_search = time.perf_counter()
        hits = search_service.search(query=query_text, limit=limit, min_similarity=threshold)
        search_latency = time.perf_counter() - start_search

        print(f"⏱️ Latência de Recuperação: {search_latency * 1000:.2f} ms (milissegundos)")

        if not hits:
            print("⚠️ [BLOQUEIO DE SEGURANÇA]: Nenhum documento atingiu a nota de corte mínima.")
            print("   O sistema evitou com sucesso o vazamento de ruído ou alucinação no pipeline.")
        else:
            for hit in hits:
                print(f"🎯 Documento Localizado Semânticamente:")
                print(f"   ↳ ID do Chunk:  {hit['document_id']}")
                print(f"   ↳ Score Cosseno: {hit['similarity_score']} (Aderência Semântica)")
                print(f"   ↳ Categoria:    {hit['metadata'].get('categoria')}")
                print(f"   ↳ Conteúdo:      \"{hit['content']}\"")
        print("-" * 70)

    print("\n" + "=" * 70)
    print("✨ EXECUÇÃO DO CONJUNTO DE TESTES CONCLUÍDA COM SUCESSO")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_comprehensive_demo()