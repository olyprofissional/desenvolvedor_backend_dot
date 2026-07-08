from collections.abc import AsyncGenerator
import pytest
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from main import app
from src.config.database import Base, get_db

# Definição de um banco de dados SQLite assíncrono estritamente em memória
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

# Criação do engine de testes
async_test_engine = create_async_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False}
)

# Fábrica de sessões de testes
AsyncTestSessionLocal = async_sessionmaker(
    bind=async_test_engine,
    class_=AsyncSession,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False
)

@pytest.fixture(scope="function")
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Fixture que gerencia o ciclo de vida do banco de dados para cada teste.
    Cria as tabelas antes da execução do teste e limpa tudo imediatamente após o término,
    garantindo que um caso de teste nunca contamine o estado do outro (Idempotência).
    """
    async with async_test_engine.begin() as conn:
        # Cria a estrutura de tabelas dinamicamente na memória
        await conn.run_sync(Base.metadata.create_all)
    
    async with AsyncTestSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()
            
    async with async_test_engine.begin() as conn:
        # Destrói as tabelas para liberar a memória e limpar o ambiente
        await conn.run_sync(Base.metadata.drop_all)


@pytest.fixture(scope="function")
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """
    Gera um cliente HTTP assíncrono para interagir com os endpoints da API.
    Utiliza o recurso de 'dependency_overrides' do FastAPI para injetar a sessão
    de banco de dados de teste de forma transparente.
    """
    # Sobrescreve a dependência real de banco de dados pela sessão isolada de testes
    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    
    # Inicializa o cliente HTTP assíncrono usando o transporte ASGI nativo do FastAPI
    async with AsyncClient(
        transport=ASGITransport(app=app), 
        base_url="http://testserver"
    ) as async_client:
        yield async_client
        
    # Limpa as sobrescritas após o término do teste para não afetar o resto da aplicação
    app.dependency_overrides.clear()