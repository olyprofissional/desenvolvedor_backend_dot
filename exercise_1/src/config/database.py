from collections.abc import AsyncGenerator
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
from src.config.settings import settings

# ==============================================================================
# MOTOR DE CONEXÃO ASSÍNCRONA (Async Engine)
# ==============================================================================
# O driver 'aiosqlite' permite que operações no SQLite rodem em threads separadas,
# liberando o Event Loop do FastAPI para processar outras requisições simultaneamente.
async_engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,  # Defina como True em ambiente de desenvolvimento se precisar auditar os SQLs gerados
    connect_args={"check_same_thread": False}  # Exigência do SQLite para operar de forma multi-threaded
)

# ==============================================================================
# FÁBRICA DE SESSÕES (Session Factory)
# ==============================================================================
# Configura o gerador de sessões assíncronas.
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False  # IMPORTANTE: Evita erros de Lazy Loading ao acessar atributos após o commit em contexto assíncrono
)

# ==============================================================================
# BASE DECLARATIVA MODERNA
# ==============================================================================
class Base(DeclarativeBase):
    """
    Classe base para o mapeamento Objeto-Relacional (ORM).
    A partir do SQLAlchemy 2.0, herdar de DeclarativeBase habilita checagem estrita de tipos (mypy/pyright).
    """
    pass

# ==============================================================================
# PROVEDOR DE INJEÇÃO DE DEPENDÊNCIA (Dependency Provider)
# ==============================================================================
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Gerenciador de contexto assíncrono que abre e fecha conexões com o banco.
    Utiliza o padrão Yield para garantir que a sessão seja encerrada de forma determinística,
    prevenindo vazamento de conexões (Connection Leaks) mesmo em cenários de falha na requisição.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()