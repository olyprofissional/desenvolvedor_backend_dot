from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.config.settings import settings
from src.routers.book import router as book_router  # IMPORTANTE: Importando o módulo de rotas

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[STARTUP] Inicializando a aplicação {settings.PROJECT_NAME}...")
    yield
    print(f"[SHUTDOWN] Encerrando os serviços de forma segura...")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.PROJECT_VERSION,
    description="API assíncrona corporativa para o gerenciamento de acervos literários.",
    lifespan=lifespan
)

# Inclusão das rotas modulares da entidade de Livros
app.include_router(book_router)

@app.get("/health", tags=["Infraestrutura"], summary="Verificar saúde do sistema")
async def health_check():
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.PROJECT_VERSION
    }