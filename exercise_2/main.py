from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.config.settings import settings
from src.routers.book import router as book_router
from src.routers.chat import router as chat_router  # IMPORTANTE: Nova importação

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[STARTUP] Inicializando a aplicação {settings.PROJECT_NAME}...")
    yield
    print(f"[SHUTDOWN] Encerrando os serviços de forma segura...")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.PROJECT_VERSION,
    description="API assíncrona corporativa integrando Persistência e IA Generativa.",
    lifespan=lifespan
)

# Acoplamento das rotas isoladas da aplicação
app.include_router(book_router)
app.include_router(chat_router)  # Injeção do ecossistema de Chatbot de IA

@app.get("/health", tags=["Infraestrutura"], summary="Verificar saúde do sistema")
async def health_check():
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.PROJECT_VERSION
    }