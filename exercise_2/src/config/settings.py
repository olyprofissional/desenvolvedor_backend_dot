from typing import Optional
from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Centraliza e valida as variáveis de ambiente de toda a aplicação.
    Aborda infraestrutura web tradicional e credenciais do ecossistema de IA.
    """
    # --------------------------------------------------------------------------
    # INFRAESTRUTURA BASE (Exercício 1)
    # --------------------------------------------------------------------------
    PROJECT_NAME: str = "Biblioteca Virtual API & AI Chatbot"
    PROJECT_VERSION: str = "1.0.0"
    DATABASE_URL: str = "sqlite+aiosqlite:///./library.db"

    # --------------------------------------------------------------------------
    # CONFIGURAÇÕES DE IA & PROVEDORES (Exercício 2)
    # --------------------------------------------------------------------------
    # O uso de SecretStr garante criptografia em memória e impede exibição em texto limpo em logs.
    OPENAI_API_KEY: SecretStr = Field(..., description="Chave oficial de API da OpenAI para acesso ao GPT-4")
    
    # Modelo padrão a ser consumido pelo ChatService
    OPENAI_MODEL_NAME: str = "gpt-4o"  # Alternativa estável e otimizada de mercado
    OPENAI_TEMPERATURE: float = 0.2    # Baixa temperatura para respostas de programação mais determinísticas e precisas

    # --------------------------------------------------------------------------
    # OBSERVABILIDADE & TELEMETRIA (LangSmith)
    # --------------------------------------------------------------------------
    # O LangChain Core escuta essas variáveis globais para iniciar o rastreamento automaticamente
    LANGCHAIN_TRACING_V2: str = Field("false", description="Habilita ou desabilita o rastreamento no LangSmith ('true' ou 'false')")
    LANGCHAIN_API_KEY: Optional[SecretStr] = Field(None, description="Chave de acesso à plataforma LangSmith")
    LANGCHAIN_PROJECT: str = Field("chat-expert-python", description="Nome do projeto para agrupamento de traces no LangSmith")

    # Configuração para leitura automatizada do arquivo .env local
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# Instância Singleton global
settings = Settings()