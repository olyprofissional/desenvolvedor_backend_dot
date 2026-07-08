from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Gerencia as configurações globais da aplicação.
    Valores padrão são definidos aqui, mas podem ser sobrescritos por um arquivo .env
    """
    PROJECT_NAME: str = "Biblioteca Virtual API"
    PROJECT_VERSION: str = "1.0.0"
    
    # URL do Banco de Dados utilizando o driver assíncrono para SQLite
    DATABASE_URL: str = "sqlite+aiosqlite:///./library.db"

    # Configuração para leitura automática de arquivos .env, se presentes
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# Instância única (Singleton) para ser importada por todo o projeto
settings = Settings()