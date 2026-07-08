from datetime import date
from pydantic import BaseModel, Field, FieldValidationInfo, field_validator, ConfigDict

# ==============================================================================
# SCHEMA BASE (Contrato Comum)
# ==============================================================================
class BookBase(BaseModel):
    """
    Contrato base contendo as definições primitivas e metadados dos campos.
    Aplica validações de tamanho de string em tempo de parsing.
    """
    titulo: str = Field(
        ..., 
        min_length=1, 
        max_length=255, 
        description="O título completo da obra literária."
    )
    autor: str = Field(
        ..., 
        min_length=1, 
        max_length=255, 
        description="O nome do autor ou autores do livro."
    )
    data_publicacao: date = Field(
        ..., 
        description="A data exata em que o livro foi publicado (Formato: YYYY-MM-DD)."
    )
    resumo: str = Field(
        ..., 
        min_length=10, 
        description="Um resumo substancial ou sinopse da obra (Mínimo de 10 caracteres)."
    )


# ==============================================================================
# SCHEMA DE ENTRADA (Sanitização e Validação Avançada)
# ==============================================================================
class BookCreate(BookBase):
    """
    Payload de entrada para criação de livros.
    Implementa regras de negócio estritas e higienização de strings contra inputs maliciosos.
    """
    
    @field_validator("titulo", "autor", "resumo", mode="before")
    @classmethod
    def sanitizar_strings(cls, value: str) -> str:
        """
        Garante que entradas compostas apenas por espaços em branco sejam rejeitadas
        e remove espaçamentos desnecessários nas bordas (Trimming).
        """
        if isinstance(value, str):
            value_stripped = value.strip()
            if not value_stripped:
                raise ValueError("O campo não pode ser vazio ou conter apenas espaços em branco.")
            return value_stripped
        return value

    @field_validator("data_publicacao")
    @classmethod
    def validar_data_nao_futura(cls, value: date) -> date:
        """
        Regra de Negócio: Impede o cadastro de livros com datas de publicação no futuro.
        Baseia-se na data atual do servidor para validação.
        """
        if value > date.today():
            raise ValueError("A data de publicação não pode ser uma data futura.")
        return value

    # Configuração de exemplo rico para a interface do Swagger UI
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "titulo": "Clean Code",
                "autor": "Robert C. Martin",
                "data_publicacao": "2008-08-01",
                "resumo": "Manual de boas práticas de engenharia de software para criar código limpo e sustentável."
            }
        }
    )


# ==============================================================================
# SCHEMA DE SAÍDA (Serialização Segura)
# ==============================================================================
class BookResponse(BookBase):
    """
    Payload de saída retornado pela API.
    Inclui os dados gerados internamente pela infraestrutura (Ex: ID do banco).
    """
    id: int

    # Configuração estrita do Pydantic V2 para mapeamento direto do ORM (SQLAlchemy)
    model_config = ConfigDict(from_attributes=True)