from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    """
    Contrato de entrada para interações com o assistente de IA.
    Exige a pergunta atual e o token de sessão para resgate do histórico contextual.
    """
    message: str = Field(
        ..., 
        min_length=1, 
        description="A pergunta, dúvida técnica ou comando em Python enviado pelo usuário."
    )
    session_id: str = Field(
        ..., 
        min_length=1, 
        description="Identificador exclusivo da sessão. Utilizado para correlacionar o histórico de mensagens."
    )

    # Exemplo rico para documentação viva e interativa no Swagger
    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Como criar uma lista em Python?",
                "session_id": "session-user-uuid-999"
            }
        }
    }