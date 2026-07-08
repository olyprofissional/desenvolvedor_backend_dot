from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse
from src.schemas.chat import ChatRequest
from src.services.chat_service import ChatService

# Inicialização do roteador dedicado a serviços cognitivos e inteligência artificial
router = APIRouter(
    prefix="/chat",
    tags=["Inteligência Artificial"]
)

# Instanciação única do serviço de chat (Padrão de escopo controlado a nível de módulo)
chat_service = ChatService()


@router.post(
    "/stream",
    summary="Interagir com o assistente especialista via Streaming",
    description=(
        "Envia uma pergunta sobre Python para a IA e recebe a resposta fragmentada "
        "em tempo real utilizando o padrão Server-Sent Events (SSE). Mantenha a conexão "
        "HTTP aberta para ler o fluxo de dados."
    )
)
async def stream_conversation(request: ChatRequest) -> StreamingResponse:
    """
    Controlador HTTP encarregado de orquestrar o fluxo de dados por streaming.
    Consome o gerador assíncrono do LangChain e transmite via Server-Sent Events.
    """
    
    async def event_generator():
        """
        Gerador assíncrono interno que formata os pedaços (chunks) de texto 
        conforme as diretrizes estritas do protocolo de streaming W3C SSE.
        """
        try:
            # Consome o stream assíncrono do motor LCEL
            async for chunk in chat_service.stream_chat(
                user_input=request.message,
                session_id=request.session_id
            ):
                # O padrão SSE exige que cada pedaço de informação comece com 'data: '
                # e termine com duas quebras de linha ('\n\n') para descarregar o buffer do cliente.
                yield f"data: {chunk}\n\n"
                
        except Exception as e:
            # Em caso de falha catastrófica durante a geração técnica, o erro é transmitido
            # no próprio canal de dados de forma tratada, sem derrubar a API.
            yield f"data: [ERRO CRÍTICO NO STREAMING]: {str(e)}\n\n"

    # Retorna uma resposta especial com o Content-Type 'text/event-stream'
    # instruindo o navegador/cliente a tratar a resposta como um fluxo contínuo.
    return StreamingResponse(
        event_generator(), 
        media_type="text/event-stream"
    )