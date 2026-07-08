from unittest.mock import patch
import pytest
from httpx import AsyncClient

# Sinaliza ao pytest que todas as funções deste arquivo são corrotinas assíncronas
pytestmark = pytest.mark.asyncio


# ==============================================================================
# MOCK DE GENERATOR PARA STREAMING
# ==============================================================================
async def mock_stream_chat(user_input: str, session_id: str):
    """
    Simula o comportamento do gerador assíncrono do ChatService (LangChain).
    Retorna pedaços (chunks) de texto de forma sequencial, emulando a resposta do GPT-4.
    """
    tokens_falsos = [
        "Para", " criar", " uma", " lista", " em", " Python,", 
        " utilize", " colchetes:", " `minha_lista = []`."
    ]
    for token in tokens_falsos:
        yield token


# ==============================================================================
# CASOS DE TESTE AUTOMATIZADOS
# ==============================================================================

@patch("src.routers.chat.chat_service.stream_chat", new_callable=lambda: mock_stream_chat)
async def test_chat_streaming_endpoint_success(mock_service, client: AsyncClient) -> None:
    """
    Garante que o endpoint de chat por streaming aceita o payload de entrada,
    estabelece o cabeçalho Server-Sent Events (SSE) correto e transmite os tokens.
    """
    payload = {
        "message": "Como criar uma lista em Python?",
        "session_id": "teste-sessao-senior-123"
    }

    # Engenharia Avançada de Teste: Para ler respostas em streaming com HTTPX,
    # NÃO utilizamos client.post() tradicional, mas sim o gerenciador de contexto client.stream().
    async with client.stream("POST", "/chat/stream", json=payload) as response:
        # 1. Valida que a requisição foi aceita com sucesso (HTTP 200 OK)
        assert response.status_code == 200
        
        # 2. Valida o cabeçalho de protocolo exigido para transmissões em tempo real (SSE)
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
        
        # 3. Consome o fluxo de dados enviado pelo FastAPI linha por linha
        linhas_recebidas = []
        async for line in response.aiter_lines():
            # Filtra linhas vazias geradas pelo protocolo de flush do SSE
            if line.strip():
                linhas_recebidas.append(line)
        
        # 4. Valida se o formato cumpre a especificação padrão do W3C para SSE ("data: <conteúdo>")
        assert len(linhas_recebidas) > 0
        assert linhas_recebidas[0].startswith("data: Para")
        assert linhas_recebidas[-1].endswith("`minha_lista = []`.")


async def test_chat_endpoint_validation_error(client: AsyncClient) -> None:
    """
    Garante que payloads malformados ou incompletos sejam barrados 
    pela camada de schemas (Pydantic V2) antes de acionar o motor de IA.
    """
    # Payload inválido: ausência do campo obrigatório 'session_id'
    payload = {
        "message": "Qual é a PEP 8?"
    }
    
    response = await client.post("/chat/stream", json=payload)
    
    # Valida que o erro de validação padrão do FastAPI foi disparado
    assert response.status_code == 422