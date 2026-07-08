from typing import AsyncIterator, Dict
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage

from src.config.settings import settings
from src.services.prompts import CHAT_PROMPT_TEMPLATE

# ==============================================================================
# GERENCIAMENTO DE MEMÓRIA STATEFUL EM MEMÓRIA
# ==============================================================================
class InMemoryChatHistory(BaseChatMessageHistory):
    """
    Implementação estrita e leve para armazenamento de histórico de mensagens em memória.
    Herda de BaseChatMessageHistory para total compatibilidade com o ecossistema LangChain Core.
    """
    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []

    def add_messages(self, messages: list[BaseMessage]) -> None:
        """Adiciona um lote de mensagens ao histórico da sessão."""
        self.messages.extend(messages)

    def clear(self) -> None:
        """Limpa o histórico de mensagens da sessão atual."""
        self.messages = []


# Dicionário global para armazenar os históricos indexados por ID de Sessão (Session ID)
# Em produção, este dicionário seria facilmente substituído por um repositório Redis.
_session_storage: Dict[str, InMemoryChatHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """
    Função de fábrica (Factory) que recupera ou cria um histórico de chat isolado 
    com base no identificador exclusivo fornecido pelo cliente da API.
    """
    if session_id not in _session_storage:
        _session_storage[session_id] = InMemoryChatHistory()
    return _session_storage[session_id]


# ==============================================================================
# CORE ENGINE - ORQUESTRADOR DO CHATBOT (LCEL)
# ==============================================================================
class ChatService:
    """
    Serviço encapsulado encarregado de gerenciar o ciclo de vida, a memória contextual
    e a execução lógica do pipeline de IA utilizando a sintaxe moderna LCEL.
    """

    def __init__(self) -> None:
        # 1. Inicializa o modelo fundamentado da OpenAI (GPT-4) com segurança avançada
        self._model = ChatOpenAI(
            api_key=settings.OPENAI_API_KEY.get_secret_value(), # Extração segura do SecretStr
            model=settings.OPENAI_MODEL_NAME,
            temperature=settings.OPENAI_TEMPERATURE,
            streaming=True  # Habilita a LLM a enviar tokens de resposta em tempo real
        )
        
        # 2. Constrói a Chain primitiva usando operadores de pipe (|) da LCEL
        # Fluxo: Input do Usuário -> prompt template -> gpt-4 -> conversor para String pura
        self._base_chain = CHAT_PROMPT_TEMPLATE | self._model | StrOutputParser()

        # 3. Encapsula a chain primitiva adicionando persistência dinâmica de estado/memória
        self.engine = RunnableWithMessageHistory(
            runnable=self._base_chain,
            get_session_history=get_session_history,
            input_messages_key="input",          # Mapeia a entrada variável do prompt
            history_messages_key="chat_history"  # Mapeia o MessagesPlaceholder do prompt
        )

    async def execute_chat(self, user_input: str, session_id: str) -> str:
        """
        Executa uma chamada assíncrona síncrona (Aguardando o bloco de resposta completo).
        Ideal para integrações tradicionais ou testes de integração.
        """
        config = {"configurable": {"session_id": session_id}}
        response = await self.engine.ainvoke(
            {"input": user_input},
            config=config
        )
        return str(response)

    async def stream_chat(self, user_input: str, session_id: str) -> AsyncIterator[str]:
        """
        Executa a pipeline gerando um fluxo assíncrono (Streaming) de tokens em tempo real.
        Garante latência percebida próxima a zero para o cliente.
        """
        config = {"configurable": {"session_id": session_id}}
        
        # O método .astream_events ou .astream é nativo da LCEL e gerencia o buffer perfeitamente
        async for chunk in self.engine.astream(
            {"input": user_input},
            config=config
        ):
            yield chunk