import pytest
from httpx import AsyncClient

# Configuração necessária para indicar ao pytest que todos os testes deste arquivo são corrotinas assíncronas
pytestmark = pytest.mark.asyncio

# ==============================================================================
# CENÁRIOS DE SUCESSO (Caminho Feliz)
# ==============================================================================

async def test_create_book_successfully(client: AsyncClient) -> None:
    """Garante que um payload válido resulta no cadastro do livro com status 201."""
    payload = {
        "titulo": "Arquitetura Limpa",
        "autor": "Robert C. Martin",
        "data_publicacao": "2018-05-08",
        "resumo": "Uma visão aprofundada sobre as estruturas de componentes de software e regras de design."
    }
    response = await client.post("/books", json=payload)
    
    assert response.status_code == 201
    data = response.json()
    assert data["titulo"] == payload["titulo"]
    assert data["autor"] == payload["autor"]
    assert "id" in data  # Valida que o banco gerou a chave primária auto-incremental


async def test_get_books_without_filters(client: AsyncClient) -> None:
    """Valida a listagem geral de livros quando nenhum parâmetro de busca é informado."""
    # Insere uma massa de dados preliminar
    await client.post("/books", json={"titulo": "Livro Um", "autor": "Autor A", "data_publicacao": "2026-01-01", "resumo": "Resumo longo do livro um"})
    await client.post("/books", json={"titulo": "Livro Dois", "autor": "Autor B", "data_publicacao": "2026-02-01", "resumo": "Resumo longo do livro dois"})

    response = await client.get("/books")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2


async def test_get_books_filter_by_titulo_case_insensitive(client: AsyncClient) -> None:
    """Verifica se o filtro por título funciona com correspondência parcial e ignorando caixa alta/baixa."""
    await client.post("/books", json={"titulo": "Engenharia de Inteligência Artificial", "autor": "John", "data_publicacao": "2026-01-01", "resumo": "Resumo longo da obra"})
    
    # Executa a busca enviando o termo em caixa baixa e parcial 'inteligência'
    response = await client.get("/books?titulo=inteligência")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["titulo"] == "Engenharia de Inteligência Artificial"


# ==============================================================================
# CENÁRIOS DE EXCEÇÃO (Validações de Regra de Negócio)
# ==============================================================================

async def test_create_book_error_empty_fields(client: AsyncClient) -> None:
    """Garante que strings vazias ou compostas apenas por espaços sejam rejeitadas pelo validador customizado."""
    payload = {
        "titulo": "    ",  # Inválido: Apenas espaços em branco
        "autor": "Machado de Assis",
        "data_publicacao": "1899-01-01",
        "resumo": "Sinopse curta"  # Inválido: Menos de 10 caracteres exigidos pelo schema
    }
    response = await client.post("/books", json=payload)
    
    # 422 Unprocessable Entity é o padrão do FastAPI para erros de validação de dados
    assert response.status_code == 422


async def test_create_book_error_future_date(client: AsyncClient) -> None:
    """Garante que livros com data de publicação posterior à data atual do servidor sejam bloqueados."""
    payload = {
        "titulo": "O Livro do Futuro",
        "autor": "Viajante do Tempo",
        "data_publicacao": "2030-12-31",  # Inválido: Data no futuro
        "resumo": "Um resumo contendo caracteres suficientes para validação."
    }
    response = await client.post("/books", json=payload)
    assert response.status_code == 422