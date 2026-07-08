from typing import Optional, Sequence
from fastapi import APIRouter, Depends, status, Query
from sqlalchemy.ext.asyncio import AsyncSession

from src.config.database import get_db
from src.repositories.book import BookRepository
from src.schemas.book import BookCreate, BookResponse

# Inicializa o roteador com prefixo e tags organizadas para o Swagger UI
router = APIRouter(
    prefix="/books",
    tags=["Livros"]
)

# ==============================================================================
# ENDPOINT: CADASTRO DE LIVROS (POST)
# ==============================================================================
@router.post(
    "", 
    response_model=BookResponse, 
    status_code=status.HTTP_201_CREATED,
    summary="Cadastrar um novo livro",
    description="Recebe os dados validados de uma obra literária e realiza a persistência assíncrona no banco de dados."
)
async def create_book(
    book_in: BookCreate, 
    db: AsyncSession = Depends(get_db)
) -> BookResponse:
    """
    Controlador HTTP para criação de registros. 
    Injeta a sessão do banco e delega a regra para o repositório.
    """
    repository = BookRepository(db)
    new_book = await repository.create(book_in)
    return new_book


# ==============================================================================
# ENDPOINT: CONSULTA DE LIVROS COM FILTROS (GET)
# ==============================================================================
@router.get(
    "", 
    response_model=Sequence[BookResponse], 
    status_code=status.HTTP_200_OK,
    summary="Consultar acervo de livros",
    description="Retorna a listagem de livros cadastrados. Permite filtros parciais e insensíveis a maiúsculas (Case-Insensitive) por título ou autor."
)
async def read_books(
    titulo: Optional[str] = Query(None, description="Parte do título do livro para busca parcial (Ex: 'clean')"),
    autor: Optional[str] = Query(None, description="Parte do nome do autor para busca parcial (Ex: 'martin')"),
    db: AsyncSession = Depends(get_db)
) -> Sequence[BookResponse]:
    """
    Controlador HTTP para recuperação de registros.
    Aplica filtros dinâmicos de forma performática através do repositório de dados.
    """
    repository = BookRepository(db)
    books = await repository.get_all(titulo=titulo, autor=autor)
    return books