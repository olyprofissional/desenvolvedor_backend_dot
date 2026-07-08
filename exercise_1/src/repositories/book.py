from typing import Sequence, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from src.models.book import BookModel
from src.schemas.book import BookCreate

class BookRepository:
    """
    Abstrai e centraliza a lógica de acesso a dados para a entidade BookModel.
    Garante o desacoplamento entre a infraestrutura de persistência (SQLAlchemy) 
    e os contratos de transporte de dados (FastAPI Routers).
    """

    def __init__(self, db: AsyncSession) -> None:
        """
        Injeta a sessão assíncrona do banco de dados necessária para as operações.
        """
        self.db = db

    async def create(self, book_in: BookCreate) -> BookModel:
        """
        Converte o contrato de entrada (Schema) para a entidade do banco de dados (Model),
        efetua a persistência de forma assíncrona e retorna o objeto sincronizado.
        """
        # Desempacota os dados validados do Pydantic diretamente no construtor do SQLAlchemy
        db_book = BookModel(**book_in.model_dump())
        
        self.db.add(db_book)
        await self.db.commit()
        
        # Recarrega os atributos gerados pelo banco (como o ID auto-incremental) 
        # antes de retornar o objeto para a camada superior
        await self.db.refresh(db_book)
        return db_book

    async def get_all(
        self, 
        titulo: Optional[str] = None, 
        autor: Optional[str] = None
    ) -> Sequence[BookModel]:
        """
        Recupera os livros cadastrados aplicando filtros dinâmicos baseados nas
        regras de busca textual parcial (busca por correspondência ILIKE).
        
        Retorna uma sequência tipada de instâncias do BookModel.
        """
        # Constrói a query base usando a sintaxe declarativa do SQLAlchemy 2.0
        query = select(BookModel)

        # Aplicação dinâmica de filtros baseada nas entradas opcionais.
        # O método .ilike() traduz para 'ILIKE %termo%' em bancos relacionais robustos,
        # garantindo que buscas por 'ia', 'IA' ou 'Ia' tragam o mesmo resultado (Case-Insensitive).
        if titulo:
            query = query.where(BookModel.titulo.ilike(f"%{titulo}%"))
        
        if autor:
            query = query.where(BookModel.autor.ilike(f"%{autor}%"))

        # Executa a query de forma assíncrona, liberando a thread durante a espera do I/O
        result = await self.db.execute(query)
        
        # .scalars().all() extrai diretamente as instâncias de BookModel da estrutura de tuplas do resultado
        return result.scalars().all()