from datetime import date
from sqlalchemy import String, Date, Text
from sqlalchemy.orm import Mapped, mapped_column
from src.config.database import Base

class BookModel(Base):
    """
    Entidade ORM que mapeia a tabela 'books' no banco de dados relacional.
    Adota a convenção de nomenclatura estrita e tipagem estática (PEP 484).
    """
    __tablename__ = "books"

    # Chave primária auto-incremental e indexada para otimização de joins/lookups futuros
    id: Mapped[int] = mapped_column(
        primary_key=True, 
        autoincrement=True, 
        index=True,
        description="Identificador único do livro"
    )
    
    # Campo indexado. Como o requisito exige busca por título, o índice acelera as consultas
    titulo: Mapped[str] = mapped_column(
        String(255), 
        nullable=False, 
        index=True,
        description="Título completo da obra"
    )
    
    # Campo indexado. Essencial para otimizar filtros baseados no autor
    autor: Mapped[str] = mapped_column(
        String(255), 
        nullable=False, 
        index=True,
        description="Nome do autor da publicação"
    )
    
    data_publicacao: Mapped[date] = mapped_column(
        Date, 
        nullable=False,
        description="Data de lançamento/publicação da obra"
    )
    
    # Utiliza Text em vez de String(X) para garantir suporte a sinopses e resumos extensos
    resumo: Mapped[str] = mapped_column(
        Text, 
        nullable=False,
        description="Breve resumo, sinopse ou abstract do livro"
    )