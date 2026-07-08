"""
Módulo de Domínio Puro do Sistema de Busca Semântica.
Este arquivo é o núcleo do software e possui ZERO dependências externas.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


class DomainException(Exception):
    """Exceção base para todas as violações de regras de negócio do sistema."""
    pass


class InvalidDocumentException(DomainException):
    """Lançada quando um documento tenta ser instanciado em um estado inválido."""
    pass


@dataclass(slots=True)
class Document:
    """
    Entidade de Domínio que representa a unidade fundamental de conhecimento (Chunk).
    
    Attributes:
        id (str): Identificador único universal do documento.
        content (str): O conteúdo textual bruto que será vetorizado e buscado.
        metadata (Dict[str, Any]): Dicionário extensível para filtros (ex: autor, data, tags).
        embedding (Optional[List[float]]): Representação vetorial densa do conteúdo.
    """
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = field(default=None, repr=False) # Oculta o vetor do repr() para evitar logs gigantes

    def __post_init__(self) -> None:
        """
        Garante a integridade dos dados na criação do objeto (Fail-Fast Principle).
        Impede estados inconsistentes no ciclo de vida da aplicação.
        """
        if not self.id or not self.id.strip():
            raise InvalidDocumentException("O identificador único (id) do documento não pode ser vazio.")
            
        if not self.content or not self.content.strip():
            raise InvalidDocumentException(f"O conteúdo do documento [{self.id}] não pode ser vazio.")
            
        if not isinstance(self.metadata, dict):
            raise InvalidDocumentException(f"Os metadados do documento [{self.id}] devem ser um dicionário estruturado.")

    def has_embedding(self) -> bool:
        """Valida se o documento já passou com sucesso pelo pipeline de inferência de ML."""
        return self.embedding is not None and len(self.embedding) > 0

    def update_embedding(self, vector: List[float]) -> None:
        """
        Atualiza atomicamente o embedding do documento após a inferência do modelo.
        
        Args:
            vector (List[float]): Vetor denso gerado por um embedding provider.
        """
        if not vector:
            raise InvalidDocumentException(f"Tentativa inválida de atribuir um embedding vazio ao documento [{self.id}].")
        self.embedding = vector

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializa a entidade para um dicionário nativo do Python.
        Útil para o mapeamento e persistência em camadas de infraestrutura (MongoDB, JSON, etc).
        """
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "has_vector": self.has_embedding()
        }