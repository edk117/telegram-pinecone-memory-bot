"""Работа с векторами и текстовыми записями в индексе Pinecone."""

import math
import os
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from pinecone import DenseVectorQuery, EmbedQuery, NotFoundError, Pinecone, TextQuery


# Сходство от этого значения включительно считается дубликатом или вариацией.
COSINE_SIMILARITY_THRESHOLD = 0.9


class PineconeManager:
    """Управляет существующим индексом Pinecone.

    Использует Documents API из pinecone >= 10.1 и индекс со схемой.
    Поля документов и доступные виды поиска зависят от схемы индекса.
    Семантический поиск по тексту требует поля с встроенными эмбеддингами;
    поиск по вектору требует поля типа dense_vector.
    """

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str | None = None,
    ) -> None:
        load_dotenv()
        api_key = api_key or os.getenv("PINECONE_API_KEY")
        index_name = index_name or os.getenv("PINECONE_INDEX_NAME")
        self.namespace = namespace if namespace is not None else (
            os.getenv("PINECONE_NAMESPACE") or "__default__"
        )

        if not api_key:
            raise ValueError("Укажите api_key или PINECONE_API_KEY")
        if not index_name:
            raise ValueError("Укажите index_name или PINECONE_INDEX_NAME")
        if not self.namespace:
            raise ValueError("Namespace не может быть пустым")

        self.index_name = index_name
        self.client = Pinecone(api_key=api_key)
        self.index = self.client.index(name=index_name)

    def _namespace(self, namespace: str | None) -> str:
        if namespace is None:
            return self.namespace
        if not namespace:
            raise ValueError("Namespace не может быть пустым")
        return namespace

    def upsert_document(
        self, document: dict[str, Any], *, namespace: str | None = None
    ) -> Any:
        """Записать документ с полем _id; существующий документ заменяется."""
        return self.upsert_documents([document], namespace=namespace)

    def remember(
        self,
        text: str,
        *,
        field: str,
        metadata: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Сохранить текст или обновить наиболее похожую запись в namespace.

        При обновлении новый текст заменяет старый, остальные поля сохраняются,
        если они не переданы в metadata. Возвращает статус updated или stored.
        Для поля требуется встроенный embedding с метрикой cosine. Поиск
        приблизительный, а запись не сразу видна в поиске; проверка и запись
        не являются атомарными.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст памяти не должен быть пустым")
        if not field or field in {"_id", "_remove_fields"}:
            raise ValueError("Укажите текстовое поле схемы")
        if not -1 <= COSINE_SIMILARITY_THRESHOLD <= 1:
            raise ValueError("Порог косинусного сходства должен быть от -1 до 1")
        metadata = metadata or {}
        if "_id" in metadata or "_remove_fields" in metadata or field in metadata:
            raise ValueError("Метаданные содержат служебное или текстовое поле")
        target = self._namespace(namespace)

        description = self.client.indexes.describe(name=self.index_name).to_dict()
        schema = description.get("schema") or {}
        text_field = (schema.get("fields") or {}).get(field) or {}
        embedding = text_field.get("embed") or {}
        if text_field.get("type") != "string" or embedding.get("metric") != "cosine":
            raise ValueError(
                "Текстовое поле индекса должно иметь embedding с метрикой cosine"
            )

        try:
            self.index.describe_namespace(name=target)
        except NotFoundError:
            matches = []
        else:
            matches = self.search_by_text(
                text, field=field, top_k=1, namespace=target
            ).matches

        similarity = None
        if matches:
            match = matches[0]
            similarity = match.score
            if similarity is None or not math.isfinite(similarity):
                raise ValueError("Pinecone вернул некорректное значение сходства")
            if similarity >= COSINE_SIMILARITY_THRESHOLD:
                self.index.documents.update(
                    namespace=target,
                    documents=[{**metadata, "_id": match.id, field: text}],
                )
                return {"status": "updated", "id": match.id, "similarity": similarity}

        record_id = uuid4().hex
        self.upsert_document(
            {**metadata, "_id": record_id, field: text}, namespace=target
        )
        return {"status": "stored", "id": record_id, "similarity": similarity}

    def upsert_documents(
        self,
        documents: list[dict[str, Any]],
        *,
        namespace: str | None = None,
        batch: bool = False,
    ) -> Any:
        """Записать документы. При batch=True проверяйте errors и failed_items.

        Документы должны содержать обязательные поля схемы индекса.
        После записи они могут появиться в поиске не сразу.
        """
        target = self._namespace(namespace)
        if batch:
            return self.index.documents.batch_upsert(
                namespace=target, documents=documents, show_progress=False
            )
        return self.index.documents.upsert(namespace=target, documents=documents)

    def upsert_vector(
        self,
        vector_id: str,
        values: list[float],
        *,
        field: str,
        metadata: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> Any:
        """Записать вектор в поле dense_vector вместе с метаданными."""
        return self.upsert_vectors(
            [{"id": vector_id, "values": values, "metadata": metadata or {}}],
            field=field,
            namespace=namespace,
        )

    def upsert_vectors(
        self,
        vectors: list[dict[str, Any]],
        *,
        field: str,
        namespace: str | None = None,
        batch: bool = False,
    ) -> Any:
        """Записать векторы в формате {id, values, metadata}.

        Для других полей схемы используйте upsert_documents напрямую.
        При batch=True проверяйте errors и failed_items в результате.
        """
        if not field or field == "_id":
            raise ValueError("Укажите имя векторного поля схемы")
        documents = []
        for vector in vectors:
            metadata = vector.get("metadata") or {}
            if "_id" in metadata or field in metadata:
                raise ValueError("Метаданные не должны содержать _id или поле вектора")
            documents.append({**metadata, "_id": vector["id"], field: vector["values"]})
        return self.upsert_documents(documents, namespace=namespace, batch=batch)

    def fetch_documents(
        self, ids: list[str], *, namespace: str | None = None
    ) -> Any:
        """Получить сохранённые документы по идентификаторам."""
        return self.index.documents.fetch(namespace=self._namespace(namespace), ids=ids)

    def search_by_vector(
        self,
        vector: list[float],
        *,
        field: str,
        top_k: int = 5,
        filter: dict[str, Any] | None = None,
        include_fields: list[str] | None = None,
        namespace: str | None = None,
    ) -> Any:
        """Найти документы по dense-вектору; поля выбираются через include_fields."""
        return self.index.documents.search(
            namespace=self._namespace(namespace),
            top_k=top_k,
            score_by=[DenseVectorQuery(field=field, values=vector)],
            filter=filter,
            include_fields=include_fields,
        )

    def search_by_text(
        self,
        text: str,
        *,
        field: str,
        top_k: int = 5,
        semantic: bool = True,
        filter: dict[str, Any] | None = None,
        include_fields: list[str] | None = None,
        namespace: str | None = None,
    ) -> Any:
        """Искать по смыслу или ключевым словам; поля выбираются через include_fields."""
        query = (
            EmbedQuery(field=field, query=text)
            if semantic
            else TextQuery(fields=[field], query=text)
        )
        return self.index.documents.search(
            namespace=self._namespace(namespace),
            top_k=top_k,
            score_by=[query],
            filter=filter,
            include_fields=include_fields,
        )
