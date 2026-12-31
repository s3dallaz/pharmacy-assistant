"""Phase 2: search by meaning over three sources (multi-document retrieval).

1. products - the pharmacy's product list
2. routines - the pharmacist's instructions for using several products together
3. answers  - replies the pharmacist already gave, saved for reuse

Each text is stored as a vector (a list of numbers that represents its meaning). A question is
turned into a vector too, and the closest texts are returned. The vectors are kept in memory and
saved to a file, which is simple and fast enough for thousands of products.
"""

import hashlib
import os
import threading
from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from .catalog import Product
from .routines import Routine


def load_embeddings(model_name: str) -> Embeddings:
    # E5 models are trained with these two prefixes; search is worse without them.
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "},
    )


class KnowledgeBase:
    def __init__(self, embeddings: Embeddings, storage_dir: Path, currency: str):
        self._embeddings = embeddings
        self._currency = currency
        self._products_file = storage_dir / "products.json"
        self._answers_file = storage_dir / "answers.json"
        self._fingerprint_file = storage_dir / "products.sha256"
        # Several customers are served at once, so only one thread may use the vectors at a time.
        self._lock = threading.Lock()
        self._products = self._load(self._products_file)
        self._answers = self._load(self._answers_file)
        self._routines = InMemoryVectorStore(embeddings)

    def index_products(
        self, products: list[Product], model_name: str, routines: Sequence[Routine] = ()
    ) -> bool:
        """Store the products and instructions. Returns False if nothing changed since last time."""
        texts = [product.to_text(self._currency) for product in products]
        fingerprint = hashlib.sha256("\0".join([model_name, repr(products), repr(list(routines)), *texts]).encode()).hexdigest()
        with self._lock:
            # There are only a few instructions, so they are read again at every start and not saved.
            self._routines = InMemoryVectorStore(self._embeddings)
            self._routines.add_documents(
                [
                    Document(r.to_text(), metadata={"id": r.id, "name": r.title, "warnings": r.warnings})
                    for r in routines
                ],
                ids=[r.id for r in routines],
            )
            if (
                self._fingerprint_file.exists()
                and self._fingerprint_file.read_text() == fingerprint
                and len(self._products.store) == len(products)
            ):
                return False
            self._products = InMemoryVectorStore(self._embeddings)
            self._products.add_documents(
                [
                    Document(
                        page_content=text,
                        metadata={"id": p.id, "price": p.price, "name": p.name, "warnings": p.warnings},
                    )
                    for p, text in zip(products, texts)
                ],
                ids=[p.id for p in products],
            )
            self._save(self._products, self._products_file)
            self._fingerprint_file.write_text(fingerprint)
        return True

    def search(self, query: str, max_price: float | None = None) -> list[Document]:
        """The closest products, instructions and saved answers. Each has an "id" in its metadata."""

        def affordable(doc: Document) -> bool:
            price = doc.metadata["price"]
            return max_price is None or (price is not None and price <= max_price)

        with self._lock:
            products = self._products.similarity_search(query, k=5, filter=affordable)
            routines = self._routines.similarity_search(query, k=3)
            answers = self._answers.similarity_search(query, k=2)
        return products + routines + answers

    def product_names(self) -> list[str]:
        with self._lock:
            return [item["metadata"]["name"] for item in self._products.store.values()]

    def warnings(self, ids: list[str]) -> list[tuple[str, str, str]]:
        """(id, name, warning) for the given products and instructions that have a warning."""
        with self._lock:
            found = [
                doc.metadata
                for store in (self._products, self._routines)
                for doc in store.get_by_ids(ids)
            ]
        return [(m["id"], m["name"], m["warnings"]) for m in found if m["warnings"]]

    def save_answer(self, question_id: int, question: str, answer: str) -> None:
        document = Document(
            page_content=f"سؤال سابق: {question}\nإجابة الصيدلي: {answer}",
            metadata={"id": f"A{question_id}"},
        )
        with self._lock:
            self._answers.add_documents([document], ids=[f"A{question_id}"])
            self._save(self._answers, self._answers_file)

    def remove_answer(self, question_id: int) -> bool:
        key = f"A{question_id}"
        with self._lock:
            if key not in self._answers.store:
                return False
            self._answers.delete([key])
            self._save(self._answers, self._answers_file)
        return True

    def _load(self, file: Path) -> InMemoryVectorStore:
        if file.exists():
            return InMemoryVectorStore.load(str(file), self._embeddings)
        return InMemoryVectorStore(self._embeddings)

    @staticmethod
    def _save(store: InMemoryVectorStore, file: Path) -> None:
        # Write a new file first, so a crash halfway cannot damage the old one.
        temporary = file.with_suffix(".tmp")
        store.dump(str(temporary))
        os.replace(temporary, file)
