
from langchain.tools import tool
from pathlib import Path
from database.database import SessionLocal

from services.Services import (
    get_low_stock_products,
    get_total_inventory_value,
    get_total_stock,
    get_highest_stock_product,
    get_product_details,
    search_products as search_products_service,
)

from RAG.retriever import retrieve_documents


@tool
def low_stock_products():
    """Get all products whose stock quantity is at or below their reorder level."""

    db = SessionLocal()

    try:
        products = get_low_stock_products(db)

        return [
            {
                "name": product.name,
                "quantity": product.quantity,
                "reorder_level": product.reorder_level
            }
            for product in products
        ]

    finally:
        db.close()


@tool
def total_inventory_value():
    """Calculate the total monetary value of all inventory."""

    db = SessionLocal()

    try:
        return get_total_inventory_value(db)

    finally:
        db.close()


@tool
def total_stock():
    """Calculate the total number of units currently in inventory."""

    db = SessionLocal()

    try:
        return get_total_stock(db)

    finally:
        db.close()


@tool
def highest_stock_product():
    """Find the product with the highest stock quantity."""

    db = SessionLocal()

    try:
        product = get_highest_stock_product(db)

        if product:
            return {
                "name": product.name,
                "quantity": product.quantity
            }

        return "No products found."

    finally:
        db.close()


@tool
def product_details(product_name: str):
    """Get detailed information about a specific inventory product."""

    db = SessionLocal()

    try:
        return get_product_details(db, product_name)

    finally:
        db.close()


@tool
def search_products(search_term: str):
    """Search inventory products by their name or category."""

    db = SessionLocal()

    try:
        products = search_products_service(db, search_term)

        return [
            {
                "name": product.name,
                "category": product.category,
                "price": product.price,
                "quantity": product.quantity
            }
            for product in products
        ]

    finally:
        db.close()


@tool
def search_inventory_knowledge(
    question: str,
    source_name: str | None = None,
    page_label: int | None = None,
):
    """Search inventory PDFs, optionally limiting results to a file or printed page number."""

    metadata_filter = {}
    if source_name:
        metadata_filter["source_name"] = source_name
    if page_label is not None:
        metadata_filter["page_label"] = page_label
    documents = retrieve_documents(question, metadata_filter=metadata_filter or None)

    return [
        {
            "content": document.page_content,
            "source": Path(document.metadata.get("source", "document.pdf")).name,
            "page": document.metadata.get("page_label")
        }
        for document in documents
    ]


inventory_tools = [
    low_stock_products,
    total_inventory_value,
    total_stock,
    highest_stock_product,
    product_details,
    search_products,
    search_inventory_knowledge
]
