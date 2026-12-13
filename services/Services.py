
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models import Product


def get_low_stock_products(db: Session):
    return db.query(Product).filter(
        Product.quantity <= Product.reorder_level
    ).all()


def get_total_inventory_value(db: Session):
    total_value = db.query(
        func.sum(Product.price * Product.quantity)
    ).scalar()

    return total_value or 0


def get_total_stock(db: Session):
    total_stock = db.query(
        func.sum(Product.quantity)
    ).scalar()

    return total_stock or 0


def get_highest_stock_product(db: Session):
    return db.query(Product).order_by(
        Product.quantity.desc()
    ).first()


def get_product_details(db: Session, product_name: str):

    product = db.query(Product).filter(
        Product.name.ilike(f"%{product_name}%")
    ).first()

    if not product:
        return None

    return {
        "id": product.id,
        "name": product.name,
        "category": product.category,
        "price": product.price,
        "quantity": product.quantity,
        "reorder_level": product.reorder_level,
        "supplier": product.supplier.name if product.supplier else None
    }

def search_products(db: Session, search_term: str):

    products = db.query(Product).filter(
        (Product.name.ilike(f"%{search_term}%")) |
        (Product.category.ilike(f"%{search_term}%"))
    ).all()

    return products


