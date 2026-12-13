import unittest

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from database.database import Base
from database import models  # noqa: F401 - registers model metadata
from database.models import Product, Supplier
from routers.products_router import (
    create_product,
    delete_product,
    get_product,
    update_product,
)
from routers.stock_movements_router import create_stock_movement
from schema import ProductCreate, StockMovementCreate
from services.Services import (
    get_highest_stock_product,
    get_low_stock_products,
    get_product_details,
    get_total_inventory_value,
    get_total_stock,
    search_products,
)


class InventoryBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.supplier = Supplier(name="Northwind Supply")
        self.db.add(self.supplier)
        self.db.flush()
        self.products = [
            Product(
                name="Widget A",
                category="Widgets",
                price=2.5,
                quantity=4,
                reorder_level=5,
                supplier_id=self.supplier.id,
            ),
            Product(
                name="Gadget B",
                category="Gadgets",
                price=10,
                quantity=12,
                reorder_level=3,
            ),
        ]
        self.db.add_all(self.products)
        self.db.commit()

    def tearDown(self) -> None:
        self.db.close()
        Base.metadata.drop_all(self.engine)
        self.engine.dispose()

    def test_inventory_totals_and_stock_alerts(self) -> None:
        self.assertEqual(get_total_stock(self.db), 16)
        self.assertEqual(get_total_inventory_value(self.db), 130)
        self.assertEqual(get_highest_stock_product(self.db).name, "Gadget B")
        self.assertEqual(
            [product.name for product in get_low_stock_products(self.db)],
            ["Widget A"],
        )

    def test_product_search_and_supplier_details(self) -> None:
        self.assertEqual(
            [product.name for product in search_products(self.db, "widget")],
            ["Widget A"],
        )
        details = get_product_details(self.db, "WIDGET")
        self.assertEqual(details["supplier"], "Northwind Supply")
        self.assertIsNone(get_product_details(self.db, "missing"))

    def test_empty_inventory_totals_are_zero(self) -> None:
        self.db.query(Product).delete()
        self.db.commit()
        self.assertEqual(get_total_stock(self.db), 0)
        self.assertEqual(get_total_inventory_value(self.db), 0)
        self.assertIsNone(get_highest_stock_product(self.db))
        self.assertEqual(get_low_stock_products(self.db), [])

    def test_product_crud_routes_use_the_supplied_database_session(self) -> None:
        product = create_product(
            ProductCreate(name="New Part", category="Parts", price=3.25),
            self.db,
        )
        self.assertEqual(get_product(product.id, self.db).name, "New Part")

        updated = update_product(
            product.id,
            ProductCreate(
                name="Updated Part", category="Parts", price=4, quantity=7
            ),
            self.db,
        )
        self.assertEqual(updated.quantity, 7)
        self.assertEqual(
            delete_product(product.id, self.db)["message"],
            "Product deleted successfully",
        )
        with self.assertRaises(HTTPException) as error:
            get_product(product.id, self.db)
        self.assertEqual(error.exception.status_code, 404)

    def test_stock_movement_updates_inventory_and_rejects_shortage(self) -> None:
        product = self.products[0]
        movement = create_stock_movement(
            StockMovementCreate(
                product_id=product.id, movement_type="IN", quantity=3
            ),
            self.db,
        )
        self.assertEqual(movement.quantity, 3)
        self.assertEqual(get_product(product.id, self.db).quantity, 7)

        create_stock_movement(
            StockMovementCreate(
                product_id=product.id, movement_type="OUT", quantity=2
            ),
            self.db,
        )
        self.assertEqual(get_product(product.id, self.db).quantity, 5)

        with self.assertRaises(HTTPException) as error:
            create_stock_movement(
                StockMovementCreate(
                    product_id=product.id, movement_type="OUT", quantity=6
                ),
                self.db,
            )
        self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(get_product(product.id, self.db).quantity, 5)


if __name__ == "__main__":
    unittest.main()
