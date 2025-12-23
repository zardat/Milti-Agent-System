"""ALL TOOLS - Info + Modifying tools together."""

import difflib
from datetime import datetime, timedelta

import pandas as pd
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode  
from sqlalchemy import text

from .core.database import engine


# ============================================================================
# Helper Functions
# ============================================================================

def _df_to_json_records(df):
    """Convert a pandas DataFrame to a list of JSON-serializable dicts."""
    records = []
    for _, row in df.iterrows():
        rec = {}
        for col, val in row.items():
            if hasattr(val, "item"):
                try:
                    rec[col] = val.item()
                except Exception:
                    rec[col] = str(val)
            else:
                rec[col] = val
        records.append(rec)
    return records


# ============================================================================
# INFO TOOLS - Read-only tools for querying data
# ============================================================================

@tool
def get_categories_products(category_name: str) -> dict:
    """Return products for the closest-matching category name as JSON.

    Behavior:
    - Accepts a (possibly misspelled) category name from the user.
    - Finds the *closest* matching category in `Categories` using
      case-insensitive + fuzzy matching (and a few manual synonyms).
    - Returns a JSON-serializable dict with matched category + products.
    - If no reasonable match is found, returns an error + available categories.
    """
    # Normalize the input for comparison
    input_name = (category_name or "").strip()
    if not input_name:
        return {
            "success": False,
            "error": "Please provide a non-empty category name.",
            "input_category": category_name,
        }

    with engine.connect() as conn:
        # Load all categories
        categories_df = pd.read_sql("SELECT CategoryID, CategoryName FROM Categories;", conn)

    # Build a case-insensitive normalized name column
    categories_df["CategoryName_norm"] = categories_df["CategoryName"].str.strip().str.lower()
    input_norm = input_name.lower()

    # 1) Exact (case-insensitive) match
    match_rows = categories_df[categories_df["CategoryName_norm"] == input_norm]

    # 2) Manual synonym mapping for common intents ("drinks" -> "Beverages", etc.)
    if match_rows.empty:
        synonyms = {
            "drink": "beverages",
            "drinks": "beverages",
            "beverage": "beverages",
            "beverages": "beverages",
            "sweet": "confections",
            "sweets": "confections",
            "candy": "confections",
            "dairy": "dairy products",
            "cheese": "dairy products",
            "grain": "grains/cereals",
            "grains": "grains/cereals",
            "cereal": "grains/cereals",
            "meat": "meat/poultry",
            "poultry": "meat/poultry",
            "fish": "seafood",
            "sea food": "seafood",
            "seafood": "seafood",
            "vegetable": "produce",
            "vegetables": "produce",
            "veggies": "produce",
        }
        synonym_target = synonyms.get(input_norm)
        target_norm = synonym_target if synonym_target is not None else None
        if target_norm is not None:
            match_rows = categories_df[categories_df["CategoryName_norm"] == target_norm]

    # 3) Fuzzy match (typos / closest name)
    if match_rows.empty:
        all_norm_names = categories_df["CategoryName_norm"].tolist()
        close = difflib.get_close_matches(input_norm, all_norm_names, n=1, cutoff=0.5)
        if close:
            target_norm = close[0]
            match_rows = categories_df[categories_df["CategoryName_norm"] == target_norm]

    # 4) If still empty, give up and list valid options
    if match_rows.empty:
        available = sorted(categories_df["CategoryName"].tolist())
        return {
            "success": False,
            "error": f"Could not find a good match for category '{category_name}'.",
            "input_category": category_name,
            "available_categories": available,
        }

    # Use the best matching row
    category_id = int(match_rows.iloc[0]["CategoryID"])
    canonical_name = match_rows.iloc[0]["CategoryName"]

    # Fetch products for this category
    with engine.connect() as conn:
        products_df = pd.read_sql(
            text("""
            SELECT ProductID, ProductName, QuantityPerUnit, UnitPrice, UnitsInStock, Discontinued
            FROM Products
            WHERE CategoryID = :category_id
            ORDER BY ProductName;
            """),
            conn,
            params={"category_id": category_id},
        )

    if products_df.empty:
        return {
            "success": True,
            "input_category": category_name,
            "matched_category": canonical_name,
            "category_id": category_id,
            "product_count": 0,
            "products": [],
        }

    # Convert to JSON-serializable product list
    products = []
    for _, row in products_df.iterrows():
        products.append(
            {
                "product_id": int(row["ProductID"]),
                "product_name": row["ProductName"],
                "quantity_per_unit": row["QuantityPerUnit"],
                "unit_price": float(row["UnitPrice"]),
                "units_in_stock": int(row["UnitsInStock"]) if row["UnitsInStock"] is not None else None,
                "discontinued": bool(row["Discontinued"]),
            }
        )

    return {
        "success": True,
        "input_category": category_name,
        "matched_category": canonical_name,
        "category_id": category_id,
        "product_count": len(products),
        "products": products,
    }


@tool
def check_product(product_name: str) -> dict:
    """Check if a product exists in the database and return JSON.

    Args:
        product_name (str): The name of the product to check.

    Returns:
        JSON-serializable dict with match information and product records.
    """
    if not product_name:
        return {
            "success": False,
            "error": "Please provide a non-empty product name.",
            "input_product_name": product_name,
        }

    with engine.connect() as conn:
        products_df = pd.read_sql(
            text("""
            SELECT ProductID, ProductName, QuantityPerUnit, UnitPrice, UnitsInStock, Discontinued
            FROM Products
            WHERE ProductName = :product_name;
            """),
            conn,
            params={"product_name": product_name.strip()},
        )

    if products_df.empty:
        return {
            "success": False,
            "error": f"No products found with name '{product_name}'.",
            "input_product_name": product_name,
            "products": [],
        }

    products = _df_to_json_records(products_df)
    return {
        "success": True,
        "input_product_name": product_name,
        "product_count": len(products),
        "products": products,
    }


@tool
def get_customer_details(customer_id: str) -> dict:
    """Get detailed information about a customer from the Customers table as JSON.

    Looks up the row in `Customers` where `CustomerID` matches (case-insensitive)
    and returns a JSON-serializable dict with customer details.
    """
    if not customer_id:
        return {
            "success": False,
            "error": "Please provide a non-empty customer ID.",
            "input_customer_id": customer_id,
        }

    cust_id = customer_id.strip()

    with engine.connect() as conn:
        df = pd.read_sql(
            text("""
            SELECT CustomerID, CompanyName, ContactName, ContactTitle,
                   Address, City, Region, PostalCode, Country, Phone, Fax
            FROM Customers
            WHERE UPPER(CustomerID) = UPPER(:cust_id)
            """),
            conn,
            params={"cust_id": cust_id},
        )

    if df.empty:
        return {
            "success": False,
            "error": f"No customer found with ID '{customer_id}'.",
            "input_customer_id": customer_id,
        }

    customer = _df_to_json_records(df)[0]
    return {
        "success": True,
        "customer": customer,
    }


@tool
def get_last_three_orders(customer_id: str) -> dict:
    """Get the last 3 orders for a customer from the Orders table as JSON.

    Orders are sorted by `OrderDate` (and then `OrderID`) descending.
    """
    if not customer_id:
        return {
            "success": False,
            "error": "Please provide a non-empty customer ID.",
            "input_customer_id": customer_id,
        }

    cust_id = customer_id.strip()

    with engine.connect() as conn:
        orders_df = pd.read_sql(
            text("""
            SELECT OrderID, CustomerID, OrderDate, RequiredDate, ShippedDate,
                   ShipName, ShipCity, ShipCountry, Freight
            FROM Orders
            WHERE UPPER(CustomerID) = UPPER(:cust_id)
            ORDER BY OrderDate DESC, OrderID DESC
            LIMIT 3;
            """),
            conn,
            params={"cust_id": cust_id},
        )

    if orders_df.empty:
        return {
            "success": False,
            "error": f"No orders found for customer ID '{customer_id}'.",
            "input_customer_id": customer_id,
            "orders": [],
        }

    orders = _df_to_json_records(orders_df)
    return {
        "success": True,
        "input_customer_id": customer_id,
        "order_count": len(orders),
        "orders": orders,
    }


@tool
def get_order_details(order_id: int) -> dict:
    """Show detailed information for an order as JSON.

    Returns header info from `Orders` and line items from `Order Details`
    (joined to `Products` for product names).
    """
    try:
        oid = int(order_id)
    except (TypeError, ValueError):
        return {
            "success": False,
            "error": "Please provide a valid numeric order ID.",
            "input_order_id": order_id,
        }

    # Fetch order header
    with engine.connect() as conn:
        order_df = pd.read_sql(
            text("""
            SELECT o.OrderID, o.CustomerID, o.EmployeeID, o.OrderDate, o.RequiredDate,
                   o.ShippedDate, o.ShipName, o.ShipAddress, o.ShipCity,
                   o.ShipRegion, o.ShipPostalCode, o.ShipCountry, o.Freight
            FROM Orders o
            WHERE o.OrderID = :oid;
            """),
            conn,
            params={"oid": oid},
        )

    if order_df.empty:
        return {
            "success": False,
            "error": f"No order found with ID {order_id}.",
            "input_order_id": order_id,
        }

    # Fetch line items from Order Details joined with Products
    with engine.connect() as conn:
        details_df = pd.read_sql(
            text("""
            SELECT od.OrderID, od.ProductID, p.ProductName,
                   od.UnitPrice, od.Quantity, od.Discount,
                   od.UnitPrice * od.Quantity * (1 - od.Discount) AS LineTotal
            FROM "Order Details" od
            JOIN Products p ON od.ProductID = p.ProductID
            WHERE od.OrderID = :oid
            ORDER BY p.ProductName;
            """),
            conn,
            params={"oid": oid},
        )

    header = _df_to_json_records(order_df)[0]
    line_items = _df_to_json_records(details_df) if not details_df.empty else []

    return {
        "success": True,
        "order_id": header.get("OrderID"),
        "header": header,
        "line_item_count": len(line_items),
        "line_items": line_items,
    }


@tool
def get_order_tracking(order_id: int) -> dict:
    """Get supplier(s) and shipper details for a specific order as JSON.

    - Suppliers are derived from the products in `Order Details`.
    - Shipper is derived from the `ShipVia` field in `Orders`.
    """
    try:
        oid = int(order_id)
    except (TypeError, ValueError):
        return {
            "success": False,
            "error": "Please provide a valid numeric order ID.",
            "input_order_id": order_id,
        }

    # Fetch shipper
    with engine.connect() as conn:
        shipper_df = pd.read_sql(
            text("""
            SELECT s.ShipperID, s.CompanyName, s.Phone
            FROM Orders o
            JOIN Shippers s ON o.ShipVia = s.ShipperID
            WHERE o.OrderID = :oid;
            """),
            conn,
            params={"oid": oid},
        )

    # Fetch distinct suppliers for products in this order
    with engine.connect() as conn:
        suppliers_df = pd.read_sql(
            text("""
            SELECT DISTINCT sup.SupplierID, sup.CompanyName, sup.ContactName,
                            sup.ContactTitle, sup.Country, sup.Phone
            FROM "Order Details" od
            JOIN Products p ON od.ProductID = p.ProductID
            JOIN Suppliers sup ON p.SupplierID = sup.SupplierID
            WHERE od.OrderID = :oid
            ORDER BY sup.CompanyName;
            """),
            conn,
            params={"oid": oid},
        )

    if shipper_df.empty and suppliers_df.empty:
        return {
            "success": False,
            "error": f"No shipper or supplier information found for order ID {order_id}.",
            "input_order_id": order_id,
        }

    shipper = _df_to_json_records(shipper_df)[0] if not shipper_df.empty else None
    suppliers = _df_to_json_records(suppliers_df) if not suppliers_df.empty else []

    return {
        "success": True,
        "order_id": oid,
        "shipper": shipper,
        "supplier_count": len(suppliers),
        "suppliers": suppliers,
    }


# ============================================================================
# MODIFYING TOOLS - Tools that create/update/delete data
# ============================================================================

@tool
def create_order_for_customer(customer_id: str, quantity: int = 1) -> dict:
    """Create a new order for a customer and return it as JSON."""

    if not customer_id:
        return {"success": False, "error": "Customer ID required."}

    try:
        qty = int(quantity)
        if qty <= 0:
            raise ValueError
    except Exception:
        return {"success": False, "error": "Quantity must be a positive integer."}

    cust_id = customer_id.strip()

    with engine.begin() as conn:

        # 1) Load customer
        customer_df = pd.read_sql(
            text("""
            SELECT *
            FROM Customers
            WHERE UPPER(CustomerID) = UPPER(:cust_id)
            """),
            conn,
            params={"cust_id": cust_id},
        )

        if customer_df.empty:
            return {"success": False, "error": f"No customer '{customer_id}'"}

        customer = customer_df.to_dict(orient="records")[0]

        # 2) Random employee
        employees = conn.execute(text(
            "SELECT EmployeeID FROM Employees ORDER BY RANDOM() LIMIT 1;"
        )).fetchone()
        employee_id = employees[0]

        # 3) Random shipper
        shippers_df = pd.read_sql(
            "SELECT * FROM Shippers ORDER BY RANDOM() LIMIT 1;",
            conn,
        )
        if shippers_df.empty:
            return {"success": False, "error": "No shippers found."}

        shipper = shippers_df.to_dict(orient="records")[0]
        ship_via = int(shipper["ShipperID"])

        # 4) Random product + supplier
        product_supplier_df = pd.read_sql(
            """
            SELECT p.*, 
                   s.CompanyName AS SupplierName, 
                   s.ContactName AS SupplierContact,
                   s.ContactTitle AS SupplierContactTitle,
                   s.Country AS SupplierCountry,
                   s.Phone AS SupplierPhone
            FROM Products p
            JOIN Suppliers s ON p.SupplierID = s.SupplierID
            WHERE p.Discontinued = 0
            ORDER BY RANDOM()
            LIMIT 1;
            """,
            conn,
        )

        if product_supplier_df.empty:
            return {"success": False, "error": "No active products."}

        ps = product_supplier_df.to_dict(orient="records")[0]

        product_id = int(ps["ProductID"])
        unit_price = float(ps["UnitPrice"])

        # 5) Dates + freight
        today = datetime.utcnow().date()
        order_date = today.isoformat()
        required_date = (today + timedelta(days=7)).isoformat()
        shipped_date = None
        line_total = unit_price * qty
        freight = round(line_total * 0.10, 2)

        # 6) Insert order header
        insert_order_stmt = text(
            """
            INSERT INTO Orders (
                CustomerID, EmployeeID, OrderDate, RequiredDate, ShippedDate,
                ShipVia, Freight, ShipName, ShipAddress, ShipCity,
                ShipRegion, ShipPostalCode, ShipCountry
            ) VALUES (
                :CustomerID, :EmployeeID, :OrderDate, :RequiredDate, :ShippedDate,
                :ShipVia, :Freight, :ShipName, :ShipAddress, :ShipCity,
                :ShipRegion, :ShipPostalCode, :ShipCountry
            );
            """
        )

        conn.execute(
            insert_order_stmt,
            {
                "CustomerID": customer["CustomerID"],
                "EmployeeID": employee_id,
                "OrderDate": order_date,
                "RequiredDate": required_date,
                "ShippedDate": shipped_date,
                "ShipVia": ship_via,
                "Freight": freight,
                "ShipName": customer["CompanyName"],
                "ShipAddress": customer["Address"],
                "ShipCity": customer["City"],
                "ShipRegion": customer.get("Region"),
                "ShipPostalCode": customer.get("PostalCode"),
                "ShipCountry": customer["Country"],
            },
        )

        # 7) LAST INSERT ID
        oid_row = conn.execute(text("SELECT last_insert_rowid();")).fetchone()
        order_id = int(oid_row[0])

        # 8) Insert detail row
        insert_detail_stmt = text(
            """
            INSERT INTO "Order Details" 
            (OrderID, ProductID, UnitPrice, Quantity, Discount)
            VALUES (:OrderID, :ProductID, :UnitPrice, :Quantity, :Discount)
            """
        )

        conn.execute(
            insert_detail_stmt,
            {
                "OrderID": order_id,
                "ProductID": product_id,
                "UnitPrice": unit_price,
                "Quantity": qty,
                "Discount": 0.0,
            },
        )

    # ---- RESPONSE JSON ----

    return {
        "success": True,
        "order_id": order_id,
        "header": {
            "OrderID": order_id,
            "CustomerID": customer["CustomerID"],
            "EmployeeID": employee_id,
            "OrderDate": order_date,
            "RequiredDate": required_date,
            "ShippedDate": shipped_date,
            "ShipVia": ship_via,
            "Freight": freight,
            "ShipName": customer["CompanyName"],
            "ShipAddress": customer["Address"],
            "ShipCity": customer["City"],
            "ShipRegion": customer.get("Region"),
            "ShipPostalCode": customer.get("PostalCode"),
            "ShipCountry": customer["Country"],
        },
        "line_item": {
            "order_id": order_id,
            "product_id": product_id,
            "product_name": ps["ProductName"],
            "unit_price": unit_price,
            "quantity": qty,
            "discount": 0.0,
            "line_total": round(line_total, 2),
        },
        "customer": customer,
        "shipper": shipper,
        "supplier": {
            "SupplierID": ps["SupplierID"],
            "CompanyName": ps["SupplierName"],
            "ContactName": ps["SupplierContact"],
            "ContactTitle": ps["SupplierContactTitle"],
            "Country": ps["SupplierCountry"],
            "Phone": ps["SupplierPhone"],
        },
    }


@tool
def cancel_order(order_id: int) -> dict:
    """Cancel (delete) an order and its line items by OrderID."""

    # Validate
    try:
        oid = int(order_id)
    except (TypeError, ValueError):
        return {
            "success": False,
            "error": "Provide a valid numeric order ID.",
            "input_order_id": order_id,
        }

    with engine.begin() as conn:
        # --- Check if order exists ---
        existing_stmt = text(
            "SELECT COUNT(*) AS cnt FROM Orders WHERE OrderID = :oid"
        )

        # Use mappings() to access columns by name
        existing = conn.execute(existing_stmt, {"oid": oid}).mappings().fetchone()

        if not existing or existing["cnt"] == 0:
            return {
                "success": False,
                "error": f"No order found with ID {oid}.",
                "input_order_id": oid,
            }

        # --- Delete order detail rows ---
        delete_details_stmt = text(
            'DELETE FROM "Order Details" WHERE OrderID = :oid'
        )
        details_result = conn.execute(delete_details_stmt, {"oid": oid})
        details_deleted = details_result.rowcount or 0

        # --- Delete order header ---
        delete_order_stmt = text(
            "DELETE FROM Orders WHERE OrderID = :oid"
        )
        order_result = conn.execute(delete_order_stmt, {"oid": oid})
        orders_deleted = order_result.rowcount or 0

    return {
        "success": True,
        "order_id": oid,
        "deleted_order_rows": orders_deleted,
        "deleted_order_detail_rows": details_deleted,
    }


# ============================================================================
# TOOL COLLECTIONS & NODES
# ============================================================================

# Info tools (read-only)
info_tools = [
    get_categories_products,
    get_order_details,
    get_last_three_orders,
    check_product,
    get_customer_details,
    get_order_tracking,
]

# Modifying tools (create/update/delete)
modifying_tools = [create_order_for_customer, cancel_order]

# Tool nodes for use in graphs
info_tool_node = ToolNode(info_tools)
modifying_tool_node = ToolNode(modifying_tools)

