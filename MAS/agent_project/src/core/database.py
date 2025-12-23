"""SQLAlchemy engine setup for the Northwind database."""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.utilities.sql_database import SQLDatabase
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

# Load environment variables
load_dotenv()


def get_engine_for_northwind_db():
    """Create a SQLAlchemy engine for the local Northwind SQLite .db file.

    Expects a ``northwind.db`` file to be present in the same directory as this
    module (or adjust ``db_path`` below to point to the correct location).

    Returns:
        sqlalchemy.engine.Engine: SQLAlchemy engine connected to the Northwind database.
    """
    # Path to the local Northwind SQLite database
    db_path = Path(os.getenv("DATABASE_PATH", "northwind.db"))

    if not db_path.exists():
        raise FileNotFoundError(f"Northwind database not found at {db_path.resolve()}")

    # Create and return a SQLAlchemy engine connected to the .db file
    return create_engine(
        f"sqlite:///{db_path}",
        poolclass=StaticPool,  # Use StaticPool to maintain single connection
        connect_args={"check_same_thread": False},  # Allow cross-thread usage
    )


# Initialize the database engine with the Northwind sample data
engine = get_engine_for_northwind_db()

# Create a LangChain SQLDatabase wrapper around the engine
# This provides convenient methods for database operations and query execution
db = SQLDatabase(engine)

