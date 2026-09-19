import psycopg2
from psycopg2 import pool
from src.config.settings import DB_CONFIG

# Initialize Connection Pool (5 min, 15 max)
_pool = None

def get_pool():
    global _pool
    if _pool is None:
        _pool = pool.SimpleConnectionPool(5, 15, **DB_CONFIG)
    return _pool

def get_connection():
    """Fetches a connection from the pool."""
    return get_pool().getconn()

def release_connection(conn):
    """Returns a connection to the pool."""
    get_pool().putconn(conn)
