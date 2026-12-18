import os

from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def get_engine():

    server = os.getenv("DB_SERVER")
    database = os.getenv("DB_NAME")

    driver = os.getenv(
        "DB_DRIVER",
        "ODBC Driver 18 for SQL Server"
    )

    trust_certificate = os.getenv(
        "DB_TRUST_SERVER_CERTIFICATE",
        "no"
    )

    if not server or not database:
        raise ValueError(
            "DB_SERVER and DB_NAME must be configured."
        )

    connection_string = (
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        f"DATABASE={database};"
        "Trusted_Connection=yes;"
        "Encrypt=yes;"
        f"TrustServerCertificate={trust_certificate};"
    )

    connection_url = (
        "mssql+pyodbc:///?odbc_connect="
        + quote_plus(connection_string)
    )

    engine = create_engine(
        connection_url,
        fast_executemany=True,
        pool_pre_ping=True
    )

    return engine