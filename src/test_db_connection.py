from src.db_connection import get_engine
from sqlalchemy import text

try:
    engine = get_engine()

    with engine.connect() as connection:

        result = connection.execute(
            text("SELECT @@VERSION")
        )

        print("SQL Server Connected Successfully!")

        print(result.scalar())

    engine.dispose()

except Exception as ex:

    print("Database Connection Failed!")

    print(ex)