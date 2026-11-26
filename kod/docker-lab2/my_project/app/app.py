# app/app.py
import time
import mysql.connector
from mysql.connector import Error

def fetch_data():
    connection = None
    while connection is None:
        try:
            connection = mysql.connector.connect(
                host="db",  # Service name from docker-compose
                user="root",
                password="rootpassword",
                database="testdb"
            )
            print("Successfully connected to MySQL database")
        except Error as e:
            print(f"Connection error: {e}. Retrying in 5 seconds...")
            time.sleep(5)  # wait 5 seconds before retrying

    cursor = connection.cursor()
    cursor.execute("SELECT * FROM users")
    rows = cursor.fetchall()
    for row in rows:
        print(row)

    cursor.close()
    connection.close()

if __name__ == "__main__":
    fetch_data()
