import sqlite3

conn = sqlite3.connect("credit_history.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions(

id INTEGER PRIMARY KEY AUTOINCREMENT,

prediction TEXT,

confidence REAL,

risk TEXT,

analysis TEXT,

date TIMESTAMP DEFAULT CURRENT_TIMESTAMP

)
""")

conn.commit()

conn.close()

print("Database Created Successfully")