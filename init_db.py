import sqlite3
from werkzeug.security import generate_password_hash

# Create a new SQLite database for users
conn = sqlite3.connect('users.db')
c = conn.cursor()

# Create users table
# Added specific columns if needed, but standard schema is fine.
c.execute('''
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    is_admin INTEGER DEFAULT 0
)
''')

# Create feedback table
c.execute('''
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    motor_id TEXT,
    rating INTEGER,
    comment TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id)
)
''')

# Create predictions table for history/graphs
c.execute('''
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    temperature REAL,
    rpm REAL,
    fuel_efficiency REAL,
    torque REAL,
    power_output REAL,
    vibration_magnitude REAL,
    result TEXT,
    faulty_sensor TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id)
)
''')

# Insert Admin if not exists
try:
    c.execute("""
    INSERT INTO users (username, email, password, is_admin)
    VALUES (?, ?, ?, ?)
    """, (
        "admin",
        "admin@gmail.com",
        generate_password_hash("admin123"),
        1
    ))
except sqlite3.IntegrityError:
    pass # Admin already exists

conn.commit()
conn.close()
print("Database initialized successfully.")
