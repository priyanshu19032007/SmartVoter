import sqlite3
import json

DB_NAME = "smartvoter.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # Check if politicians table exists and what columns it has
    cursor.execute("PRAGMA table_info(politicians)")
    columns = [col[1] for col in cursor.fetchall()]
    
    if not columns:
        # Create table with all required fields
        cursor.execute("""
        CREATE TABLE politicians (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            party TEXT,
            house TEXT,
            constituency TEXT,
            state TEXT,
            election_year TEXT,
            age INTEGER,
            spouse_name TEXT,
            spouse_profession TEXT,
            education TEXT,
            education_details TEXT,
            assets TEXT,
            liabilities TEXT,
            assets_breakdown TEXT,
            criminal_cases INTEGER DEFAULT 0,
            pending_cases_details TEXT,
            convicted_cases_details TEXT,
            questions_asked INTEGER,
            debates INTEGER,
            attendance_pct REAL,
            career_brief TEXT,
            source_url TEXT,
            photo_path TEXT,
            embedding TEXT
        )
        """)
        print("Created 'politicians' table with full editorial civic schema.")
    else:
        # Safe migration: add missing columns if any
        required_cols = {
            "house": "TEXT",
            "state": "TEXT",
            "election_year": "TEXT",
            "age": "INTEGER",
            "spouse_name": "TEXT",
            "spouse_profession": "TEXT",
            "education_details": "TEXT",
            "liabilities": "TEXT",
            "assets_breakdown": "TEXT",
            "pending_cases_details": "TEXT",
            "convicted_cases_details": "TEXT",
            "debates": "INTEGER",
            "attendance_pct": "REAL",
            "career_brief": "TEXT",
            "source_url": "TEXT",
            "photo_path": "TEXT",
            "embedding": "TEXT"
        }
        for col_name, col_type in required_cols.items():
            if col_name not in columns:
                try:
                    cursor.execute(f"ALTER TABLE politicians ADD COLUMN {col_name} {col_type}")
                    print(f"Added missing column '{col_name}' to politicians table.")
                except Exception as e:
                    print(f"Error adding column {col_name}: {e}")
                    
    conn.commit()
    conn.close()
    print("Database schema updated and verified successfully!")

if __name__ == "__main__":
    init_db()

