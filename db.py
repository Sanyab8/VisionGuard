import psycopg
import os

def get_connection():
    return psycopg.connect(
        host="localhost",
        port=5433,
        dbname="visionguard",
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"]
    )

with get_connection() as conn:
    print("Database connected successfully")

def create_tables():
    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                id SERIAL PRIMARY KEY,
                filename TEXT NOT NULL,
                fps DOUBLE PRECISION,
                sampled_frames INTEGER
            );
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS qa_results (
                id SERIAL PRIMARY KEY,
                video_id INTEGER REFERENCES videos(id),
                question TEXT,
                answer TEXT,
                timestamp_seconds DOUBLE PRECISION,
                similarity DOUBLE PRECISION
            );
        """)
    
def add_video(filename, fps, sampled_frames):
    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO videos (filename, fps, sampled_frames)
            VALUES (%s, %s, %s)
            RETURNING id;
        """, (filename, fps, sampled_frames))

        return cursor.fetchone()[0]

def save_answer(video_id, question, answer, timestamp, similarity):
    with get_connection() as conn:

        conn.execute("""
            INSERT INTO qa_results (
                video_id,
                question,
                answer,
                timestamp_seconds,
                similarity
            )
            VALUES (%s, %s, %s, %s, %s);
        """, (video_id, question, answer, timestamp, similarity))


if __name__ == "__main__":
    create_tables()
    print("Tables created successfully")