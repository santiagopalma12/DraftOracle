import asyncio
import asyncpg
import os

# Internal Docker connection string
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@db:5432/draftoracle").replace("postgresql+asyncpg", "postgresql")

async def inspect_table():
    try:
        print(f"Connecting to database...")
        conn = await asyncpg.connect(DATABASE_URL)
        
        table_name = "champion_synergies"
        print(f"Inspecting table: {table_name}")
        
        # Query generic info to get columns
        query = f"SELECT column_name, data_type FROM information_schema.columns WHERE table_name = '{table_name}'"
        rows = await conn.fetch(query)
        
        if not rows:
            print(f"Table '{table_name}' not found!")
        else:
            print(f"Found {len(rows)} columns:")
            print(f"{'Name':<20} {'Type':<15}")
            print("-" * 35)
            for row in rows:
                print(f"{row['column_name']:<20} {row['data_type']:<15}")
                
        await conn.close()
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(inspect_table())
