import asyncio
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from services.grid_ingestion import GRIDIngestionService
from config.settings import get_settings

async def main():
    print("Initializing GRID Ingestion Service...")
    try:
        # Force settings reload or just pass key directly if needed, 
        # but the service should pick up .env if python-dotenv is loaded by settings.
        # Let's try passing the key directly to be sure, or rely on .env loading.
        # Ideally, config.settings loads .env automatically.
        
        async with GRIDIngestionService() as service:
            print(f"Using API Key: {service.api_key[:5]}...{service.api_key[-5:]}")
            print("Testing connection...")
            success = await service.test_connection()
            
            if success:
                print("[SUCCESS] GRID API connection successful!")
                sys.exit(0)
            else:
                print("[FAILED] GRID API connection failed.")
                sys.exit(1)
                
    except Exception as e:
        print(f"[!] Error during connection test: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
    
    asyncio.run(main())
