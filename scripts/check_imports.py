import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

print("Checking imports...")
try:
    print("Attempting to import src.api.main...")
    import src.api.main
    print("SUCCESS: Successfully imported src.api.main")
except ImportError as e:
    print(f"FAILED: ImportError in src.api.main: {e}")
except ModuleNotFoundError as e:
    print(f"FAILED: ModuleNotFoundError in src.api.main: {e}")
except Exception as e:
    print(f"FAILED: Error in src.api.main: {e}")

try:
    print("Attempting to import src.tasks...")
    import src.tasks
    print("SUCCESS: Successfully imported src.tasks")
except Exception as e:
    print(f"FAILED: Error in src.tasks: {e}")
