import requests

API_BASE_URL = "http://127.0.0.1:8000"

try:
    response = requests.get(f"{API_BASE_URL}/health", timeout=2)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    print(f"Success: {response.status_code == 200}")
except Exception as e:
    print(f"Error: {e}")
