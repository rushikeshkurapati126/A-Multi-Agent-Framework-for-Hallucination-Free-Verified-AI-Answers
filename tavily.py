
from dotenv import load_dotenv
import os
import requests

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    print("ERROR: Tavily API key not loaded.")
    raise SystemExit

response = requests.post(
    "https://api.tavily.com/search",
    json={
        "api_key": api_key,
        "query": "Who is the current Prime Minister of India?",
        "search_depth": "advanced",
        "max_results": 5,
        "include_answer": True
    },
    timeout=30
)

print("HTTP STATUS:", response.status_code)

if response.ok:
    data = response.json()

    print("\nTAVILY ANSWER:")
    print(data.get("answer"))

    print("\nSEARCH RESULTS:")

    for item in data.get("results", []):
        print("\nTitle:", item.get("title"))
        print("URL:", item.get("url"))
        print("Content:", item.get("content"))
else:
    print(response.text)
