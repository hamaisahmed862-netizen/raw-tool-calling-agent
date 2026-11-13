import os
import requests

response = requests.get(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
    timeout=30,
)
print(response.status_code)
for model in response.json().get("data", []):
    print(model["id"])