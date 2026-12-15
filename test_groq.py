from dotenv import load_dotenv
from groq import Groq
import os

# Load API kry from .env
load_dotenv()

#Connect to Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

#send a message
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": "What is Artificial Intelligence?"}
    ]
)

# Print the answer
print(response.choices[0].message.content)
