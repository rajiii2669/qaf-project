#Milestone 1: Install ollama and pypdf packages
import ollama
response = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": "Explain what a PDF is in one sentence."}],
)
print(response["message"]["content"])