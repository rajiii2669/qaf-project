import ollama
from pypdf import PdfReader
reader = PdfReader("sample.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()
    question = "Give me in two lines about this pdf?"
    prompt = f"""Answer the question using only the document below.
If the answer is not in the document, say you don't know.

Document:
{text[:6000]}

Question: {question}"""
response = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": prompt}],
)
print(response["message"]["content"])