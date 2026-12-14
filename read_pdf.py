from pypdf import PdfReader       #pypdy is a package, pdfreader is a tool to look inside the pdf
reader = PdfReader("sample.pdf")  #reader is a variable
text = ""
for page in reader.pages:
    text += page.extract_text()
print(f"Pages: {len(reader.pages)}")
print(f"Characters: {len(text)}")
print(text[:500])