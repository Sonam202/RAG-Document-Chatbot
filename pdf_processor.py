
from pypdf import PdfReader

# Read PDF file
reader = PdfReader("data/sample.pdf")

# Extract text
text = ""

for page in reader.pages:
    text += page.extract_text() or ""

# Display extracted text
print(text)
