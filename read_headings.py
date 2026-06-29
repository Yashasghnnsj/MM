import re
try:
    import pypdf
    with open("Hybrid ARIMA RNN.pdf", "rb") as f:
        reader = pypdf.PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
            
        headings = re.findall(r'^[IVXLCDM]+\.\s+[A-Z\s]+$', text, re.MULTILINE)
        print("HEADINGS:")
        for h in headings:
            print(h)
except Exception as e:
    print(f"Error: {e}")
