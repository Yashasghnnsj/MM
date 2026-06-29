import sys
try:
    import pypdf
    with open("Hybrid ARIMA RNN.pdf", "rb") as f:
        reader = pypdf.PdfReader(f)
        text = ""
        for i in range(min(5, len(reader.pages))):
            text += reader.pages[i].extract_text() + "\n"
        print(text[:3000])
except Exception as e:
    print(f"Error: {e}")
