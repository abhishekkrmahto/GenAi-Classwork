from app.rag.pdf_loader import load_pdf
from app.rag.chunker import create_chunks

def ingest_pdf(file_path):
  # page = [{page_number,text}...]
  pages = load_pdf(file_path=file_path)
  all_chunks = []
  for page in pages:
    chunks = create_chunks(
        page["text"], chunk_size=500, overlap_Size=150
    )
    for chunk in chunks:
      all_chunks.append(
          {"text": chunk, "page": page["page"], "source": file_path}
      )
  return all_chunks


if __name__ == "__main__":
  chunks = ingest_pdf("data/aws_notes.pdf")
  print("TOTAL CHUNKS = ", len(chunks))
  for i, chunk in enumerate(chunks[:3]):  # first 3 elements of chunks
    print("\nCHUNK NUMBER = ", i + 1)
    print("PAGE = ", chunk["page"])
    print("TEXT = ", chunk["text"])
