
import fitz


def load_pdf(file_path):

    document = fitz.open(file_path) # fitz is use to open pdf

    pages = []

    for page_number, page in enumerate(document): #type:ignore

        text = page.get_text() # extract the page content

        if text.strip():
            pages.append({
                "page": page_number + 1,
                "text": text
            })

    document.close()

    return pages


if __name__ == "__main__":

    documents = load_pdf("data/aws_notes.pdf")

    print("Total pages:", len(documents))

    for doc in documents[:2]:
        print("\nPage:", doc["page"])
        print(doc["text"][:500])