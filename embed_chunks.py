import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import json
from langchain_core.documents import Document

os.environ["HF_TOKEN"] = "add_your_huggingface_token_here"

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-2-7b-chat-hf",
    task="text-generation",
    temperature=0.7,
    model_kwargs={"max_length": 2048},
)
model = ChatHuggingFace(llm=llm)


CLEANED_DIR = "./regrouped"


def load_documents_from_cleaned():
    documents = []

    for filename in os.listdir(CLEANED_DIR):
        if not filename.endswith(".json"):
            continue

        file_path = os.path.join(CLEANED_DIR, filename)

        with open(file_path, "r", encoding="utf-8") as f:
            messages = json.load(f)

        for msg in messages:
            text = msg.get("chunk_text", "").strip()

            # Skip empty messages (safety)
            if not text:
                continue

            doc = Document(
                page_content=text,
                metadata={
                    "date": msg.get("date"),
                    "source_file": msg.get("source_file"),
                    "message_count": msg.get("message_count"),
                },
            )

            documents.append(doc)

    return documents


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

documents = load_documents_from_cleaned()
print(f"✅ Loaded {len(documents)} Documents")

BATCH_SIZE = 64
all_texts = [doc.page_content for doc in documents]
all_metadata = [doc.metadata for doc in documents]

vectors = []
metadata_batches = []

# 4️⃣ Batch embedding with progress updates
for i in range(0, len(all_texts), BATCH_SIZE):
    batch_texts = all_texts[i : i + BATCH_SIZE]
    batch_metadata = all_metadata[i : i + BATCH_SIZE]

    # embed_documents automatically calls the cloud if embeddings are set to HF cloud
    batch_vectors = embeddings.embed_documents(batch_texts)
    vectors.extend(batch_vectors)
    metadata_batches.extend(batch_metadata)

    # Progress update
    print(f"📌 Embedded {i + len(batch_texts)} / {len(all_texts)} documents")

# 5️⃣ Create vector store manually (so you persist after embedding)
vector_store = Chroma.from_documents(
    documents=[
        Document(page_content=text, metadata=meta)
        for text, meta in zip(all_texts, metadata_batches)
    ],
    embedding=embeddings,
    persist_directory="./chroma_langchain_db",  # if you are contributing, change this to avoid conflicts
)
