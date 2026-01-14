# 🎓 FUTO AI (Open Source)

![Status](https://img.shields.io/badge/Status-Beta_prototype-yellow)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Focus](https://img.shields.io/badge/Focus-RAG_%26_NLP-green)
![Data Source](https://img.shields.io/badge/Data-WhatsApp_Exports-25D366)

> **"Solving the Information Fragmentation problem at FUTO."**

**FUTO AI** is an experimental Retrieval-Augmented Generation (RAG) system designed to act as a central knowledge base for students. It is trained on the exported chat logs of **18 different departmental WhatsApp groups** to capture the "tribal knowledge" that never makes it to the official school website.

---

## 🏗️ High-Level Architecture

We are dealing with unstructured social data, so the pipeline is critical. Here is how FUTO AI processes the WhatsApp chats:

```mermaid
graph TD
    A[📂 WhatsApp Exports .txt] -->|Regex Cleaning| B(Cleaned Text)
    B -->|LangChain Splitter| C[🗂️ Text Chunks]
    C -->|HuggingFace| D{Embeddings}
    D -->|Upsert| E[(Vector Database)]

    U[👤 Student User] -->|Query| F[App Interface]
    F -->|Search| E
    E -->|Retrieved Context + Query| G[LLM Inference]
    G -->|Answer| U
```

## 🧪 The Engineering Journey

Building a RAG system on clean Wikipedia articles is easy. Building one on **18 diverse WhatsApp groups** full of slang, emojis, and noise is a different beast. Here is a transparent look at the hurdles I faced.

### Challenge 1: The "Noise" in WhatsApp Exports

- **The Problem:** WhatsApp exports are about 40% noise. They contain system messages (_"Messages and calls are end-to-end encrypted"_), timestamps, birthday wished, greetings and "sticker" notifications.
- **The Fix:** I wrote a custom cleaning pipeline using **Regex** to strip timestamps, remove system notifications, and anonymize phone numbers before embedding.

<details>
 <summary><b>🔻 Click to view the Cleaning Script (Node.js)</b></summary>

```javascript
const fs = require("fs");
const path = require("path");

// A sample of the "Noise Words" specific to Nigerian Student Chats
const NOISE_WORDS = [
  "<media omitted>",
  "this message was deleted",
  "lol",
  "lmao",
  "😂😂",
  "yes",
  "no",
  "okay",
  "thanks",
  "sharp",
  "ajeh",
  "swrs",
  "omo",
  "chai",
  "mad",
  "cook",
  "rest",
  "dey play",
  "steeze",
  "boss",
  "chief",
];

function isNoise(message) {
  if (!message) return true;
  const trimmed = message.trim().toLowerCase();

  // Filter out short reactions and specific slang
  if (trimmed.length < 5) return true;
  return NOISE_WORDS.includes(trimmed);
}
```

// ... (Full script in repo)

</details>

#### 📊 Data Cleaning Metrics by Department

Here is the breakdown of how much noise (spam, emojis, short texts) was removed from each departmental group.

| Department / Group         | 📥 Raw Messages | 🧹 Cleaned Messages | 🗑️ Noise Removed | 📉 % Noise |
| :------------------------- | :-------------- | :------------------ | :--------------- | :--------- |
| **Mechanical Eng (MEE)**   | 87,285          | 52,981              | 34,304           | **39.3%**  |
| **RAD (Group 2)**          | 81,797          | 57,831              | 23,966           | **29.3%**  |
| **Computer Science (CSC)** | 53,804          | 35,238              | 18,566           | **34.5%**  |
| **Electrical Power (EPE)** | 26,289          | 18,858              | 7,431            | **28.3%**  |
| **Civil Engineering**      | 25,118          | 16,847              | 8,271            | **32.9%**  |
| **Electrical Eng (ELE)**   | 20,832          | 14,578              | 6,254            | **30.0%**  |
| **Computer Eng (CPE)**     | 18,419          | 12,224              | 6,195            | **33.6%**  |
| **Biochem (BCH)**          | 18,353          | 12,186              | 6,167            | **33.6%**  |
| **Cyber Security (CYB)**   | 16,414          | 10,969              | 5,445            | **33.2%**  |
| **Radiography**            | 8,500           | 4,821               | 3,679            | **43.3%**  |
| **Hostel E**               | 6,563           | 3,167               | 3,396            | **51.7%**  |
| **Tetfund (Male/Female)**  | 5,227           | 2,035               | 3,192            | **61.1%**  |
| **Software Eng (SE)**      | 4,715           | 3,453               | 1,262            | **26.8%**  |
| **Hostel B**               | 2,570           | 1,917               | 653              | **25.4%**  |
| **SMHOS Eziobodo**         | 849             | 754                 | 95               | **11.2%**  |
| **Building Tech**          | 657             | 247                 | 410              | **62.4%**  |
| **Hostel NDDC**            | 312             | 77                  | 235              | **75.3%**  |
| **Tetfund II**             | 235             | 55                  | 180              | **76.6%**  |
| **TOTAL**                  | **366,160**     | **233,485**         | **132,675**      | **36.2%**  |

> **Observation:** Hostel and General groups (like Tetfund/NDDC) tend to have significantly higher noise (up to 76%) compared to departmental academic groups.

### 🧠 Phase 2: The Embedding Bottleneck

Once the data was cleaned, the next challenge was converting massive text files into mathematical vectors that the AI could "understand."

#### 1. The "Localhost" Crash

- **The Scale:** After splitting the text into chunks, **243,682 standalone documents** were generated.
- **The Attempt:** I initially tried to generate embeddings locally on my machine.
- **The Failure:** 💥 **System Crash.** The process consumed all available RAM and froze the OS. The sheer volume of vector calculations (243k \* 1536 dimensions) was too much for a standard local environment.

#### 2. The Solution: Google Colab & Batch Processing

- **The Fix:** I migrated the pipeline to **Google Colab** (TPU/GPU runtime) and rewrote the ingestion script to process data in **batches of 64**.
- **The Result:** The process that crashed my local PC was completed in **~30 minutes** on the cloud.
- **Outcome:** Successfully upserted ~243k vectors into the ChromaDB store.

<details>
<summary><b>🛠️ View the Batch Processing Script</b></summary>

```python
documents = load_documents_from_cleaned()
print(f"✅ Loaded {len(documents)} Documents")

BATCH_SIZE = 64
all_texts = [doc.page_content for doc in documents]
all_metadata = [doc.metadata for doc in documents]

vectors = []
metadata_batches = []

# 4️⃣ Batch embedding with progress updates (Prevents Memory Overflow)
for i in range(0, len(all_texts), BATCH_SIZE):
    batch_texts = all_texts[i : i + BATCH_SIZE]
    batch_metadata = all_metadata[i : i + BATCH_SIZE]

    # embed_documents automatically calls the cloud if embeddings are set to HF cloud
    batch_vectors = embeddings.embed_documents(batch_texts)
    vectors.extend(batch_vectors)
    metadata_batches.extend(batch_metadata)

    # Progress update
    print(f"📌 Embedded {i + len(batch_texts)} / {len(all_texts)} documents")

# 5️⃣ Create vector store manually (Persist to Disk)
vector_store = Chroma.from_documents(
    documents=[
        Document(page_content=text, metadata=meta)
        for text, meta in zip(all_texts, metadata_batches)
    ],
    embedding=embeddings,
    persist_directory="./chroma_langchain_db"
)
```

</details>

### Challenge 2: Retrieval Accuracy (The "Lost in the Middle" Phenomenon)

After successfully embedding the 243k cleaned messages, I ran the first full test. The result? **Disaster.**

#### 1. Problem: The "Dumb" Model

Despite having the data, the RAG system kept answering _"I don't know"_ or simply hallucinating.

> _Proof of Failure: The model retrieving irrelevant one-liners._ > ![RAG Failing Screenshot](https://drive.google.com/file/d/1f8L0oY-FmoUDTQIWthtDPXScDvriVVM7/view?usp=drive_link)

**The Root Cause:**
I debugged the retrieval step and realized the issue: **WhatsApp messages are not standalone documents.**

- _Query:_ "When is the MEE 101 exam?"
- _Retrieved Chunk:_ "Yes." (Message sent 1 minute after the exam schedule was posted).
- _Result:_ The LLM sees "Yes" and has zero context to answer the question.

#### 2. The Fix: "Sliding Window" Grouping

I realized that to capture meaning, I needed to group messages together. I wrote a script to concatenate **5-6 consecutive messages** into a single "conversation chunk" with a sliding window overlap to preserve context across splits.

<details>
<summary><b>🛠️ View the "Sliding Window" Regrouping Script</b></summary>

```python
import json
from collections import defaultdict

WINDOW_SIZE = 6   # messages per chunk
STEP_SIZE = 3     # overlap

def regroup_file(file_path):
    # ... (loads json) ...

    # group messages by date first
    messages_by_date = defaultdict(list)
    # ... (grouping logic) ...

    regrouped_chunks = []
    for date, msgs in messages_by_date.items():
        # The Sliding Window Logic
        for i in range(0, len(msgs), STEP_SIZE):
            window = msgs[i : i + WINDOW_SIZE]
            if len(window) < 2: continue

            chunk_text = " ".join(window) # Concatenate valid context

            regrouped_chunks.append({
                "chunk_text": chunk_text,
                "date": date,
                "message_count": len(window)
            })
    return regrouped_chunks
```

</details>

#### 3. Data Optimization (Quality > Quantity)

By restructuring the data from single messages into "conversation windows" (6 messages concatenated), we drastically reduced the vector search space while increasing context.

| Metric                   | Phase 2 (Naïve Split) | Phase 3 (Context Window) | Improvement       |
| :----------------------- | :-------------------- | :----------------------- | :---------------- |
| **Total Vector Chunks**  | ~243,682              | **82,675**               | 📉 66% Reduction  |
| **Avg Tokens per Chunk** | ~15                   | ~80                      | 📈 Richer Context |
| **Retrieval Speed**      | Slow (High latency)   | **Fast**                 | ⚡ Faster Search  |

> **Analysis:** The consistent ~66% reduction confirms that our sliding window (Step Size 3) effectively compressed every 3 raw messages into 1 rich context chunk.

#### 4. The Result

After re-embedding the new 82,675 chunks, the system performance skyrocketed. The RAG could now "read" the conversation surrounding each standalone message or keyword.

> _Proof of Success: The model correctly answering the same question.._ > ![RAG Performing Better Screenshot](https://drive.google.com/file/d/1xx1IXeABNpHlO7Z6QEInmHbz6oxF0K1N/view?usp=drive_link)

## 🛠️ Tech Stack

- **Core Logic:** ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
- **Data Processing:** ![Node.js](https://img.shields.io/badge/Node.js-43853D?style=for-the-badge&logo=node.js&logoColor=white)
- **Orchestration:** ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
- **Vector Database:** ![ChromaDB](https://img.shields.io/badge/ChromaDB-Data_Store-important?style=for-the-badge)
- **Embeddings:** ![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
- **Frontend:** ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

## 🚀 Getting Started

Since this is a hybrid project (Node.js for cleaning, Python for AI), follow these steps carefully.

### Prerequisites

- **Python 3.10+**
- **Node.js** (for the initial cleaning script)
- **API Keys:** HuggingFace or OpenAI API Key.

### Installation

1.  **Clone the Repository**

    ```bash
    git clone [git@github.com:Emmanuel-xt/futo-ai-RAG.git]
    ```

2.  **Install Python Dependencies**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up Environment Variables**
    Create a `.env` file in the root directory:

    ```bash
    HF_TOKEN=your_token_here

    GROQ_API_KEY=your_key_here
    ```

### Usage Pipeline

**Step 1: Clean the Raw WhatsApp Exports (Node.js)**

```bash
# Removes "Media omitted", timestamps, and noise
node scripts/remove_noise.js
```

**Step 2: Parse the cleaned data (Node.js)**

```bash
# Converts the cleaned .txt to a well structured JSON
node scripts/parser.js
```

**Step 3: Regroup the parsed data (Python)**

```bash
# Concatenates the JSON to chunked documents
python scripts/regroup.py
```

**Step 4: Embedding and Vectore Store Persisting (Python)**

```bash
# embeds the chunked data and saves the vector embeding to a vectore store in the local directory
python embed_chunks.py
```

### 🚀Launch the Frontend

```bash
streamlit run app.py
```

## 🗺️ Roadmap

We are currently in **Beta**. Here is what we are building next:

- [x] **Core Pipeline:** Clean, Regroup, and Embed WhatsApp Data.
- [x] **Vector Database:** Successfully migrated to ChromaDB with 82k+ optimized chunks.
- [x] **Frontend:** Build a simple chat interface using Streamlit.
- [ ] **Date Filtering:** Add metadata filters so the AI knows that a message from 2023 is "old news."
- [ ] **Voice Notes:** Integrate OpenAI Whisper to transcribe and search audio messages.
- [ ] **Pidgin Support:** Fine-tune the embedding model on Nigerian student slang.

---

## 🤝 Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1.  **Fork the Project**
2.  **Create your Feature Branch** (`git checkout -b feature/AmazingFeature`)
3.  **Commit your Changes** (`git commit -m 'Add some AmazingFeature'`)
4.  **Push to the Branch** (`git push origin feature/AmazingFeature`)
5.  **Open a Pull Request**

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

## 📧 Contact

**Your Name** - [LinkedIn Profile](https://linkedin.com/in/yourprofile) - your.email@example.com

Project Link: [https://github.com/yourusername/futo-ai](https://github.com/yourusername/futo-ai)

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=auto&height=100&section=footer"/>
</p>
