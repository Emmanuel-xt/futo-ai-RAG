import os
import json
from collections import defaultdict

CLEANED_DIR = "./cleaned"
OUTPUT_DIR = "./regrouped"

WINDOW_SIZE = 6   # number of consecutive messages per chunk
STEP_SIZE = 3     # overlap (sliding window)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def regroup_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        messages = json.load(f)

    # group messages by date
    messages_by_date = defaultdict(list)

    for msg in messages:
        text = msg.get("message", "").strip()
        if not text:
            continue
        date = msg.get("date_raw")
        messages_by_date[date].append(text)

    regrouped_chunks = []

    for date, msgs in messages_by_date.items():
        for i in range(0, len(msgs), STEP_SIZE):
            window = msgs[i : i + WINDOW_SIZE]
            if len(window) < 2:
                continue  # skip weak chunks

            chunk_text = " ".join(window)

            regrouped_chunks.append({
                "chunk_text": chunk_text,
                "date": date,
                "source_file": os.path.basename(file_path),
                "message_count": len(window)
            })

    return regrouped_chunks


def regroup_all():
    total_chunks = 0

    for filename in os.listdir(CLEANED_DIR):
        if not filename.endswith(".json"):
            continue

        input_path = os.path.join(CLEANED_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        chunks = regroup_file(input_path)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        print(f"✅ {filename}: {len(chunks)} chunks created")
        total_chunks += len(chunks)

    print(f"\n🎯 Total regrouped chunks: {total_chunks}")


if __name__ == "__main__":
    regroup_all()
