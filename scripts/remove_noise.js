const fs = require("fs");
const path = require("path");

const PARSED_DIR = "../parsed";
const CLEANED_DIR = "../cleaned";

if (!fs.existsSync(CLEANED_DIR)) {
  fs.mkdirSync(CLEANED_DIR);
}

// --- UPDATED NOISE LIST ---
// All standalone words/phrases you pasted, normalized to lowercase for comparison
const NOISE_WORDS = [
  "<media omitted>",
  "this message was deleted",
  "<this message was edited>",
  "<view once voice message omitted>",
  "lol",
  "lmao",
  "😂😂",
  "yes",
  "no",
  "okay",
  "ok",
  "alright",
  "thanks",
  "thank you",
  "you're welcome",
  "true",
  "false",
  "sharp",
  "ajeh",
  "swrs",
  "omo",
  "chai",
  "eweeeee",
  "mad",
  "cook",
  "rest",
  "dey play",
  "composure",
  "steeze",
  "normal",
  "normally",
  "exactly",
  "sure",
  "confirmed",
  "nice one",
  "boss",
  "chief",
  "man",
  "bro",
  "guy",
  "babe",
];

// --- FUNCTION TO CHECK IF MESSAGE IS NOISE ---
function isNoise(message) {
  if (!message) return true;

  const trimmed = message.trim().toLowerCase();

  // Very short messages are likely noise
  if (trimmed.length < 5) return true;

  // Remove if message is exactly equal to any word in NOISE_WORDS
  return NOISE_WORDS.includes(trimmed);
}

// --- PROCESS FILES ---
const files = fs.readdirSync(PARSED_DIR);

files.forEach((file) => {
  if (!file.endsWith(".json")) return;

  const data = JSON.parse(
    fs.readFileSync(path.join(PARSED_DIR, file), "utf-8")
  );

  const cleaned = data.filter((item) => !isNoise(item.message));

  fs.writeFileSync(
    path.join(CLEANED_DIR, file),
    JSON.stringify(cleaned, null, 2)
  );

  console.log(`${file}: ${data.length} → ${cleaned.length} messages kept`);
});
