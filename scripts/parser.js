const fs = require("fs");
const path = require("path");

const RAW_DIR = "../raw";
const PARSED_DIR = "../parsed";

if (!fs.existsSync(PARSED_DIR)) {
  fs.mkdirSync(PARSED_DIR);
}

// Detects the start of a WhatsApp message
const messageStartRegex =
  /^(\d{1,2}\/\d{1,2}\/\d{2,4}),\s(\d{1,2}:\d{2}(?:\s?[APMapm]{2})?)\s-\s/;

const files = fs.readdirSync(RAW_DIR);

files.forEach((file) => {
  if (!file.endsWith(".txt")) return;

  const content = fs.readFileSync(path.join(RAW_DIR, file), "utf-8");
  const lines = content.split("\n");

  const messages = [];
  let currentMessage = null;

  lines.forEach((line) => {
    line = line.trim();
    if (!line) return;

    const match = line.match(messageStartRegex);

    if (match) {
      // Save previous message
      if (currentMessage) {
        messages.push(currentMessage);
      }

      const [, date, time] = match;

      // Remove date/time prefix
      const cleanedLine = line.replace(messageStartRegex, "");
      const separatorIndex = cleanedLine.indexOf(": ");

      // Ignore system messages
      if (separatorIndex === -1) {
        currentMessage = null;
        return;
      }

      currentMessage = {
        message: cleanedLine.slice(separatorIndex + 2).trim(),

        // 🔹 restored metadata
        date_raw: date,
        time_raw: time,

        source_file: file,
      };
    } else {
      // Continuation of previous message
      if (currentMessage) {
        currentMessage.message += " " + line;
      }
    }
  });

  if (currentMessage) {
    messages.push(currentMessage);
  }

  const outputFile = file.replace(".txt", ".json");
  fs.writeFileSync(
    path.join(PARSED_DIR, outputFile),
    JSON.stringify(messages, null, 2)
  );

  console.log(`Parsed ${file}: ${messages.length} messages`);
});
