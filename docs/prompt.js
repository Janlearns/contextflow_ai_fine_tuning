// Prompts and task detection mirror app/preprocessing/formatter.py: the model was trained on exactly this text.
const SYSTEM_PROMPTS = {
  company:
    "You are a company profile summarizer. Given the company information in the context, write a brief company profile summary. Only use information provided in the context. Do not add any information that is not in the context. Do not mention CEO names, website URLs, or details not provided. Keep your response concise and factual.",
  chatbot: "You are a helpful assistant. Answer the user's question accurately and concisely.",
  qa: "You are a reading comprehension assistant. Answer the question based only on the given context. Keep your answer brief and to the point.",
};
const COMPANY_WORDS =
  /company|perusahaan|business|founded|revenue|employees|legal type|headquartered|located in|sector/i;

/** The first line is the question, anything below it is the text to answer from. */
export function buildPrompt(message) {
  const text = message.replace(/<\/?s>|<\|\w+\|>/g, "").trim();
  const context = text.split("\n").slice(1).join("\n").trim();
  const task = COMPANY_WORDS.test(text) ? "company" : context.length > 100 ? "qa" : "chatbot";
  return `<|system|>\n${SYSTEM_PROMPTS[task]}</s>\n<|user|>\n${text}</s>\n<|assistant|>\n`;
}
