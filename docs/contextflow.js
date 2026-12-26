import { startChat } from "./chat.js";
import { buildPrompt } from "./prompt.js";
import { Wllama } from "./wllama/index.js";

const BASE_MODEL =
  "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf";
const here = (path) => new URL(path, import.meta.url).href;
const $ = (id) => document.getElementById(id);

async function load() {
  $("error").textContent = "";
  $("load").hidden = true;
  $("loading").hidden = false;
  const engine = new Wllama({ default: here("wllama/wllama.wasm") });
  try {
    await engine.loadModelFromUrl(
      { url: BASE_MODEL, loraUrls: [here("contextflow-lora.gguf")] },
      {
        n_ctx: 2048,
        progressCallback: ({ loaded, total }) => {
          const done = total ? loaded / total : 0;
          $("loading").querySelector("progress").value = done;
          $("status").textContent = done < 1 ? `Downloading, ${Math.floor(done * 100)}%` : "Starting the model";
        },
      },
    );
  } catch (cause) {
    console.error(cause);
    engine.exit().catch(() => {});
    $("loading").hidden = true;
    $("load").hidden = false;
    $("error").textContent = "The model could not start. Check your connection, or try a computer with more free memory.";
    return;
  }
  $("start").hidden = true;
  for (const id of ["examples", "log", "form"]) $(id).hidden = false;
  startChat({
    label: { waiting: "Writing an answer", failed: "No answer came back. Try again." },
    ask: async (history, onText) => {
      let reply = "";
      await engine.createCompletion({
        prompt: buildPrompt(history.at(-1).content),
        max_tokens: 200,
        temperature: 0,
        repeat_penalty: 1.1,
        // Training padded with </s> (token 2), so the model rarely ends an answer unless nudged.
        logit_bias: { 2: 2 },
        stop: ["</s>", "<|user|>", "<|system|>"],
        stream: true,
        onData: (chunk) => {
          reply += chunk.choices[0]?.text ?? "";
          if (reply.trim()) onText(reply.trimStart());
        },
      });
      return reply.trim();
    },
  });
  $("form").querySelector("textarea").focus();
}

$("load").addEventListener("click", load);
