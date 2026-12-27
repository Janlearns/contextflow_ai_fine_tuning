import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/index.min.js";
import { startChat } from "./chat.js";
import { buildPrompt } from "./prompt.js";

const SPACE = "Janlearns/contextflow-ai";

let connection;
/** Connecting also wakes the Space if it is asleep. A failed attempt is dropped so the next question retries. */
function connect() {
  connection ??= Client.connect(SPACE, { events: ["data", "status"] }).catch((cause) => {
    connection = undefined;
    throw cause;
  });
  return connection;
}

startChat({
  label: {
    waiting: "Writing an answer. The first one can take a minute while the server wakes up.",
    failed: "No answer came back. The free server may be busy or out of quota, so try again later.",
  },
  ask: async (history, onText) => {
    const server = await connect();
    let reply = "";
    for await (const event of server.submit("/chat", { prompt: buildPrompt(history.at(-1).content) })) {
      if (event.type === "data") {
        reply = event.data[0] ?? "";
        if (reply) onText(reply);
      } else if (event.type === "status" && event.stage === "error") {
        throw new Error(event.message ?? "The server failed");
      } else if (event.type === "status" && event.stage === "complete") {
        break;
      }
    }
    return reply;
  },
});
connect().catch(console.error);
