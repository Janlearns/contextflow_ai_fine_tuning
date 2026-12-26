/** Wires the page's chat elements. `ask(history, onText)` resolves to the reply; `label` holds the page's wording. */
export function startChat({ ask, label }) {
  const [log, form, examples, error] = ["log", "form", "examples", "error"].map((id) => document.getElementById(id));
  const input = form.querySelector("textarea");
  const button = form.querySelector("button");
  const history = [];
  let busy = false;

  const add = (className, text) => {
    const line = document.createElement("p");
    line.className = className;
    line.textContent = text;
    log.append(line);
    log.scrollTop = log.scrollHeight;
    return line;
  };

  const send = async (text) => {
    const question = text.trim();
    if (!question || busy) return;
    busy = button.disabled = true;
    examples.hidden = true;
    error.textContent = "";
    input.value = "";
    const asked = add("user", question);
    const answer = add("pending", label.waiting);
    answer.setAttribute("aria-busy", "true");
    history.push({ role: "user", content: question });
    try {
      const reply = await ask(history, (partial) => {
        answer.className = "";
        answer.textContent = partial;
        log.scrollTop = log.scrollHeight;
      });
      if (!reply) throw new Error("empty reply");
      history.push({ role: "assistant", content: reply });
      answer.className = "";
      answer.textContent = reply;
      answer.removeAttribute("aria-busy");
      log.scrollTop = log.scrollHeight;
    } catch (cause) {
      console.error(cause);
      history.pop();
      asked.remove();
      answer.remove();
      input.value = question;
      examples.hidden = history.length > 0;
      error.textContent = cause.userMessage ?? label.failed;
    }
    busy = button.disabled = false;
    input.focus();
  };

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    send(input.value);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    send(input.value);
  });
  examples.addEventListener("click", (event) => {
    const example = event.target.closest("button");
    if (example) send(example.dataset.text);
  });
}
