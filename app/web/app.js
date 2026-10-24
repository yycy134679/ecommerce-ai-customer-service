(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const timeFormatter = new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });

  const elements = {
    messages: document.querySelector("#messages"),
    emptyState: document.querySelector("#empty-state"),
    composer: document.querySelector("#composer"),
    input: document.querySelector("#message"),
    send: document.querySelector("#send"),
    newChat: document.querySelector("#new-chat"),
    sessionLabel: document.querySelector("#session-label"),
    announcer: document.querySelector("#announcer"),
  };

  let sessionId = "";
  let activeController = null;
  let busy = false;
  let followOutput = true;
  let activeSource = null;
  let citationSequence = 0;

  updateSessionLabel();
  resizeInput();

  elements.messages.addEventListener("scroll", () => {
    closeSource();
    const distance = elements.messages.scrollHeight - elements.messages.scrollTop - elements.messages.clientHeight;
    followOutput = distance < 96;
  });

  elements.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (busy) return;
    const text = elements.input.value.trim();
    if (!text) {
      elements.input.focus();
      return;
    }
    elements.input.value = "";
    resizeInput();
    void sendMessage(text);
  });

  elements.input.addEventListener("input", resizeInput);
  elements.input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    elements.composer.requestSubmit();
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      if (busy) return;
      const prompt = button.dataset.prompt || "";
      if (!prompt) return;
      elements.input.value = prompt;
      resizeInput();
      elements.composer.requestSubmit();
    });
  });

  elements.newChat.addEventListener("click", () => {
    if (activeController) activeController.abort();
    activeController = null;
    setBusy(false);
    sessionId = "";
    updateSessionLabel();
    clearConversation();
    elements.input.value = "";
    resizeInput();
    elements.announcer.textContent = "已开始新对话";
    elements.input.focus();
  });

  async function sendMessage(text) {
    followOutput = true;
    elements.emptyState.hidden = true;
    appendUserMessage(text);
    const assistant = appendAssistantMessage();
    const typewriter = new Typewriter(assistant.text, assistant.cursor);
    const controller = new AbortController();
    activeController = controller;
    setBusy(true);
    scrollToBottom("smooth");

    let sources = [];
    let completed = false;
    let receivedText = false;
    let streamError = "";

    try {
      const response = await fetch("/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: sessionId || null }),
        signal: controller.signal,
      });

      if (!response.ok) {
        if (response.status === 422) {
          throw new Error("消息为空或格式不正确，请修改后再试。");
        }
        throw new Error(`服务暂时没有响应（HTTP ${response.status}），请稍后重试。`);
      }
      if (!response.body) {
        throw new Error("浏览器没有收到可读取的回复流，请换一个浏览器再试。");
      }

      await readEventStream(response.body, ({ event, data }) => {
        if (event === "session" && typeof data.session_id === "string") {
          sessionId = data.session_id;
          updateSessionLabel();
          return;
        }

        if (event === "token" && typeof data.content === "string" && data.content) {
          if (!receivedText) {
            receivedText = true;
            assistant.typing.hidden = true;
          }
          typewriter.push(data.content);
          return;
        }

        if (event === "tool_start" && typeof data.id === "string") {
          assistant.addToolStart(data);
          return;
        }

        if (event === "tool_end" && typeof data.id === "string") {
          assistant.finishTool(data);
          return;
        }

        if (event === "sources" && Array.isArray(data.sources)) {
          sources = data.sources;
          return;
        }

        if (event === "done") {
          completed = true;
          return;
        }

        if (event === "error") {
          streamError = data.message || "模型服务暂时不可用，请稍后重试。";
        }
      });

      await typewriter.drain();
      assistant.typing.hidden = true;

      if (streamError) {
        assistant.showError(streamError);
        announce(streamError);
      } else if (!completed) {
        assistant.showError("连接提前结束，请再发一次或重试。");
        announce("连接提前结束，请再试一次。");
      } else {
        if (!receivedText) {
          assistant.text.textContent = "这轮没有收到文字回复，请再试一次。";
        }
        if (receivedText) assistant.complete(sources);
        announce(assistant.text.textContent || "客服回复完成。");
      }
    } catch (error) {
      if (error.name === "AbortError") return;
      assistant.typing.hidden = true;
      await typewriter.drain();
      const message = error instanceof Error ? error.message : "连接中断，请稍后再试。";
      assistant.showError(message);
      announce(message);
    } finally {
      typewriter.finish();
      if (activeController === controller) {
        activeController = null;
        setBusy(false);
        elements.input.focus();
      }
    }
  }

  function appendUserMessage(text) {
    const article = document.createElement("article");
    article.className = "message message--user";

    const head = document.createElement("div");
    head.className = "message-head";
    const time = document.createElement("time");
    time.textContent = timeFormatter.format(new Date());
    head.append(time);

    const bubble = document.createElement("div");
    bubble.className = "bubble bubble--user";
    const body = document.createElement("p");
    body.className = "bubble-text";
    body.textContent = text;
    bubble.append(body);
    article.append(head, bubble);
    elements.messages.append(article);
    return article;
  }

  function appendAssistantMessage() {
    const article = document.createElement("article");
    article.className = "message message--assistant";

    const head = document.createElement("div");
    head.className = "message-head";
    const mark = document.createElement("span");
    mark.className = "mini-mark";
    mark.setAttribute("aria-hidden", "true");
    mark.textContent = "M";
    const author = document.createElement("span");
    author.className = "author";
    author.textContent = "MewHelp";
    const time = document.createElement("time");
    time.textContent = timeFormatter.format(new Date());
    head.append(mark, author, time);

    const bubble = document.createElement("div");
    bubble.className = "bubble bubble--assistant";
    const badges = document.createElement("div");
    badges.className = "tool-badges";
    badges.hidden = true;
    badges.setAttribute("aria-label", "本轮调用的工具");
    const textBox = document.createElement("p");
    textBox.className = "bubble-text";
    const text = document.createTextNode("");
    textBox.append(text);
    const typing = document.createElement("span");
    typing.className = "typing";
    typing.setAttribute("aria-label", "客服正在输入");
    typing.append(document.createElement("span"), document.createElement("span"), document.createElement("span"));
    const cursor = document.createElement("span");
    cursor.className = "cursor";
    cursor.setAttribute("aria-hidden", "true");
    bubble.append(badges, textBox, typing, cursor);
    article.append(head, bubble);
    elements.messages.append(article);
    const toolNodes = new Map();

    return {
      text,
      cursor,
      typing,
      addToolStart(data) {
        const label = data.label || data.name || "工具";
        const summary = toolSummary(data.name, data.args);
        const badge = document.createElement("span");
        badge.className = "tool-badge is-running";
        badge.dataset.toolId = data.id;
        badge.textContent = `正在${label}…`;
        badges.hidden = false;
        badges.append(badge);
        toolNodes.set(data.id, { badge, label, summary, name: data.name });
        announce(`正在${label}`);
      },
      finishTool(data) {
        const item = toolNodes.get(data.id);
        if (!item) return;
        item.badge.classList.remove("is-running");
        if (data.ok) {
          item.badge.textContent = item.summary
            ? `${item.label} · ${item.summary}`
            : item.label;
          return;
        }
        item.badge.classList.add("is-error");
        item.badge.textContent = item.summary
          ? `${item.label} · ${item.summary} · 查询失败`
          : `${item.label} · 查询失败`;
        announce(`${item.label}失败`);
      },
      complete(sources) {
        const content = text.textContent;
        const sourceMap = new Map(sources.map((item) => [String(item.citation), item]));
        textBox.replaceChildren();
        let offset = 0;
        for (const match of content.matchAll(/\[(\d+)\]/g)) {
          textBox.append(document.createTextNode(content.slice(offset, match.index)));
          const source = sourceMap.get(match[1]);
          if (source) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "citation";
            button.textContent = match[0];
            button.setAttribute("aria-label", `查看来源 ${match[1]}`);
            button.setAttribute("aria-expanded", "false");
            button.setAttribute("aria-haspopup", "dialog");
            button.dataset.sourceId = `source-${++citationSequence}`;
            button.addEventListener("click", () => showSource(source, button));
            textBox.append(button);
          } else textBox.append(document.createTextNode(match[0]));
          offset = match.index + match[0].length;
        }
        textBox.append(document.createTextNode(content.slice(offset)));
        const feedback = document.createElement("div");
        feedback.className = "answer-feedback";
        feedback.setAttribute("aria-label", "回答满意度");
        const status = document.createElement("span");
        status.setAttribute("aria-live", "polite");
        const answerId = typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
        let locked = false;
        for (const [value, icon, label] of [["up", "👍", "满意"], ["down", "👎", "不满意"]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = icon;
          button.setAttribute("aria-label", label);
          button.setAttribute("aria-pressed", "false");
          button.addEventListener("click", () => {
            if (locked) return;
            locked = true;
            button.setAttribute("aria-pressed", "true");
            feedback.querySelectorAll("button").forEach((item) => { item.disabled = true; });
            status.textContent = "已反馈";
            const signal = { answer_id: answerId, session_id: sessionId, value, created_at: new Date().toISOString() };
            try {
              const saved = JSON.parse(localStorage.getItem("mewhelp-feedback") || "[]");
              localStorage.setItem("mewhelp-feedback", JSON.stringify([...saved, signal].slice(-200)));
            } catch { /* 浏览器禁用存储时仍保留本次选中状态。 */ }
            window.dispatchEvent(new CustomEvent("mewhelp:feedback", { detail: signal }));
          });
          feedback.append(button);
        }
        feedback.append(status);
        bubble.append(feedback);
      },
      showError(message) {
        bubble.classList.add("bubble--error");
        this.typing.hidden = true;
        toolNodes.forEach((item) => {
          if (!item.badge.classList.contains("is-running")) return;
          item.badge.classList.remove("is-running");
          item.badge.classList.add("is-error");
          item.badge.textContent = `${item.label} · 查询失败`;
        });
        const note = document.createElement("p");
        note.className = "message-error";
        note.textContent = message;
        bubble.append(note);
      },
    };
  }

  function closeSource(restoreFocus = false) {
    if (!activeSource) return;
    const { panel, anchor } = activeSource;
    activeSource = null;
    panel.remove();
    anchor.setAttribute("aria-expanded", "false");
    anchor.removeAttribute("aria-controls");
    if (restoreFocus && anchor.isConnected) anchor.focus({ preventScroll: true });
  }

  document.addEventListener("click", (event) => {
    if (!activeSource) return;
    if (activeSource.panel.contains(event.target) || activeSource.anchor.contains(event.target)) return;
    closeSource();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !activeSource) return;
    event.preventDefault();
    closeSource(true);
  });
  document.addEventListener("focusin", (event) => {
    if (activeSource && !activeSource.panel.contains(event.target) && event.target !== activeSource.anchor) {
      closeSource();
    }
  });
  window.addEventListener("resize", () => closeSource());
  window.addEventListener("scroll", (event) => {
    if (activeSource && !activeSource.panel.contains(event.target)) closeSource();
  }, true);

  function showSource(source, anchor) {
    const isCurrent = activeSource?.anchor === anchor;
    closeSource();
    if (isCurrent) return;
    const panel = document.createElement("section");
    panel.id = anchor.dataset.sourceId;
    panel.className = "source-popover";
    panel.setAttribute("role", "dialog");
    const header = document.createElement("div");
    header.className = "source-header";
    const close = document.createElement("button");
    close.type = "button";
    close.className = "source-close";
    close.textContent = "关闭";
    close.addEventListener("click", () => closeSource(true));
    const title = document.createElement("h2");
    title.id = `${panel.id}-title`;
    title.textContent = `来源 [${source.citation}]`;
    panel.setAttribute("aria-labelledby", title.id);
    header.append(title, close);
    const path = document.createElement("p");
    path.className = "source-path";
    path.textContent = source.section_path || source.category;
    const original = document.createElement("div");
    original.className = "source-original";
    original.tabIndex = 0;
    original.setAttribute("role", "region");
    original.setAttribute("aria-label", "知识块原文");
    original.textContent = source.answer;
    const link = document.createElement("a");
    link.textContent = "打开原文知识块";
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener";
    panel.append(header, path, original, link);
    document.body.append(panel);

    const margin = 16;
    const gap = 8;
    const rect = anchor.getBoundingClientRect();
    const below = Math.max(0, window.innerHeight - rect.bottom - gap - margin);
    const above = Math.max(0, rect.top - gap - margin);
    // 先量自然高度，再选方向，长原文只在可用高度内滚动。
    const naturalHeight = panel.getBoundingClientRect().height;
    const useBelow = below >= naturalHeight || below >= above;
    panel.style.maxHeight = `${Math.min(480, useBelow ? below : above)}px`;
    const { width, height } = panel.getBoundingClientRect();
    panel.style.left = `${Math.max(margin, Math.min(rect.left, window.innerWidth - width - margin))}px`;
    panel.style.top = `${useBelow ? rect.bottom + gap : Math.max(margin, rect.top - gap - height)}px`;
    activeSource = { panel, anchor };
    anchor.setAttribute("aria-expanded", "true");
    anchor.setAttribute("aria-controls", panel.id);
    close.focus({ preventScroll: true });
  }

  function toolSummary(name, args) {
    if (!args || typeof args !== "object") return "";
    if (name === "create_ticket") return String(args.ticket_type || "");
    const first = Object.values(args)[0];
    if (first === undefined || first === null) return "";
    const text = String(first);
    return text.length > 24 ? `${text.slice(0, 24)}…` : text;
  }

  class Typewriter {
    constructor(textNode, cursor) {
      this.textNode = textNode;
      this.cursor = cursor;
      this.queue = "";
      this.timer = null;
      this.waiters = [];
    }

    push(text) {
      if (!text) return;
      this.queue += text;
      if (this.timer === null) this.tick();
    }

    tick = () => {
      this.timer = null;
      if (!this.queue) {
        this.cursor.classList.remove("is-live");
        this.resolveWaiters();
        return;
      }

      if (reduceMotion) {
        this.textNode.appendData(this.queue);
        this.queue = "";
        this.cursor.classList.remove("is-live");
        scrollIfFollowing();
        this.resolveWaiters();
        return;
      }

      const next = this.takeCharacter();
      this.textNode.appendData(next);
      this.cursor.classList.add("is-live");
      scrollIfFollowing();

      if (this.queue) {
        this.timer = window.setTimeout(this.tick, 17);
      } else {
        this.cursor.classList.remove("is-live");
        this.resolveWaiters();
      }
    };

    takeCharacter() {
      const first = this.queue[0];
      const code = first.charCodeAt(0);
      const length = code >= 0xd800 && code <= 0xdbff && this.queue.length > 1 ? 2 : 1;
      const character = this.queue.slice(0, length);
      this.queue = this.queue.slice(length);
      return character;
    }

    drain() {
      if (!this.queue && this.timer === null) return Promise.resolve();
      return new Promise((resolve) => this.waiters.push(resolve));
    }

    finish() {
      if (this.timer !== null) window.clearTimeout(this.timer);
      this.timer = null;
      this.queue = "";
      this.cursor.classList.remove("is-live");
      this.resolveWaiters();
    }

    resolveWaiters() {
      const waiters = this.waiters;
      this.waiters = [];
      waiters.forEach((resolve) => resolve());
    }
  }

  async function readEventStream(stream, onEvent) {
    const reader = stream.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        buffer = consumeBlocks(buffer, onEvent);
      }
      buffer = consumeBlocks(buffer, onEvent);
    } finally {
      reader.releaseLock();
    }
  }

  function consumeBlocks(buffer, onEvent) {
    buffer = buffer.replace(/\r\n/g, "\n");
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (block.trim()) onEvent(parseEventBlock(block));
      boundary = buffer.indexOf("\n\n");
    }
    return buffer;
  }

  function parseEventBlock(block) {
    let event = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (!line || line.startsWith(":")) continue;
      const separator = line.indexOf(":");
      const field = separator === -1 ? line : line.slice(0, separator);
      let value = separator === -1 ? "" : line.slice(separator + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") event = value;
      if (field === "data") dataLines.push(value);
    }

    let data = {};
    if (dataLines.length) {
      try {
        data = JSON.parse(dataLines.join("\n"));
      } catch {
        throw new Error("回复数据格式不正确，请稍后重试。");
      }
    }
    return { event, data };
  }

  function setBusy(value) {
    busy = value;
    elements.send.disabled = value;
    elements.composer.setAttribute("aria-busy", String(value));
    const label = elements.send.querySelector("span");
    if (label) label.textContent = value ? "生成中" : "发送";
    document.querySelectorAll("[data-prompt]").forEach((button) => {
      button.disabled = value;
    });
  }

  function resizeInput() {
    elements.input.style.height = "auto";
    elements.input.style.height = `${Math.min(elements.input.scrollHeight, 160)}px`;
  }

  function scrollIfFollowing() {
    if (!followOutput) return;
    elements.messages.scrollTop = elements.messages.scrollHeight;
  }

  function scrollToBottom(behavior) {
    elements.messages.scrollTo({
      top: elements.messages.scrollHeight,
      behavior: reduceMotion ? "auto" : behavior,
    });
  }

  function clearConversation() {
    closeSource();
    elements.messages.querySelectorAll(".message").forEach((node) => node.remove());
    elements.emptyState.hidden = false;
    elements.messages.scrollTop = 0;
    followOutput = true;
  }

  function announce(message) {
    elements.announcer.textContent = "";
    window.setTimeout(() => {
      elements.announcer.textContent = message;
    }, 30);
  }

  function updateSessionLabel() {
    if (!sessionId) {
      elements.sessionLabel.textContent = "尚未开始";
      elements.sessionLabel.title = "尚未开始";
      return;
    }
    const compact = sessionId.length > 13 ? `${sessionId.slice(0, 8)}…${sessionId.slice(-4)}` : sessionId;
    elements.sessionLabel.textContent = compact;
    elements.sessionLabel.title = sessionId;
  }

})();
