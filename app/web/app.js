(() => {
  "use strict";

  const reduceMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)",
  ).matches;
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
    conversationNav: document.querySelector("#conversation-nav"),
    conversationList: document.querySelector("#conversation-list"),
    conversationEmpty: document.querySelector("#conversation-empty"),
    announcer: document.querySelector("#announcer"),
    ticketDialog: document.querySelector("#ticket-dialog"),
    refundOrder: document.querySelector("#refund-order"),
    refundReason: document.querySelector("#refund-reason"),
    ticketForm: document.querySelector("#ticket-form"),
    ticketType: document.querySelector("#ticket-type"),
    ticketDescription: document.querySelector("#ticket-description"),
    ticketError: document.querySelector("#ticket-form-error"),
    ticketCancel: document.querySelector(".ticket-cancel"),
    ticketSubmit: document.querySelector(".ticket-submit"),
  };

  const actionLabels = {
    refund_form: "申请退款",
    transfer_human: "转人工演示",
    create_ticket: "建工单",
  };
  const actionOrder = ["refund_form", "transfer_human", "create_ticket"];

  let sessionId = "";
  let activeController = null;
  let busy = false;
  let followOutput = true;
  let activeSource = null;
  let citationSequence = 0;
  let ticketTrigger = null;
  let ticketSuccess = null;
  let ticketSubmitting = false;
  let refundOrderId = "";
  let ticketSessionId = "";
  let pendingSelection = null;
  let conversationItems = [];
  let conversationListRequestSequence = 0;
  let conversationHistoryRequestSequence = 0;
  let conversationListController = null;
  let conversationHistoryController = null;
  let historyLoading = false;

  updateSessionLabel();
  resizeInput();
  void refreshConversations();
  window.setInterval(() => {
    if (!document.hidden) void refreshConversations();
  }, 15000);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void refreshConversations();
  });
  window.addEventListener("focus", () => {
    if (!document.hidden) void refreshConversations();
  });

  elements.messages.addEventListener("scroll", () => {
    closeSource();
    const distance =
      elements.messages.scrollHeight -
      elements.messages.scrollTop -
      elements.messages.clientHeight;
    followOutput = distance < 96;
  });

  elements.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (busy || historyLoading) return;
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
    if (
      event.key !== "Enter" ||
      event.shiftKey ||
      event.isComposing ||
      event.keyCode === 229
    )
      return;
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
    if (busy) return;
    conversationHistoryRequestSequence += 1;
    conversationHistoryController?.abort();
    conversationHistoryController = null;
    setHistoryLoading(false);
    if (activeController) activeController.abort();
    activeController = null;
    setBusy(false);
    sessionId = "";
    updateSessionLabel();
    updateConversationSelection();
    closeTicketDialog(false);
    pendingSelection?.disable();
    pendingSelection = null;
    clearConversation();
    elements.input.value = "";
    resizeInput();
    elements.announcer.textContent = "已开始新对话";
    elements.input.focus();
  });

  async function sendMessage(text) {
    pendingSelection?.disable();
    pendingSelection = null;
    followOutput = true;
    elements.emptyState.hidden = true;
    appendUserMessage(text);
    const assistant = appendAssistantMessage();
    await streamReply(assistant, "/chat/stream", {
      message: text,
      session_id: sessionId || null,
    });
  }

  async function streamReply(assistant, url, payload) {
    const buffer = new FrameBuffer(assistant.text, assistant.cursor);
    const controller = new AbortController();
    activeController = controller;
    setBusy(true);
    scrollToBottom("smooth");

    let completed = false;
    let paused = false;
    let receivedText = false;
    let streamError = "";
    let actions = [];
    const activeTools = new Set();
    assistant.typing.hidden = false;

    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!response.ok) {
        if (response.status === 409)
          throw new Error("这次选单已结束，请重新发送你的问题。");
        if (response.status === 422) {
          throw new Error("消息为空或格式不正确，请修改后再试。");
        }
        throw new Error(
          `服务暂时没有响应（HTTP ${response.status}），请稍后重试。`,
        );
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

        if (
          event === "token" &&
          typeof data.content === "string" &&
          data.content
        ) {
          // 本连接已暂停、完成或报错后到达的正文一律忽略。
          if (paused || completed || streamError) return;
          if (!receivedText) {
            receivedText = true;
            assistant.typing.hidden = true;
          }
          assistant.rawText += data.content;
          buffer.push(data.content);
          return;
        }

        if (event === "progress_start" && typeof data.id === "string") {
          assistant.addProgress(data);
          return;
        }

        if (event === "progress_end" && typeof data.id === "string") {
          assistant.finishProgress(data);
          return;
        }

        if (event === "tool_start" && typeof data.id === "string") {
          activeTools.add(data.id);
          assistant.typing.hidden = true;
          assistant.addToolStart(data);
          return;
        }

        if (event === "tool_end" && typeof data.id === "string") {
          activeTools.delete(data.id);
          assistant.finishTool(data);
          if (!activeTools.size && !receivedText && !paused && !completed && !streamError)
            assistant.typing.hidden = false;
          return;
        }

        if (event === "sources" && Array.isArray(data.sources)) {
          assistant.sources = data.sources;
          return;
        }

        if (event === "actions" && Array.isArray(data.items)) {
          actions = normalizeActions(data.items);
          return;
        }

        if (
          event === "interrupt" &&
          data.kind === "select_order" &&
          Array.isArray(data.orders)
        ) {
          paused = true;
          assistant.typing.hidden = true;
          assistant.showPrompt("请选择要办理的订单");
          assistant.showOrders(data.orders);
          followOutput = true;
          scrollToBottom("smooth");
          announce("请选择要办理的订单。");
          return;
        }

        if (event === "interrupt" && data.kind === "confirm_ticket" && data.preview) {
          paused = true;
          assistant.typing.hidden = true;
          assistant.showPrompt("请核对工单内容，确认后才会提交");
          assistant.showTicketPreview(data);
          followOutput = true;
          scrollToBottom("smooth");
          announce("请确认是否提交工单。");
          return;
        }

        if (event === "done") {
          assistant.turnId = data.turn_id;
          completed = true;
          assistant.typing.hidden = true;
          return;
        }

        if (event === "error") {
          streamError = data.message || "模型服务暂时不可用，请稍后重试。";
          assistant.typing.hidden = true;
        }
      });

      buffer.drain();
      assistant.typing.hidden = true;

      if (streamError) {
        assistant.showError(streamError);
        announce(streamError);
      } else if (paused) {
        // 正常暂停，输入框仍可用；暂停期间不展示最终动作和反馈。
      } else if (!completed) {
        assistant.showError("连接提前结束，请再发一次或重试。");
        announce("连接提前结束，请再试一次。");
      } else {
        if (!assistant.rawText) {
          assistant.text.textContent = "这轮没有收到文字回复，请再试一次。";
        }
        if (assistant.rawText || actions.length)
          assistant.complete(actions);
        announce(assistant.plainText() || "客服回复完成。");
        void refreshConversations();
      }
    } catch (error) {
      if (error.name === "AbortError") return;
      assistant.typing.hidden = true;
      buffer.drain();
      const message =
        error instanceof Error ? error.message : "连接中断，请稍后再试。";
      assistant.showError(message);
      announce(message);
    } finally {
      assistant.typing.hidden = true;
      buffer.close();
      if (activeController === controller) {
        activeController = null;
        setBusy(false);
        elements.input.focus();
      }
    }
  }

  function appendUserMessage(text, { historical = false } = {}) {
    const article = document.createElement("article");
    article.className = historical
      ? "message message--user message--history"
      : "message message--user";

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
    if (historical) article.append(bubble);
    else article.append(head, bubble);
    elements.messages.append(article);
    return article;
  }

  function appendHistoricalAssistantMessage(text, turnId = null, feedbackSessionId = sessionId) {
    const article = document.createElement("article");
    article.className = "message message--assistant message--history";
    const head = document.createElement("div");
    head.className = "message-head";
    const mark = document.createElement("span");
    mark.className = "mini-mark";
    mark.setAttribute("aria-hidden", "true");
    mark.textContent = "M";
    const author = document.createElement("span");
    author.className = "author";
    author.textContent = "MewHelp";
    head.append(mark, author);
    const bubble = document.createElement("div");
    bubble.className = "bubble bubble--assistant";
    const body = document.createElement("div");
    body.className = "bubble-text markdown";
    body.append(renderMarkdown(text, () => null));
    bubble.append(body);
    if(turnId){
      const feedback=document.createElement("div");feedback.className="answer-feedback";
      const status=document.createElement("span");status.setAttribute("aria-live","polite");
      for(const [rating,label] of [["up","满意"],["down","不满意"]]){
        const button=document.createElement("button");button.type="button";button.setAttribute("aria-label",label);button.append(feedbackIcon(rating));
        button.onclick=async()=>{feedback.querySelectorAll("button").forEach(b=>b.disabled=true);try{const r=await fetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({conversation_id:feedbackSessionId,turn_id:turnId,rating})});if(!r.ok)throw Error();status.textContent="已反馈";}catch{status.textContent="提交失败，请重试";feedback.querySelectorAll("button").forEach(b=>b.disabled=false);}};feedback.append(button);
      }feedback.append(status);bubble.append(feedback);
    }
    article.append(head, bubble);
    elements.messages.append(article);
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
    badges.setAttribute("aria-label", "本轮处理步骤");
    // 按帧缓冲只往这个不挂载的文本节点追加原文；每次变化后按 Markdown 重绘到 textBox。
    const textBox = document.createElement("div");
    textBox.className = "bubble-text markdown";
    const text = document.createTextNode("");
    const typing = document.createElement("span");
    typing.className = "typing";
    typing.setAttribute("role", "status");
    typing.append(document.createTextNode("思考中"));
    const dots = document.createElement("span");
    dots.className = "typing-dots";
    dots.setAttribute("aria-hidden", "true");
    dots.append(
      document.createElement("span"),
      document.createElement("span"),
      document.createElement("span"),
    );
    typing.append(dots);
    const cursor = document.createElement("span");
    cursor.className = "cursor";
    cursor.setAttribute("aria-hidden", "true");
    // 暂停提示单独占一个元素，恢复后隐藏，不覆盖已经收到的正文。
    const prompt = document.createElement("p");
    prompt.className = "message-prompt";
    prompt.hidden = true;
    bubble.append(badges, textBox, typing, prompt);
    article.append(head, bubble);
    elements.messages.append(article);
    const toolNodes = new Map();
    let sourceMap = new Map();
    let finalized = false;

    const citationButton = (number) => {
      const source = sourceMap.get(number);
      if (!source) return null;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "citation";
      button.textContent = `[${number}]`;
      button.setAttribute("aria-label", `查看来源 ${number}`);
      button.setAttribute("aria-expanded", "false");
      button.setAttribute("aria-haspopup", "dialog");
      button.dataset.sourceId = `source-${++citationSequence}`;
      button.addEventListener("click", () => showSource(source, button));
      return button;
    };
    const render = () => {
      textBox.replaceChildren(renderMarkdown(text.data, citationButton));
      // 光标跟在最后一段文字末尾，而不是另起一行。
      let host = textBox;
      while (
        host.lastElementChild &&
        /^(UL|OL|LI|BLOCKQUOTE|DIV|P|H3|H4|PRE|TABLE|TBODY|TR|TD)$/.test(
          host.lastElementChild.tagName,
        )
      )
        host = host.lastElementChild;
      host.append(cursor);
      // 重绘之后容器高度才是最新值，跟随滚动必须放在这里，不能用旧高度计算。
      scrollIfFollowing();
    };
    new MutationObserver(render).observe(text, { characterData: true });
    render();

    return {
      text,
      cursor,
      typing,
      // 本轮来源与原始正文挂在消息对象上，暂停恢复的多次 streamReply 共用。
      rawText: "",
      sources: [],
      plainText() {
        return textBox.textContent.trim();
      },
      showPrompt(message) {
        prompt.textContent = message;
        prompt.hidden = false;
      },
      clearPrompt() {
        prompt.hidden = true;
        prompt.textContent = "";
      },
      showOrders(orders) {
        article.classList.add("message--with-orders");
        pendingSelection = createOrderSelector(orders, this);
        bubble.append(pendingSelection.panel);
      },
      showTicketPreview(data) {
        article.classList.add("message--with-orders");
        pendingSelection = createTicketPreview(data, this);
        bubble.append(pendingSelection.panel);
      },
      prepareResume() {
        this.clearPrompt();
        typing.hidden = false;
        bubble.append(textBox, typing);
      },
      addProgress(data) {
        const label = data.label;
        if (typeof label !== "string" || !label) return;
        const badge = document.createElement("span");
        badge.className = "tool-badge is-running";
        badge.textContent = `正在${label}…`;
        badges.hidden = false;
        badges.append(badge);
        toolNodes.set(`progress:${data.id}`, { badge, label });
        announce(`正在${label}`);
      },
      finishProgress(data) {
        const item = toolNodes.get(`progress:${data.id}`);
        if (!item) return;
        item.badge.classList.remove("is-running");
        if (!data.ok) item.badge.classList.add("is-error");
        item.badge.textContent = data.result || (data.ok ? `已完成${item.label}` : `${item.label}失败`);
      },
      addToolStart(data) {
        const label = data.label || data.name || "工具";
        const summary = toolSummary(data.name, data.args);
        const badge = document.createElement("span");
        badge.className = "tool-badge is-running";
        badge.dataset.toolId = data.id;
        badge.textContent = `正在处理${label}请求…`;
        badges.hidden = false;
        badges.append(badge);
        toolNodes.set(data.id, { badge, label, summary, name: data.name });
        announce(`正在处理${label}请求`);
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
        const reason = data.status === "权限拒绝"
          ? "未执行" : data.status === "超时" ? "执行超时" : "执行失败";
        item.badge.classList.add("is-error");
        item.badge.textContent = item.summary
          ? `${item.label} · ${item.summary} · ${reason}`
          : `${item.label} · ${reason}`;
        announce(`${item.label}失败`);
      },
      turnId: null,
      complete(actions = []) {
        // 最终连接 drain 之后只执行一次，重复调用直接返回。
        if (finalized) return;
        finalized = true;
        const turnId = this.turnId;
        const feedbackSessionId = sessionId;
        sourceMap = new Map(
          (this.sources || []).map((item) => [String(item.citation), item]),
        );
        render();
        if (actions.length) {
          article.classList.add("message--with-actions");
          bubble.append(createActionPanel(actions));
        }
        const feedback = document.createElement("div");
        feedback.className = "answer-feedback";
        feedback.setAttribute("aria-label", "回答满意度");
        const status = document.createElement("span");
        status.setAttribute("aria-live", "polite");
        const answerId =
          typeof crypto.randomUUID === "function"
            ? crypto.randomUUID()
            : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
        let locked = false;
        for (const [value, label] of [
          ["up", "满意"],
          ["down", "不满意"],
        ]) {
          const button = document.createElement("button");
          button.type = "button";
          button.append(feedbackIcon(value));
          button.setAttribute("aria-label", label);
          button.setAttribute("aria-pressed", "false");
          button.addEventListener("click", async () => {
            if (locked) return;
            locked = true;
            button.setAttribute("aria-pressed", "true");
            feedback.querySelectorAll("button").forEach((item) => {
              item.disabled = true;
            });
            status.textContent = "正在提交…";
            try {
              const response = await fetch("/api/feedback", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({conversation_id:feedbackSessionId, turn_id:turnId, rating:value})});
              if(!response.ok) throw new Error("反馈提交失败");
              status.textContent = "已反馈";
            } catch {
              locked = false;
              feedback.querySelectorAll("button").forEach(item=>{item.disabled=false;item.setAttribute("aria-pressed","false");});
              status.textContent = "提交失败，请重试";
              return;
            }
            const signal = {
              answer_id: answerId,
              session_id: sessionId,
              value,
              created_at: new Date().toISOString(),
            };
            try {
              const saved = JSON.parse(
                localStorage.getItem("mewhelp-feedback") || "[]",
              );
              localStorage.setItem(
                "mewhelp-feedback",
                JSON.stringify([...saved, signal].slice(-200)),
              );
            } catch {
              /* 浏览器禁用存储时仍保留本次选中状态。 */
            }
            window.dispatchEvent(
              new CustomEvent("mewhelp:feedback", { detail: signal }),
            );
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
          item.badge.textContent = `${item.label} · 未完成`;
        });
        const note = document.createElement("p");
        note.className = "message-error";
        note.textContent = message;
        bubble.append(note);
      },
    };
  }

  function createTicketPreview(data, assistant) {
    const panel = document.createElement("section");
    panel.className = "ticket-preview";
    panel.setAttribute("aria-label", "工单预览");
    const title = document.createElement("strong");
    title.textContent = `工单类型：${data.preview.ticket_type}`;
    const description = document.createElement("p");
    description.className = "ticket-preview__description";
    description.textContent = data.preview.description;
    const actions = document.createElement("div");
    actions.className = "ticket-preview__actions";
    const order = data.preview.order_id ? document.createElement("p") : null;
    if (order) {
      order.className = "ticket-preview__description";
      order.textContent = `关联订单：${data.preview.order_id}${data.preview.product_name ? `（${data.preview.product_name}）` : ""}`;
    }
    const buttons = [];
    const selection = { panel, disable() { buttons.forEach(button => { button.disabled = true; }); } };
    for (const [confirmed, label] of [[true, "确认提交"], [false, "取消"]]) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = confirmed ? "ticket-preview__confirm" : "ticket-preview__cancel";
      button.textContent = label;
      button.addEventListener("click", () => {
        if (busy || button.disabled) return;
        selection.disable();
        pendingSelection = null;
        assistant.prepareResume();
        announce(confirmed ? "正在提交工单。" : "正在取消工单。");
        void streamReply(assistant, "/api/actions/resume", {
          session_id: sessionId, confirmation_id: data.confirmation_id, confirmed,
        });
      });
      buttons.push(button);
      actions.append(button);
    }
    panel.append(title);
    if (order) panel.append(order);
    panel.append(description, actions);
    return selection;
  }

  function createOrderSelector(orders, assistant) {
    const panel = document.createElement("section");
    panel.className = "order-selector";
    panel.setAttribute("aria-label", "选择订单");
    const buttons = [];
    const selection = {
      panel,
      disable() {
        buttons.forEach((button) => {
          button.disabled = true;
        });
      },
    };
    for (const order of orders) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "order-card";
      button.dataset.orderId = order.order_id;
      button.setAttribute("aria-pressed", "false");
      const add = (tag, className, text) => {
        const element = document.createElement(tag);
        element.className = className;
        element.textContent = text;
        button.append(element);
      };
      add("span", "order-card__id", `订单 ${order.order_id}`);
      add("span", "order-card__status", order.status);
      add("strong", "order-card__name", order.product_name);
      add("span", "order-card__sku", order.sku);
      add(
        "span",
        "order-card__amount",
        new Intl.NumberFormat("zh-CN", {
          style: "currency",
          currency: "CNY",
        }).format(order.amount),
      );
      button.addEventListener("click", () => {
        if (busy || button.disabled) return;
        selection.disable();
        button.classList.add("is-selected");
        button.setAttribute("aria-pressed", "true");
        pendingSelection = null;
        assistant.prepareResume();
        announce(`已选择订单 ${order.order_id}，正在查询。`);
        void streamReply(assistant, "/api/actions/resume", {
          session_id: sessionId,
          order_id: order.order_id,
        });
      });
      buttons.push(button);
      panel.append(button);
    }
    return selection;
  }

  function normalizeActions(items) {
    const available = new Map(
      items
        .filter((item) => item && Object.hasOwn(actionLabels, item.type))
        .map((item) => [item.type, item]),
    );
    return actionOrder
      .filter(
        (type) =>
          available.has(type) &&
          (type !== "refund_form" ||
            typeof available.get(type).order_id === "string"),
      )
      .map((type) => ({
        type,
        ...(type === "refund_form"
          ? { order_id: available.get(type).order_id }
          : {}),
      }));
  }

  function createActionPanel(actions) {
    const panel = document.createElement("section");
    panel.className = "message-actions";
    panel.setAttribute("aria-label", "后续操作");

    const hint = document.createElement("p");
    hint.className = "message-actions__hint";
    hint.textContent = actions.some((action) => action.type === "transfer_human")
      ? "需要进一步处理的话。转人工仅作页面演示，不会连接真实客服。"
      : "需要进一步处理的话";

    const row = document.createElement("div");
    row.className = "message-actions__buttons";
    const notices = document.createElement("div");
    notices.className = "message-action-notices";
    notices.hidden = true;
    const transferStatus = document.createElement("p");
    transferStatus.className =
      "message-action-status message-action-status--transfer";
    transferStatus.setAttribute("role", "status");
    transferStatus.hidden = true;
    const ticketStatus = document.createElement("p");
    ticketStatus.className =
      "message-action-status message-action-status--ticket";
    ticketStatus.setAttribute("role", "status");
    ticketStatus.hidden = true;
    notices.append(transferStatus, ticketStatus);

    let transferred = false;
    for (const action of actions) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "message-action";
      button.dataset.action = action.type;
      button.textContent = actionLabels[action.type];

      if (action.type === "transfer_human") {
        button.addEventListener("click", () => {
          if (transferred) return;
          transferred = true;
          transferStatus.textContent = "已进入人工客服演示，未连接真实客服。";
          transferStatus.hidden = false;
          notices.hidden = false;
          appendHumanGreeting();
          announce("已进入人工客服演示，未连接真实客服；客服小猫向你问好。");
        });
      } else {
        button.addEventListener("click", () => {
          closeSource();
          openTicketDialog(
            button,
            (ticketNo) => {
              ticketStatus.textContent = `工单已创建 ${ticketNo}`;
              ticketStatus.hidden = false;
              notices.hidden = false;
              button.disabled = true;
              announce(`工单已创建，工单号 ${ticketNo}`);
            },
            action.type === "refund_form" ? action.order_id : "",
          );
        });
      }
      row.append(button);
    }

    panel.append(hint, row, notices);
    return panel;
  }

  function appendHumanGreeting() {
    const article = document.createElement("article");
    article.className = "message message--assistant message--human";

    const head = document.createElement("div");
    head.className = "message-head";
    const mark = document.createElement("span");
    mark.className = "mini-mark";
    mark.setAttribute("aria-hidden", "true");
    mark.textContent = "猫";
    const author = document.createElement("span");
    author.className = "author";
    author.textContent = "客服小猫 · 演示";
    const time = document.createElement("time");
    time.textContent = timeFormatter.format(new Date());
    head.append(mark, author, time);

    const bubble = document.createElement("div");
    bubble.className = "bubble bubble--assistant bubble--human";
    const text = document.createElement("p");
    text.className = "bubble-text";
    text.textContent =
      "您好，我是客服小猫。当前是人工客服演示，没有真实客服接入。请问有什么可以帮您的？";
    bubble.append(text);
    article.append(head, bubble);
    elements.messages.append(article);
    followOutput = true;
    scrollToBottom("smooth");
  }

  function setTicketError(message = "") {
    elements.ticketError.textContent = message;
    elements.ticketError.hidden = !message;
  }

  function setTicketSubmitting(value) {
    ticketSubmitting = value;
    elements.ticketForm.setAttribute("aria-busy", String(value));
    elements.ticketSubmit.disabled = value;
    elements.ticketCancel.disabled = value;
    elements.ticketSubmit.textContent = value
      ? "正在提交…"
      : refundOrderId
        ? "提交退款申请"
        : "提交工单";
  }

  function openTicketDialog(trigger, onSuccess, orderId = "") {
    if (ticketSubmitting) return;
    ticketTrigger = trigger;
    ticketSuccess = onSuccess;
    refundOrderId = orderId;
    ticketSessionId = sessionId;
    elements.ticketForm.reset();
    const refund = Boolean(orderId);
    elements.refundOrder.value = orderId;
    elements.refundOrder.closest("label").hidden = !refund;
    elements.refundReason.closest("label").hidden = !refund;
    elements.refundReason.disabled = !refund;
    elements.refundReason.required = refund;
    elements.ticketType.closest("label").hidden = refund;
    elements.ticketType.disabled = refund;
    elements.ticketType.required = !refund;
    elements.ticketDescription.required = !refund;
    elements.ticketDescription.placeholder = refund
      ? "可补充商品情况或具体诉求（选填）。"
      : "说说发生了什么、期望怎么处理。订单号或商品型号知道的话也可以写上。";
    document.querySelector(".ticket-form-head > span").hidden = refund;
    document.querySelector("#ticket-dialog-title").textContent = refund
      ? "申请退款"
      : "创建售后工单";
    document.querySelector("#ticket-description-label").textContent = refund
      ? "补充说明"
      : "反馈描述";
    document.querySelector("#ticket-description-required").hidden = refund;
    document.querySelector("#ticket-form-hint").textContent = refund
      ? "提交后生成退款工单，由客服审核处理。"
      : "类别和描述都必填。提交后会生成一张待处理工单，不会自动转接人工客服。";
    setTicketError();
    setTicketSubmitting(false);
    if (!elements.ticketDialog.open) elements.ticketDialog.showModal();
    window.requestAnimationFrame(() =>
      (refund ? elements.refundReason : elements.ticketType).focus({
        preventScroll: true,
      }),
    );
  }

  function closeTicketDialog(restoreFocus = true) {
    const trigger = ticketTrigger;
    ticketTrigger = null;
    ticketSuccess = null;
    if (elements.ticketDialog.open) elements.ticketDialog.close();
    if (restoreFocus && trigger?.isConnected)
      trigger.focus({ preventScroll: true });
  }

  elements.ticketCancel.addEventListener("click", () => closeTicketDialog());
  elements.ticketDialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    if (!ticketSubmitting) closeTicketDialog();
  });
  elements.ticketDialog.addEventListener("click", (event) => {
    if (event.target === elements.ticketDialog && !ticketSubmitting)
      closeTicketDialog();
  });
  elements.ticketForm.addEventListener("input", () => {
    if (!ticketSubmitting) setTicketError();
  });
  elements.ticketForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (ticketSubmitting) return;
    setTicketError();

    if (refundOrderId && !elements.refundReason.value) {
      setTicketError("请选择退款原因。");
      elements.refundReason.focus();
      return;
    }
    if (!refundOrderId && !elements.ticketType.value) {
      setTicketError("请选择反馈类别，并填写反馈描述。");
      elements.ticketType.focus();
      return;
    }
    if (!refundOrderId && !elements.ticketDescription.value.trim()) {
      setTicketError("请填写反馈描述，再提交工单。");
      elements.ticketDescription.focus();
      return;
    }
    if (!ticketSessionId) {
      setTicketError("会话还没有准备好，请稍后再试。");
      return;
    }

    const trigger = ticketTrigger;
    const onSuccess = ticketSuccess;
    setTicketSubmitting(true);
    try {
      const response = await fetch(
        refundOrderId
          ? "/api/actions/create-refund"
          : "/api/actions/create-ticket",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: ticketSessionId,
            ...(refundOrderId
              ? { order_id: refundOrderId, reason: elements.refundReason.value }
              : { ticket_type: elements.ticketType.value }),
            description: elements.ticketDescription.value.trim(),
          }),
        },
      );
      if (!response.ok) {
        let detail = "";
        try {
          const failure = await response.json();
          if (typeof failure.detail === "string") detail = failure.detail;
        } catch {
          /* 非 JSON 错误仍使用统一提示。 */
        }
        throw new Error(
          detail
            ? `工单没有创建成功：${detail}`
            : "工单没有创建成功，请稍后重试。",
        );
      }
      const result = await response.json();
      if (typeof result.ticket_no !== "string" || !result.ticket_no) {
        throw new Error("工单已提交，但没有收到工单号，请稍后重试。");
      }

      setTicketSubmitting(false);
      closeTicketDialog(false);
      if (trigger?.isConnected) {
        onSuccess?.(result.ticket_no);
        const panel = trigger.closest(".message-actions");
        const nextAction = panel?.querySelector(
          '[data-action="transfer_human"]:not(:disabled)',
        );
        (nextAction || elements.input).focus({ preventScroll: true });
      }
    } catch (error) {
      setTicketSubmitting(false);
      const message =
        error instanceof Error
          ? error.message
          : "工单没有创建成功，请稍后重试。";
      setTicketError(message);
      elements.ticketSubmit.focus();
    }
  });

  function closeSource(restoreFocus = false) {
    if (!activeSource) return;
    const { panel, anchor } = activeSource;
    activeSource = null;
    panel.remove();
    anchor.setAttribute("aria-expanded", "false");
    anchor.removeAttribute("aria-controls");
    if (restoreFocus && anchor.isConnected)
      anchor.focus({ preventScroll: true });
  }

  document.addEventListener("click", (event) => {
    if (!activeSource) return;
    if (
      activeSource.panel.contains(event.target) ||
      activeSource.anchor.contains(event.target)
    )
      return;
    closeSource();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !activeSource) return;
    event.preventDefault();
    closeSource(true);
  });
  document.addEventListener("focusin", (event) => {
    if (
      activeSource &&
      !activeSource.panel.contains(event.target) &&
      event.target !== activeSource.anchor
    ) {
      closeSource();
    }
  });
  window.addEventListener("resize", () => closeSource());
  window.addEventListener(
    "scroll",
    (event) => {
      if (activeSource && !activeSource.panel.contains(event.target))
        closeSource();
    },
    true,
  );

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
    // 下方空间到消息区底部为止，浮层不盖住输入框。
    const floor = Math.min(
      window.innerHeight,
      elements.messages.getBoundingClientRect().bottom,
    );
    const below = Math.max(0, floor - rect.bottom - gap - margin);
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

  // 轻量 Markdown 渲染：只认客服回答常用的语法，全部用 DOM 节点生成，
  // 不使用 innerHTML，模型输出里的 HTML 标签会原样显示为文字。
  // citation(number) 返回引用按钮，或在没有对应来源时返回 null。
  function renderMarkdown(source, citation) {
    const fragment = document.createDocumentFragment();
    const lines = source.replace(/\r\n?/g, "\n").split("\n");
    let paragraph = [];
    let list = null;
    let quote = null;

    const flushParagraph = () => {
      if (!paragraph.length) return;
      const p = document.createElement("p");
      paragraph.forEach((line, index) => {
        if (index) p.append(document.createElement("br"));
        appendInline(p, line, citation);
      });
      (quote || fragment).append(p);
      paragraph = [];
    };
    const closeList = () => {
      list = null;
    };
    const closeBlocks = () => {
      flushParagraph();
      closeList();
    };

    for (let index = 0; index < lines.length; index++) {
      const line = lines[index];
      const fence = line.match(/^\s*```/);
      if (fence) {
        closeBlocks();
        quote = null;
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        const body = [];
        while (++index < lines.length && !/^\s*```/.test(lines[index]))
          body.push(lines[index]);
        code.textContent = body.join("\n");
        pre.append(code);
        fragment.append(pre);
        continue;
      }
      if (!line.trim()) {
        closeBlocks();
        quote = null;
        continue;
      }
      const quoted = line.match(/^\s*>\s?(.*)$/);
      if (quoted) {
        if (!quote) {
          closeBlocks();
          quote = document.createElement("blockquote");
          fragment.append(quote);
        }
        paragraph.push(quoted[1]);
        continue;
      }
      if (quote) {
        flushParagraph();
        quote = null;
      }
      const heading = line.match(/^\s*(#{1,6})\s+(.+?)\s*#*\s*$/);
      if (heading) {
        closeBlocks();
        // 回答里的标题统一降成小标题，避免和页面标题抢层级。
        const h = document.createElement(heading[1].length <= 2 ? "h3" : "h4");
        appendInline(h, heading[2], citation);
        fragment.append(h);
        continue;
      }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
        closeBlocks();
        fragment.append(document.createElement("hr"));
        continue;
      }
      if (isTableRow(line) && isTableDivider(lines[index + 1] || "")) {
        closeBlocks();
        const table = document.createElement("table");
        const head = table.createTHead().insertRow();
        splitRow(line).forEach((cell) => {
          const th = document.createElement("th");
          appendInline(th, cell, citation);
          head.append(th);
        });
        const body = table.createTBody();
        index += 1;
        while (index + 1 < lines.length && isTableRow(lines[index + 1])) {
          const row = body.insertRow();
          splitRow(lines[++index]).forEach((cell) =>
            appendInline(row.insertCell(), cell, citation),
          );
        }
        const wrap = document.createElement("div");
        wrap.className = "md-table";
        wrap.append(table);
        fragment.append(wrap);
        continue;
      }
      const item = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
      if (item) {
        flushParagraph();
        const ordered = /\d/.test(item[2]);
        const tag = ordered ? "OL" : "UL";
        if (!list || list.tagName !== tag) {
          list = document.createElement(tag);
          if (ordered && parseInt(item[2], 10) !== 1)
            list.start = parseInt(item[2], 10);
          fragment.append(list);
        }
        const li = document.createElement("li");
        appendInline(li, item[3], citation);
        list.append(li);
        continue;
      }
      // 紧跟列表项的缩进行算作上一项的续行。
      if (list && /^\s{2,}\S/.test(line) && list.lastElementChild) {
        list.lastElementChild.append(document.createElement("br"));
        appendInline(list.lastElementChild, line.trim(), citation);
        continue;
      }
      closeList();
      paragraph.push(line);
    }
    flushParagraph();
    return fragment;
  }

  function isTableRow(line) {
    return /^\s*\|.*\|\s*$/.test(line);
  }

  function isTableDivider(line) {
    return /^\s*\|(\s*:?-{3,}:?\s*\|)+\s*$/.test(line);
  }

  function splitRow(line) {
    return line.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());
  }

  // 行内语法：`代码`、**粗体**、*斜体*、[文字](链接)、引用角标 [1]。
  const inlinePattern =
    /(`[^`\n]+`)|(\*\*[^*\n]+?\*\*|__[^_\n]+?__)|(\*[^*\s][^*\n]*?\*)|(\[[^\]\n]+\]\((?:https?:\/\/|\/)[^)\s]+\))|(\[\d+\])/g;

  function appendInline(target, text, citation) {
    let offset = 0;
    for (const match of text.matchAll(inlinePattern)) {
      if (match.index > offset)
        target.append(document.createTextNode(text.slice(offset, match.index)));
      const token = match[0];
      if (match[1]) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        target.append(code);
      } else if (match[2]) {
        const strong = document.createElement("strong");
        appendInline(strong, token.slice(2, -2), citation);
        target.append(strong);
      } else if (match[3]) {
        const em = document.createElement("em");
        appendInline(em, token.slice(1, -1), citation);
        target.append(em);
      } else if (match[4]) {
        const [, label, href] = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
        const link = document.createElement("a");
        link.href = href;
        link.textContent = label;
        if (/^https?:/.test(href)) {
          link.target = "_blank";
          link.rel = "noopener noreferrer";
        }
        target.append(link);
      } else {
        const button = citation(token.slice(1, -1));
        target.append(button || document.createTextNode(token));
      }
      offset = match.index + token.length;
    }
    if (offset < text.length)
      target.append(document.createTextNode(text.slice(offset)));
  }

  // 满意度按钮用线框拇指图标；“不满意”是同一图形上下翻转。
  function feedbackIcon(value) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("aria-hidden", "true");
    if (value === "down") svg.setAttribute("transform", "scale(1 -1)");
    const path = document.createElementNS(ns, "path");
    path.setAttribute(
      "d",
      "M5 7v6.5H2.5V7zM5 7l2.6-4.6c.9 0 1.6.8 1.4 1.7L8.6 6.5h3.9c.9 0 1.5.8 1.3 1.6l-1 4.2c-.2.7-.8 1.2-1.5 1.2H5",
    );
    svg.append(path);
    return svg;
  }

  function toolSummary(name, args) {
    if (!args || typeof args !== "object") return "";
    if (name === "create_ticket") return String(args.ticket_type || "");
    const first = Object.values(args)[0];
    if (first === undefined || first === null) return "";
    const text = String(first);
    return text.length > 24 ? `${text.slice(0, 24)}…` : text;
  }

  // 按动画帧合并收到的正文：每帧只追加一次，长回答不再逐个字符排定时器。
  class FrameBuffer {
    constructor(textNode, cursor) {
      this.textNode = textNode;
      this.cursor = cursor;
      this.queue = "";
      this.frame = 0;
      this.closed = false;
    }

    push(text) {
      if (!text || this.closed) return;
      this.queue += text;
      if (!reduceMotion) this.cursor.classList.add("is-live");
      if (this.frame === 0) {
        this.frame = window.requestAnimationFrame(this.flush);
      }
    }

    flush = () => {
      this.frame = 0;
      if (this.closed || !this.queue) return;
      this.textNode.appendData(this.queue);
      this.queue = "";
    };

    drain() {
      if (this.closed) return;
      if (this.frame !== 0) {
        window.cancelAnimationFrame(this.frame);
        this.frame = 0;
      }
      if (this.queue) {
        this.textNode.appendData(this.queue);
        this.queue = "";
      }
      this.cursor.classList.remove("is-live");
    }

    close() {
      if (this.frame !== 0) window.cancelAnimationFrame(this.frame);
      this.frame = 0;
      this.queue = "";
      this.closed = true;
      this.cursor.classList.remove("is-live");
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

  async function refreshConversations() {
    const requestSequence = ++conversationListRequestSequence;
    conversationListController?.abort();
    const controller = new AbortController();
    conversationListController = controller;
    elements.conversationNav.setAttribute("aria-busy", "true");

    try {
      const response = await fetch("/api/conversations?user_id=guest", {
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      if (!response.ok) throw new Error("conversation list unavailable");
      const data = await response.json();
      if (!Array.isArray(data)) throw new Error("invalid conversation list");
      if (requestSequence !== conversationListRequestSequence) return;
      conversationItems = normalizeConversations(data);
      renderConversations();
    } catch (error) {
      if (error.name === "AbortError") return;
      // 侧栏是次要功能，失败时保留当前列表，不打断聊天。
    } finally {
      if (
        requestSequence === conversationListRequestSequence &&
        conversationListController === controller
      ) {
        conversationListController = null;
        elements.conversationNav.setAttribute("aria-busy", "false");
      }
    }
  }

  function normalizeConversations(data) {
    return data
      .filter(
        (item) =>
          item &&
          typeof item.id === "string" &&
          item.id.length > 0 &&
          typeof item.preview === "string",
      )
      .sort((left, right) => {
        const leftTime = Date.parse(left.created_at);
        const rightTime = Date.parse(right.created_at);
        if (Number.isNaN(leftTime) || Number.isNaN(rightTime)) return 0;
        return rightTime - leftTime;
      })
      .slice(0, 50);
  }

  function renderConversations() {
    const fragment = document.createDocumentFragment();
    const dateFormatter = new Intl.DateTimeFormat("zh-CN", {
      month: "2-digit",
      day: "2-digit",
    });

    for (const item of conversationItems) {
      const listItem = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "conversation-item";
      button.dataset.conversationId = item.id;
      button.disabled = busy;
      if (item.id === sessionId) button.setAttribute("aria-current", "page");

      const preview = document.createElement("span");
      preview.className = "conversation-preview";
      preview.textContent = item.preview.trim() || "新会话";

      const meta = document.createElement("span");
      meta.className = "conversation-meta";
      const createdAt = new Date(item.created_at);
      if (!Number.isNaN(createdAt.getTime())) {
        const time = document.createElement("time");
        time.dateTime = createdAt.toISOString();
        time.textContent = dateFormatter.format(createdAt);
        meta.append(time);
      } else {
        meta.append(document.createElement("span"));
      }
      if (item.has_summary) {
        const badge = document.createElement("span");
        badge.className = "conversation-summary";
        badge.textContent = "已摘要";
        meta.append(badge);
      }

      button.append(preview, meta);
      button.addEventListener("click", () => {
        void selectConversation(item.id);
      });
      listItem.append(button);
      fragment.append(listItem);
    }

    elements.conversationList.replaceChildren(fragment);
    elements.conversationEmpty.hidden = conversationItems.length > 0;
  }

  async function selectConversation(id) {
    if (busy || !id || id === sessionId) return;
    const requestSequence = ++conversationHistoryRequestSequence;
    conversationHistoryController?.abort();
    const controller = new AbortController();
    conversationHistoryController = controller;
    setHistoryLoading(true);
    elements.conversationNav.setAttribute("aria-busy", "true");

    try {
      const response = await fetch(
        `/api/conversations/${encodeURIComponent(id)}/messages?include_ids=true`,
        {
          headers: { Accept: "application/json" },
          signal: controller.signal,
        },
      );
      if (!response.ok) throw new Error("conversation history unavailable");
      const messages = await response.json();
      if (!Array.isArray(messages)) throw new Error("invalid conversation history");
      const validMessages = messages.filter(
        (message) =>
          message &&
          (message.role === "user" || message.role === "assistant") &&
          typeof message.content === "string" &&
          message.content.trim().length > 0,
      );
      if (
        requestSequence !== conversationHistoryRequestSequence ||
        busy ||
        conversationHistoryController !== controller
      )
        return;

      sessionId = id;
      closeTicketDialog(false);
      pendingSelection?.disable();
      pendingSelection = null;
      updateSessionLabel();
      clearConversation();
      if (validMessages.length) elements.emptyState.hidden = true;
      let feedbackTurns = [];
      try { const feedbackResponse = await fetch(`/api/feedback/turns/${encodeURIComponent(id)}`); if(feedbackResponse.ok) feedbackTurns = await feedbackResponse.json(); } catch {}
      for (const message of validMessages) {
        if (message.role === "user")
          appendUserMessage(message.content, { historical: true });
        else { const turn = feedbackTurns.find(t=>t.message_id===message.id); appendHistoricalAssistantMessage(message.content, turn?.turn_id, id); }
      }
      updateConversationSelection();
      elements.messages.scrollTop = elements.messages.scrollHeight;
    } catch (error) {
      if (error.name === "AbortError") return;
      // 历史加载失败时保留原会话，静默等待用户重试。
    } finally {
      if (
        requestSequence === conversationHistoryRequestSequence &&
        conversationHistoryController === controller
      ) {
        conversationHistoryController = null;
        setHistoryLoading(false);
        elements.conversationNav.setAttribute("aria-busy", "false");
      }
    }
  }

  function updateConversationSelection() {
    elements.conversationList
      .querySelectorAll(".conversation-item")
      .forEach((button) => {
        if (button.dataset.conversationId === sessionId)
          button.setAttribute("aria-current", "page");
        else button.removeAttribute("aria-current");
      });
  }

  function setBusy(value) {
    busy = value;
    elements.send.disabled = value || historyLoading;
    elements.newChat.disabled = value;
    elements.conversationList
      .querySelectorAll(".conversation-item")
      .forEach((button) => {
        button.disabled = value;
      });
    elements.composer.setAttribute("aria-busy", String(value || historyLoading));
    const label = elements.send.querySelector("span");
    if (label) label.textContent = value ? "生成中" : "发送";
    document.querySelectorAll("[data-prompt]").forEach((button) => {
      button.disabled = value;
    });
  }

  function setHistoryLoading(value) {
    historyLoading = value;
    elements.send.disabled = busy || value;
    elements.composer.setAttribute("aria-busy", String(busy || value));
    if (!value) elements.conversationNav.setAttribute("aria-busy", "false");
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
    elements.messages
      .querySelectorAll(".message")
      .forEach((node) => node.remove());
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
    elements.sessionLabel.textContent = "本轮对话";
    elements.sessionLabel.title = sessionId;
  }
})();
