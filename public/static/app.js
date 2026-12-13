(() => {
  const form = document.querySelector("#chat-form");
  const input = document.querySelector("#message-input");
  const messages = document.querySelector("#messages");
  const sendButton = document.querySelector("#send-button");
  const resetButton = document.querySelector("#reset-button");
  const voiceButton = document.querySelector("#voice-button");
  const welcomeTemplate = document.querySelector("#welcome-template");
  const sourcePanel = document.querySelector("#source-panel");
  const sourceOverlay = document.querySelector("#source-overlay");
  const sourceClose = document.querySelector("#source-close");
  const sourceTitle = document.querySelector("#source-title");
  const sourceMeta = document.querySelector("#source-meta");
  const sourceText = document.querySelector("#source-text");
  const sourceError = document.querySelector("#source-error");
  const defaultInputPlaceholder = input.placeholder;
  const microphoneIcon = voiceButton.innerHTML;
  const stopIcon = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
  const avatarIcons = {
    assistant: '<svg viewBox="0 0 24 24"><path d="M12 3v2"/><rect x="4" y="6" width="16" height="15" rx="4"/><path d="M9 12h.01M15 12h.01M9 16h6M2 12v4m20-4v4"/></svg>',
    user: '<svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3.5"/><path d="M5 20a7 7 0 0 1 14 0"/></svg>',
  };

  let voiceSocket = null;
  let microphoneStream = null;
  let audioContext = null;
  let microphoneSource = null;
  let microphoneProcessor = null;
  let voiceStarting = false;
  let voiceActive = false;
  let voiceStopRequested = false;
  let liveUserMessage = null;
  let liveAssistantMessage = null;
  let liveUserText = "";
  let liveAssistantText = "";
  let liveAssistantFallback = "";
  let liveTurnStartedAt = null;
  let liveResponseSeconds = null;
  let playbackSources = new Set();
  let nextPlaybackTime = 0;

  function setVoiceState(state) {
    const active = state === "live";
    const busy = state === "starting" || active;
    voiceButton.disabled = state === "starting";
    voiceButton.classList.toggle("is-live", active);
    voiceButton.innerHTML = active ? stopIcon : microphoneIcon;
    voiceButton.setAttribute("aria-label", active ? "Stop voice mode" : "Start voice mode");
    voiceButton.title = active ? "Stop voice mode" : "Start voice mode";
    sendButton.disabled = busy;
    resetButton.disabled = busy;
    input.disabled = busy;
    input.placeholder = active ? "Listening..." : defaultInputPlaceholder;
  }

  function showWelcome() {
    if (!messages.children.length) {
      messages.append(welcomeTemplate.content.cloneNode(true));
    }
  }

  function appendMessage(role, text = "") {
    messages.querySelector(".welcome-message")?.remove();
    const article = document.createElement("article");
    article.className = `message message-${role}`;
    const avatar = document.createElement("span");
    avatar.className = `message-avatar ${role}-avatar`;
    avatar.setAttribute("aria-hidden", "true");
    avatar.innerHTML = avatarIcons[role];
    const messageContent = document.createElement("div");
    messageContent.className = "message-content";
    const content = document.createElement("div");
    content.className = "message-text";
    content.textContent = text;
    messageContent.append(content);
    article.append(avatar, messageContent);
    messages.append(article);
    messages.scrollTop = messages.scrollHeight;
    return content;
  }

  function appendResponseTime(messageText, seconds) {
    if (!Number.isFinite(seconds)) return;
    const messageContent = messageText.parentElement;
    if (!messageContent || messageContent.querySelector(".response-time")) return;
    const responseTime = document.createElement("div");
    responseTime.className = "response-time";
    responseTime.textContent = `Response time: ${seconds.toFixed(1)} s`;
    messageContent.append(responseTime);
  }

  async function copyResponseText(button, messageText) {
    const text = messageText.innerText.trim();
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const textarea = document.createElement("textarea");
        textarea.value = text;
        textarea.setAttribute("readonly", "");
        textarea.style.position = "fixed";
        textarea.style.opacity = "0";
        document.body.append(textarea);
        textarea.select();
        if (!document.execCommand("copy")) throw new Error("Copy command failed.");
        textarea.remove();
      }
      button.textContent = "Copied";
      button.dataset.state = "success";
    } catch {
      button.textContent = "Copy failed";
      button.dataset.state = "error";
    }
    window.setTimeout(() => {
      button.textContent = "Copy";
      button.dataset.state = "";
    }, 1800);
  }

  function appendCopyButton(messageText) {
    const messageContent = messageText.parentElement;
    if (!messageContent || messageContent.querySelector(".copy-response")) return;
    const copyButton = document.createElement("button");
    copyButton.className = "copy-response";
    copyButton.type = "button";
    copyButton.textContent = "Copy";
    copyButton.setAttribute("aria-label", "Copy response text");
    messageContent.append(copyButton);
  }

  function closeSource() {
    sourcePanel.classList.remove("is-open");
    sourcePanel.setAttribute("aria-hidden", "true");
    sourceOverlay.hidden = true;
    document.body.classList.remove("source-open");
  }

  async function openSource(sourceId) {
    sourceTitle.textContent = "Loading source…";
    sourceMeta.textContent = "";
    sourceText.textContent = "";
    sourceError.hidden = true;
    sourceOverlay.hidden = false;
    sourcePanel.classList.add("is-open");
    sourcePanel.setAttribute("aria-hidden", "false");
    document.body.classList.add("source-open");
    sourceClose.focus();
    try {
      const response = await fetch(`/api/sources/${encodeURIComponent(sourceId)}`);
      const source = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(source.error || "Could not load this source.");
      sourceTitle.textContent = source.fund || "Factsheet source";
      const kind = (source.kind || "factsheet").replaceAll("_", " ");
      const pages = source.pages?.length ? `Page ${source.pages.join(", ")}` : "Page unavailable";
      const date = source.as_of ? `Data as of ${source.as_of}` : "Date unavailable";
      sourceMeta.textContent = `${kind} · ${pages} · ${date}`;
      sourceText.textContent = source.text || "This source has no text.";
    } catch (error) {
      sourceTitle.textContent = "Source unavailable";
      sourceError.textContent = error.message || "Could not load this source.";
      sourceError.hidden = false;
    }
  }

  sourceClose.addEventListener("click", closeSource);
  sourceOverlay.addEventListener("click", closeSource);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && sourcePanel.classList.contains("is-open")) closeSource();
  });

  showWelcome();

  function dispatchEventBlock(block, assistantMessage, typingIndicator, onComplete) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    let data;
    try {
      data = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    if (eventName === "text") {
      typingIndicator.remove();
      assistantMessage.textContent += data;
    }
    if (eventName === "rendered") {
      typingIndicator.remove();
      assistantMessage.innerHTML = data;
    }
    if (eventName === "error") {
      typingIndicator.remove();
      assistantMessage.textContent = data.message || "The assistant could not complete this response.";
    }
    if (eventName === "done" && data.complete) onComplete(data);
    return eventName === "error";
  }

  async function sendMessage(message) {
    const startedAt = performance.now();
    appendMessage("user", message);
    const assistantMessage = appendMessage("assistant");
    const typingIndicator = document.createElement("span");
    typingIndicator.className = "typing-indicator";
    typingIndicator.setAttribute("aria-label", "Thinking");
    typingIndicator.innerHTML = "<i></i><i></i><i></i>";
    assistantMessage.append(typingIndicator);
    sendButton.disabled = true;
    resetButton.disabled = true;
    input.disabled = true;
    let failed = false;
    let completed = false;
    let responseSeconds = null;
    const markComplete = (data) => {
      completed = true;
      const serverSeconds = Number(data.responseSeconds);
      responseSeconds = Number.isFinite(serverSeconds) && serverSeconds >= 0
        ? serverSeconds
        : (performance.now() - startedAt) / 1000;
    };
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ message }),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || "The assistant service is unavailable.");
      }
      if (!response.body) throw new Error("Streaming is not supported by this browser.");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop();
        for (const block of blocks) {
          failed = dispatchEventBlock(block, assistantMessage, typingIndicator, markComplete) || failed;
        }
        if (done) break;
      }
      if (buffer.trim()) {
        failed = dispatchEventBlock(buffer, assistantMessage, typingIndicator, markComplete) || failed;
      }
      if (typingIndicator.isConnected && !failed) typingIndicator.remove();
    } catch (error) {
      failed = true;
      typingIndicator.remove();
      assistantMessage.textContent = error.message || "Something went wrong. Please try again.";
    } finally {
      if (completed && !failed) {
        appendResponseTime(assistantMessage, responseSeconds);
        appendCopyButton(assistantMessage);
      }
      sendButton.disabled = false;
      resetButton.disabled = false;
      input.disabled = false;
      input.focus();
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message || sendButton.disabled) return;
    input.value = "";
    sendMessage(message);
  });

  messages.addEventListener("click", (event) => {
    const copyButton = event.target.closest(".copy-response");
    if (copyButton) {
      const messageText = copyButton.parentElement?.querySelector(".message-text");
      if (messageText) void copyResponseText(copyButton, messageText);
      return;
    }
    const sourceLink = event.target.closest("[data-source]");
    if (sourceLink) {
      event.preventDefault();
      const sourceId = sourceLink.dataset.source;
      void openSource(sourceId);
      return;
    }
    const button = event.target.closest("[data-prompt]");
    if (!button || sendButton.disabled) return;
    sendMessage(button.dataset.prompt);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  resetButton.addEventListener("click", async () => {
    resetButton.disabled = true;
    sendButton.disabled = true;
    try {
      const response = await fetch("/api/reset", { method: "POST" });
      if (!response.ok) throw new Error("Reset failed. Please try again.");
      messages.replaceChildren();
      showWelcome();
    } catch (error) {
      appendMessage("assistant", error.message || "Reset failed. Please try again.");
    } finally {
      resetButton.disabled = false;
      sendButton.disabled = false;
      input.focus();
    }
  });

  function decodeAudioMessage(event) {
    if (typeof event.data === "string") return Promise.resolve(event.data);
    if (event.data instanceof Blob) return event.data.text();
    if (event.data instanceof ArrayBuffer) return Promise.resolve(new TextDecoder().decode(event.data));
    throw new Error("Unsupported Live API response format.");
  }

  function appendLiveTranscript(role, text) {
    if (!text) return;
    if (role === "user") {
      liveUserText += text;
      if (!liveUserMessage) liveUserMessage = appendMessage("user");
      liveUserMessage.textContent = liveUserText;
    } else {
      liveAssistantText += text;
      if (!liveAssistantMessage) liveAssistantMessage = appendMessage("assistant");
      liveAssistantMessage.textContent = liveAssistantText;
    }
    messages.scrollTop = messages.scrollHeight;
  }

  async function saveLiveTranscript() {
    const userText = liveUserText.trim();
    const assistantText = (liveAssistantText || liveAssistantFallback).trim();
    const responseSeconds = liveResponseSeconds;
    const assistantMessage = liveAssistantMessage;
    liveUserText = "";
    liveAssistantText = "";
    liveAssistantFallback = "";
    liveTurnStartedAt = null;
    liveResponseSeconds = null;
    liveUserMessage = null;
    liveAssistantMessage = null;
    if (!userText && !assistantText) return;

    try {
      const response = await fetch("/api/live-history", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ userText, assistantText, responseSeconds }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.error || "Voice transcript could not be saved.");
      if (assistantMessage && typeof result.rendered === "string") {
        assistantMessage.innerHTML = result.rendered;
        appendCopyButton(assistantMessage);
      }
    } catch (error) {
      appendMessage("assistant", error.message || "Voice transcript could not be saved.");
    }
  }

  function stopPlayback() {
    for (const source of playbackSources) {
      try {
        source.stop();
      } catch {
        // The source may already have finished.
      }
    }
    playbackSources.clear();
    nextPlaybackTime = 0;
  }

  async function playPcmAudio(base64Audio) {
    if (!audioContext || audioContext.state === "closed") return;
    if (audioContext.state === "suspended") await audioContext.resume();
    const bytes = Uint8Array.from(atob(base64Audio), (character) => character.charCodeAt(0));
    const pcm = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const samples = new Float32Array(Math.floor(bytes.byteLength / 2));
    for (let index = 0; index < samples.length; index += 1) {
      samples[index] = pcm.getInt16(index * 2, true) / 32768;
    }
    if (!samples.length) return;

    const audioBuffer = audioContext.createBuffer(1, samples.length, 24000);
    audioBuffer.copyToChannel(samples, 0);
    const source = audioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioContext.destination);
    const startAt = Math.max(audioContext.currentTime, nextPlaybackTime);
    source.start(startAt);
    nextPlaybackTime = startAt + audioBuffer.duration;
    playbackSources.add(source);
    source.onended = () => playbackSources.delete(source);
  }

  function handleLiveMessage(message) {
    const content = message.serverContent;
    if (!content) return;
    for (const part of content.modelTurn?.parts || []) {
      if (part.inlineData?.mimeType?.startsWith("audio/pcm") && part.inlineData.data) {
        void playPcmAudio(part.inlineData.data).catch((error) => {
          appendMessage("assistant", error.message || "Could not play the live response.");
          void stopVoice();
        });
      } else if (part.text) {
        liveAssistantFallback += part.text;
      }
    }
    if (content.inputTranscription?.text) {
      if (liveTurnStartedAt === null) liveTurnStartedAt = performance.now();
      appendLiveTranscript("user", content.inputTranscription.text);
    }
    if (content.outputTranscription?.text) {
      appendLiveTranscript("assistant", content.outputTranscription.text);
    }
    if (content.interrupted) stopPlayback();
    if (content.turnComplete) {
      if (liveTurnStartedAt !== null) {
        liveResponseSeconds = Math.round((performance.now() - liveTurnStartedAt) / 100) / 10;
        if (!liveAssistantMessage && liveAssistantFallback) {
          liveAssistantMessage = appendMessage("assistant", liveAssistantFallback);
        }
        if (liveAssistantMessage) appendResponseTime(liveAssistantMessage, liveResponseSeconds);
      }
      void saveLiveTranscript();
    }
  }

  function downsampleAudio(input, inputRate, outputRate) {
    if (inputRate === outputRate) return input;
    const ratio = inputRate / outputRate;
    const output = new Float32Array(Math.floor(input.length / ratio));
    for (let index = 0; index < output.length; index += 1) {
      const start = Math.floor(index * ratio);
      const end = Math.min(Math.floor((index + 1) * ratio), input.length);
      let total = 0;
      for (let sample = start; sample < end; sample += 1) total += input[sample];
      output[index] = total / Math.max(1, end - start);
    }
    return output;
  }

  function encodePcm16(samples) {
    const bytes = new Uint8Array(samples.length * 2);
    const view = new DataView(bytes.buffer);
    for (let index = 0; index < samples.length; index += 1) {
      const sample = Math.max(-1, Math.min(1, samples[index]));
      view.setInt16(index * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    }
    let binary = "";
    for (const byte of bytes) binary += String.fromCharCode(byte);
    return btoa(binary);
  }

  function startMicrophoneCapture() {
    microphoneSource = audioContext.createMediaStreamSource(microphoneStream);
    microphoneProcessor = audioContext.createScriptProcessor(4096, 1, 1);
    microphoneProcessor.onaudioprocess = (event) => {
      event.outputBuffer.getChannelData(0).fill(0);
      if (!voiceActive || voiceSocket?.readyState !== WebSocket.OPEN) return;
      const inputSamples = event.inputBuffer.getChannelData(0);
      const samples = downsampleAudio(inputSamples, audioContext.sampleRate, 16000);
      if (!samples.length) return;
      voiceSocket.send(JSON.stringify({
        realtimeInput: {
          audio: {
            mimeType: "audio/pcm;rate=16000",
            data: encodePcm16(samples),
          },
        },
      }));
    };
    microphoneSource.connect(microphoneProcessor);
    microphoneProcessor.connect(audioContext.destination);
  }

  function releaseVoiceResources(closeSocket = true) {
    voiceActive = false;
    voiceStarting = false;
    if (microphoneProcessor) {
      microphoneProcessor.onaudioprocess = null;
      microphoneProcessor.disconnect();
      microphoneProcessor = null;
    }
    if (microphoneSource) {
      microphoneSource.disconnect();
      microphoneSource = null;
    }
    if (microphoneStream) {
      microphoneStream.getTracks().forEach((track) => track.stop());
      microphoneStream = null;
    }
    stopPlayback();
    if (audioContext && audioContext.state !== "closed") void audioContext.close();
    audioContext = null;
    const socket = voiceSocket;
    voiceSocket = null;
    if (closeSocket && socket && socket.readyState < WebSocket.CLOSING) {
      socket.close(1000, "Voice mode stopped");
    }
    setVoiceState("idle");
  }

  async function stopVoice() {
    voiceStopRequested = true;
    const savePromise = saveLiveTranscript();
    releaseVoiceResources();
    await savePromise;
  }

  async function startVoice() {
    if (voiceStarting || voiceActive || sendButton.disabled) return;
    voiceStarting = true;
    voiceStopRequested = false;
    setVoiceState("starting");
    let rejectSetup;
    let setupResolved = false;

    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.WebSocket) {
        throw new Error("Live voice is not supported by this browser.");
      }
      microphoneStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const AudioContextType = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextType) throw new Error("Audio capture is not supported by this browser.");
      audioContext = new AudioContextType();
      await audioContext.resume();

      const tokenResponse = await fetch("/api/live-token", { method: "POST" });
      const liveSession = await tokenResponse.json().catch(() => ({}));
      if (!tokenResponse.ok) {
        throw new Error(liveSession.error || "Could not start live voice.");
      }

      const url = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained?access_token="
        + encodeURIComponent(liveSession.token);
      const socket = new WebSocket(url);
      voiceSocket = socket;

      await new Promise((resolve, reject) => {
        rejectSetup = reject;
        const timeout = setTimeout(() => reject(new Error("Timed out connecting to live voice.")), 30000);
        const finishSetup = () => {
          clearTimeout(timeout);
          setupResolved = true;
          resolve();
        };
        socket.onopen = () => {
          socket.send(JSON.stringify({
            setup: { model: `models/${liveSession.model}`, ...liveSession.config },
          }));
        };
        socket.onmessage = async (event) => {
          try {
            const message = JSON.parse(await decodeAudioMessage(event));
            if (message.error) {
              const error = new Error(message.error.message || "The Live API rejected the connection.");
              if (!setupResolved) reject(error);
              else {
                appendMessage("assistant", error.message);
                void stopVoice();
              }
              return;
            }
            if (message.setupComplete && !setupResolved) {
              if (!voiceStarting) return;
              if (liveSession.history.length) {
                socket.send(JSON.stringify({
                  clientContent: {
                    turns: liveSession.history.map((item) => ({
                      role: item.role === "assistant" ? "model" : "user",
                      parts: [{ text: item.text }],
                    })),
                    turnComplete: false,
                  },
                }));
              }
              startMicrophoneCapture();
              voiceStarting = false;
              voiceActive = true;
              setVoiceState("live");
              finishSetup();
              return;
            }
            handleLiveMessage(message);
          } catch (error) {
            if (!setupResolved) reject(error);
            else {
              appendMessage("assistant", error.message || "Live voice encountered an error.");
              void stopVoice();
            }
          }
        };
        socket.onerror = () => {
          if (!setupResolved) reject(new Error("Could not connect to live voice."));
        };
        socket.onclose = (event) => {
          if (voiceSocket !== socket) return;
          if (!setupResolved) {
            reject(new Error(event.reason || "The Live API connection closed."));
            return;
          }
          if (!voiceStopRequested) {
            void saveLiveTranscript();
            releaseVoiceResources(false);
            appendMessage("assistant", "Live voice disconnected. Tap the microphone to start again.");
          }
        };
      });
    } catch (error) {
      voiceStopRequested = true;
      releaseVoiceResources();
      appendMessage("assistant", error.message || "Could not start live voice.");
    }
  }

  voiceButton.addEventListener("click", () => {
    if (voiceActive) void stopVoice();
    else void startVoice();
  });
})();
