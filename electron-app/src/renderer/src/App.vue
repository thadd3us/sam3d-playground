<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref } from "vue";

type Mode = "segmentation" | "body3d";

const mode = ref<Mode>("segmentation");
const prompt = ref("person");
const status = ref("idle");
const lastError = ref<string | null>(null);
const captured = ref<string | null>(null); // data: URL of last captured frame
const overlay = ref<string | null>(null); // data: URL of result image (mask overlay or skeleton render)

const videoEl = ref<HTMLVideoElement | null>(null);
const captureCanvas = ref<HTMLCanvasElement | null>(null);

const SIDECAR_URL = "http://127.0.0.1:8765";

let stream: MediaStream | null = null;

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1024, height: 768 },
      audio: false,
    });
    if (videoEl.value) {
      videoEl.value.srcObject = stream;
    }
    status.value = "camera ready";
  } catch (e) {
    lastError.value = `getUserMedia failed: ${(e as Error).message}`;
    status.value = "camera error";
  }
}

function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
}

function captureToDataUrl(): string | null {
  const v = videoEl.value;
  const c = captureCanvas.value;
  if (!v || !c || !v.videoWidth) return null;
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  const ctx = c.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}

async function takePhoto() {
  lastError.value = null;
  const dataUrl = captureToDataUrl();
  if (!dataUrl) {
    lastError.value = "could not capture frame from video";
    return;
  }
  captured.value = dataUrl;
  overlay.value = null;
  status.value = "running inference...";

  try {
    const endpoint = mode.value === "segmentation" ? "/segment" : "/body3d";
    const resp = await fetch(`${SIDECAR_URL}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl, prompt: prompt.value }),
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    }
    const data = await resp.json();
    overlay.value = data.overlay ?? null;
    status.value = `done (${data.detected ?? 0} detected, ${data.elapsed_s?.toFixed(2) ?? "?"}s)`;
  } catch (e) {
    lastError.value = (e as Error).message;
    status.value = "error";
  }
}

onMounted(startCamera);
onBeforeUnmount(stopCamera);
</script>

<template>
  <main>
    <header>
      <h1>SAM 3 webcam demo</h1>
      <div class="controls">
        <label>
          Mode:
          <select v-model="mode">
            <option value="segmentation">Segmentation (SAM 3)</option>
            <option value="body3d" disabled>3D Body (gated, soon)</option>
          </select>
        </label>
        <label>
          Prompt:
          <input v-model="prompt" placeholder="e.g. person, hand, face" />
        </label>
        <button @click="takePhoto">Take photo</button>
      </div>
      <div class="status">{{ status }}<span v-if="lastError" class="err"> — {{ lastError }}</span></div>
    </header>

    <section class="panes">
      <div class="pane">
        <h2>Live webcam</h2>
        <video ref="videoEl" autoplay playsinline muted></video>
      </div>
      <div class="pane">
        <h2>Result</h2>
        <div class="result">
          <img v-if="overlay" :src="overlay" alt="inference result" />
          <img v-else-if="captured" :src="captured" alt="captured frame (no overlay yet)" />
          <div v-else class="placeholder">Take a photo to see SAM 3 segmentation here.</div>
        </div>
      </div>
    </section>

    <canvas ref="captureCanvas" style="display: none"></canvas>
  </main>
</template>

<style scoped>
main {
  display: flex;
  flex-direction: column;
  height: 100vh;
  padding: 12px;
  gap: 12px;
  box-sizing: border-box;
}
header h1 {
  margin: 0 0 6px 0;
  font-size: 1.3rem;
}
.controls {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  align-items: center;
}
.controls label {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 0.9rem;
}
.controls input,
.controls select {
  padding: 4px 8px;
}
.controls button {
  padding: 6px 14px;
  cursor: pointer;
}
.status {
  font-size: 0.85rem;
  opacity: 0.75;
}
.status .err {
  color: #c44;
}
.panes {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  flex: 1;
  min-height: 0;
}
.pane {
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.pane h2 {
  margin: 0 0 6px 0;
  font-size: 1rem;
  opacity: 0.8;
}
.pane video,
.result {
  flex: 1;
  min-height: 0;
  background: #111;
  border-radius: 6px;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}
.pane video {
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.result img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
}
.placeholder {
  color: #777;
  font-size: 0.9rem;
  padding: 12px;
}
</style>

<style>
:root {
  font-family: Inter, Avenir, Helvetica, Arial, sans-serif;
  font-size: 14px;
  color: #eee;
  background-color: #1a1a1a;
}
body {
  margin: 0;
}
input,
select,
button {
  background: #222;
  color: #eee;
  border: 1px solid #444;
  border-radius: 4px;
}
</style>
