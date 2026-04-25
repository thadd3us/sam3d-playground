import { app, BrowserWindow, session } from "electron";
import { spawn, ChildProcess } from "node:child_process";
import { join, resolve } from "node:path";
import { existsSync } from "node:fs";

const SIDECAR_PORT = 8765;

let mainWindow: BrowserWindow | null = null;
let sidecar: ChildProcess | null = null;

function pickProjectRoot(): string {
  // In dev (electron-vite dev), __dirname points into out/main; the project
  // root is two levels up. In a packaged app, sidecar.py is in the resources
  // directory (process.resourcesPath).
  if (app.isPackaged) {
    return process.resourcesPath;
  }
  // out/main/index.js → ../../ is electron-app, then ../ is sam3d-app.
  return resolve(__dirname, "..", "..", "..");
}

async function isSidecarAlreadyRunning(): Promise<boolean> {
  // Short-circuit if another instance (or a manually-started sidecar) is
  // already serving the same port — don't burn another model load.
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 500);
    const r = await fetch(`http://127.0.0.1:${SIDECAR_PORT}/health`, {
      signal: ctrl.signal,
    });
    clearTimeout(t);
    return r.ok;
  } catch {
    return false;
  }
}

async function startSidecar() {
  if (await isSidecarAlreadyRunning()) {
    console.log(`sidecar already running on :${SIDECAR_PORT}, reusing`);
    return;
  }
  const projectRoot = pickProjectRoot();
  const sidecarScript = join(projectRoot, "sidecar.py");
  if (!existsSync(sidecarScript)) {
    console.error(`sidecar.py not found at ${sidecarScript}`);
    return;
  }
  // In dev, run via uv against the project venv. In the packaged app, we'll
  // need a different strategy (PyInstaller'd binary or system Python).
  const cmd = "uv";
  const args = [
    "run",
    "--directory",
    projectRoot,
    "uvicorn",
    "sidecar:app",
    "--host",
    "127.0.0.1",
    "--port",
    String(SIDECAR_PORT),
  ];
  console.log(`spawning sidecar: ${cmd} ${args.join(" ")}`);
  sidecar = spawn(cmd, args, {
    cwd: projectRoot,
    env: { ...process.env, PYTHONUNBUFFERED: "1" },
    stdio: "inherit",
  });
  sidecar.on("exit", (code) => {
    console.error(`sidecar exited with code ${code}`);
    sidecar = null;
  });
}

function stopSidecar() {
  if (sidecar) {
    sidecar.kill("SIGTERM");
    sidecar = null;
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 800,
    title: "SAM 3 Webcam",
    backgroundColor: "#1a1a1a",
    webPreferences: {
      preload: join(__dirname, "..", "preload", "index.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  // Auto-grant camera permission for our own renderer (dev + packaged).
  session.defaultSession.setPermissionRequestHandler((_wc, permission, cb) => {
    cb(permission === "media" || permission === "camera");
  });

  if (process.env["ELECTRON_RENDERER_URL"]) {
    mainWindow.loadURL(process.env["ELECTRON_RENDERER_URL"]);
    mainWindow.webContents.openDevTools({ mode: "detach" });
  } else {
    mainWindow.loadFile(join(__dirname, "..", "renderer", "index.html"));
  }
}

app.whenReady().then(async () => {
  await startSidecar();
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("window-all-closed", () => {
  stopSidecar();
  if (process.platform !== "darwin") app.quit();
});

app.on("before-quit", stopSidecar);
