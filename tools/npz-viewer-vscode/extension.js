// DeepRock NPY/NPZ viewer: a read-only custom editor for .npy / .npz files.
// The extension host reads and decodes the file (npy.js) and sends the raw array bytes to
// the webview (media/viewer.js), which does all rendering.
"use strict";
const vscode = require("vscode");
const path = require("path");
const { parseFile } = require("./npy");

const VIEW_TYPE = "deeprock.npzViewer";
const SETTINGS_KEY = "deeprock.npzViewer.settings";

const natural = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

async function siblings(uri) {
  const dir = vscode.Uri.joinPath(uri, "..");
  const ext = path.extname(uri.path).toLowerCase();
  try {
    const list = await vscode.workspace.fs.readDirectory(dir);
    return list
      .filter(([n, t]) => t === vscode.FileType.File && path.extname(n).toLowerCase() === ext)
      .map(([n]) => n)
      .sort(natural.compare)
      .map(n => vscode.Uri.joinPath(dir, n));
  } catch {
    return [uri];
  }
}

class NpzEditorProvider {
  constructor(context) { this.context = context; }

  openCustomDocument(uri) { return { uri, dispose() {} }; }

  async resolveCustomEditor(document, panel) {
    const media = vscode.Uri.joinPath(this.context.extensionUri, "media");
    panel.webview.options = { enableScripts: true, localResourceRoots: [media] };
    panel.webview.html = this.html(panel.webview, media);

    let current = document.uri;
    let files = null;
    const disposables = [];

    const load = async (uri, reason) => {
      current = uri;
      panel.title = path.basename(uri.path);
      try {
        if (!files || reason === "refresh") files = await siblings(uri);
        let index = files.findIndex(f => f.toString() === uri.toString());
        if (index < 0) { files = await siblings(uri); index = files.findIndex(f => f.toString() === uri.toString()); }
        const bytes = await vscode.workspace.fs.readFile(uri);
        const arrays = parseFile(uri.path, bytes);
        panel.webview.postMessage({
          type: "data",
          file: path.basename(uri.path),
          dir: path.dirname(uri.fsPath || uri.path),
          index, total: files.length, reason,
          bytes: bytes.byteLength,
          arrays,
          settings: this.context.globalState.get(SETTINGS_KEY) || null,
        });
      } catch (err) {
        panel.webview.postMessage({ type: "error", file: path.basename(uri.path), message: String(err && err.message || err) });
      }
    };

    disposables.push(panel.webview.onDidReceiveMessage(async msg => {
      if (msg.type === "ready") await load(current, "open");
      else if (msg.type === "nav") {
        if (!files || !files.length) files = await siblings(current);
        const i = files.findIndex(f => f.toString() === current.toString());
        let j = msg.index != null ? msg.index : i + (msg.delta || 0);
        j = ((j % files.length) + files.length) % files.length;
        await load(files[j], "nav");
      } else if (msg.type === "reload") await load(current, "refresh");
      else if (msg.type === "settings") await this.context.globalState.update(SETTINGS_KEY, msg.value);
      else if (msg.type === "openDefault") await vscode.commands.executeCommand("vscode.openWith", current, "default");
      else if (msg.type === "reveal") await vscode.commands.executeCommand("revealInExplorer", current);
    }));

    // Reload when the file currently shown changes on disk.
    const watcher = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.joinPath(document.uri, ".."), "*"));
    const onChange = uri => { if (uri.toString() === current.toString()) load(current, "refresh"); };
    disposables.push(watcher, watcher.onDidChange(onChange), watcher.onDidCreate(() => { files = null; }), watcher.onDidDelete(() => { files = null; }));
    panel.onDidDispose(() => disposables.forEach(d => d.dispose()));
  }

  html(webview, media) {
    const nonce = Array.from({ length: 24 }, () => Math.floor(Math.random() * 36).toString(36)).join("");
    const js = webview.asWebviewUri(vscode.Uri.joinPath(media, "viewer.js"));
    const css = webview.asWebviewUri(vscode.Uri.joinPath(media, "viewer.css"));
    return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} data: blob:; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}';">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="${css}">
</head><body>
<div id="app"><div class="empty">Loading…</div></div>
<script nonce="${nonce}" src="${js}"></script>
</body></html>`;
  }
}

function activate(context) {
  context.subscriptions.push(
    vscode.window.registerCustomEditorProvider(VIEW_TYPE, new NpzEditorProvider(context), {
      supportsMultipleEditorsPerDocument: true,
      webviewOptions: { retainContextWhenHidden: true },
    }),
    vscode.commands.registerCommand("deeprock.npzViewer.open", async uri => {
      uri = uri || (vscode.window.activeTextEditor && vscode.window.activeTextEditor.document.uri);
      if (!uri) {
        const pick = await vscode.window.showOpenDialog({ filters: { "NumPy arrays": ["npy", "npz"] } });
        uri = pick && pick[0];
      }
      if (uri) await vscode.commands.executeCommand("vscode.openWith", uri, VIEW_TYPE);
    }),
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
