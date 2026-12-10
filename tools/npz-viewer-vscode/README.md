# DeepRock NPY/NPZ Prediction Viewer (VS Code)

This extension opens `.npy` and `.npz` files as images instead of binary
data. It is made for the files that `predict_best_runs.py` writes:
`evaluate/best_val_loss/predictions/<sample>.npz`, with `prob` (C, H, W),
`pred` (H, W) and `label` (H, W). Any NumPy array with at least two
non-singleton dimensions also works.

Plain JavaScript, with no dependencies and no build step.

## Install

```bash
tools/npz-viewer-vscode/install.sh          # builds deeprock-npz-viewer-0.1.0.vsix and runs `code --install-extension`
tools/npz-viewer-vscode/install.sh --build  # only build the .vsix (then: Extensions → ⋯ → Install from VSIX…)
```

Then run **Developer: Reload Window**. With Remote-SSH, run the script in a
terminal of the remote window. The extension then runs on the remote machine,
where the files are. The `.vsix` is built with Python's standard library, so
node and vsce are not needed.

## Use

Click a `.npz`/`.npy` file in the Explorer. If another viewer opens instead,
right-click the file → *Open With…* → *NPY/NPZ Viewer*, or use
*DeepRock: Open with NPY/NPZ Viewer*.

- **Files:** ◀ ▶ (or ←/→) open the previous or next file of the same folder,
  in natural order (`0.npz, 1.npz, …, 10.npz`). The number box jumps to a
  file. ⟳ reloads the file, and it also reloads when the file changes on disk.
- **Arrays:** the chips list every array (dtype, shape; small arrays show
  their values, e.g. `sample_no = 5`). Click a chip to add a panel for that array.
- **Panels:** each panel shows one array with one view. Use **+ Panel** to add
  one, and ◂ ▸ ⧉ ✕ to move, duplicate or remove it. Zoom (mouse wheel), pan
  (drag), reset (double-click or `0`) and the hover crosshair are synchronized
  across panels.
  - *prediction (argmax)*: class map of a (C, H, W) probability array.
  - *channel / probability*: one channel (class probability) with a
    continuous colormap. ‹ › step through the channels.
  - *confidence* (max probability) and *entropy*.
  - *labels*: integer arrays with a discrete colormap. Values < 0 use the
    "ignored" color.
  - *values*: any array with a continuous colormap.
  - *threshold*: value > threshold, for single-channel (binary) maps.
  - *errors vs reference*: correct / wrong / ignored against the reference
    label array.
  - *RGB*: shown for 3-channel arrays.
  - *ch axis*: picks which axis holds the channels (default: the shortest of
    the last three). Leading extra axes get an index box.
- **Reference:** `auto` uses `label`, `labels`, `gt`, `target`, `mask` or `y`.
  The reference is used for:
  - the *errors* view;
  - per-panel pixel accuracy and mIoU (expand for per-class IoU);
  - *edges*: its class boundaries drawn over every panel.
- **Style:** discrete and continuous colormaps (each can be reversed), value
  range (`min`/`max`, empty = auto), threshold, colors (correct / wrong /
  ignored / edges), smooth scaling, transpose (`T`), legend, columns and
  panel size.

Settings and panels are remembered between files and VS Code sessions.

## Files

- `package.json`: contributes the custom editor `deeprock.npzViewer` (`*.npy`, `*.npz`) and a command.
- `extension.js`: reads the file, decodes it with `npy.js`, and handles folder navigation and reloads.
- `npy.js`: `.npy` header parser and `.npz` (zip, stored/deflate, zip64) reader. It uses only Node.
- `media/viewer.js`, `media/viewer.css`: the webview. Rendering, colormaps and metrics are done here.

Supported dtypes: bool, int8–64, uint8–64, float16/32/64, either byte order,
C or Fortran order. Object, string and structured arrays are listed but not
drawn.
