# CMU Serif (Computer Modern Unicode) for the monitor's saved figures

`monitor_metrics.py` loads every `.ttf`/`.otf` in this folder. The Visualizer's
"Save figures" writes its PDF text in CMU Serif.

| file | style |
|---|---|
| `cmunrm.ttf` | Roman |
| `cmunbx.ttf` | Bold |
| `cmunti.ttf` | Italic |
| `cmunbi.ttf` | Bold italic |

- **Source:** cm-unicode 0.7.0 by Andrey V. Panov, from CTAN
  (https://ctan.org/pkg/cm-unicode, `fonts/otf/`).
- **License:** SIL Open Font License 1.1 (`OFL.txt`).
- **Conversion:** CTAN ships CFF-based OpenType (`.otf`). matplotlib embeds those
  in PDFs as TrueType, which is not valid (pdffonts: "Mismatch between font type
  and embedded font file"). So the fonts were converted to TrueType outlines with
  fontTools:

  ```bash
  python fonts/otf2ttf.py cmunrm.otf cmunbx.otf cmunti.otf cmunbi.otf
  ```
