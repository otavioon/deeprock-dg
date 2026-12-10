#!/usr/bin/env bash
# Build deeprock-npz-viewer-<version>.vsix (python3 stdlib only, no node/vsce) and install it
# with `code --install-extension` (works in a Remote-SSH terminal too).
#   install.sh            build + install
#   install.sh --build    only build the .vsix (in this folder)
#   install.sh --copy DIR copy the unpacked extension into an extensions folder instead
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILES=(package.json extension.js npy.js README.md media/viewer.js media/viewer.css)

VSIX="$(python3 - "$SRC" "${FILES[@]}" <<'EOF'
import json, sys, zipfile
from pathlib import Path
src, files = Path(sys.argv[1]), sys.argv[2:]
pkg = json.loads((src / "package.json").read_text())
ident = f'{pkg["publisher"]}.{pkg["name"]}'
out = src / f'{pkg["name"]}-{pkg["version"]}.vsix'
manifest = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
  <Metadata>
    <Identity Language="en-US" Id="{pkg["name"]}" Version="{pkg["version"]}" Publisher="{pkg["publisher"]}"/>
    <DisplayName>{pkg["displayName"]}</DisplayName>
    <Description xml:space="preserve">{pkg["description"]}</Description>
    <Categories>{",".join(pkg.get("categories", []))}</Categories>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{pkg["engines"]["vscode"]}"/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace"/>
    </Properties>
  </Metadata>
  <Installation><InstallationTarget Id="Microsoft.VisualStudio.Code"/></Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true"/>
  </Assets>
</PackageManifest>
"""
types = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json"/><Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".css" ContentType="text/css"/><Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>
"""
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", types)
    z.writestr("extension.vsixmanifest", manifest)
    for f in files:
        z.write(src / f, f"extension/{f}")
print(out)
EOF
)"
echo "built $VSIX"

case "${1:-}" in
  --build) exit 0 ;;
  --copy)
    DEST="${2:?usage: install.sh --copy <extensions dir>}/deeprock.deeprock-npz-viewer"
    rm -rf "$DEST"; mkdir -p "$DEST/media"
    for f in "${FILES[@]}"; do cp "$SRC/$f" "$DEST/$f"; done
    echo "copied -> $DEST (reload VS Code)"; exit 0 ;;
esac

if command -v code >/dev/null 2>&1; then
  code --install-extension "$VSIX" --force
  echo "Installed. Run 'Developer: Reload Window' in VS Code."
else
  echo "'code' not on PATH: in VS Code run 'Extensions: Install from VSIX...' and pick $VSIX"
fi
