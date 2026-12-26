#!/bin/sh
# Builds eaw-blood and packages it as a standalone native macOS bundle: build/eaw-blood.app
set -eu
cd "$(dirname "$0")/.."

app="build/eaw-blood.app"
version=$(sed -n 's/^    version: "\(.*\)"$/\1/p' package.blood)
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"

# Generate macOS .icns icon from mac/icon.svg
icons="build/eaw-blood.iconset"
rm -rf "$icons"
mkdir -p "$icons"
for size in 16 32 128 256 512; do
    sips -s format png -z $size $size mac/icon.svg --out "$icons/icon_${size}x${size}.png" >/dev/null
    sips -s format png -z $((size * 2)) $((size * 2)) mac/icon.svg --out "$icons/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$icons" -o "$app/Contents/Resources/eaw-blood.icns"
rm -rf "$icons"

# Bundle compiled real 3D Star Wars meshes & textures into Contents/Resources/assets
if [ -d assets ]; then
    cp -R assets "$app/Contents/Resources/"
fi

# Compile optimized native Blood + Metal binary
blood build eaw.main --release -o "$app/Contents/MacOS/eaw-blood"

cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>local.eaw-blood</string>
    <key>CFBundleName</key><string>Empire at War (Blood)</string>
    <key>CFBundleDisplayName</key><string>Empire at War (Blood)</string>
    <key>CFBundleExecutable</key><string>eaw-blood</string>
    <key>CFBundleIconFile</key><string>eaw-blood</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>15.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

codesign --force --sign - "$app"
echo "Built $app ($(du -sh "$app" | awk '{print $1}'))"
