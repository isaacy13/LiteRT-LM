#!/bin/bash
# Builds a Mac Catalyst (arm64) slice of LiteRT-LM v0.18.0 for GuideAI by retagging
# Google's macOS release dylib into a Catalyst-only CLiteRTLM_catalyst.xcframework; it borrows the
# GuideAI fork's iOS release (used only for its umbrella header and framework module map).
#
# Why a retag works: the macOS dylib is a self-contained C library (the full LiteRT-LM
# runtime, Metal accelerator, samplers and the Gemma constraint provider in one image)
# that only links system frameworks present in Mac Catalyst processes. Mac Catalyst
# uses the same arm64 ABI as macOS; dyld/ld refuse a third-party image only because
# its LC_BUILD_VERSION says "macos". We rewrite it to "maccatalyst", give it a
# framework install name, wrap it in a macOS-layout framework and re-sign ad hoc.
#
# Output (in $OUT):
#   CLiteRTLM_catalyst.xcframework      one slice, ios-arm64-maccatalyst, holding
#                                       CLiteRTLM.framework (module `CLiteRTLM`, the same
#                                       module the macOS and iOS builds expose)
#   CLiteRTLM_catalyst.xcframework.zip  for a SwiftPM binaryTarget `CLiteRTLM_catalyst`
#                                       with condition .when(platforms: [.macCatalyst])
#
# On Mac Catalyst the one CLiteRTLM image exports everything; LiteRtRuntime,
# LiteRtMetalAccelerator, LiteRtTopKMetalSampler and GemmaModelConstraintProvider
# have no Catalyst slice and must not be linked there (they are separate images only
# in the iOS build).
#
# Usage: scripts/build_catalyst_slice.sh [work-dir]
# Env:   DEVELOPER_DIR (default /Applications/Xcode-beta.app/Contents/Developer)
#        CATALYST_MINOS (default 17.0), CATALYST_SDK (default 26.4)
set -euo pipefail

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode-beta.app/Contents/Developer}"
WORK="${1:-$PWD/build-catalyst}"
CATALYST_MINOS="${CATALYST_MINOS:-17.0}"
CATALYST_SDK="${CATALYST_SDK:-26.4}"

MAC_URL="https://github.com/google-ai-edge/LiteRT-LM/releases/download/v0.18.0/CLiteRTLM_mac.xcframework.zip"
MAC_SHA="5f6ee68d95eeccb084c6e66d5ee47255e3020fa0fb29696dd0301ae26d6cfb4f"
IOS_URL="https://github.com/isaacy13/LiteRT-LM/releases/download/guideai-ios-gpu-vision-v0.18.0-1/CLiteRTLM.xcframework.zip"
IOS_SHA="bfaff3a6c0413d228b7b40195c30cd0c910e8cdb7504f0833f050a3d33fdfe7b"

DL="$WORK/downloads"
EX="$WORK/extracted"
STAGE="$WORK/stage"
OUT="$WORK/out"
rm -rf "$EX" "$STAGE" "$OUT"
mkdir -p "$DL" "$EX/mac" "$EX/ios" "$STAGE" "$OUT"

fetch() { # url sha dest
  if [ ! -f "$3" ] || [ "$(shasum -a 256 "$3" | cut -d' ' -f1)" != "$2" ]; then
    curl -fsSL -o "$3" "$1"
  fi
  local got; got="$(shasum -a 256 "$3" | cut -d' ' -f1)"
  [ "$got" = "$2" ] || { echo "checksum mismatch for $3: $got" >&2; exit 1; }
}
fetch "$MAC_URL" "$MAC_SHA" "$DL/CLiteRTLM_mac.xcframework.zip"
fetch "$IOS_URL" "$IOS_SHA" "$DL/CLiteRTLM.xcframework.zip"
ditto -x -k "$DL/CLiteRTLM_mac.xcframework.zip" "$EX/mac"
ditto -x -k "$DL/CLiteRTLM.xcframework.zip" "$EX/ios"

MAC_SLICE="$EX/mac/CLiteRTLM_mac.xcframework/macos-arm64_x86_64"
IOS_XC="$EX/ios/CLiteRTLM.xcframework"

# 1. Binary: arm64 only, platform maccatalyst, framework install name.
FW="$STAGE/maccatalyst/CLiteRTLM.framework"
mkdir -p "$FW/Versions/A/Headers" "$FW/Versions/A/Modules" "$FW/Versions/A/Resources"
BIN="$FW/Versions/A/CLiteRTLM"
xcrun lipo "$MAC_SLICE/libCLiteRTLM_mac.dylib" -thin arm64 -output "$STAGE/thin.dylib"
xcrun vtool -set-build-version maccatalyst "$CATALYST_MINOS" "$CATALYST_SDK" -replace \
  -output "$BIN" "$STAGE/thin.dylib"
chmod u+w "$BIN"
xcrun install_name_tool -id @rpath/CLiteRTLM.framework/Versions/A/CLiteRTLM "$BIN" 2>/dev/null
# The release dylib carries LC_RPATH /usr/lib/swift; harmless, kept as is.

# 2. Headers and module: the macOS release headers (they match this binary; the
#    C API exports are identical to the iOS fork build) plus the iOS umbrella.
for h in "$MAC_SLICE"/Headers/*.h; do cp "$h" "$FW/Versions/A/Headers/"; done
cp "$IOS_XC/ios-arm64/CLiteRTLM.framework/Headers/CLiteRTLM.h" "$FW/Versions/A/Headers/"
cp "$IOS_XC/ios-arm64/CLiteRTLM.framework/Modules/module.modulemap" "$FW/Versions/A/Modules/"

cat > "$FW/Versions/A/Resources/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key><string>en</string>
	<key>CFBundleExecutable</key><string>CLiteRTLM</string>
	<key>CFBundleIdentifier</key><string>com.google.odml.litertlm.CLiteRTLM</string>
	<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
	<key>CFBundleName</key><string>CLiteRTLM</string>
	<key>CFBundlePackageType</key><string>FMWK</string>
	<key>CFBundleShortVersionString</key><string>0.18.0</string>
	<key>CFBundleVersion</key><string>1</string>
	<key>CFBundleSupportedPlatforms</key><array><string>MacOSX</string></array>
	<key>LSMinimumSystemVersion</key><string>12.0</string>
	<key>UIDeviceFamily</key><array><integer>2</integer><integer>6</integer></array>
</dict>
</plist>
PLIST

ln -s A "$FW/Versions/Current"
for l in CLiteRTLM Headers Modules Resources; do ln -s "Versions/Current/$l" "$FW/$l"; done
xcrun codesign --force --sign - --timestamp=none "$FW"

# 3. xcframework: the Catalyst slice only.
XC=CLiteRTLM_catalyst.xcframework
xcodebuild -create-xcframework -framework "$FW" -output "$OUT/$XC"

(cd "$OUT" && ditto -c -k --sequesterRsrc --keepParent "$XC" "$XC.zip")

echo "== Catalyst slice"
xcrun vtool -show-build "$OUT/$XC/ios-arm64-maccatalyst/CLiteRTLM.framework/CLiteRTLM"
xcrun otool -D "$OUT/$XC/ios-arm64-maccatalyst/CLiteRTLM.framework/CLiteRTLM"
plutil -p "$OUT/$XC/Info.plist" | grep -E 'LibraryIdentifier|SupportedPlatform'
echo "zip: $OUT/$XC.zip"
echo "checksum: $(cd "$OUT" && swift package compute-checksum "$XC.zip")"
