#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Gradle Native Android SDK APK Builder for OmniStudio Mobile v2.0.
Uses aapt2 + javac + d8 + zipalign + apksigner directly (< 5 seconds!).
"""

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path.home() / "OmniStudio-Android"
SDK = Path.home() / "Android/Sdk"
BT = SDK / "build-tools" / "36.0.0"
PLATFORM_JAR = SDK / "platforms" / "android-35" / "android.jar"

BUILD = ROOT / "build"
DIST = ROOT / "dist"
KEYSTORE = ROOT / "omnistudio.keystore"
API_KEY_FILE = Path.home() / "model_hub/api_key.txt"
OUT_APK = DIST / "OmniStudio-v3.5.apk"
LATEST_APK = DIST / "OmniStudio-latest.apk"
COPY_APK = Path.home() / "Documents/Antigravity/OmniStudio-v3.5.apk"


def run(cmd, cwd=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.check_call([str(x) for x in cmd], cwd=str(cwd) if cwd else None)


def make_icons():
    # Generate refined v3.0 Porcelain Editorial + Warm Terracotta brand icon
    base = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    # Warm terracotta rounded squircle
    d.rounded_rectangle((16, 16, 496, 496), radius=118, fill=(201, 100, 66, 255))
    # Subtle warm cream inner highlight ring
    d.rounded_rectangle((40, 40, 472, 472), radius=96, outline=(246, 245, 241, 68), width=6)
    # Clean crisp porcelain lightning/spark mark
    bolt = [(290, 96), (154, 278), (244, 278), (216, 416), (358, 230), (266, 230)]
    d.polygon(bolt, fill=(250, 249, 246, 255))

    for folder, sz in [
        ("mipmap-mdpi", 48),
        ("mipmap-hdpi", 72),
        ("mipmap-xhdpi", 96),
        ("mipmap-xxhdpi", 144),
        ("mipmap-xxxhdpi", 192),
    ]:
        out_dir = ROOT / "res" / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        base.resize((sz, sz), Image.Resampling.LANCZOS).save(out_dir / "ic_launcher.png")


def main():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "res_flat").mkdir(parents=True)
    (BUILD / "gen").mkdir(parents=True)
    (BUILD / "classes").mkdir(parents=True)
    (BUILD / "dex").mkdir(parents=True)
    (BUILD / "assets").mkdir(parents=True)
    DIST.mkdir(parents=True, exist_ok=True)

    make_icons()

    # Stage app.html with real default local API key + exact source web_hash injected
    api_key = API_KEY_FILE.read_text(encoding="utf-8").strip() if API_KEY_FILE.exists() else ""
    raw_html = (ROOT / "assets/app.html").read_text(encoding="utf-8")
    web_hash = hashlib.sha256(raw_html.encode("utf-8")).hexdigest()[:12]
    html = raw_html.replace("__INJECT_API_KEY__", api_key).replace("__INJECT_WEB_HASH__", web_hash)
    (BUILD / "assets/app.html").write_text(html, encoding="utf-8")

    # 1. Compile resources with aapt2
    res_zips = []
    for f in sorted((ROOT / "res").rglob("*")):
        if f.is_file():
            run([BT / "aapt2", "compile", str(f), "-o", str(BUILD / "res_flat")])
    flat_files = sorted((BUILD / "res_flat").glob("*.flat"))

    unsigned_apk = BUILD / "app-unsigned.apk"
    run([
        BT / "aapt2", "link",
        "-I", str(PLATFORM_JAR),
        "--manifest", str(ROOT / "AndroidManifest.xml"),
        "--java", str(BUILD / "gen"),
        "-A", str(BUILD / "assets"),
        "-o", str(unsigned_apk),
    ] + [str(f) for f in flat_files])

    # 2. Compile Java -> bytecode -> DEX
    java_files = list((ROOT / "src").rglob("*.java")) + list((BUILD / "gen").rglob("*.java"))
    run([
        "javac", "--release", "11",
        "-cp", str(PLATFORM_JAR),
        "-d", str(BUILD / "classes"),
    ] + [str(f) for f in java_files])

    class_files = sorted((BUILD / "classes").rglob("*.class"))
    run([
        BT / "d8",
        "--min-api", "26",
        "--lib", str(PLATFORM_JAR),
        "--output", str(BUILD / "dex"),
    ] + [str(f) for f in class_files])

    # 3. Add classes.dex into APK
    with zipfile.ZipFile(unsigned_apk, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(BUILD / "dex/classes.dex", "classes.dex")

    # 4. zipalign
    aligned_apk = BUILD / "app-aligned.apk"
    run([BT / "zipalign", "-f", "-p", "4", str(unsigned_apk), str(aligned_apk)])

    # 5. Create signing keystore if missing & sign with apksigner
    if not KEYSTORE.exists():
        run([
            "keytool", "-genkeypair", "-v",
            "-keystore", str(KEYSTORE),
            "-alias", "omnistudio",
            "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
            "-storepass", "omnistudio2026", "-keypass", "omnistudio2026",
            "-dname", "CN=OmniStudio, OU=OpenSource, O=OmniStudio, L=CN, ST=CN, C=CN",
        ])

    run([
        BT / "apksigner", "sign",
        "--ks", str(KEYSTORE),
        "--ks-key-alias", "omnistudio",
        "--ks-pass", "pass:omnistudio2026",
        "--key-pass", "pass:omnistudio2026",
        "--out", str(OUT_APK),
        str(aligned_apk),
    ])
    run([BT / "apksigner", "verify", "--verbose", str(OUT_APK)])
    shutil.copy2(OUT_APK, LATEST_APK)
    shutil.copy2(OUT_APK, COPY_APK)
    print(f"\n[SUCCESS] Built & signed APK: {OUT_APK} ({OUT_APK.stat().st_size/1024:.1f} KB)")
    print(f"[LATEST]  {LATEST_APK}")
    print(f"[COPIED]  {COPY_APK}")


if __name__ == "__main__":
    main()
