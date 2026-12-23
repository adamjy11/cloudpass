#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const runQA = process.argv.includes("--qa");

function parseAssetArg() {
  const idx = process.argv.indexOf("--asset");
  if (idx !== -1 && process.argv[idx + 1]) {
    return process.argv[idx + 1];
  }
  return "hero";
}

const ASSETS = {
  hero: {
    script: path.join(rootDir, "blender", "build_hero_asset.py"),
    outGlb: path.join(rootDir, "public", "models", "hero.glb"),
    outBlend: path.join(rootDir, "blender", "scenes", "hero.blend"),
  },
  showcase_prop: {
    script: path.join(rootDir, "blender", "build_showcase_prop.py"),
    outGlb: path.join(rootDir, "public", "models", "showcase_prop.glb"),
    outBlend: path.join(rootDir, "blender", "scenes", "showcase_prop.blend"),
  },
};

const assetName = parseAssetArg();
const assetConfig = ASSETS[assetName];
if (!assetConfig) {
  console.error(`[blender:build] Unknown asset '${assetName}'. Available: ${Object.keys(ASSETS).join(", ")}`);
  process.exit(1);
}

function findBlender() {
  const candidates = [
    process.env.BLENDER_EXE,
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "/opt/homebrew/bin/blender",
    "/usr/local/bin/blender",
    "blender",
  ].filter(Boolean);

  for (const candidate of candidates) {
    if (candidate.includes("/") && fs.existsSync(candidate)) {
      return candidate;
    }
    const probe = spawnSync(candidate, ["--version"], { encoding: "utf8" });
    if (probe.status === 0) return candidate;
  }
  return null;
}

const blenderBin = findBlender();
if (!blenderBin) {
  console.error("Blender 5.2+ executable not found. Set BLENDER_EXE or install Blender.");
  process.exit(1);
}

const args = [
  "-b",
  "--factory-startup",
  "--python-exit-code",
  "1",
  "-P",
  assetConfig.script,
  "--",
  "--out-glb",
  assetConfig.outGlb,
  "--out-blend",
  assetConfig.outBlend,
];

if (runQA) {
  args.push("--qa-dir", path.join(rootDir, "blender", "qa"));
}

console.log(`[blender:build] Building asset '${assetName}' with ${blenderBin}`);
const result = spawnSync(blenderBin, args, {
  cwd: rootDir,
  encoding: "utf8",
  stdio: ["ignore", "pipe", "pipe"],
});

if (result.status !== 0) {
  console.error(result.stdout);
  console.error(result.stderr);
  process.exit(result.status ?? 1);
}

const jsonLines = result.stdout
  .split("\n")
  .filter((line) => line.startsWith("@@JSON@@"))
  .map((line) => line.slice("@@JSON@@".length));

if (jsonLines.length > 0) {
  const report = JSON.parse(jsonLines[jsonLines.length - 1]);
  console.log("[blender:build] Asset report:");
  console.log(JSON.stringify(report, null, 2));
} else {
  console.log(result.stdout.trim());
}

const glbPath = assetConfig.outGlb;
if (!fs.existsSync(glbPath) || fs.statSync(glbPath).size === 0) {
  console.error(`[blender:build] Expected non-empty GLB at ${glbPath}`);
  process.exit(1);
}
