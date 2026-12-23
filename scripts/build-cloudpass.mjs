// Single-file offline build of 云海之上 · 破云 plus the source package.
//   node scripts/build-cloudpass.mjs [outDir]
// Inlines: JS bundle (three.js + shaders), CSS, the photographic sky/ranges (WebP/JPEG data URLs)
// and public/models/cloudpass_ice_rock.glb with its embedded 2K WebP PBR textures.
import { build } from "esbuild";
import {
  readFileSync,
  writeFileSync,
  mkdirSync,
  existsSync,
  renameSync,
  statSync,
} from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const read = (path, format = "utf8") =>
  readFileSync(resolve(root, path), format);
const out = resolve(root, process.argv[2] || "dist-cloudpass");
mkdirSync(out, { recursive: true });

// The near-field asset is required: refuse to ship without a complete GLB.
const glbPath = "public/models/cloudpass_ice_rock.glb";
const readyPath = "blender/scenes/cloudpass_v3.ready";
if (!existsSync(resolve(root, readyPath)))
  throw new Error("风口新版模型尚未完成验收，缺少 " + readyPath);
const glb = readFileSync(resolve(root, glbPath));
const sha = createHash("sha256").update(glb).digest("hex");
const recorded = read(readyPath)
  .match(/\b[0-9a-f]{64}\b/i)?.[0]
  ?.toLowerCase();
if (recorded && recorded !== sha)
  throw new Error("GLB 与就绪文件的 SHA-256 不一致");
console.log("近景 GLB SHA-256", sha);
if (
  glb.readUInt32LE(0) !== 0x46546c67 ||
  glb.readUInt32LE(4) !== 2 ||
  glb.readUInt32LE(8) !== glb.length
) {
  throw new Error(`${glbPath} 不完整或不是 glTF 2.0 二进制文件`);
}
const json = JSON.parse(
  glb.subarray(20, 20 + glb.readUInt32LE(12)).toString("utf8"),
);
for (const name of [
  "SM_WindPassCliff",
  "SM_BlueIceSerac",
  "SM_SnowCornice",
  "POI_WindPass",
  "POI_BlueIce",
]) {
  if (!json.nodes.some((n) => n.name === name))
    throw new Error(`${glbPath} 缺少节点 ${name}`);
}

if (
  !json.images?.length ||
  json.images.some((image) => image.bufferView == null)
) {
  throw new Error("独立版需要内嵌冰岩贴图");
}
const bundle = await build({
  absWorkingDir: root,
  entryPoints: ["src/cloudpass/main.js"],
  bundle: true,
  write: false,
  minify: true,
  format: "iife",
  target: "es2021",
  loader: { ".webp": "dataurl", ".jpg": "dataurl" },
  define: {
    "import.meta.url": "document.baseURI",
    "import.meta.env.BASE_URL": '"./"',
    "import.meta.env.DEV": "false",
  },
  legalComments: "inline",
});
const script = bundle.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");
const html = read("cloudpass.html")
  .replace(
    '<link rel="stylesheet" href="./src/cloudpass/style.css">',
    () => "<style>" + read("src/cloudpass/style.css") + "</style>",
  )
  .replace(
    '<script type="module" src="./src/cloudpass/main.js"></script>',
    () =>
      `<!-- three.js: ${read("node_modules/three/LICENSE").replace(/--/g, "- -")} -->\n` +
      `<!-- 实景照片与天空：公有领域 / CC0，来源见源码包 src/cloudpass/assets/CREDITS.md -->\n` +
      `<script>window.__icerock="${glb.toString("base64")}";</script>\n<script>${script}</script>`,
  );
const htmlPath = resolve(out, "云海之上-破云.html");
const htmlTemp = htmlPath + "." + process.pid;
writeFileSync(htmlTemp, html);
console.log(
  "独立文件",
  htmlPath,
  (Buffer.byteLength(html) / 1048576).toFixed(1),
  "MB",
);

// Source package: everything needed to edit and rebuild this sample.
const zipPath = resolve(out, "云海之上-破云源码.zip");
const zipTemp = zipPath + "." + process.pid + ".zip";
const files = [
  "cloudpass.html",
  "src/cloudpass",
  "scripts/build-cloudpass.mjs",
  "scripts/check-cloudpass.mjs",
  glbPath,
  readyPath,
  "blender/build_cloudpass_ice_rock.py",
  "docs/cloudpass-preview.md",
  "package.json",
  "package-lock.json",
];
execFileSync(
  "zip",
  [
    "-q",
    "-r",
    "-X",
    zipTemp,
    ...files,
    "-x",
    "*.DS_Store",
    "*/__pycache__/*",
    "*/flank_left.webp",
    "*/range_far.webp",
  ],
  { cwd: root },
);
execFileSync("unzip", ["-tq", zipTemp]);
const archived = execFileSync("unzip", ["-p", zipTemp, glbPath], {
  maxBuffer: glb.length + 1024,
});
if (!glb.equals(archived))
  throw new Error("封装期间近景 GLB 发生变化，请重新打包");
renameSync(zipTemp, zipPath);
renameSync(htmlTemp, htmlPath);
console.log(
  "源码包",
  zipPath,
  (statSync(zipPath).size / 1048576).toFixed(1),
  "MB",
);
