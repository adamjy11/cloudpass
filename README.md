# 云海之上 · 破云

[打开线上作品](https://adamjy11.github.io/cloudpass/)

点击「播放破云段」，用 18 秒穿过风口、越过雪檐，在云海上看日照金山。使用支持 WebGL 2 的浏览器。按空格暂停或继续，按 H 隐藏界面。可拖动进度条或切换天气。

## 本地开发

使用 Node.js 22，执行 `npm ci` 和 `npm run dev`，打开本地服务的 `/cloudpass.html`。近景冰岩由 Blender 制作，发布版本使用内嵌 PBR 贴图的 GLB。远山和天空来自实景照片。

## 更新发布版本

执行 `npm test` 检查相机轨迹，再运行 `npm run build`。构建需要 zip 和 unzip。先在浏览器打开 `docs/index.html` 核对离线播放，再将源码和更新后的页面一起提交到 main。GitHub Pages 从 main 的 /docs 自动发布。

[运镜、交互和构建说明](docs/cloudpass-preview.md) · [实景素材来源与授权](src/cloudpass/assets/CREDITS.md)

## 下载和复现

[v1.0.0 发行版](https://github.com/adamjy11/cloudpass/releases/tag/v1.0.0) 提供单文件 HTML 和破云段源码 ZIP。下载 HTML 后可断网双击打开。Pages 首页与离线版共用同一个文件，包含近景 GLB、烘焙贴图、天空和山峰照片。

- 仓库内执行 `npm run build:web` 可另行生成分离资源的 Vite 版，部署整个 `dist/` 目录即可。旧展台的开发入口是 `/studio.html`。
- 重新生成冰岩需要 Blender 5.2+。在仓库根目录执行 `blender -b --factory-startup --python-exit-code 1 -P blender/build_cloudpass_ice_rock.py -- --publish`，输出源场景到 `blender/scenes/`，模型到 `public/models/`。复核烘焙结果及镜头净空后再更新 `blender/scenes/cloudpass_v3.ready`。直接运行网页无需重新烘焙。
- [五幕分镜初稿](docs/snow-mountain.md) 记录前期构想。最终发布范围为 18 秒的破云段。
