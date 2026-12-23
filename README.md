# 云海之上 · 破云

[打开线上作品](https://adamjy11.github.io/cloudpass/)

点击「播放破云段」，用 18 秒穿过风口、越过雪檐，在云海上看日照金山。使用支持 WebGL 2 的浏览器。按空格暂停或继续，按 H 隐藏界面。可拖动进度条或切换天气。

## 本地开发

使用 Node.js 22，执行 `npm ci` 和 `npm run dev`，打开本地服务的 `/cloudpass.html`。近景冰岩由 Blender 制作，发布版本使用内嵌 PBR 贴图的 GLB。远山和天空来自实景照片。

## 更新发布版本

执行 `npm test` 检查相机轨迹，再运行 `npm run build`。构建需要 zip 和 unzip。先在浏览器打开 `docs/index.html` 核对离线播放，再将源码和更新后的页面一起提交到 main。GitHub Pages 从 main 的 /docs 自动发布。

[运镜、交互和构建说明](docs/cloudpass-preview.md) · [实景素材来源与授权](src/cloudpass/assets/CREDITS.md)
