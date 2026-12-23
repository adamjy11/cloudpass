# 实景素材来源与授权

破云段远山与天空使用以下公有领域（Public Domain）/ CC0 照片，经 `src/cloudpass/tools/prepare_backdrop.py` 抠除天空、去除蓝边并压缩为 WebP/JPEG。原图未随项目分发，需要重做时按下表下载后运行该脚本。

| 文件 | 内容 | 原图 | 作者 | 授权 |
|---|---|---|---|---|
| `peaks_main.webp` | 主峰群（尼泊尔梅拉峰顶望昆布喜马拉雅，3638×1755） | [Mera Peak Panorama Nepal.JPG](https://commons.wikimedia.org/wiki/File:Mera_Peak_Panorama_Nepal.JPG) | Andrewgrandison | Public domain |
| `sky.jpg` | 黄昏积云天空（8K 等距全景的仰角 −6°～64° 段） | [Kloppenheim 06 (Pure Sky)](https://polyhaven.com/a/kloppenheim_06_puresky) | Greg Zaal、Jarod Guest / Poly Haven | CC0 1.0 |

`backdrop.json` 由脚本生成，记录主峰全景像素尺寸和天空中太阳的位置，`backdrop.js` 据此摆放柱面巨幕。运行时将主峰全景水平翻转以对齐光向，用原片坐标修整山脊残留的云块。更换全景时请同步修改 ridgeGuide 和主峰锚点。
