<div align="center">

# ✦ Gemini娘 Live2D（原皮猫猫 / Q版小猫）

**基于简体中文社区「Gemini娘（原皮猫猫 / 哈基米 / 极其猫）」拟人形象制作的纯前端 WebGL2 实时网格形变 Live2D + Cubism 分层 PSD 开源项目**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-gemini.passionsugar.online-8ca8ff?style=for-the-badge)](https://gemini.passionsugar.online)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-a88cff?style=for-the-badge)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/Frontend-Pure%20WebGL2%20ES%20Modules-56d364?style=for-the-badge)](#技术架构)

</div>

---

## 预览（双形态一键热切换）

| 原比例形态 (`Standard`) | Q 版小猫形态 (`Chibi`) |
| :---: | :---: |
| ![Gemini娘 原比例 Live2D 预览](docs/preview_standard.png) | ![Gemini娘 Q版小猫 Live2D 预览](docs/preview_chibi.png) |

- 🌐 **在线体验（原比例）**：https://gemini.passionsugar.online/
- 🐾 **在线体验（直达 Q 版）**：https://gemini.passionsugar.online/?model=chibi

---

## 核心特性

- **双形态无缝热切换**：同时内置 **原比例 (`864×1152`)** 与 **Q 版小猫 (`640×960`)** 两套完整分层模型，点击顶部 **`原比例` | `Q版小猫`** 即时切换并自动释放旧 GPU 纹理。
- **原画像素级五官还原**：异色猫瞳（左玫红 / 右金珀）、纤细暖棕睫毛与双眼皮褶、细眉、额前碎刘海与精致 `:3` 小嘴均直接从原立绘像素级提取，保持神韵贴合。
- **自研零依赖 WebGL2 网格形变引擎 (`src/live2d-engine.js`)**：
  - 全部件细分 2D ArtMesh 三角网格实时形变，支持 `W` 键实时开启 GPU 网格线框透视（Wireframe）。
  - 紧致自然的 2.5D 伪三维转头与身体呼吸联动。
  - **WebGL2 Stencil Buffer（模板缓冲）** 动态眼白裁剪，眼球追踪鼠标视线平滑不越界，支持自然随机眨眼与 `^ ^` 微笑闭眼。
- **二阶弹簧摆物理系统 (`src/physics.js`)**：后发、侧鬓发、前额刘海、呆毛、猫耳、双星芒飘带、渐层猫尾（自动适配原比例左摆 / Q 版右摆）与眼神微高光的真实惯性回弹。
- **6 组简体中文社区经典表情差分 (`1`–`6`)**：
  1. `默认 · 猫猫笑` (`:3`)
  2. `星星眼 · 极其对`（“你是极其对的喵w”）
  3. `傲娇 · 飞机耳哈气`（猫耳压平 + 双虎牙哈气）
  4. `害羞 · 摸头呼噜`（`^ ^` 弯弯笑眼 + 脸颊红晕）
  5. `震惊 · 429 宕机`（RGB 故障特效）
  6. `深度思考 · 极客猫`
- **丰富互动与直播友好**：
  - **碰撞热区互动**：直接点击 **头顶 / 猫耳 / 呆毛 / 四角星发卡 / 脸蛋 / 猫尾** 触发物理回弹、临时表情与社区梗台词。
  - **口型同步（Lip-Sync）**：支持内置台词模拟口型（`Space`）与真实 **Web Audio API 麦克风口型同步**（线上需 HTTPS）。
  - **直播 / 调试工具**：内置 **星夜 / 白棚 / OBS 绿幕 (`#00FF00`) / 透明网格** 四种背景、Cubism 风格实时参数滑块调台、图层显隐检查器、`H` 键隐藏面板及透明 PNG 截图导出。
- **附带可导入 Live2D Cubism Editor 的 39 图层标准 `.psd`**：
  - 原比例分层源文件：`assets/psd/gemini_tan_live2d.psd`
  - Q 版小猫分层源文件：`assets/psd/gemini_tan_chibi_live2d.psd`

---

## 快速开始

前端为纯静态文件（零构建、零外部 CDN 依赖），任选一种静态服务即可在本地运行：

```bash
# 方式 1：使用内置 Python 静态服务
python serve.py 8765

# 方式 2：使用任意静态服务器（如 npx serve / Nginx / Caddy）
npx serve -l 8765 .
```

打开浏览器访问：
- `http://127.0.0.1:8765/`（原比例）
- `http://127.0.0.1:8765/?model=chibi`（Q 版小猫）

### 常用快捷键

| 按键 | 功能 |
| --- | --- |
| `1` – `6` | 切换 6 组表情差分 |
| `Space` | 开关模拟台词口型同步演示 |
| `W` | 开关 ArtMesh 三角网格线框透视 |
| `H` | 收起 / 展开右侧控制台（适合 OBS 录屏/直播） |
| 鼠标滚轮 / 拖拽 | 自由缩放与平移镜头 |

---

## 目录结构

```text
gemini-live2d/
├── index.html                           # Live2D 交互展示主页面
├── serve.py                             # 本地静态调试服务器
├── src/
│   ├── live2d-engine.js                 # WebGL2 ArtMesh 形变、2.5D 转头与模板缓冲引擎
│   ├── physics.js                       # 多链条二阶弹簧摆物理系统
│   ├── app.js                           # 交互控制、双模型热切换、口型同步与参数调台
│   └── styles.css                       # 界面样式与多背景预设（含 OBS 绿幕）
├── assets/
│   ├── master_raw.png                   # 原比例正面标准立绘底稿 (864×1152)
│   ├── chibi_master_raw.png             # Q 版正面原画底稿 (640×960)
│   ├── rig_manifest.json                # 原比例部件、枢轴、网格与碰撞热区清单
│   ├── physics.json                     # 弹簧物理参数配置
│   ├── expressions.json                 # 6 组社区表情差分参数
│   ├── parts/                           # 原比例 40 个透明 RGBA 独立部件
│   ├── chibi/
│   │   ├── rig_manifest.json            # Q 版部件、枢轴、网格与碰撞热区清单
│   │   └── parts/                       # Q 版 40 个透明 RGBA 独立部件
│   └── psd/
│       ├── gemini_tan_live2d.psd        # 原比例 39 图层 Cubism 分层 PSD
│       └── gemini_tan_chibi_live2d.psd  # Q 版 39 图层 Cubism 分层 PSD
├── scripts/                             # 可选：用于从底稿自动重新拆图与导出 PSD
│   ├── build_parts.py                   # 原比例像素级拆图与底层修补脚本
│   ├── build_chibi_parts.py             # Q 版像素级拆图与 PSD 导出脚本
│   └── export_psd.py                    # 标准 Adobe PSD (PackBits RLE) 生成器
├── reference/                           # 简体中文社区参考原图归档
└── docs/                                # README 实机预览图
```

### 可选：复现拆图与 PSD 导出流水线

如果你想调整拆图遮罩或重新生成分层 `.psd`：

```bash
pip install -r requirements.txt
python scripts/build_parts.py
python scripts/export_psd.py
python scripts/build_chibi_parts.py
```

---

## 版权与社区鸣谢

- **代码许可**：本仓库中的所有前端渲染引擎、物理系统、样式界面与 Python 构建脚本均采用 [MIT License](LICENSE) 开源。
- **角色设定与参考素材声明**：
  - 角色形象参考自简体中文 AI 拟人二创社区（**「蓝色大肥鱼 · AI 娘二创表情包开放档案」** [`lmy414/ai-girl-stickers`](https://github.com/lmy414/ai-girl-stickers) 及 **萌娘百科「Gemini娘」**）中的经典「原皮猫猫 / 哈基米 / 极其猫」设定（其中原皮猫猫三视图参考署名作者为 **观久**）。
  - MIT 许可**仅覆盖代码与脚本，不覆盖社区角色设定及参考画作本身**；参考原图及衍生二创切片仅作非商业同人展示与 Live2D 技术学习用途，著作权归原作者所有。如原作者需要补充署名、修改说明或申请下架，请随时提交 GitHub Issue，我们将第一时间处理。
