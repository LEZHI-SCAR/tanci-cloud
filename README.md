# 彈詞工作台 · 雲端版（Streamlit Cloud）

明清弹词刻本智能校订与数字化传播 —— 对照阅读演示端。

## 功能

| 视图 | 内容 |
|---|---|
| **對照閱讀** | 《玉釧緣》16 页演示数据：原扫描页 + 字格框、现代阅读版（**人工标点** 1987 整理本 / **模型标点** p10 自训模型 并排对比）、**校记联动**（选条 → 原文朱底高亮 + 刻本↔整理本证据）、**说书朗读**（七言格律 2/2/3 微停顿 + 古筝配乐自动避让） |
| **現場辨識** | 拖入任意扫描页 → PP-OCRv4 行级检测＋识别（onnxruntime CPU，云端推理，页图不上传留存） |
| 說明 | 技术路线速览 |

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 部署到 Streamlit Cloud

1. 本仓库推送到 GitHub 后，登录 <https://share.streamlit.io> → **New app** → 选择本仓库 → 部署；
2. 依赖与启动命令由 `requirements.txt` 与 `app.py` 自动识别，无需额外设置；
3. 部署完成后得到公开网址（形如 `https://<user>-tanci-cloud.streamlit.app`）。

## 目录

```
app.py                  # 单文件应用（无前端工程）
requirements.txt        # 依赖
data/yuchuanyuan/       # 16 页演示数据（字格坐标 / 现代文本 / 校记 / 模型标点）
assets/models/          # PP-OCRv4 det/rec + 字典（现场辨识用）
assets/audio/bg_loop.wav# 古筝配乐 loop
.streamlit/config.toml  # 宣纸主题
```

## 说明

云端简版不含 p10 标点模型的**现场推理**与字格级切分（模型权重 409MB + BERT 333MB，
超出 GitHub 单文件 100MB 限制），故模型标点以预生成结果呈现；完整现场推理见本地完整版。
