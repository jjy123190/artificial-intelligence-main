# 实验四：课堂汇报材料

## 提交文件

- [实验报告](../../deliverables/lab4/实验四_小样本学习与特征校准_实验报告.docx)：8 页，含可更新的 Word 目录和 11 项配对消融的数值表。
- [可编辑 PPT](../../deliverables/lab4/实验四_小样本学习与特征校准_汇报_实时推理.pptx)：20 页，文件名含 `_实时推理`。
- [网站 Demo](../../deliverables/lab4/实验四_网站操作演示_Demo.mp4)：120.000 秒、1920×1080、H.264、30 fps；无音轨或字幕轨。

## 结果与复核路径

报告与 PPT 使用 2026-11-30 从网站获得的 CPU 推理响应。任务编号 `20261124`；每种 shot 单独运行一次，每次 75 张查询图，每种 shot 下所有 13 项使用同一批图片。内置默认模型本次 5-shot 为 64/75（85.33%）；1-shot 局部匹配为 56/75（74.67%），完整校准为 58/75（77.33%）。不把这些单次成绩解释为总体平均。“均衡上传”与内置推理使用同一组原始 PNG（25 张支持、75 张查询），13 项均逐张核对；普通上传默认关闭均衡，可单张预测且无需真实标签。

- 报告与幻灯片：`build_live_materials.py`；输入与渲染工作区为 `源码/.local/lab04-final-20261130/materials/`（本机制作缓存，不是正式交付）。按 `builtin-{shot}-{method}.json` 取 `queries` 逐张计数；`upload-exact-{method}.json` 与 `../input-parity.json` 用于两种入口一致性核验。权重不用重训。
- 跨类别特征漂移：在 `源码` 运行 `python -B -m experiments.lab04.measure_feature_shift --json .local/lab04-final-20261130/feature-shift.json`。只读训练统计和完整测试图像。分类成绩仍只来自本次网站返回值。
- `verify_live_materials.py` 核对正式 DOCX、PPTX、Office 渲染、目录页码、11 项消融差值与各项实时预测。前端回归可在 `源码/web` 中执行 `npm run test:lab04-upload`（真实上传）、`npm run test:lab04-product`（同图比较与可访问性）及 `npm run test:lab04-recovery`（异常恢复）。
- Demo：`record_demo_live_120s.mjs` 用浏览器真实选择全部 13 项，等待分类完成并展示结果，再进入模型对比、消融、模型说明和上传图片推理。`finalize_live_demo.py` 只剪去点击运行后的一段 CPU 等待；验证视频完整解码、静音轨道、关键帧与浏览器截图、逐图结果及导出文件。本次上传的是 [Mixkit 的真实狗狗视频](https://mixkit.co/free-stock-video/dog-being-petted-1478/) 第 2.8 秒的近景画面，作为无标签演示图，不计入 mini-ImageNet 的实验成绩。[帧、来源及许可](demo-assets/query-source.json)随制作脚本留存。最新录像证据在 `源码/.local/lab04-dog-demo-20261130/demo/`；报告和 PPT 的原始渲染记录不变。重新测量的耗时可变，不更改准确率。
- 在仓库根目录可运行 `python -B -X utf8 制作资料/实验四/build_live_materials.py`（先用 `test:lab04-product` 保存浏览器响应，再运行 `verify_live_paths.py` 核对两种输入并准备 5 张参考图和 1 张来自狗狗视频的待分类图；还需上述特征测量与本机 Office），或 `node 制作资料/实验四/record_demo_live_120s.mjs`、`python -B -X utf8 制作资料/实验四/finalize_live_demo.py`。后者默认只写制作目录，使用 `--verify-only --publish` 可在核验通过后发布成片。录制前在端口 8765 启动网站；重录应指定全新工作目录（`LAB04_RELEASE_WORK`），并准备 `demo-input`，不要覆盖已验收的录制。

实验研究的原始权重和批量评测证据独立保存在 `源码/outputs`。本次网站、报告、幻灯片和视频不将归档均值用作本次任务的成绩。

发布前：`render_live_materials.py` 渲染并检查目录和页面，`verify_live_materials.py --candidate` 校验候选，`publish_live_materials.py` 只替换指纹匹配且未打开的上版报告与幻灯片。待录像也通过验证后，运行 `write_live_record.py --write` 从实际返回值、成片和文件指纹生成交付记录。备份清单在工作目录的 `before-delivery`，不要把制作缓存复制进 `deliverables/lab4`。
