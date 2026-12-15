# 仓库交接说明

## 2026-12-16 首次打包

取自个人电脑上实际运行的 Trainctl，包括命令行、远端工作程序、Slurm 集群和历史记录兼容逻辑、DexGen PPO 与 POISE 解析、DexFlex v4、通用 Python 命令入口、实验页面、Firefox Snap 支持、邮件队列及 Thunderbird 扩展。共享端与本机使用同一份源代码，通过安装角色决定目录和执行位置。

- app/ 为核心源码。worker.py 通过 SSH 随请求送到提交节点，提交时写入运行目录。
- systemd/ 保存本机同步服务和定时器。assets/ 提供桌面入口、Native Messaging 模板和扩展包。thunderbird-extension/ 保存可审查的扩展源码。
- examples/ 包含四节点、两组已用项目、额外工作树和自定义命令模板。setup.py 根据个人设置生成实际配置。共享主账号、SSH 别名、集群地址、项目根目录和邮箱均可重新配置。
- AGENTS.md 和 skills/ 提供 AI 安装与操作规则。项目不依赖特定 AI 客户端。实验室管理员提供的调度程序、模型与私有数据由实际使用者单独取得。
- 旧代码中固定写入的个人路径、旧服务器别名和状态接口已参数化。可在 status_urls 中按顺序填写主备地址。更新后的 lab-submit 路径会为可识别的普通输入文件加 --input-file，在共享任务快照准备好后检查预览和 MPS 预检。外部依赖与间接输入仍需项目负责人核对。

## 发布验证

在仓库根执行 `PYTHONPATH=app python3 -m unittest discover -s tests`。离线测试使用临时用户目录和调度器替身，覆盖安装、隔离、升级、确认、排队、取消校验、快照、产物和浏览器页面。演示数据由 demo.py 本地生成。

在原实验室用个人配置进行无邮件预检时，两个项目均返回四个候选节点。没有真实提交、取消作业或发送通知。Ada 节点的旧版 Git 可能需要手工核对可信仓库真实路径。以新电脑上的 doctor 结果和当前集群预检为准。

## 更新扩展

修改扩展源码后，在仓库根运行以下命令重建 XPI，再在 Thunderbird 中更新安装。

```bash
python3 -m zipfile -c assets/trainctl-mail.xpi thunderbird-extension/manifest.json thunderbird-extension/mail.js
```
