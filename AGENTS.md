# 给协助部署和使用 Trainctl 的 AI

## 用户请你部署时

1. 查看 README.md、docs/setup.md 和 docs/usage.md。用用户的语言说明工具能做什么。先运行 python3 demo.py；打开或链接生成的模拟页面。用当前用户的普通权限执行。
2. 检查 Linux、Python、Git、SSH、个人主目录，以及有没有已安装的 trainctl 或活动台账。只读取相关非秘密配置。需要账号时询问共享目录主账号、项目目录、SSH 别名、环境名和集群首页。登录、密钥和验证码均由用户在本机操作。
3. 使用 python3 setup.py init，或以 examples/settings.json 为模板在本机创建被忽略的 settings.json。将差异写在 overrides 中，避免改公共示例。只配置用户选定的项目。真实训练仓库和数据独立准备。先跑 doctor，再按用户条件跑 doctor --online。
4. 安装前说明目标目录和可选项。用户要求部署即可在授权范围安装。只有用户明确选择项目追踪后才对该项目运行 enable。遇到已有配置，先比较并说明，再决定是否 --upgrade。保留其他项目、运行记录和现有服务。若要在服务器使用，按 docs/setup.md 部署共享端一次，只将去掉邮件和本机敏感信息的设置放入该账号的共享目录。
5. 邮件为可选功能。Thunderbird 由用户在客户端确认安装；测试邮件需用户指定并授权。禁止把凭据、私人配置、运行数据、真实页面和生产日志加入 Git。
6. 验收包括安装目录、当前项目、节点、预检、总览及已选择的通知功能。将模拟结果与实际联网结果分开说明。预检使用 --no-confirmation-mail。禁止用真实 start 或 cancel 做安装测试。

## 用户要求训练时

- 先读项目规则、集群最新指南与项目设置。尊重集群用户绑定与共享盘权限。查 trainctl project、trainctl cluster 和队列，检查共享 Git 版本、输入文件及运行环境。若未启用，向用户说明所需项目配置。
- 使用 trainctl plan。默认由 Slurm 自动派发，指定机器须有用户要求或必要的兼容性依据。预检或模拟时传 --no-confirmation-mail，正式待确认方案按用户配置发提醒。
- 在一次确认里列出项目、方案编号、过期时间、候选节点和 GPU、资源及 MPS、版本和关键参数。使用客户端提问卡或清晰的文字请求。只有用户明确确认该方案后才运行 trainctl start ID --confirm ID。修改条件或过期需新方案。用户未回复时保持等待。
- 用 trainctl list --refresh 验证实际作业号和状态。提交结果不明时先查唯一作业名与远端回执。取消只针对用户明确授权的运行号和 JobID。用 trainctl fetch 按需取文件。
- 项目变更同步记录到文档。修改工具后运行 PYTHONPATH=app python3 -m unittest discover -s tests。测试使用临时目录和模拟调度器。

## Trainctl 实验描述与追溯

在已启用项目的实际 Git 工作树中执行 `trainctl project`，核对仓库、分支和共享提交。新分支先同步已提交的版本，禁止退回默认分支。发起正式方案时，根据本次对话、改动和已有实验，主动填写 `--title` 短标题、`--situation` 问题、`--goal` 预期、`--changes` 具体改动及 `--purpose` 训练目的。每项一句，描述随原方案一次确认。已知对照、续训或参考运行号时使用 `--baseline-run`、`--resume-run`、`--reference-run`。只有明确的量化标准才填 `--targets`，勿自行编造。

查询结果时核对 `trainctl list --refresh`、提交版本、轮数、评估口径和文件。后台自动写简要结果。有新证据时用 `trainctl annotate 运行号 --ai --fields '{"result":"简短结论","evidence":"依据及文件位置"}'` 补充，保留人工字段。有充分证据时才填 verdict（达到预期、部分达标、未达预期），其余保留待验证。区分运行完成、训练指标和独立评估。通过 `trainctl discover` 核对直接提交的个人作业，不确定的归属留在待归档。打开 `trainctl view --all --open` 可编辑、筛选和查看修订。不得因补录而提交、重跑或取消作业。
