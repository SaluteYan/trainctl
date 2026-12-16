---
name: lab-gpu-shared-training
description: 在已配置 trainctl 的 lab-gpu 共享集群中查看资源、预检或提交训练、跟踪作业及按需获取文件。
---

在目标项目运行 trainctl project，读取该用户实际启用的项目、共享仓库、SSH 入口和集群状态地址。查看当前项目的 AGENTS.md。在节点读取 /opt/lab-slurm/docs/AGENT_SLURM_GUIDE.md 或集群首页的 /llms.txt，核对当前账号绑定与队列。遵守用户授权和集群规则。

1. 运行 trainctl cluster 核实遥测时效。使用本人共享目录中的训练环境、项目和数据。默认使用自动路由和集群指定的可见设备。
2. 询问或从项目文档确定训练目的、改动、峰值显存和入口参数。纯预检用 trainctl plan --no-confirmation-mail --vram 估算值，预检阶段不提交作业。
3. 展示候选节点、GPU 型号、MPS、分片、CPU、主机内存、时限、版本、输入、参数及方案编号和有效期。需要真实确认时使用原生提问卡或简明文字。等待确切回复。
4. 仅在用户明确确认同一方案后，运行 trainctl start ID --confirm ID。变更或过期时重新生成方案。提交结果不明时用唯一作业名和回执核对，避免重复提交。
5. 用 trainctl list --refresh 和 trainctl view 查询进展。使用 trainctl fetch ID 获取文件清单，再按需选择文件。只在用户明确授权该项任务时取消，核对当前作业状态和归属，再运行 trainctl cancel ID --confirm-job JOB_ID。

## Trainctl 实验描述与追溯

在已启用项目的实际 Git 工作树中执行 `trainctl project`，核对仓库、分支和共享提交。新分支先同步已提交的版本，禁止退回默认分支。发起正式方案时，根据本次对话、改动和已有实验，主动填写 `--title` 短标题、`--situation` 问题、`--goal` 预期、`--changes` 具体改动及 `--purpose` 训练目的。每项一句，描述随原方案一次确认。已知对照、续训或参考运行号时使用 `--baseline-run`、`--resume-run`、`--reference-run`。只有明确的量化标准才填 `--targets`，勿自行编造。

查询结果时核对 `trainctl list --refresh`、提交版本、轮数、评估口径和文件。后台自动写简要结果。有新证据时用 `trainctl annotate 运行号 --ai --fields '{"result":"简短结论","evidence":"依据及文件位置"}'` 补充，保留人工字段。有充分证据时才填 verdict（达到预期、部分达标、未达预期），其余保留待验证。区分运行完成、训练指标和独立评估。通过 `trainctl discover` 核对直接提交的个人作业，不确定的归属留在待归档。打开 `trainctl view --all --open` 可编辑、筛选和查看修订。不得因补录而提交、重跑或取消作业。
