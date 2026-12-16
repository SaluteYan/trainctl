# Trainctl · 实验室 GPU 训练助手 · GPU Training Assistant

<details name="trainctl-language">
<summary><strong>English</strong></summary>

Ask your AI coding assistant to “check whether I can run 32 training iterations with this version of the code.” Trainctl checks the available resources and prepares a plan for your review. Once you confirm, Slurm assigns a GPU. Later, you can find the parameters, charts, and files for that run by experiment goal, date, Git commit, or job ID.

Trainctl is designed for **Linux, SSH, and the lab-gpu Slurm cluster**. Use it from your Linux computer or directly in the cluster’s shared workspace. Your project team provides the training code, models, datasets, Python environment, and cluster account.

## Follow an experiment across branches

Run `trainctl view --all --open` to filter by project, Git branch, date and server. Each entry gives a short title and four answers. What prompted the experiment? What was the goal? What changed? What happened? A completed job can still miss its target. Compare a run with its baseline and follow links to evaluations, videos and checkpoints.

After you enable a project, other worktrees with the same Git origin can reuse its settings. Plan from the intended branch and verify the shared commit. Install both ends for synchronized edit history. A personal Slurm accounting ID also lets you find jobs submitted outside Trainctl under **其他作业**. Use **待归档** for unmatched jobs. The editable service runs on your own computer. The offline demo is read-only.

Select **查看视频** on either the training run or its video export. The local dashboard downloads a remote clip only when you open it. To keep older clips available, use a separate output directory for each export.

## Try the offline demo

On GitHub, choose **Code → Download ZIP**. Extract the archive, open the entire folder in your AI coding tool, and run `python3 demo.py` from the repository root. If you have Git installed, you can also download the repository and run the demo with these commands.

```bash
git clone https://github.com/SaluteYan/trainctl.git
cd trainctl
python3 demo.py
```

Open `demo-output/overview-all.html` in your browser. Use the three simulated experiments to try the search, switch between metrics, and inspect training parameters. The demo works offline and writes files only inside the repository.

![The training dashboard showing simulated runs and an interactive chart](docs/demo.png)

## Copy this prompt into your AI coding assistant

> Read AGENTS.md and docs/setup.md in this repository. Run python3 demo.py first and show me the sample dashboard. Help me install Trainctl in English. Check my system and SSH aliases, then ask for any missing details about my primary cluster account, project folders, training environment, and notification preferences. Run the doctor checks and a read-only preflight with my configuration. Do not submit training jobs, request GPUs, or send email. Finish with copyable commands, the dashboard location, and any steps I need to complete myself.

The assistant can use the [setup wizard](setup.py) to generate your configuration. Start with one project so you can verify each step. The demo checks that the dashboard works locally. The SSH checks and project preflight verify access to the real cluster.

## Everyday use

| Ask your AI assistant | What Trainctl does |
| --- | --- |
| Enable training tracking for this project. | Registers the project folder once so future chats can use the same experiment history. |
| Which nodes are available? | Checks node status, GPU memory, GPU shares, and the queue. |
| Run a preflight using the current commit in the shared repository. | Checks the Git revision, inputs, environment, and resources, then shows the plan. |
| I confirm this plan. Start training. | Checks the 30-minute approval window and resources, submits the job once, and reports the run ID and Slurm job ID. |
| Find out why the last run failed and download its video. | Refreshes the run record, locates the logs, and retrieves the requested file if available. |

## Further reading

The detailed guides and dashboard are in Chinese. You can ask your AI assistant to walk you through them in English.

- [Setup guide](docs/setup.md) · Local and shared installations, SSH, email, and troubleshooting
- [Project configuration and training](docs/usage.md) · DexGen MuJoCo, POISE, DexFlex v4, and custom Python commands
- [Experiment dashboard](docs/overview.md) · Run status, charts, artifacts, and file locations
- [Release and validation notes](docs/release.md) · Package contents, tested workflows, and limitations

This repository includes the command-line tool, remote worker, HTML dashboard, project templates, AI instructions, user-level timer, and Thunderbird extension. Each user manages their own training records, email addresses, SSH keys, and credentials on their computer.

</details>

<details name="trainctl-language" open>
<summary><strong>简体中文</strong></summary>

在电脑上说「帮我用这版代码预检 32 轮训练」，AI 就可以用 Trainctl 查资源、生成待确认方案。确认后，实验室的 Slurm 调度系统分配显卡。几天后打开本机实验记录，按实验目的、日期、版本或作业号就能找到当时的参数、曲线和文件位置。

适合使用 **Linux、SSH 和实验室 lab-gpu 集群** 的同学。可以直接在实验室共享目录使用，也可以从自己的 Linux 电脑操作。训练模型、数据、Python 训练环境和集群账号由项目组提供。

## 几周后，怎么找回一次实验

运行 `trainctl view --all --open`，按项目、Git 分支、日期或服务器筛选。标题下的简述回答三个问题。遇到了什么问题？想达到什么效果？具体改了什么？点开看实际结果、对照实验、评估和视频。即使作业已完成，实验仍可能未达预期。

启用一次后，同一 Git 仓库的新分支和工作树可以沿用配置。在目标分支规划，核对共享端的提交。两端安装后可以同步修订。配置个人 Slurm 计费账号后，直接提交的任务也能在「其他作业」中找到，来源不明确的进入「待归档」。本机服务支持编辑，离线演示只读。

原训练和单独的导出任务都可以点击「查看视频」。打开远端视频时才下载，之后可直接播放或另存。建议每次导出使用独立目录，避免覆盖旧版。

## 第一次用，先看效果

在 GitHub 页面点击 **Code → Download ZIP**，解压后用 AI 编程工具打开整个文件夹，在仓库根目录运行 `python3 demo.py`。如果已经安装 Git，也可以用以下命令下载仓库并运行演示。

```bash
git clone https://github.com/SaluteYan/trainctl.git
cd trainctl
python3 demo.py
```

用浏览器打开 `demo-output/overview-all.html`。这里的三个模拟实验可以用来试搜索、切换曲线、看参数。演示只在仓库目录生成文件，离线也能运行。

![用模拟记录展示训练概览和可切换的指标曲线](docs/demo.png)

## 把这段话发给 AI

> 请阅读这个仓库的 AGENTS.md 和 docs/setup.md，先运行 python3 demo.py，让我看到模拟页面。用中文帮我安装 Trainctl，先检查系统和 SSH 别名，再询问缺少的主账号、项目目录、训练环境和通知偏好。用我的配置运行 doctor 与只读预检。不要提交训练、申请显卡或发邮件。最后把能直接复制的查看命令、页面位置和仍需我操作的步骤列给我。

AI 会用 [安装向导](setup.py) 生成你自己的配置。第一次只接一个项目最容易验证。能看见模拟实验说明本机页面正常，真实集群还需通过 SSH 和项目预检。

## 部署后怎么用

| 你可以对 AI 说 | 工具做什么 |
| --- | --- |
| 为当前项目启用训练追踪 | 关联项目目录和台账，注册一次即可 |
| 看一下集群现在有哪些可选节点 | 读取节点状态、显存、分片和排队信息 |
| 用共享仓库当前版本，预检一次训练 | 检查 Git 提交、输入、环境与资源，显示预检结果 |
| 确认这份方案，开始训练 | 核对 30 分钟有效期和资源，提交一次，返回运行号与作业号 |
| 查上次失败的原因，把视频拿回来 | 刷新台账，定位日志，按需取回指定文件 |

## 继续阅读

- [从零部署](docs/setup.md) · 本机、四机共享端、SSH、邮件与常见错误
- [项目配置与训练](docs/usage.md) · DexGen MuJoCo、POISE、DexFlex v4 和自定义 Python 入口
- [实验总览](docs/overview.md) · 查看状态、训练曲线、材料和路径
- [交接与验证记录](docs/release.md) · 发布范围、已测功能和运行边界

本仓库包含训练助手、远端执行程序、HTML 总览、项目模板、AI 指令、用户级定时器和 Thunderbird 扩展。训练记录、真实邮箱、SSH 密钥和登录凭据由每个用户在自己的电脑上管理。

</details>
