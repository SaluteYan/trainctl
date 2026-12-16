# 从零部署

## 1. 准备资料

本机推荐 Ubuntu 和 Python 3.10 或更新版本，安装 Git、OpenSSH 客户端、tar 和浏览器。核心程序只使用 Python 标准库。macOS、Windows 原生环境与其他调度系统尚未验证。服务器需提供实验室的 lab-submit、lab-cancel、Slurm 和共享存储。普通 Slurm 集群需要移植提交接口。

向项目负责人索取以下信息即可，不要向 AI 提交密码、密钥或验证码。

| 要问的内容 | 填写位置或用途 |
| --- | --- |
| 共享主账号 | 假设目录是 /shared/users/alice，那么 primary 填 alice，各台登录名可以不同 |
| 个人独占的 Slurm 计费账号 | 可选的 slurm_account，用于查找直接提交的个人作业。若多人共用或不清楚，请留空 |
| 电脑上的科研项目总目录 | projects，示例为 ~/PhdResearch |
| 已有的训练代码和数据在哪 | 核对 examples 中对应模板的 root、code_root、repo、storage 和 inputs |
| 集群首页、节点名和本机 SSH 别名 | status_urls 指向首页下的 /api/status；hosts 里的 ssh 是本机实际能连到的名字 |
| 每个节点能用的 Python 环境 | hosts 里的 env 对应共享目录 envs 下的文件夹名 |

先连实验室网络。在终端执行 `ssh 你的别名`，核对主机指纹并完成账号绑定。自动同步需要无需交互的 SSH 登录。可以请 AI 执行 `ssh -o BatchMode=yes 你的别名 hostname` 检查。遇到权限错误时确认账号、挂载和 ACL，联系管理员处理跨账号目录。训练目录、环境和数据须在所有候选节点可访问。

## 2. 生成个人配置

在解压或克隆后的仓库目录执行。每次按回车就使用方括号里的默认值。

```bash
python3 demo.py
python3 setup.py init
python3 setup.py doctor
python3 setup.py doctor --online
```

向导在当前仓库根生成私有的 `settings.json`。AI 也可以复制 [示例](../examples/settings.json) 并修改。每次修改后重新运行两种检查。带 --online 的检查会连接状态接口，依次读取各节点的 Git 提交和运行条件。它不会提交作业。首次只想看页面，可以在 demo.py 后停止。

示例按本实验室配置了 4 台机器。请核对本机的 SSH 别名，尤其是 PRO 6000 和 Ada。若只有一个共享环境，可以把相应 env 改为同一个名称。若实际项目名称、路径或启动脚本与模板不同，将相应模板的**完整对象**放进 settings.json 的 overrides 下，键为模板名。详见[自定义入口](usage.md)。备用状态地址可以追加到 status_urls，旧 Grafana 接口是可选项。

## 3. 安装和启用

本机可运行下面的命令。没有 systemd 用户会话时去掉 --timer，用 `trainctl sync` 手动刷新。

```bash
python3 setup.py install --timer
~/.local/bin/trainctl --help
```

安装器把程序写到 ~/.local/lib/trainctl，入口是 ~/.local/bin/trainctl，配置在 ~/.config/trainctl，实验记录在 ~/.local/share/trainctl。应用菜单里搜索 Trainctl 即可打开页面。终端找不到 trainctl 时直接使用完整路径。定时器在上一次执行结束约 45 秒后再次同步，依赖本机用户会话和网络。

安装器会打印每个项目对应的 enable 命令。选定要启用的项目，执行那一行。它会登记项目，并按需向项目根目录的 AGENTS.md 追加训练指令。如果需要让 AI 在该目录知道完整的确认要求，可将本仓库 AGENTS.md 的「用户要求训练时」一节合并到项目现有规则。进入该项目后检查以下输出。

```bash
~/.local/bin/trainctl project
~/.local/bin/trainctl cluster
~/.local/bin/trainctl list
~/.local/bin/trainctl view --open
```

看到项目编号、正确的共享目录和节点列表后，再按[训练使用说明](usage.md)做无邮件预检。空台账首次打开显示「暂无实验记录」。

## 4. 共享台账与服务器入口

只用个人电脑提交时，trainctl 通过 SSH 发送执行程序。若要同步描述、从 Slurm 补录作业或直接在服务器对话中创建方案和查历史，按以下步骤在本人共享目录安装一次。

1. 使用主账号，在共享区的 projects 下克隆本仓库，或把从 GitHub 下载的源码解压到这里。准备独立的 settings.json，沿用本机的 primary、profiles、SSH 别名、节点和环境配置，mail 设为 null。共享端通过模板中的 repo 定位项目。避免把个人邮件、密钥或本机台账传到服务器。
2. 在共享端的仓库目录执行 `python3 setup.py doctor --shared` 和 `python3 setup.py install --shared`。检查打印的项目路径，再根据需要执行指定项目的 enable。工具使用 /shared/users/主账号/bin/trainctl，建议将这个 bin 目录加入各节点的 PATH。
3. 在各节点运行该入口的 project 和 cluster，并核实共享目录、输出目录、.local/share/trainctl 及 .config/trainctl 的跨节点权限。不同 UID 的账户需管理员配置默认 ACL。共享端与本机使用相同项目编号和提交别名。
4. 双向同步方案、提交标志、运行摘要和修订记录。两端版本和 slurm_account 保持一致，个人备注也会存到共享账号下。各端根据共享作业回执获取运行状态，按需取回文件。请在一台个人电脑上启用邮件，避免多台桌面重复投递。

安装本机时使用 `--timer` 会启动用户级同步定时器和网页服务。更新程序时用 `python3 setup.py install --upgrade --timer`。在本机运行以下命令验收。

```bash
systemctl --user is-active trainctl-sync.timer trainctl-view.service
trainctl discover --days 30
trainctl view --all --open
```

网页仅在本机 127.0.0.1:18763 监听，勿对外转发。使用可信个人电脑。无 systemd 时可以在另一个终端运行 `trainctl serve` 并按需执行 `trainctl sync`。关闭服务用 `systemctl --user disable --now trainctl-view.service`。浏览器直接打开 HTML 时只能查看。系统休眠或用户会话退出后，同步可能暂停。

## 5. 可选的 Thunderbird 提醒

向导里填写本机 Thunderbird 已登录的发件地址和接收地址，或在 settings.json 里将 mail 设置成以下格式。请用自己的地址替换示例。

```json
{"transport": "thunderbird", "sender": "sender@example.org", "recipient": "recipient@example.org"}
```

安装后，在 Thunderbird 140 或更新版本里选择「附加组件和主题 → 齿轮 → 从文件安装附加组件」，选择仓库中的 [trainctl-mail.xpi](../assets/trainctl-mail.xpi)。扩展读取已登录身份，调用本机助手取出待发通知，再通过该身份发信。确认或结束提醒依赖 Thunderbird 运行。Linux 原生 Thunderbird 可使用 ~/.mozilla/native-messaging-hosts，沙箱版的权限需另行核实。

`trainctl mail status` 的 thunderbird_connected 和 sender_configured 都为 true 时，表示能连接且匹配发信身份。用户明确希望发测试邮件时才运行 `trainctl mail test`。测试回执独立存放。扩展源码位于 thunderbird-extension，安装器会校验打包内容。通用 SMTP 代码随源码保留，向导默认关闭发信，选配时使用 Thunderbird。

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| 账号已登录但 Git 拒绝目录所有权 | 检查本人共享路径的 realpath 和仓库归属。部分旧 Git 版本需要在该节点单独登记已确认可信的真实工作树。只设置具体路径，避免全局通配。 |
| 提示缺少 lab-submit | 核对 SSH 非交互环境中的 PATH，确认已进入正确的集群 |
| 方案 30 分钟过期 | 重新 plan 并确认，已提交的任务可在队列等待 |
| 已提交但状态不明 | 使用 list --refresh 并按 tc-加编号末尾 12 位查 squeue 和 sacct，先查清远端回执 |
| 预检失败或显存不足 | 查看具体节点、输入和 ACL，调整资源后重新生成方案 |
| 修改配置后仍指向旧项目 | 已启用项目的 project.json 是独立快照。用 AI 比对新版 config.json 中对应的 profile，确认后只更新本项目的 project.json，保留运行目录和方案记录。 |

升级前查看已有配置，运行 `python3 setup.py install --upgrade` 可备份并替换不同的安装文件。修改过定时器时同时传 --timer。备份在安装前缀下的 .local/share/trainctl/backups。停用自动同步可运行 `systemctl --user disable --now trainctl-sync.timer`。如需停用邮件，在 Thunderbird 中禁用该扩展。保留台账便于回看历史。

## 给 AI 的长期项目指令

项目启用时会向目标目录写入简短规则。若想让 Codex 识别更详细的共享训练流程，可把仓库中的 skills/lab-gpu-shared-training 文件夹放到已启用项目的 .agents/skills/ 下。已有同名技能时先比较内容，保留项目特有的说明。其他 AI 工具可以直接阅读该文件。调度规则以当前集群发布的指南为准。
