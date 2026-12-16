# 按项目使用 Trainctl

## 如何理解一次训练

一次计划由项目、代码提交、输入、资源和训练参数组成。计划号在提交后沿用为运行号。数字 JobID 是调度器给这次作业的编号。两者都能在台账中查询。自动模式在派发时确定执行节点，宿主机槽位与程序里的 cuda:0 含义不同。

在项目目录先运行 `trainctl project` 和 `trainctl cluster`。确认代码来自期望的共享仓库。训练快照以共享工作树已经提交的 Git 版本为准，本机修改需要先同步并核对。开训前请查看实验室当前指南，核对账号、存储、队列、遥测和依赖文件。纯 CPU 检查直接在自己的环境执行。

## 同一个仓库，新建了分支

在目标 Git 工作树内运行 `trainctl project`，核对 repository、worktree_branch、local_commit。GitHub SSH 和 HTTPS 的同一 origin 可匹配同一个已登记项目。不同 fork 按不同仓库处理。同一仓库登记多个项目而路径无法区分时，回到已登记目录。只在项目父目录中操作时使用配置的共享默认版本。

正式方案先检查共享端已有的同分支工作树。缺少工作树时，需先把指定提交推到 origin 对应分支。工具核对提交后，在共享项目目录下创建同级工作树。仅做无邮件预检时不会创建工作树。已有工作树版本不一致时应先人工核对并同步。不会自动覆盖已有分支或提交本机改动。

## 给一次实验写清楚前因后果

把以下选项放入已有的 `trainctl plan` 命令，在训练脚本参数分隔符 `--` 之前。标题和 STAR 随原方案一起确认。没有明确标准时去掉 targets。

```bash
--title '抓取稳定性 · 延长接触阶段' \
--situation '基线在抓起物体后容易滑落。' \
--goal '验证延长接触阶段能否把末轮训练掉落率降至 15% 以内。' \
--purpose '评估延长接触阶段对稳定性的影响' \
--changes '将接触阶段从 8 步延长至 16 步，其余配置保持一致。' \
--targets '[{"metric":"ep_drop_pct","op":"<=","value":15}]'
```

用 `--baseline-run` 指定基线，`--reference-run` 记录参考实验，`--resume-run` 记录续训来源。这里填写完整运行号，实际续训还需传训练脚本的检查点参数。训练目标支持 ep_goal_sr_pct、ep_drop_pct、pos_err_m、rot_err_rad、mean_step_rew、fps。命令行位置误差用米，页面用毫米。全部目标有数据并正常完成时，按全部满足、部分满足、全部未满足分别判定。缺失指标或提前结束时默认待验证。

后台依据记录生成结果。AI 在查询时可根据评估补充 `trainctl annotate 运行号 --ai --fields '{"result":"留出集 32 次有 24 次成功。","evidence":"eval_summary.json"}'`。该例是示意，须用真实证据替换。手动修订可以在网页完成。用 `trainctl discover --days 30` 查个人直接提交的 Slurm 作业。项目路径或作业名称中的训练编号不足以唯一关联时，请在待归档中核对。不会补造未知参数、Git 提交或测量值。

## 用一个例子预检

### DexGen MuJoCo

在启用了 dexgen-mujoco 的目录执行。将下方 student 改成你的共享主账号，核实模型和离线库文件属于当前实验。示例中的显存和时间仅用于预检。

```bash
PRIMARY=student
trainctl plan --purpose '标准 L20 预检' --changes '验证目录和资源' \
  --no-confirmation-mail --vram 12 --time 00:30:00 --type C -- \
  --asset-dir assets/linker_l20_left --mesh-dir assets/linker_l20_left \
  --template assets/linker_l20_left/hand_training_v2.xml \
  --offline-bank "/shared/users/$PRIMARY/datasets/DexGen/linker_l20_checked_epa_20261211/l20_standard_conditions_checked_epa.pt" \
  --iterations 32 --num-envs 4096 --linker-l20-curriculum-v2 --contact-solref .004
```

返回 awaiting_confirmation 说明预检已通过。查看 checked.targets、gres、mps、commit 和 parameters。该命令会保存方案。需要提醒的正式方案去掉 --no-confirmation-mail。续训时使用训练脚本的 --resume 和检查点路径，--iterations 填目标总轮数。POISE 需要带有对应训练入口的项目版本。示例中的 worktrees 是分支到本机、共享目录的映射，按实际情况调整或移除。

### DexFlex v4

启用 dexflex 后，确认共享仓库提供 experiments/l20_contact_v4 下的 train_all.py、protocol.py 和 run.sh，并备好专家数据及冻结输入目录。工具读取四阶段步数并核对数据摘要。当前入口面向新训练。

```bash
trainctl plan --purpose 'DexFlex v4 预检' --changes '核对四阶段配置' \
  --no-confirmation-mail --vram 12 --type C -- \
  --motion-label clean_policy_increment_fk
```

### 自己的 Python 项目

在 settings.json 的 profiles 中选择 command。将 [command.json](../examples/command.json) 整个对象复制到 overrides.command 中，修改其中的目录、程序和输入。以下内容是 settings.json 的局部示范，可与其他项目并用。

```json
{
  "profiles": ["command"],
  "overrides": {
    "command": {
      "id": "my-training",
      "adapter": "command",
      "scheduler": "lab-slurm",
      "root": "{projects}/MyProject",
      "code_root": "{projects}/MyProject",
      "repo": "{shared}/projects/MyProject",
      "storage": "{shared}/logs/MyProject/trainctl",
      "command": ["-u", "train.py", "--log-dir", "{log_dir}"],
      "inputs": ["data/inputs.json"]
    }
  }
}
```

程序由节点配置中的 Python 启动。{log_dir} 是每次运行的独立输出目录参数。{projects} 是本机项目区，{shared} 是本人共享目录，{home} 是当前用户主目录。可在模板增加 envs 字段，按节点键覆盖该项目的环境名。运行前让 AI 核对训练脚本支持的参数，并将实际参数值同步写入 --parameters。

```bash
trainctl plan --purpose '自定义 PPO 检查' --changes '验证入口' \
  --no-confirmation-mail --vram 12 \
  --parameters '{"iterations":32,"num_envs":512,"minibatch_size":512,"mini_epochs":5,"horizon_length":16}' \
  -- --iterations 32 --num-envs 512 --minibatch-size 512 --epochs 5 --horizon 16
```

通用入口要求上述五个正整数。--parameters 用于登记，训练程序真正收到的是 command 和独立分隔符 -- 后面的参数。其他训练框架需要据实扩展适配器。训练器按轮写 metrics.jsonl，每行是 JSON，例如 `{"iter":0,"ep_goal_sr_pct":15.5,"ep_drop_pct":23.1,"pos_err_m":0.012}`。iter 从 0 起算。使用其他指标格式时仍可记录作业状态和文件位置。

## 提交、追踪与取消

默认 --cpus 2、--mem auto、--compute auto、--type C。显存按全流程峰值和合理余量申请，实际有相机、视频或渲染传感器时才用 CG。自动派发使用集群的候选范围，只有需要固定运行节点时才用 --host。可在 `trainctl plan --help` 查看其他选项。审批前请复核实际版本、输入和 MPS。盲跑 IsaacLab 要求 shared_MPS=ON。

以下是分开的操作示例。启动和取消分别需要用户明确授权。

| 时机 | 操作 |
| --- | --- |
| 用户确认同一份有效方案后 | `trainctl start PLAN_ID --confirm PLAN_ID`，两处填同一个计划号 |
| 查看作业 | `trainctl list --refresh`，核对 job_id、slurm_state、assigned_node 和实际轮次 |
| 查看本机台账 | `trainctl view --all --open` |
| 列出远端文件 | `trainctl fetch PLAN_ID` |
| 下载单个文件 | `trainctl fetch PLAN_ID training/metrics.jsonl`，文件名以实际清单为准 |
| 已获该任务的取消授权 | `trainctl cancel PLAN_ID --confirm-job JOB_ID`，再刷新核对终态 |

queued 表示任务正在排队或启动。running 表示已出现训练进程。unconfirmed 表示提交结果待核实。completed、failed、interrupted 分别表示完成、失败、中断。历史摘要和下载文件位于 ~/.local/share/trainctl/projects/项目编号/runs/运行编号/。任务结束后有独立评估数据时，汇报应注明具体评估条件。
