# Trainctl · GPU training assistant for the lab

[简体中文](README.md) · **English**

Ask your AI coding assistant to “check whether I can run 32 training iterations with this version of the code.” Trainctl checks the available resources and prepares a plan for your review. Once you confirm, Slurm assigns a GPU. Later, you can find the parameters, charts, and files for that run by experiment goal, date, Git commit, or job ID.

Trainctl is designed for **Linux, SSH, and the lab-gpu Slurm cluster**. Use it from your Linux computer or directly in the cluster’s shared workspace. Your project team provides the training code, models, datasets, Python environment, and cluster account.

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
