#!/usr/bin/env python3
"""Build an isolated synthetic dashboard without contacting a cluster."""
from pathlib import Path
import json
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "app"))
import view
import journal
from worker import write_json


def main():
    state = HERE / "demo-output"
    active = state / "projects"
    prefix = active / "demo"
    prefix.mkdir(parents=True, exist_ok=True)
    write_json(prefix / "project.json", {"id": "demo"})
    runs = []
    for index, (purpose, status, rounds) in enumerate([
        ("抓取策略 · 新场景验证", "queued", None),
        ("掌内旋转 · 基线实验", "completed", 1200),
        ("手部接触 · 调参试跑", "failed", 67),
    ]):
        run_id = f"2026010{3-index}T120000-{index:012x}"
        folder = prefix / "runs" / run_id
        folder.mkdir(parents=True, exist_ok=True)
        record = dict(id=run_id, project="demo", host="auto" if not rounds else "lab-node",
                      purpose="【模拟】" + purpose, status=status, completed_rounds=rounds,
                      parameters=dict(iterations=1200, num_envs=4096, minibatch_size=8192,
                                      mini_epochs=5, horizon_length=16, seed=42),
                      commit="demo", changes="用于熟悉搜索、曲线与实验文件入口的合成数据。",
                      remote_directory=f"/example/runs/{run_id}", artifacts=[],
                      submitted_at=f"2026-01-0{3-index}T03:59:59+00:00",
                      gpus=[{"index": "Slurm 分配" if not rounds else 1}])
        situation, task, action = [
            ("旧场景中的抓取效果能否迁移到新场景，还没有验证。", "检查不同摆放位置下的抓取稳定性。", "扩大物体初始位置的采样范围，保持策略结构不变。"),
            ("目前缺少可用于后续比较的掌内旋转基线。", "训练 1,200 轮，末轮训练达标率至少达到 65%。", "固定初始抓姿和随机种子，训练一版基础策略。"),
            ("接触后物体容易滑落。", "验证更短的更新间隔能否降低掉落率。", "把每个环境的采样步数从 32 调为 16。"),
        ][index]
        record.update(title=record["purpose"], situation=situation, task=task, action=action, changes=action,
                      branch=["scene-test", "main", "contact"][index])
        if index == 1:
            record["targets"] = [dict(metric="ep_goal_sr_pct", op=">=", value=65)]
        if rounds:
            record.update(actual_started_at=f"2026-01-0{3-index}T04:00:00+00:00",
                          actual_ended_at=f"2026-01-0{3-index}T05:12:35+00:00")
            output = folder / "files/training"
            output.mkdir(parents=True, exist_ok=True)
            with (output / "metrics.jsonl").open("w") as stream:
                for step in range(rounds):
                    success = 70 * (1 - math.exp(-step / 230)) + 3 * math.sin(step / 4)
                    point = dict(ep_goal_sr_pct=round(success, 2), ep_drop_pct=round(85 - success, 2),
                                 pos_err_m=round(0.025 - success / 5000, 5))
                    stream.write(json.dumps(dict(iter=step, **point)) + "\n")
            record["metrics"] = point
            if status == "failed":
                record["reason"] = "模拟故障，展示训练提前停止时的记录。"
            (folder / "summary.md").write_text(f"# {purpose}\n\n模拟实验完成 {rounds} 轮。\n")
            view.curves(folder)
        write_json(folder / "run.json", record)
        runs.append(record)
    view.refresh(state, active, journal.combine(state, runs))
    print("用浏览器打开模拟总览", state / "overview-all.html")


if __name__ == "__main__":
    main()
