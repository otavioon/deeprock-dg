from pathlib import Path
import pandas as pd


tasks = [
    "binary_channel_identification/cigchannel",
    "facies/aicrowd_seamai",
    "faults/thebe",
    "salt/tgs",
    "seismic_attribute_computation/f3/envelope",
    "seismic_attribute_computation/f3/semblance",
    "super_resolution/seismic_super_resolution"
]

log_dir = Path("logs_fewshot_sfm")

stats = []

for model_dir in log_dir.iterdir():
    if not model_dir.is_dir():
        continue

    for task in tasks:
        model_task_dir = model_dir / task

        # if not model_task_dir.exists():
        #     stats.append({
        #         "model": model_dir.name,
        #         "task": task,
        #         "train_status": "not_started",
        #         "train_completed": False,
        #         "run": -1,
        #         'last_epoch': -1,
        #         "eval_status": "not_evaluated",
        #         "evalateds": ""
        #     })
        #     continue
    
        runs = [0, 1, 2]
        # for run_dir in model_task_dir.iterdir():
        for run in runs:
            run_dir =  model_task_dir / str(run)
            if not run_dir.exists():
                stats.append({
                    "model": model_dir.name,
                    "task": task,
                    "train_status": "not_started",
                    "train_completed": False,
                    "run": run,
                    'last_epoch': -1,
                    "eval_status": "not_evaluated",
                    "evalateds": ""
                })
                continue
                
            train_completed = False
            train_status = ""
            last_epoch = 0
            if (run_dir / "TRAIN_DONE").exists():
                train_completed = True
            
            metrics_file = run_dir / "train" / "metrics.csv"

            if not (metrics_file).exists():
                train_status = "train_not_started"
            else:
                if not train_completed:
                    train_status = "training" 
                else:
                    train_status = "train_completed"
                with open(metrics_file, "r", encoding="utf-8") as f:
                    lines = f.read().splitlines()

                if len(lines) > 1: #header only
                    last_epoch = int(lines[-1].split(',')[0])
            
            eval_status = "not_evaluated"
            evals = ["best_train", "best_val", "last"]
            evaluateds = []
            evaluate_str = ""
            # Now let's check evals
            if (run_dir / "evaluate").exists():
                for e in evals:
                    if (run_dir / "evaluate" / e / "metrics.csv").exists():
                        evaluateds.append(e)
            if len(evaluateds) == 3:
                eval_status = "all_evaluated"
            elif len(evaluateds) > 0:
                eval_status = "some_evaluated"
            
            if evaluateds:
                evaluate_str = ", ".join(evaluateds)

            stats.append({
                "model": model_dir.name,
                "task": task,
                "train_status": train_status,
                "train_completed": train_completed,
                "run": run_dir.name,
                'last_epoch': last_epoch,
                "eval_status": eval_status,
                "evalateds": evaluate_str
            })


df = pd.DataFrame(stats).sort_values(by=["train_status", "model", "task", "run"], ascending=[False, True, True, True])
print(df.to_markdown(index=False))