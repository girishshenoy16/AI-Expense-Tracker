import subprocess
import sys
import os


def run_script(script_name):

    print("\n" + "=" * 60)
    print(f"Running: {script_name}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script_name],
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.stderr:
        print("ERROR:")
        print(result.stderr)


def main():

    base_dir = os.path.dirname(__file__)

    scripts = [
        "preprocess.py",
        "eda.py",
        "feature_engineering.py",
        "train_models.py",
        "model_evaluation.py"
    ]

    for script in scripts:

        script_path = os.path.join(base_dir, script)
        run_script(script_path)

    print("\n" + "=" * 60)
    print("ALL PIPELINE STEPS COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()